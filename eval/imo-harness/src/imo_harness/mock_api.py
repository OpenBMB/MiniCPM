"""Local synthetic LLM API for exercising the GVR pipeline over real HTTP."""

import json
import math
import random
import re
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ._math.templates import PROOF_GENERATION, PROOF_VERIFICATION
from .common import atomic_json, canonical, read_json, sha256


def sampling_parameters(body):
    """A small, explicitly synthetic sampling contract, not a model tokenizer."""
    supported = {
        "model",
        "messages",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "max_completion_tokens",
        "seed",
    }
    if set(body) - supported:
        raise ValueError("Unsupported mock parameters: " + ", ".join(sorted(set(body) - supported)))
    parameters = {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "seed": None}
    parameters.update({k: body[k] for k in parameters if k in body})
    for name in ("temperature", "top_p"):
        value = parameters[name]
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(name + " must be finite")
    if parameters["temperature"] < 0 or not 0 < parameters["top_p"] <= 1:
        raise ValueError("Invalid sampling parameters")
    if (
        type(parameters["top_k"]) is not int
        or parameters["top_k"] not in (-1, 0)
        and parameters["top_k"] < 1
    ):
        raise ValueError("top_k must be -1, 0 or a positive integer")
    if parameters["seed"] is not None and type(parameters["seed"]) is not int:
        raise ValueError("seed must be an integer")
    for name in ("max_tokens", "max_completion_tokens"):
        if name in body and (type(body[name]) is not int or body[name] < 1):
            raise ValueError(name + " must be a positive integer")
    if type(body.get("stream", False)) is not bool:
        raise ValueError("stream must be boolean")
    options = body.get("stream_options", {})
    if not isinstance(options, dict) or set(options) - {"include_usage"}:
        raise ValueError("Unsupported stream_options")
    if "include_usage" in options and type(options["include_usage"]) is not bool:
        raise ValueError("include_usage must be boolean")
    return parameters


def mock_options(value):
    if not isinstance(value, dict):
        raise ValueError("mock must be an object")
    options = {
        "fault": "none",
        "fault_first_attempts": 1,
        "delay_seconds": 0,
        "chunk_delay_seconds": 0,
        "proof_chars": 0,
    }
    if set(value) - set(options):
        raise ValueError("Unknown mock options")
    options.update(value)
    if options["fault"] not in {"none", "http429", "broken_stream", "invalid_score"}:
        raise ValueError("Unsupported mock fault")
    for name in ("fault_first_attempts", "proof_chars"):
        if type(options[name]) is not int or options[name] < 0:
            raise ValueError(name + " must be a nonnegative integer")
    for name in ("delay_seconds", "chunk_delay_seconds"):
        if (
            type(options[name]) not in (int, float)
            or not math.isfinite(options[name])
            or options[name] < 0
        ):
            raise ValueError(name + " must be finite and nonnegative")
    return options


class MockJournal:
    """Independent server evidence, persisted before sending any response bytes."""

    def __init__(self, output=None, seed=0):
        self.root = Path(output) / "mock-api-calls" if output is not None else None
        self.seed = seed
        self.session_id = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.records = {}
        self.attempts = Counter()
        if self.root:
            for path in sorted(self.root.glob("*.json")):
                row = read_json(path)
                if row["seed"] != seed:
                    raise ValueError("Mock journal seed changed; choose a new output directory")
                self.records[row["provider_response_id"]] = row
                self.attempts[row["request_id"]] = max(
                    self.attempts[row["request_id"]], row["attempt"]
                )

    def next_attempt(self, request_id):
        with self.lock:
            self.attempts[request_id] += 1
            return self.attempts[request_id]

    def record(self, row):
        row = {**row, "mock": True, "seed": self.seed, "session_id": self.session_id}
        with self.lock:
            if self.root:
                atomic_json(self.root / (row["provider_response_id"] + ".json"), row)
            self.records[row["provider_response_id"]] = row

    def summary(self):
        with self.lock:
            rows = list(self.records.values())
        return {
            "schema_version": 2,
            "mock": True,
            "seed": self.seed,
            "session_id": self.session_id,
            "calls": dict(Counter(row["stage"] for row in rows)),
            "scores": dict(Counter(str(row["score"]) for row in rows if row["score"] is not None)),
            "session_calls": dict(
                Counter(row["stage"] for row in rows if row["session_id"] == self.session_id)
            ),
        }


def task_kind(prompt):
    # Generation contains a quoted grading rubric: do not classify by "score".
    if prompt.startswith(
        PROOF_VERIFICATION.format(statement="", proof="").split("\n## Problem\n")[0]
    ):
        return "V"
    if prompt.startswith(PROOF_GENERATION.split("{question}")[0]):
        return "R" if "\n## Candidate Solution(s) to Refine\n" in prompt else "G"
    raise ValueError("Unsupported prompt: expected the harness G/V/R templates")


class MockModel:
    def __init__(self, seed=0):
        self.seed = seed

    def respond(self, prompt, request_id, parameters):
        stage = task_kind(prompt)
        temperature = parameters["temperature"]
        digest = sha256(
            canonical([self.seed, request_id if temperature else "", prompt, parameters])
        )
        # Three toy variants use weights 0.5/0.3/0.2. This is not LLM sampling.
        count = parameters["top_k"]
        count = min(count, 3) if count > 0 else 3
        weights = [
            math.exp(math.log(weight / 0.5) / temperature) if temperature else 0
            for weight in (0.5, 0.3, 0.2)[:count]
        ]
        weights[0] = 1
        total, cumulative, keep = sum(weights), 0, 0
        for weight in weights:
            cumulative += weight / total
            keep += 1
            if cumulative >= parameters["top_p"]:
                break
        choice = random.Random(int(digest, 16)).choices(range(keep), weights=weights[:keep], k=1)[0]
        if stage != "V":
            digest = sha256(canonical([digest, choice]))
        if stage == "V":
            score = [0, 0.5, 1][choice]
            text = (
                "Here is my evaluation of the solution:\n"
                "This is a synthetic protocol test. The score is sampled, not a mathematical judgment.\n\n"
                "Based on my evaluation, the final overall score should be:\n"
                f"\\boxed{{{score}}}"
            )
        else:
            action = "Refined" if stage == "R" else "Generated"
            text = (
                "## Solution\n"
                f"{action} mock candidate {digest[:24]}.\n\n"
                "This synthetic solution exercises parsing, verification and refinement. "
                "It is not a proof of the supplied problem. "
                "For the demonstration identity, n and n+1 are consecutive integers; "
                "one is even, so their product is even."
            )
        return text


class MockServer(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 128


def make_server(host="127.0.0.1", port=0, seed=0, output=None, options=None):
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("The mock server must bind to loopback")
    model = MockModel(seed)
    journal = MockJournal(output, seed)
    options = mock_options({} if options is None else options)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, value, status=200, content_type="application/json"):
            data = value.encode() if isinstance(value, str) else canonical(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            path = urlsplit(self.path).path
            if path != "/v1/chat/completions":
                self.send({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 8 * 1024 * 1024:
                    raise ValueError("Request size outside supported range")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                messages = body.get("messages")
                if isinstance(messages, str):
                    prompt = messages
                else:
                    prompt = messages[-1]["content"]
                    if isinstance(prompt, list):
                        prompt = "".join(part["text"] for part in prompt)
                if not isinstance(prompt, str):
                    raise ValueError("Expected text input")
                request_id = self.headers.get("X-GVR-Request-Id") or uuid.uuid4().hex
                parameters = sampling_parameters(body)
                stage = task_kind(prompt)
                if options["fault"] == "broken_stream" and not body.get("stream"):
                    raise ValueError("broken_stream requires stream: true")
                attempt = journal.next_attempt(request_id)
                text = model.respond(prompt, request_id, parameters)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                self.send({"error": str(exc)}, 400)
                return
            rid = "mock-" + uuid.uuid4().hex
            fault = options["fault"] if attempt <= options["fault_first_attempts"] else "none"
            if fault == "invalid_score" and stage == "V":
                text = "Synthetic invalid verification response: no parseable score."
            if stage != "V" and options["proof_chars"] > len(text):
                # Deterministic varied text can exercise proof-size filters.
                extra = []
                for i in range((options["proof_chars"] - len(text)) // 65 + 1):
                    extra.append(sha256(canonical([request_id, i])) + " ")
                text = (text + "".join(extra))[: options["proof_chars"]]
            cap = min(
                body.get("max_tokens", len(text)), body.get("max_completion_tokens", len(text))
            )
            finish = "length" if len(text) > cap else "stop"
            text = text[:cap]  # One Unicode character is one synthetic budget unit.
            if fault == "broken_stream":
                text, finish = text[:32], None
            if fault == "http429":
                text, finish = "", None
            scores = re.findall(r"\\boxed\{(0|0\.5|1)\}", text)
            score = float(scores[-1]) if stage == "V" and scores and finish == "stop" else None
            journal.record(
                {
                    "request_id": request_id,
                    "attempt": attempt,
                    "stage": stage,
                    "request_sha256": sha256(canonical(body)),
                    "provider_response_id": rid,
                    "http_status": 429 if fault == "http429" else 200,
                    "text_sha256": sha256(text),
                    "finish_reason": finish,
                    "score": score,
                }
            )
            try:
                time.sleep(options["delay_seconds"])
                if fault == "http429":
                    self.send({"error": "Synthetic rate limit", "mock": True}, 429)
                    return
                self.send_completion(body, text, rid, finish)
            except (BrokenPipeError, ConnectionResetError):
                # A deliberately timed-out client may already have disconnected.
                pass

        def send_completion(self, body, text, rid, finish):
            # No fabricated model token usage: the character budget is synthetic.
            result = {
                "id": rid,
                "object": "chat.completion",
                "model": body.get("model", "mock-gvr"),
                "mock": True,
                "usage": {},
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish,
                    }
                ],
            }
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                for start in range(0, len(text), 32):
                    self.send_event(
                        {
                            "id": rid,
                            "mock": True,
                            "choices": [
                                {"index": 0, "delta": {"content": text[start : start + 32]}}
                            ],
                        }
                    )
                    time.sleep(options["chunk_delay_seconds"])
                if finish:
                    self.send_event(
                        {
                            "id": rid,
                            "mock": True,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        }
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            else:
                self.send(result)

        def send_event(self, event):
            self.wfile.write(("data: " + canonical(event) + "\n\n").encode())
            self.wfile.flush()

    server = MockServer((host, port), Handler)
    server.journal = journal
    return server


@contextmanager
def running_mock(seed=0, port=0, output=None, options=None):
    server = make_server(port=port, seed=seed, output=output, options=options)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        if output is not None:
            atomic_json(Path(output) / "mock-api-report.json", server.journal.summary())
