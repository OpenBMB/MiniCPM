"""Behavioral checks for shared configuration, synthetic faults and recovery evidence."""

import json
import runpy
import threading
from pathlib import Path

import pytest
from test_contracts import engine_policy
from test_mock_api import prompts

from imo_harness.cli import defaults, main
from imo_harness.common import atomic_json, read_json, request_key, sha256
from imo_harness.mock_api import running_mock
from imo_harness.providers import HTTPProvider, ProviderFailure, UnknownOutcome
from imo_harness.store import RunStore


def job(stage="G", **parameters):
    wire = {
        "model": "mock-gvr",
        "stream": True,
        "messages": [{"role": "user", "content": prompts()[stage]}],
        **parameters,
    }
    return {"id": stage, "wire": wire, "request_key": request_key(stage, wire)}


def provider(server, output, **settings):
    return HTTPProvider(
        {
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "model": "mock-gvr",
            "mock": True,
            **settings,
        },
        output,
    )


@pytest.mark.parametrize("stream", [False, True])
def test_mock_sampling_caps_and_explicit_rejections(tmp_path, stream):
    with running_mock(output=tmp_path) as server:
        p = provider(server, tmp_path)
        short = p.call(job(max_tokens=1, temperature=0, stream=stream))
        assert short["text"] == "#" and short["finish_reason"] == "length"
        assert short["usage"] == {}
        p = provider(server, tmp_path / "greedy")
        first = p.call(job("V", temperature=0, max_completion_tokens=999, stream=stream))
        assert first["text"].endswith(r"\boxed{0}") and first["finish_reason"] == "stop"
        for index, params in enumerate(
            (
                {"top_k": 1},
                {"top_p": 0.1},
                {"temperature": 0},
            )
        ):
            result = provider(server, tmp_path / str(index)).call(job("V", **params))
            assert result["text"].endswith(r"\boxed{0}")
        changed = provider(server, tmp_path / "changed").call(
            job(temperature=2, top_p=1, seed=15, max_tokens=999)
        )
        assert changed["text"].startswith("## Solution") and changed["finish_reason"] == "stop"
        for index, params in enumerate(
            (
                {"max_tokens": 0},
                {"top_p": 2},
                {"temperature": -1},
                {"top_k": -2},
                {"unsupported_parameter": 1},
            )
        ):
            with pytest.raises(ProviderFailure, match="HTTP 400"):
                provider(server, tmp_path / f"invalid-{index}").call(job(**params))


@pytest.mark.parametrize("fault", ["http429", "broken_stream"])
def test_fault_recovery_retains_attempts_and_requires_unknown_opt_in(tmp_path, fault):
    options = {"fault": fault}
    with running_mock(output=tmp_path, options=options) as server:
        port = server.server_port
        p = provider(server, tmp_path, max_attempts=2)
        with pytest.raises(ProviderFailure if fault == "http429" else UnknownOutcome):
            p.call(job())
        if fault == "broken_stream":
            with pytest.raises(UnknownOutcome):
                p.call(job())
        assert server.journal.summary()["calls"] == {"G": 1}
    with running_mock(port=port, output=tmp_path, options=options) as server:
        p = provider(server, tmp_path, max_attempts=2)
        if fault == "broken_stream":
            p.recover_unknown = True
        result = p.call(job())
        assert result["attempt"] == 2 and result["finish_reason"] == "stop"
        assert server.journal.summary()["calls"] == {"G": 2}
        assert server.journal.summary()["session_calls"] == {"G": 1}
        assert p.call(job()) == result
    assert len(list((tmp_path / "mock-api-calls").glob("*.json"))) == 2


def test_delays_invalid_score_long_proof_and_chunked_stream(tmp_path):
    with running_mock(options={"delay_seconds": 0.1}, output=tmp_path) as server:
        with pytest.raises(UnknownOutcome):
            provider(server, tmp_path, read_timeout=0.01).call(job())
    assert read_json(tmp_path / "transport" / sha256("G") / "state.json")["status"] == "unknown"
    with running_mock(
        options={
            "fault": "invalid_score",
            "proof_chars": 1200,
            "chunk_delay_seconds": 0.001,
        }
    ) as server:
        p = provider(server, tmp_path / "responses")
        verification = p.call(job("V"))
        assert verification["finish_reason"] == "stop" and r"\boxed" not in verification["text"]
        proof = p.call(job("R", max_tokens=2000))
        assert len(proof["text"]) == 1200 and proof["finish_reason"] == "stop"
        raw = (tmp_path / "responses/transport" / sha256("R") / "attempt_0001.sse").read_text()
        assert raw.count('"content"') == 38 and raw.endswith("data: [DONE]\n\n")


@pytest.mark.parametrize("mode", ["mock", "http"])
def test_cli_concurrency_override_and_transport_settings_are_shared(tmp_path, monkeypatch, mode):
    original_call = HTTPProvider.call
    original_init = HTTPProvider.__init__
    lock = threading.Lock()
    active = peak = 0
    settings = []

    def init(self, endpoint, *args, **kwargs):
        settings.append(dict(endpoint))
        original_init(self, endpoint, *args, **kwargs)

    def call(self, request):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        try:
            return original_call(self, request)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(HTTPProvider, "__init__", init)
    monkeypatch.setattr(HTTPProvider, "call", call)
    with running_mock(options={"delay_seconds": 0.01}) as server:
        endpoint = {
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "model": "mock-gvr",
            "api": "chat",
            "mock": True,
            "connect_timeout": 7,
            "read_timeout": 9,
            "max_attempts": 4,
            "key_env": None,
        }
        config = tmp_path / "config.json"
        atomic_json(
            config,
            {
                "policy": {**engine_policy(), "n_proof_gen": 8},
            },
        )
        provider_config = tmp_path / "provider.json"
        atomic_json(provider_config, {"endpoint": endpoint})
        problems = tmp_path / "problems.jsonl"
        atomic_json(problems, {"problem_idx": "P", "question": "Q"})
        args = [
            "run",
            "--provider",
            mode,
            "--config",
            str(config),
            "--provider-config",
            str(provider_config),
            "--problems",
            str(problems),
            "--output",
            str(tmp_path / "run"),
            "--set",
            "api_concurrency=3",
        ]
        assert main(args) == 0
        assert read_json(tmp_path / "run/report.json")["policy"]["api_concurrency"] == 3
        assert peak == 3
        for key in ("connect_timeout", "read_timeout", "max_attempts"):
            assert settings[-1][key] == endpoint[key]
        for field, value in (("concurrency", 3), ("api", "responses"), ("read_timeout", 0)):
            atomic_json(provider_config, {"endpoint": {**endpoint, field: value}})
            assert main(args) == 1


def test_api_evidence_survives_crash_before_checkpoint_and_rejects_tampering(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    root = Path(__file__).resolve().parents[1]
    atomic_json(
        config,
        {
            "problems": str(root / "data/imo2026-final-outputs/final_outputs.jsonl"),
            "policy": {**defaults()["policy"], "n_proof_gen": 2, "max_rounds": 1},
        },
    )
    output = tmp_path / "run"
    args = ["run", "--config", str(config), "--output", str(output)]
    original_commit = RunStore.commit

    def crash(self, state, events):
        if state["responses"]:
            raise RuntimeError("Simulated crash after transport archive, before checkpoint")
        return original_commit(self, state, events)

    monkeypatch.setattr(RunStore, "commit", crash)
    assert main(args) == 1
    old_api = read_json(output / "mock-api-report.json")
    assert old_api["calls"]["G"] == 12
    # Exercise recovery from raw responses as well as from result.json.
    archived = list((output / "transport").glob("*/result.json"))
    assert len(archived) == 12
    for result in archived:
        result.unlink()
        state = read_json(result.parent / "state.json")
        atomic_json(result.parent / "state.json", {**state, "status": "started"})
    monkeypatch.setattr(RunStore, "commit", original_commit)
    assert main(args) == 0
    checker = runpy.run_path(str(root / "scripts/check_mock_run.py"))["check"]
    accepted = checker(output, expected_rounds=1, expected_proofs=2)
    assert accepted["passed"] and accepted["api_attempts"] == accepted["settled_responses"]
    api = read_json(output / "mock-api-report.json")
    assert api["calls"]["G"] == 12 and api["session_calls"].get("G", 0) == 0
    assert main(args) == 0
    assert checker(output, 1, 2)["passed"]

    assert read_json(output / "mock-api-report.json")["session_calls"] == {}
    for field in ("calls", "scores"):
        original = read_json(output / "mock-api-report.json")
        altered = json.loads(json.dumps(original))
        key = next(iter(altered[field]))
        altered[field][key] += 1
        atomic_json(output / "mock-api-report.json", altered)
        with pytest.raises(AssertionError):
            checker(output, 1, 2)
        atomic_json(output / "mock-api-report.json", original)
    evidence = next((output / "mock-api-calls").glob("*.json"))
    original = evidence.read_text()
    evidence.unlink()
    with pytest.raises((AssertionError, KeyError)):
        checker(output, 1, 2)
    evidence.write_text(original)
    assert checker(output, 1, 2)["passed"]


def test_multi_problem_round_reports_are_stable_across_restart(tmp_path, monkeypatch):
    # Force a completion order different from canonical checkpoint key order.
    from imo_harness.live import run_http

    def respond(self, request):
        result = {
            "response_uid": request["id"],
            "mock": True,
            "text": r"Partial. \boxed{0.5}" if request["stage"] == "V" else "## Solution\nProof.",
            "finish_reason": "stop",
            "usage": {},
        }
        atomic_json(self.output / "transport" / sha256(request["id"]) / "result.json", result)
        return result

    monkeypatch.setattr(HTTPProvider, "call", respond)
    config = {
        **defaults(),
        "policy": {
            **engine_policy(),
            "api_concurrency": 1,
            "max_rounds": 2,
            "n_refine_source_proofs": 1,
            "n_refine_per_proof": 1,
        },
        "endpoint": {"base_url": "http://127.0.0.1:1/v1", "model": "fixture"},
    }
    problems = [{"problem_idx": pid, "question": "Q"} for pid in ["Z", "A"]]
    first = run_http(config, problems, tmp_path)
    assert [(row["problem_id"], row["round"]) for row in first["rounds"]] == [
        ("A", 1),
        ("A", 2),
        ("Z", 1),
        ("Z", 2),
    ]
    assert run_http(config, problems, tmp_path) == first
