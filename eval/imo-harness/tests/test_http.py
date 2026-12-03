import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from imo_harness.common import atomic_json, request_key, sha256
from imo_harness.providers import HTTPProvider, UnknownOutcome


@pytest.fixture
def server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            data = (
                "data: "
                + json.dumps(
                    {"id": "chat-1", "choices": [{"index": 0, "delta": {"content": "Answer"}}]}
                )
                + "\n\n"
            )
            data += (
                "data: "
                + json.dumps(
                    {
                        "id": "chat-1",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"completion_tokens": 2},
                    }
                )
                + "\n\ndata: [DONE]\n\n"
            )
            encoded = data.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{s.server_port}/v1", calls
    s.shutdown()
    s.server_close()
    t.join()


def job():
    wire = {
        "model": "fixture",
        "stream": True,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "Q"}],
    }
    return {"id": "P/r1/generate/1", "wire": wire, "request_key": request_key("G", wire)}


def test_http_protocol_cache_and_crash_recovery(tmp_path, server):
    base, calls = server
    provider = HTTPProvider({"base_url": base, "model": "fixture", "api": "chat"}, tmp_path)
    result = provider.call(job())
    assert result["text"] == "Answer" and result["finish_reason"] == "stop"
    assert provider.call(job()) == result and len(calls) == 1
    folder = tmp_path / "transport" / sha256(job()["id"])
    (folder / "result.json").unlink()
    atomic_json(
        folder / "state.json",
        {"status": "started", "attempt": 1, "request_key": job()["request_key"]},
    )
    assert provider.call(job())["text"] == "Answer" and len(calls) == 1
    assert calls[0][0] == "/v1/chat/completions"
    assert "messages" in calls[0][1] and "input" not in calls[0][1]


@pytest.mark.parametrize("api", ["responses", "unknown"])
def test_unsupported_protocol_fails_before_request(tmp_path, server, api):
    base, calls = server
    with pytest.raises(ValueError, match="api must be chat"):
        HTTPProvider({"base_url": base, "model": "fixture", "api": api}, tmp_path)
    assert calls == []
    assert not (tmp_path / "transport").exists()


def test_unknown_never_resends_without_explicit_recovery(tmp_path, server):
    base, calls = server
    folder = tmp_path / "transport" / sha256(job()["id"])
    atomic_json(
        folder / "state.json",
        {"status": "unknown", "attempt": 1, "request_key": job()["request_key"]},
    )
    provider = HTTPProvider({"base_url": base, "model": "fixture"}, tmp_path)
    with pytest.raises(UnknownOutcome):
        provider.call(job())
    assert calls == []
    recovery = HTTPProvider({"base_url": base, "model": "fixture"}, tmp_path, recover_unknown=True)
    assert recovery.call(job())["attempt"] == 2 and len(calls) == 1


def test_missing_credential_does_not_spend_an_attempt(tmp_path, server, monkeypatch):
    base, calls = server
    monkeypatch.delenv("MINICPM_TEST_KEY", raising=False)
    provider = HTTPProvider(
        {"base_url": base, "model": "fixture", "key_env": "MINICPM_TEST_KEY"}, tmp_path
    )
    with pytest.raises(ValueError, match="Missing credential"):
        provider.call(job())
    assert not list(tmp_path.rglob("state.json")) and not calls
    monkeypatch.setenv("MINICPM_TEST_KEY", "fixture-only")
    assert provider.call(job())["attempt"] == 1
    changed = HTTPProvider({"base_url": base + "/different", "model": "fixture"}, tmp_path)
    with pytest.raises(ValueError, match="identity"):
        changed.call(job())
    assert len(calls) == 1
