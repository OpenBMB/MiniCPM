"""Explicit HTTP provider. Credentials are never persisted with requests."""

from __future__ import annotations

import math
import os
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .common import atomic_json, canonical, now, read_json, sha256
from .provider_types import ModelResponse
from .wire import response_parts, stream_parts


class UnknownOutcome(RuntimeError):
    pass


class ProviderFailure(RuntimeError):
    pass


class HTTPProvider:
    def __init__(self, endpoint, output, recover_unknown=False):
        self.endpoint = dict(endpoint)
        if "concurrency" in endpoint:
            raise ValueError("endpoint.concurrency was removed; use policy.api_concurrency")
        base = self.endpoint.get("base_url", "").rstrip("/")
        parsed = urlsplit(base)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must be an HTTP(S) endpoint without credentials")
        if endpoint.get("api", "chat") != "chat":
            raise ValueError("Only Chat Completions is supported; api must be chat")
        if any(k in endpoint for k in {"api_key", "token", "authorization", "password"}):
            raise ValueError("Use key_env, never a literal credential")
        if not isinstance(endpoint.get("model"), str) or not endpoint["model"]:
            raise ValueError("A model name is required")
        for name in ("max_attempts", "connect_timeout", "read_timeout"):
            if name in endpoint and (
                isinstance(endpoint[name], bool)
                or not isinstance(endpoint[name], (int, float))
                or endpoint[name] <= 0
                or not math.isfinite(endpoint[name])
            ):
                raise ValueError(name + " must be positive")
        for name in ("max_attempts",):
            if name in endpoint and not isinstance(endpoint[name], int):
                raise ValueError(name + " must be an integer")
        self.output = Path(output)
        self.base = base
        self.recover_unknown = recover_unknown

    def call(self, job) -> ModelResponse:
        folder = self.output / "transport" / sha256(job["id"])
        folder.mkdir(parents=True, exist_ok=True)
        identity = sha256(
            canonical(
                {
                    "request_key": job["request_key"],
                    "model": self.endpoint["model"],
                    "api": self.endpoint.get("api", "chat"),
                    "endpoint": self.base,
                }
            )
        )
        cached = read_json(folder / "result.json")
        if cached is not None:
            if cached.get("identity") != identity:
                raise ValueError("Cached response identity differs from requested input")
            return cached
        state = read_json(folder / "state.json", {})
        if state.get("identity") and state["identity"] != identity:
            raise ValueError("Archived request identity changed")
        if state.get("request_key") and state["request_key"] != job["request_key"]:
            raise ValueError("Archived request input changed")
        # A result durably archived before the owner checkpoint can be recovered.
        if state.get("status") in {"started", "unknown"}:
            attempt = state["attempt"]
            prefix = folder / f"attempt_{attempt:04d}"
            parsed = None
            if prefix.with_suffix(".response.json").exists():
                body = read_json(prefix.with_suffix(".response.json"))
                text, reasoning, finish, usage, rid = response_parts(body)
                parsed = (
                    text,
                    reasoning,
                    {
                        "finish_reason": finish,
                        "usage": usage,
                        "id": rid,
                        "mock": body.get("mock", False),
                    },
                )
            elif prefix.with_suffix(".sse").exists():
                parsed = stream_parts(prefix.with_suffix(".sse"))
            if parsed and parsed[2].get("finish_reason"):
                result = {**self._result(job, *parsed, attempt), "identity": identity}
                atomic_json(folder / "result.json", result)
                atomic_json(
                    folder / "state.json", {**state, "status": "completed", "finished_at": now()}
                )
                return result
            if not self.recover_unknown:
                raise UnknownOutcome(
                    "Unresolved request requires explicit --recover-unknown: " + job["id"]
                )
        limit = self.endpoint.get("max_attempts", 1)
        attempt = state.get("attempt", 0) + 1
        if attempt > limit and not self.recover_unknown:
            raise ProviderFailure("Attempt budget exhausted: " + job["id"])
        wire = dict(job["wire"])
        wire["model"] = self.endpoint["model"]
        headers = {"Content-Type": "application/json"}
        if self.endpoint.get("mock"):
            headers["X-GVR-Request-Id"] = job["id"]
        key_env = self.endpoint.get("key_env")
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise ValueError("Missing credential environment variable: " + key_env)
            headers["Authorization"] = "Bearer " + key
        prefix = folder / f"attempt_{attempt:04d}"
        atomic_json(prefix.with_suffix(".request.json"), wire)
        state = {
            "request_id": job["id"],
            "attempt": attempt,
            "status": "started",
            "started_at": now(),
            "request_key": job["request_key"],
            "identity": identity,
        }
        atomic_json(folder / "state.json", state)
        session = requests.Session()
        session.trust_env = False
        try:
            response = session.post(
                self.base + "/chat/completions",
                json=wire,
                headers=headers,
                stream=True,
                timeout=(
                    self.endpoint.get("connect_timeout", 30),
                    self.endpoint.get("read_timeout", 3900),
                ),
            )
            if response.status_code >= 400:
                atomic_json(
                    prefix.with_suffix(".failure.json"),
                    {
                        "http_status": response.status_code,
                        "body": response.text,
                        "finished_at": now(),
                    },
                )
                atomic_json(
                    folder / "state.json",
                    {
                        **state,
                        "status": "failed",
                        "http_status": response.status_code,
                        "finished_at": now(),
                    },
                )
                raise ProviderFailure(f"HTTP {response.status_code}; request {job['id']}")
            if "text/event-stream" in response.headers.get("Content-Type", ""):
                with prefix.with_suffix(".sse").open("wb") as f:
                    for data in response.iter_content(chunk_size=65536):
                        if data:
                            f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                text, reasoning, meta = stream_parts(prefix.with_suffix(".sse"))
            else:
                body = response.json()
                atomic_json(prefix.with_suffix(".response.json"), body)
                text, reasoning, finish, usage, rid = response_parts(body)
                meta = {
                    "finish_reason": finish,
                    "usage": usage,
                    "id": rid,
                    "mock": body.get("mock", False),
                }
            if not meta.get("finish_reason"):
                raise UnknownOutcome("Response has no terminal status: " + job["id"])
            result = {**self._result(job, text, reasoning, meta, attempt), "identity": identity}
            atomic_json(folder / "result.json", result)
            atomic_json(
                folder / "state.json", {**state, "status": "completed", "finished_at": now()}
            )
            return result
        except ProviderFailure:
            raise
        except Exception:
            atomic_json(
                folder / "state.json", {**state, "status": "unknown", "last_observed_at": now()}
            )
            raise UnknownOutcome(
                "Transport outcome unknown; archive retained for " + job["id"]
            ) from None
        finally:
            session.close()

    @staticmethod
    def _result(job, text, reasoning, meta, attempt):
        return {
            "text": text,
            "reasoning": reasoning,
            "finish_reason": meta.get("finish_reason"),
            "usage": meta.get("usage", {}),
            "provider_response_id": meta.get("id"),
            "response_uid": "live:" + sha256(canonical([job["id"], attempt])),
            "attempt": attempt,
            "mock": bool(meta.get("mock")),
        }
