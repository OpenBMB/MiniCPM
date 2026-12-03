from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from .common import atomic_json, canonical, file_hash, read_json, sha256
from .engine import MathEngine
from .providers import HTTPProvider
from .store import RunStore


def run_http(config, problems, output, recover_unknown=False):
    policy = dict(config["policy"])
    endpoint = config["endpoint"]
    wire = {
        "model": endpoint["model"],
        "stream": True,
        "temperature": policy["temperature"],
        "top_p": policy["top_p"],
        "max_tokens": config.get(
            "output_tokens", max(policy["proof_gen_max_tokens"], policy["verify_max_tokens"])
        ),
        **config.get("wire_defaults", {}),
    }
    provider = HTTPProvider(endpoint, output, recover_unknown)
    package = Path(__file__).parent
    implementation = {
        str(p.relative_to(package)): file_hash(p) for p in sorted(package.rglob("*.py"))
    }
    identity = sha256(
        canonical(
            {
                "policy": policy,
                "wire": wire,
                "problems": problems,
                "api": endpoint.get("api", "chat"),
                "endpoint": endpoint["base_url"],
                "seed": config.get("seed", 0),
                "provider": config.get("provider", "http"),
                "mock_options": config.get("mock", {}),
                "implementation": implementation,
            }
        )
    )
    run_id = config.get("run_id", "live-" + identity[:12])
    store = RunStore(output, run_id, identity)
    saved = store.load()
    responses = saved.get("responses", {}) if saved else {}

    def load_response(key):
        folder = Path(output) / "transport" / responses[key]
        return read_json(folder / "result.json")

    engine = MathEngine(
        problems,
        policy,
        wire,
        load_response,
        seed=config.get("seed", 0),
        saved=saved.get("engine") if saved else None,
    )

    def commit(status="running"):
        store.commit(
            {
                "engine": engine.snapshot(),
                "responses": responses,
                "status": status,
                "mock": report["mock"],
            },
            engine.events,
        )
        engine.events.clear()

    report = {
        "status": "running",
        "run_id": run_id,
        "mock": bool(saved.get("mock")) if saved else config.get("provider") == "mock",
        "policy": policy,
    }
    futures = {}
    executor = ThreadPoolExecutor(max_workers=policy["api_concurrency"])
    try:
        while True:
            engine.schedule()
            # Persist intent before any worker can send.
            commit()
            for key, job in engine.pending.items():
                if key not in futures:
                    futures[key] = executor.submit(provider.call, job)
            if not futures:
                report["status"] = "complete"
                break
            wait(futures.values(), timeout=0.2, return_when=FIRST_COMPLETED)
            failures = []
            for key, future in list(futures.items()):
                if not future.done():
                    continue
                del futures[key]
                try:
                    result = future.result()
                except Exception as exc:
                    failures.append(
                        {"request_id": key, "type": type(exc).__name__, "message": str(exc)}
                    )
                    job = engine.pending[key]
                    engine.emit(
                        "request_failed",
                        request_id=key,
                        problem_id=job["pid"],
                        round=job["round"],
                        stage=job["stage"],
                        outcome_unknown=type(exc).__name__ == "UnknownOutcome",
                        error_type=type(exc).__name__,
                    )
                    continue
                responses[result["response_uid"]] = sha256(key)
                report["mock"] = report["mock"] or result.get("mock", False)
                engine.apply(key, result, result["response_uid"])
            commit()
            if failures:
                report.update(status="halted", failures=failures)
                break
        report.update(
            stats=engine.stats,
            stage_calls=engine.stage_calls,
            rounds=sorted(
                engine.rounds.values(), key=lambda row: (row["problem_id"], row["round"])
            ),
            selections=[engine.selection(p) for p in engine.problem_by_pid],
        )
        commit(report["status"])
    finally:
        # Already-started calls are archived before shutdown; no unknown request is resent.
        executor.shutdown(wait=True, cancel_futures=True)
        store.close()
    atomic_json(Path(output) / "report.json", report)
    return report
