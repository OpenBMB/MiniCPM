"""Check a completed six-problem IMO2026 mock run (16 proofs / 3 rounds by default)."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def check_api_evidence(output, settled, created):
    """Match every settled response to independent, durable server evidence."""
    output = Path(output)
    records = {}
    for path in (output / "mock-api-calls").glob("*.json"):
        row = json.loads(path.read_text())
        rid = row["provider_response_id"]
        assert rid not in records, "Duplicate Mock API response ID"
        assert row["mock"] is True and row["request_id"] in created
        records[rid] = row
    api = json.loads((output / "mock-api-report.json").read_text())
    assert api["schema_version"] == 2 and api["mock"] is True
    assert all(row["seed"] == api["seed"] for row in records.values())
    calls = Counter(row["stage"] for row in records.values())
    scores = Counter(str(row["score"]) for row in records.values() if row["score"] is not None)
    assert Counter(api["calls"]) == calls, "Mock API cumulative counts differ from its journal"
    assert Counter(api["scores"]) == scores, "Mock API scores differ from its journal"
    assert Counter(api["session_calls"]) == Counter(
        row["stage"] for row in records.values() if row["session_id"] == api["session_id"]
    )
    seen = set()
    for event in settled:
        request_id = event["request_id"]
        assert request_id not in seen, "Logical response settled more than once"
        seen.add(request_id)
        folder = output / "transport" / digest(request_id)
        result = json.loads((folder / "result.json").read_text())
        row = records[result["provider_response_id"]]
        assert row["request_id"] == request_id and row["stage"] == event["stage"]
        assert row["http_status"] == 200
        assert row["finish_reason"] == result["finish_reason"] == event["finish_reason"]
        assert row["text_sha256"] == digest(result["text"])
        assert row["score"] == event["score"]
        assert result["response_uid"] == event["response_uid"]
        wire = json.loads((folder / f"attempt_{result['attempt']:04d}.request.json").read_text())
        assert row["request_sha256"] == digest(canonical(wire))
    return {"api_attempts": sum(calls.values()), "settled_responses": len(seen)}


def check(output, expected_rounds=3, expected_proofs=16):
    assert expected_rounds >= 1 and expected_proofs >= 1
    output = Path(output)
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "complete" and report["mock"] is True
    policy = report["policy"]
    expected = {
        "n_proof_gen": expected_proofs,
        "max_rounds": expected_rounds,
        "n_refine_source_proofs": 16,
        "n_refine_per_proof": 8,
        "n_verify_initial": 4,
        "n_verify_top32_total": 8,
        "n_verify_perfect_total": 16,
        "n_verify_final_total": 64,
        "solve_verify_threshold": 64,
        "n_verify_analyses": 4,
    }
    assert all(policy[key] == value for key, value in expected.items())
    problems = {row["problem_id"] for row in report["selections"]}
    assert len(report["selections"]) == 6
    assert problems == {f"IMO2026-P{i}" for i in range(1, 7)}
    stages = Counter()
    rounds = Counter()
    scores = Counter()
    settled, created = [], set()
    with sqlite3.connect(f"file:{output.resolve() / 'state.sqlite3'}?mode=ro", uri=True) as db:
        for (payload,) in db.execute("SELECT payload FROM events ORDER BY seq"):
            event = json.loads(payload)
            if event["event_type"] == "request_created":
                created.add(event["request_id"])
            if event["event_type"] == "response_settled":
                settled.append(event)
                stages[event["stage"]] += 1
                if event["stage"] == "V":
                    assert event["score"] in {0, 0.5, 1}
                    scores[str(event["score"])] += 1
            if event["event_type"] == "round_completed":
                assert event["outcome"] in {"continue_refinement", "budget_exhausted"}
                rounds[(event["problem_id"], event["round"])] += 1
    assert set(rounds) == {(pid, rnd) for pid in problems for rnd in range(1, expected_rounds + 1)}
    assert all(value == 1 for value in rounds.values())
    assert stages == Counter(report["stage_calls"])
    evidence = check_api_evidence(output, settled, created)
    assert stages["G"] == expected_proofs * len(problems)
    assert stages["R"] == (expected_rounds - 1) * 16 * 8 * len(problems)
    assert set(scores) == {"0.0", "0.5", "1.0"}
    assert len(report["rounds"]) == expected_rounds * len(problems)
    assert all(
        r["candidates"] == (expected_proofs if r["round"] == 1 else 128) for r in report["rounds"]
    )
    assert all(r["proof"] and not r["internal_solved"] for r in report["selections"])
    return {
        "passed": True,
        "problems": len(problems),
        "initial_proofs_per_problem": expected_proofs,
        "rounds_per_problem": expected_rounds,
        "stage_calls": dict(stages),
        "scores": dict(scores),
        "synthetic": True,
        "mock_api_counts_match": True,
        **evidence,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--proofs", type=int, default=16, help="Expected initial proofs per problem"
    )
    parser.add_argument(
        "--rounds", type=int, default=3, help="Expected rounds per problem (default: 3)"
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.proofs < 1:
        parser.error("--rounds and --proofs must be positive")
    print(json.dumps(check(args.output, args.rounds, args.proofs), indent=2))
