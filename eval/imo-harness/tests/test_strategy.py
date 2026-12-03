"""Fixed-response regressions from source commit 29b7584, using the long prompt label."""

import hashlib
import json
import random

import pytest

from imo_harness.cli import defaults
from imo_harness.common import canonical, sha256
from imo_harness.engine import MathEngine

# Digests include the policy label recorded in the run-start event.
BASELINE_DIGESTS = {
    "mixed": "a3fa7445ce0f30c9faaa3a4077cab49c9b3751e703d2a68ad23584bfdb1bdd8e",
    "perfect": "0bb0eeda34e5444c535e0fb9da4add70e697c4edcc0afdfdf04a098432926fe7",
    "invalid": "4eadd92d61a1949feb54574a5ec1bf4e44bd33aa801a3fc1250cec1edb57a48a",
}


def baseline_response(job):
    """Frozen response fixture from 29b7584; independent of the live Mock API."""
    digest = sha256(canonical([0, job["id"], job["prompt"]]))
    if job["stage"] == "V":
        score = random.Random(int(digest, 16)).choice([0, 0.5, 1])
        return (
            "Here is my evaluation of the solution:\n"
            "This is a synthetic protocol test. The score is sampled, not a mathematical judgment.\n\n"
            "Based on my evaluation, the final overall score should be:\n"
            f"\\boxed{{{score}}}"
        )
    action = "Refined" if job["stage"] == "R" else "Generated"
    return (
        "## Solution\n"
        f"{action} mock candidate {digest[:24]}.\n\n"
        "This synthetic solution exercises parsing, verification and refinement. "
        "It is not a proof of the supplied problem. "
        "For the demonstration identity, n and n+1 are consecutive integers; "
        "one is even, so their product is even."
    )


def small_policy():
    return {
        **defaults()["policy"],
        "n_proof_gen": 4,
        "max_rounds": 3,
        "api_concurrency": 4,
        "n_verify_initial": 2,
        "n_verify_top32_total": 4,
        "n_verify_perfect_total": 4,
        "n_verify_final_total": 8,
        "solve_verify_threshold": 8,
        "min_valid_for_ranking": 4,
        "funnel_top32": 4,
        "funnel_top16": 2,
        "n_refine_source_proofs": 2,
        "n_refine_per_proof": 2,
        "n_verify_analyses": 2,
        "max_invalid_verify_retries": 2,
    }


def trajectory(policy, scenario="mixed", restore_at=None, problems=None):
    problems = problems or [{"problem_idx": "P", "question": "Prove that n(n+1) is even."}]
    wire = {"model": "fixture", "stream": True, "max_tokens": 1024}
    responses = {}
    engine = MathEngine(problems, policy, wire, responses.__getitem__, seed=0)
    events_hash, jobs_hash = hashlib.sha256(), hashlib.sha256()
    applied = 0

    def collect():
        for event in engine.events:
            events_hash.update((canonical(event) + "\n").encode())
        engine.events.clear()

    collect()
    while True:
        engine.schedule()
        collect()
        if not engine.pending:
            break
        for job_id in list(engine.pending):
            job = engine.pending[job_id]
            jobs_hash.update((canonical(job) + "\n").encode())
            text = baseline_response(job)
            finish = "stop"
            if job["stage"] == "V" and scenario == "perfect":
                text = "Correct. \\boxed{1}"
            if scenario == "invalid":
                if job["stage"] == "G" and job_id.endswith("/1"):
                    text, finish = "unfinished", "length"
                elif job["stage"] == "G" and job_id.endswith("/2"):
                    text = ""
                elif job["stage"] == "V":
                    text = "No parseable score" if job["value"] == 1 else "Partial. \\boxed{0.5}"
            result = {"text": text, "finish_reason": finish, "usage": {}, "mock": True}
            uid = "fixture:" + job_id
            responses[uid] = result
            engine.apply(job_id, result, uid)
            applied += 1
            collect()
            if applied == restore_at:
                saved = json.loads(canonical(engine.snapshot()))
                engine = MathEngine(
                    problems, policy, wire, responses.__getitem__, seed=0, saved=saved
                )
        assert applied < 500000, "Strategy failed to terminate"
    assert all(state.finalized for state in engine.states.values())
    summary = {
        "events_sha256": events_hash.hexdigest(),
        "jobs_sha256": jobs_hash.hexdigest(),
        "stage_calls": engine.stage_calls,
        "stats": engine.stats,
        "rounds": list(engine.rounds.values()),
        "selections": [engine.selection(p["problem_idx"]) for p in problems],
    }
    return {"digest": sha256(canonical(summary)), "summary": summary}


@pytest.mark.parametrize("scenario", ["mixed", "perfect", "invalid"])
def test_strategy_matches_baseline_and_recovers_pending_work(scenario):
    uninterrupted = trajectory(small_policy(), scenario)
    resumed = trajectory(small_policy(), scenario, restore_at=5)
    assert uninterrupted["digest"] == BASELINE_DIGESTS[scenario]
    assert resumed == uninterrupted
    summary = uninterrupted["summary"]
    if scenario == "perfect":
        assert summary["selections"][0]["internal_solved"]
        assert summary["stage_calls"]["R"] == 0
    else:
        assert summary["stage_calls"]["R"] > 0
        assert len(summary["rounds"]) == 3
    if scenario == "invalid":
        assert summary["stats"]["dropped_garbage"] == 1
        assert summary["stats"]["dropped_empty"] == 1
