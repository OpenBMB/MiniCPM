from hashlib import sha256
from pathlib import Path

import pytest

from imo_harness.cli import defaults
from imo_harness.engine import MathEngine
from imo_harness.store import RunStore


def engine_policy():
    return {
        **defaults()["policy"],
        "n_proof_gen": 1,
        "max_rounds": 1,
        "api_concurrency": 8,
        "n_verify_initial": 1,
        "n_verify_top32_total": 1,
        "n_verify_perfect_total": 2,
        "n_verify_final_total": 2,
        "solve_verify_threshold": 2,
        "min_valid_for_ranking": 1,
        "funnel_top32": 1,
        "funnel_top16": 1,
    }


def test_math_runs_gvr_and_preserves_late_results():
    policy = engine_policy()
    e = MathEngine(
        [{"problem_idx": "P", "question": "Prove 1=1."}],
        policy,
        {"model": "fixture", "max_tokens": 100},
        lambda _: {},
    )
    jobs = e.schedule()
    assert len(jobs) == 1
    e.apply(
        jobs[0]["id"],
        {
            "text": "## Solution\nThe equality follows by reflexivity.",
            "finish_reason": "stop",
            "usage": {},
        },
        "g",
    )
    for i in range(2):
        jobs = e.schedule()
        assert len(jobs) == 1 and jobs[0]["stage"] == "V"
        e.apply(
            jobs[0]["id"],
            {"text": "Correct. \\boxed{1}", "finish_reason": "stop", "usage": {}},
            f"v{i}",
        )
    assert e.states["P"].finalized
    assert e.selection("P")["internal_solved"]
    assert e.selection("P")["proof_id"] == 1
    assert e.stats["gen_calls"] == 1 and e.stats["verify_calls"] == 2


def test_transport_failure_is_not_a_verification_score():
    e = MathEngine(
        [{"problem_idx": "P", "question": "Q"}], engine_policy(), {"model": "fixture"}, lambda _: {}
    )
    assert (
        e._normalize_verify_result({"text": "\\boxed{1}", "finish_reason": "length"})["score"]
        is None
    )
    assert e._normalize_verify_result({"text": "", "finish_reason": "unknown"})["score"] is None
    assert e._normalize_verify_result({"text": "\\boxed{0}", "finish_reason": "stop"})["score"] == 0


def test_checkpoint_blobs_identity_and_lock(tmp_path):
    s = RunStore(tmp_path, "r", "identity")
    text = "full response " * 1000
    s.commit({"body": text, "repeat": text}, [{"event_type": "run_started"}])
    assert s.load()["body"] == text
    assert s.db.execute("SELECT count(*) FROM artifacts").fetchone()[0] == 1
    with pytest.raises(RuntimeError):
        RunStore(tmp_path, "r", "identity")
    s.close()
    s = RunStore(tmp_path, "r", "identity")
    assert s.load()["repeat"] == text
    s.close()
    with pytest.raises(ValueError):
        RunStore(tmp_path, "r", "changed")


def test_released_final_outputs_are_byte_for_byte_unchanged():
    root = Path(__file__).resolve().parents[1]
    release = root / "data" / "imo2026-final-outputs"
    path = release / "final_outputs.jsonl"
    assert {entry.name for entry in release.iterdir()} == {path.name}
    assert path.is_file() and not path.is_symlink()
    assert sha256(path.read_bytes()).hexdigest() == (
        "579f74762a6d24cc6b7416844d56ee38ceb38caa616e849f4b5e453272531de9"
    ), "The released final_outputs.jsonl is read-only and must stay byte-for-byte unchanged"
