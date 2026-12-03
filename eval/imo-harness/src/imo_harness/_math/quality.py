"""Shared helpers for detecting degenerate / under-verified GVR proofs."""
from __future__ import annotations


def tail_repetition_score(text: str, tail_chars: int = 5000) -> float:
    if len(text) < 500:
        return 0.0
    words = text[-tail_chars:].split()
    if len(words) < 20:
        return 0.0
    return 1.0 - len(set(words)) / len(words)


def is_garbage_proof_text(
    proof: str,
    finish_reason: str = "",
    *,
    max_chars: int = 100_000,
    max_tail_repetition: float = 0.85,
) -> bool:
    text = (proof or "").strip()
    if not text:
        return True
    if finish_reason == "length":
        return True
    if len(text) > max_chars:
        return True
    if tail_repetition_score(text) > max_tail_repetition:
        return True
    return False


def count_valid_ratings(ratings: list[dict] | None) -> int:
    return sum(1 for r in (ratings or []) if r.get("score") is not None)


def pool_valid_count(rec: dict) -> int:
    score2ratings = rec.get("score2ratings")
    if isinstance(score2ratings, dict) and score2ratings:
        return sum(len(v) for v in score2ratings.values())
    return count_valid_ratings(rec.get("ratings"))








def is_tainted_pool_record(
    rec: dict,
    *,
    max_chars: int = 100_000,
    max_tail_repetition: float = 0.85,
    min_valid_for_ranking: int = 8,
) -> bool:
    proof = rec.get("proof") or ""
    proof_len = rec.get("proof_len")
    if proof_len is None:
        proof_len = len(proof)
    if is_garbage_proof_text(
        proof,
        rec.get("finish_reason", ""),
        max_chars=max_chars,
        max_tail_repetition=max_tail_repetition,
    ):
        return True
    if proof_len > max_chars:
        return True
    n_valid = pool_valid_count(rec)
    return 0 < n_valid < min_valid_for_ranking
