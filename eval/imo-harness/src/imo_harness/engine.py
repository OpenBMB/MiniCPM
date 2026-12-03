"""Single-owner mathematical engine with explicit response and choice inputs."""

from __future__ import annotations

import copy
import random
import threading
from collections import deque
from types import SimpleNamespace

from ._math.core import GVRMath, ProblemRoundState
from ._math.templates import PROOF_REFINEMENT_SIMPLE, PROOF_VERIFICATION
from .common import request_key, sha256


class MathEngine(GVRMath):
    def __init__(
        self,
        problems,
        policy,
        wire_defaults,
        response_loader,
        seed=0,
        saved=None,
    ):
        self.problem_by_pid = {p["problem_idx"]: p for p in problems}
        self.policy = copy.deepcopy(policy)
        self.args = SimpleNamespace(**self.policy)
        self.wire_defaults = copy.deepcopy(wire_defaults)
        self.response_loader = response_loader
        self.random = random.Random(seed)
        self.lock = threading.RLock()
        self.states = {}
        self.pools = {p["problem_idx"]: [] for p in problems}
        self.priority_verify_queue, self.verify_queue, self.generation_queue = (
            deque(),
            deque(),
            deque(),
        )
        self.pending = {}
        self.serial = 0
        self.stats = dict(
            gen_calls=0,
            valid_proofs=0,
            dropped_empty=0,
            dropped_garbage=0,
            dropped_over_budget=0,
            verify_calls=0,
            funnel_promoted=0,
            finalized=0,
        )
        self.stage_calls = {"G": 0, "V": 0, "R": 0}
        self.events = []
        self.rounds = {}
        self.origins = {}
        self.refinement_inputs = {}
        self._result = None
        self._response_uid = None
        if saved:
            self.restore(saved)
        else:
            self.emit(
                "run_started", model=wire_defaults.get("model"), problems=problems, policy=policy
            )
            for pid in self.problem_by_pid:
                self.start_round(pid, 1)

    def emit(self, event_type, **data):
        self.events.append({"event_type": event_type, **data})

    def _refresh_done_checkpoint(self, pid):
        state = self.states[pid]
        self.rounds[f"{pid}:{state.round_idx}"] = {
            "problem_id": pid,
            "round": state.round_idx,
            "mode": state.mode,
            "candidates": len(state.proofs),
            "solved": state.solved,
            "top32": sorted(state.top32_selected),
            "top16": sorted(state.top16_selected),
        }

    def _call_engine(self):
        if self._result is None:
            raise RuntimeError("Math functions cannot call a model directly")
        return self._result

    def _normalize_verify_result(self, result):
        row = super()._normalize_verify_result(result)
        row["rating_ref"] = self._response_uid
        row["rating"] = ""
        return row

    def _build_refine_prompt(self, question, rec):
        ratings = [
            r
            for values in rec.get("score2ratings", {}).values()
            for r in values
            if r.get("score") != 1.0
        ]
        texts = [
            self.response_loader(r["rating_ref"])["text"]
            if r.get("rating_ref")
            else r.get("rating", "")
            for r in ratings
        ]
        instruction = self._generation_instruction(question).strip()
        selected = (
            self.random.sample(range(len(ratings)), self.args.n_verify_analyses)
            if len(ratings) > self.args.n_verify_analyses
            else list(range(len(ratings)))
        )
        proof = (
            "--- Solution ---\n"
            + rec["proof"]
            + "\n\n"
            + "\n\n".join(f"=== Evaluation {i} ===\n{texts[j]}" for i, j in enumerate(selected))
        )
        prompt = PROOF_REFINEMENT_SIMPLE.format(
            instruction=instruction, proofs_to_refine=proof.strip()
        )
        self.refinement_inputs[sha256(prompt)] = {
            "problem_id": self._starting_pid,
            "round": rec["round_idx"],
            "candidate_id": rec["candidate_id"],
            "proof_sha256": sha256(rec["proof"]),
            "review_response_uids": [ratings[j].get("rating_ref") for j in selected],
        }
        self.emit(
            "refinement_prepared",
            problem_id=self._starting_pid,
            round=self._starting_round,
            parent_proof_sha256=sha256(rec["proof"]),
            review_response_uids=[ratings[j].get("rating_ref") for j in selected],
            prompt_sha256=sha256(prompt),
        )
        return prompt

    def start_round(self, pid, rnd):
        pool = self.pools[pid]
        self._starting_pid, self._starting_round = pid, rnd
        seeds = []
        mode = "generate"
        if rnd > 1 and pool:
            mode = "refine"
            top = sorted(self._trusted_pool_records(pool), key=self._pool_rank_key, reverse=True)[
                : self.args.n_refine_source_proofs
            ]
            seeds = [
                self._build_refine_prompt(self.problem_by_pid[pid]["question"], rec)
                for rec in top
                for _ in range(self.args.n_refine_per_proof)
            ]
        if not seeds:
            mode = "generate"
            seeds = [
                self._generation_instruction(self.problem_by_pid[pid]["question"])
            ] * self.args.n_proof_gen
        state = ProblemRoundState(
            pid,
            self.problem_by_pid[pid]["question"],
            rnd,
            mode,
            len(seeds),
        )
        self.states[pid] = state
        for prompt in seeds:
            self._enqueue_generation_locked(pid, prompt, count_launch=True)
        self.emit("round_started", problem_id=pid, round=rnd, mode=mode, budget=len(seeds))

    def _finalize_problem(self, pid, rnd):
        state = self.states[pid]
        if state.round_idx != rnd or state.finalized:
            return
        state.finalized = True
        pool = self.pools[pid]
        by_proof = {r["proof"]: i for i, r in enumerate(pool)}
        for cand in state.proofs.values():
            if not self._should_persist_candidate(cand):
                continue
            valid = [r for r in cand.ratings if r.get("score") is not None]
            grouped = {}
            for rating in valid:
                grouped.setdefault(str(rating["score"]), []).append(rating)
            row = {
                "proof": cand.proof,
                "meanscore": cand.mean_score(),
                "score2ratings": grouped,
                "self_eval": cand.self_eval,
                "self_eval_score": cand.self_eval_score,
                "proof_id": len(pool) + 1,
                "round_idx": rnd,
                "candidate_id": cand.proof_id,
                "finish_reason": cand.finish_reason,
                "proof_len": len(cand.proof),
                "usage": cand.usage,
            }
            if cand.proof in by_proof:
                i = by_proof[cand.proof]
                depth = sum(len(v) for v in pool[i]["score2ratings"].values())
                if len(valid) > depth:
                    row["proof_id"] = pool[i]["proof_id"]
                    pool[i] = row
            else:
                by_proof[cand.proof] = len(pool)
                pool.append(row)
        self._refresh_done_checkpoint(pid)
        self.stats["finalized"] += 1
        for q in (self.priority_verify_queue, self.verify_queue, self.generation_queue):
            keep = [x for x in q if not (x[0] == pid and x[1] == rnd)]
            q.clear()
            q.extend(keep)
        outcome = (
            "internal_solved"
            if state.solved
            else "budget_exhausted"
            if rnd >= self.args.max_rounds
            else "continue_refinement"
        )
        self.emit(
            "round_completed",
            problem_id=pid,
            round=rnd,
            outcome=outcome,
            selection=self.selection(pid),
        )
        if not state.solved and rnd < self.args.max_rounds:
            self.start_round(pid, rnd + 1)

    def schedule(self):
        created = []
        for queue, kind in (
            (self.priority_verify_queue, "verify"),
            (self.verify_queue, "verify"),
            (self.generation_queue, "generate"),
        ):
            for _ in range(len(queue)):
                if len(self.pending) >= self.args.api_concurrency:
                    return created
                pid, rnd, value = queue.popleft()
                state = self.states[pid]
                if state.round_idx != rnd or state.finalized or state.solved:
                    continue
                self.serial += 1
                prompt = (
                    value
                    if kind == "generate"
                    else PROOF_VERIFICATION.format(
                        statement=state.question.strip(),
                        proof=self._proof_for_verify(state.proofs[value].proof),
                    )
                )
                stage = (
                    "V"
                    if kind == "verify"
                    else "G"
                    if value == self._generation_instruction(state.question)
                    else "R"
                )
                wire = {
                    **self.wire_defaults,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.args.temperature,
                    "top_p": self.args.top_p,
                }
                if self.args.top_k > 0:
                    wire["top_k"] = self.args.top_k
                # The profile explicitly represents the historical omission/cap semantics.
                for field in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
                    if field in wire:
                        wire[field] = min(
                            wire[field],
                            self.args.verify_max_tokens
                            if stage == "V"
                            else self.args.proof_gen_max_tokens,
                        )
                job = {
                    "id": f"{pid}/r{rnd}/{kind}/{self.serial}",
                    "pid": pid,
                    "round": rnd,
                    "kind": kind,
                    "stage": stage,
                    "value": value,
                    "prompt": prompt,
                    "wire": wire,
                    "request_key": request_key(stage, wire),
                }
                self.pending[job["id"]] = job
                created.append(job)
                self.emit(
                    "request_created",
                    problem_id=pid,
                    round=rnd,
                    stage=stage,
                    request_id=job["id"],
                    request_key=job["request_key"],
                )
        return created

    def apply(self, job_id, result, response_uid):
        job = self.pending[job_id]
        state = self.states[job["pid"]]
        self.stage_calls[job["stage"]] += 1
        before = set(state.proofs)
        old_round = state.round_idx
        first_event = len(self.events)
        self._result, self._response_uid = result, response_uid
        try:
            if job["stage"] == "V":
                self._do_verify(job["pid"], job["round"], job["value"])
            else:
                self._do_generate(job["pid"], job["round"])
        finally:
            self._result = None
        for cid in set(state.proofs) - before:
            cand = state.proofs[cid]
            self.origins[f"{job['pid']}:{old_round}:{cid}"] = job_id
            self.emit(
                "proof_created",
                problem_id=job["pid"],
                round=old_round,
                candidate_id=cid,
                request_id=job_id,
                response_uid=response_uid,
                proof=cand.proof,
                proof_sha256=sha256(cand.proof),
                parent=self.refinement_inputs.get(sha256(job["prompt"]))
                if job["stage"] == "R"
                else None,
            )
        for c in state.proofs.values():
            c.raw_output = ""
        self.pending.pop(job_id)
        score = self._normalize_verify_result(result).get("score") if job["stage"] == "V" else None
        self.emit(
            "response_settled",
            problem_id=job["pid"],
            round=job["round"],
            stage=job["stage"],
            request_id=job_id,
            candidate_id=job["value"] if job["stage"] == "V" else None,
            response_uid=response_uid,
            score=score,
            finish_reason=result.get("finish_reason"),
            usage=result.get("usage", {}),
        )
        self.events.insert(first_event, self.events.pop())

    def selection(self, pid):
        eligible = self._trusted_pool_records(self.pools[pid])
        solved = [
            r
            for r in eligible
            if len(r["score2ratings"].get("1.0", [])) >= self.args.solve_verify_threshold
        ]

        best = max(solved or eligible, key=self._pool_rank_key, default=None)
        return {
            "problem_id": pid,
            "proof": best["proof"] if best else "",
            "proof_sha256": sha256(best["proof"]) if best else None,
            "proof_id": best["proof_id"] if best else None,
            "candidate_id": best["candidate_id"] if best else None,
            "source_round": best["round_idx"] if best else None,
            "internal_solved": bool(solved),
            "mean_score": best["meanscore"] if best else None,
            "rule": "mean_score_then_verification_count",
        }

    def snapshot(self):
        return {
            "states": {p: self._serialize_state_locked(s) for p, s in self.states.items()},
            "pools": self.pools,
            "pending": self.pending,
            "serial": self.serial,
            "stats": self.stats,
            "stage_calls": self.stage_calls,
            "rounds": self.rounds,
            "origins": self.origins,
            "refinement_inputs": self.refinement_inputs,
            "queues": [
                list(self.priority_verify_queue),
                list(self.verify_queue),
                list(self.generation_queue),
            ],
            "random_state": self.random.getstate(),
        }

    def restore(self, saved):
        self.stage_calls = saved["stage_calls"]
        self.states = {p: self._load_partial_state(v) for p, v in saved["states"].items()}
        for k in ("pools", "pending", "serial", "stats", "rounds", "origins"):
            setattr(self, k, saved[k])
        self.refinement_inputs = saved.get("refinement_inputs", {})
        self.priority_verify_queue, self.verify_queue, self.generation_queue = [
            deque(q) for q in saved["queues"]
        ]

        def tuples(x):
            return tuple(tuples(v) for v in x) if isinstance(x, list) else x

        self.random.setstate(tuples(saved["random_state"]))
