from __future__ import annotations
from dataclasses import dataclass, field
from . import parse as gvr_v1
from .quality import count_valid_ratings, is_garbage_proof_text, is_tainted_pool_record
from .templates import PROOF_GENERATION
from .text import extract_boxed_answers, strip_think_tags

@dataclass
class ProofCandidate:
    proof_id: int
    proof: str
    self_eval: str = ''
    self_eval_score: float = 0.0
    raw_output: str = ''
    finish_reason: str = ''
    usage: dict = field(default_factory=dict)
    ratings: list[dict] = field(default_factory=list)
    target_verify: int = 0
    verify_pending: int = 0
    invalid_verify_streak: int = 0
    priority_track: bool = False
    final_done: bool = False

    def mean_score(self) -> float:
        valid = [r['score'] for r in self.ratings if r.get('score') is not None]
        return float(sum(valid) / len(valid)) if valid else 0.0


    def ones_count(self) -> int:
        return sum((1 for r in self.ratings if r.get('score') == 1.0))

    def valid_verify_count(self) -> int:
        return count_valid_ratings(self.ratings)

    def first_n_valid_are_ones(self, n: int) -> bool:
        valid = [r for r in self.ratings if r.get('score') is not None]
        if len(valid) < n:
            return False
        return all((r.get('score') == 1.0 for r in valid[:n]))

    def all_valid_are_ones(self) -> bool:
        valid = [r for r in self.ratings if r.get('score') is not None]
        return bool(valid) and all((r.get('score') == 1.0 for r in valid))

@dataclass
class ProblemRoundState:
    pid: str
    question: str
    round_idx: int
    mode: str
    target_valid_proofs: int
    launched: int = 0
    completed: int = 0
    gen_inflight: int = 0
    solved: bool = False
    solved_proof_id: int | None = None
    top32_started: bool = False
    top16_started: bool = False
    top32_selected: set[int] = field(default_factory=set)
    top16_selected: set[int] = field(default_factory=set)
    finalized: bool = False
    proofs: dict[int, ProofCandidate] = field(default_factory=dict)
    next_proof_id: int = 1

class GVRMath:

    @staticmethod
    def _serialize_candidate(cand: ProofCandidate) -> dict:
        return {'proof_id': cand.proof_id, 'proof': cand.proof, 'self_eval': cand.self_eval, 'self_eval_score': cand.self_eval_score, 'raw_output': cand.raw_output, 'finish_reason': cand.finish_reason, 'usage': cand.usage, 'ratings': cand.ratings, 'target_verify': cand.target_verify, 'verify_pending': cand.verify_pending, 'invalid_verify_streak': cand.invalid_verify_streak, 'priority_track': cand.priority_track, 'final_done': cand.final_done}

    @staticmethod
    def _deserialize_candidate(data: dict) -> ProofCandidate:
        return ProofCandidate(proof_id=data['proof_id'], proof=data['proof'], self_eval=data.get('self_eval', ''), self_eval_score=data.get('self_eval_score', 0.0), raw_output=data.get('raw_output', ''), finish_reason=data.get('finish_reason', ''), usage=data.get('usage', {}), ratings=data.get('ratings', []), target_verify=data.get('target_verify', 0), verify_pending=data.get('verify_pending', 0), invalid_verify_streak=data.get('invalid_verify_streak', 0), priority_track=data.get('priority_track', False), final_done=data.get('final_done', False))

    def _serialize_state_locked(self, state: ProblemRoundState, *, status: str='running') -> dict:
        return {'status': status, 'pid': state.pid, 'question': state.question, 'round_idx': state.round_idx, 'mode': state.mode, 'target_valid_proofs': state.target_valid_proofs, 'launched': state.launched, 'completed': state.completed, 'gen_inflight': state.gen_inflight, 'solved': state.solved, 'solved_proof_id': state.solved_proof_id, 'top32_started': state.top32_started, 'top16_started': state.top16_started, 'top32_selected': sorted(state.top32_selected), 'top16_selected': sorted(state.top16_selected), 'finalized': state.finalized, 'next_proof_id': state.next_proof_id, 'proofs': [self._serialize_candidate(cand) for cand in sorted(state.proofs.values(), key=lambda c: c.proof_id)]}

    def _load_partial_state(self, data: dict) -> ProblemRoundState:
        proofs = {item['proof_id']: self._deserialize_candidate(item) for item in data.get('proofs', [])}
        return ProblemRoundState(pid=data['pid'], question=data['question'], round_idx=data['round_idx'], mode=data['mode'], target_valid_proofs=data.get('target_valid_proofs', 0), launched=data.get('launched', 0), completed=data.get('completed', 0), gen_inflight=data.get('gen_inflight', 0), solved=data.get('solved', False), solved_proof_id=data.get('solved_proof_id'), top32_started=data.get('top32_started', False), top16_started=data.get('top16_started', False), top32_selected=set(data.get('top32_selected', [])), top16_selected=set(data.get('top16_selected', [])), finalized=data.get('finalized', False), proofs=proofs, next_proof_id=data.get('next_proof_id', max(proofs.keys(), default=0) + 1))

    def _generation_instruction(self, question: str) -> str:
        return PROOF_GENERATION.format(question=question.strip())

    def _is_garbage_candidate(self, cand: ProofCandidate) -> bool:
        return is_garbage_proof_text(cand.proof, cand.finish_reason, max_chars=self.args.max_proof_chars, max_tail_repetition=self.args.max_tail_repetition)

    def _is_tainted_pool_rec(self, rec: dict) -> bool:
        return is_tainted_pool_record(rec, max_chars=self.args.max_proof_chars, max_tail_repetition=self.args.max_tail_repetition, min_valid_for_ranking=self.args.min_valid_for_ranking)

    def _trusted_pool_records(self, pool: list[dict]) -> list[dict]:
        return [rec for rec in pool if not self._is_tainted_pool_rec(rec)]

    def _should_persist_candidate(self, cand: ProofCandidate) -> bool:
        if self._is_garbage_candidate(cand):
            return False
        if count_valid_ratings(cand.ratings) < self.args.min_valid_for_ranking:
            return False
        return True

    def _proof_for_verify(self, proof: str) -> str:
        text = proof.strip()
        limit = self.args.verify_max_proof_chars
        if limit > 0 and len(text) > limit:
            return text[:limit] + '\n\n[... truncated for verification ...]'
        return text

    def _candidate_rank_key(self, cand: ProofCandidate) -> tuple:
        if self._is_garbage_candidate(cand):
            return (-1.0, -1, -1.0)
        depth = cand.valid_verify_count()
        return (self._current_mean(cand), depth, -cand.proof_id)

    def _candidate_rank_key_top16(self, cand: ProofCandidate) -> tuple:
        if self._is_garbage_candidate(cand) or cand.valid_verify_count() < self.args.min_valid_for_ranking:
            return (-1.0, -1, -1.0)
        return self._candidate_rank_key(cand)

    def _pool_rank_key(self, rec: dict) -> tuple:
        if self._is_tainted_pool_rec(rec):
            return (-1.0, -1, -1.0)
        from .quality import pool_valid_count
        depth = pool_valid_count(rec)
        return (rec['meanscore'], depth, -rec.get('proof_id', 0))

    def _normalize_verify_result(self, result: dict) -> dict:
        raw_text = strip_think_tags(result.get('text', ''))
        normalized_score = None
        if result.get('finish_reason') == 'stop':
            scores = [s.strip() for s in extract_boxed_answers(raw_text) if s.strip()]
            try:
                score = float(scores[-1])
                if 0.0 <= score <= 0.02:
                    normalized_score = 0.0
                elif 0.48 <= score <= 0.52:
                    normalized_score = 0.5
                elif 0.98 <= score <= 1.02:
                    normalized_score = 1.0
            except (ValueError, IndexError):
                pass
        return {'rating': raw_text, 'score': normalized_score, 'usage': result.get('usage', {}), 'finish_reason': result.get('finish_reason', 'unknown')}

    @staticmethod
    def _current_mean(cand: ProofCandidate) -> float:
        return cand.mean_score()

    def _extend_candidate_locked(self, cand: ProofCandidate, total: int) -> list[int]:
        if cand.verify_pending > 0:
            return []
        extra = max(0, total - cand.valid_verify_count())
        if extra <= 0:
            return []
        cand.target_verify = max(cand.target_verify, total)
        cand.verify_pending += extra
        return [cand.proof_id] * extra

    def _maybe_schedule_priority_locked(self, state: ProblemRoundState) -> list[int]:
        verify_jobs = []
        for cand in state.proofs.values():
            if cand.first_n_valid_are_ones(self.args.n_verify_initial):
                cand.priority_track = True
                verify_jobs.extend(self._extend_candidate_locked(cand, self.args.n_verify_perfect_total))
            if cand.priority_track and cand.first_n_valid_are_ones(self.args.n_verify_perfect_total):
                verify_jobs.extend(self._extend_candidate_locked(cand, self.args.n_verify_final_total))
        return verify_jobs

    def _generation_finished_locked(self, state: ProblemRoundState) -> bool:
        """True once no further generation can arrive for this round."""
        return state.gen_inflight <= 0

    def _generation_stage_complete_locked(self, state: ProblemRoundState) -> bool:
        """Fixed generation budget; completion includes rejected candidates."""
        return self._generation_finished_locked(state)


    def _maybe_start_top32_locked(self, state: ProblemRoundState) -> list[int]:
        if state.top32_started or state.solved:
            return []
        if not self._generation_stage_complete_locked(state):
            return []
        if any((cand.valid_verify_count() < self.args.n_verify_initial for cand in state.proofs.values())):
            return []
        ranked = sorted((cand for cand in state.proofs.values() if not self._is_garbage_candidate(cand)), key=self._candidate_rank_key, reverse=True)
        if not ranked:
            state.top32_started = True
            state.top32_selected = set()
            return []
        selected = ranked[:min(self.args.funnel_top32, len(ranked))]
        state.top32_started = True
        state.top32_selected = {cand.proof_id for cand in selected}
        verify_jobs = []
        for cand in selected:
            verify_jobs.extend(self._extend_candidate_locked(cand, self.args.n_verify_top32_total))
        return verify_jobs

    def _maybe_start_top16_locked(self, state: ProblemRoundState) -> list[int]:
        if state.top16_started or state.solved or (not state.top32_started):
            return []
        for proof_id in state.top32_selected:
            cand = state.proofs.get(proof_id)
            if cand is None:
                continue
            if cand.verify_pending > 0 or cand.valid_verify_count() < self.args.n_verify_top32_total:
                return []
        ranked = sorted((state.proofs[pid] for pid in state.top32_selected if pid in state.proofs), key=self._candidate_rank_key_top16, reverse=True)
        if not ranked:
            state.top16_started = True
            state.top16_selected = set()
            return []
        selected = ranked[:min(self.args.funnel_top16, len(ranked))]
        state.top16_started = True
        state.top16_selected = {cand.proof_id for cand in selected}
        verify_jobs = []
        for cand in selected:
            verify_jobs.extend(self._extend_candidate_locked(cand, self.args.n_verify_perfect_total))
        return verify_jobs

    def _has_priority_candidate_locked(self, state: ProblemRoundState) -> bool:
        for cand in state.proofs.values():
            if cand.verify_pending > 0:
                continue
            n_valid = cand.valid_verify_count()
            if cand.first_n_valid_are_ones(self.args.n_verify_initial) and n_valid < self.args.n_verify_perfect_total:
                return True
            if cand.priority_track and cand.all_valid_are_ones() and (n_valid < self.args.n_verify_final_total):
                return True
        return False


    def _can_finalize_locked(self, state: ProblemRoundState) -> bool:
        if state.finalized:
            return False
        if state.solved:
            return True
        if not self._generation_stage_complete_locked(state):
            return False
        if any((cand.verify_pending > 0 for cand in state.proofs.values())):
            return False
        if self._has_priority_candidate_locked(state):
            return False
        if not state.top32_started:
            return False
        if not state.top16_started:
            return False
        return True

    def _enqueue_generation_locked(self, pid: str, prompt: str, *, count_launch: bool) -> bool:
        state = self.states.get(pid)
        if state is None or state.finalized or state.solved:
            return False
        if count_launch:
            state.launched += 1
        state.gen_inflight += 1
        self.generation_queue.append((pid, state.round_idx, prompt))
        return True

    def _queue_verify_jobs_locked(self, pid: str, round_idx: int, proof_ids: list[int], *, priority: bool):
        queue = self.priority_verify_queue if priority else self.verify_queue
        for proof_id in proof_ids:
            queue.append((pid, round_idx, proof_id))

    def _candidate_needs_priority_locked(self, cand: ProofCandidate) -> bool:
        if cand.verify_pending <= 0:
            return False
        if cand.priority_track:
            return True
        return cand.first_n_valid_are_ones(self.args.n_verify_initial)

    def _process_problem_locked(self, state: ProblemRoundState) -> bool:
        if state.finalized:
            return False
        if state.solved:
            return self._can_finalize_locked(state)
        priority_jobs = self._maybe_schedule_priority_locked(state)
        if priority_jobs:
            self._queue_verify_jobs_locked(state.pid, state.round_idx, priority_jobs, priority=True)
            return False
        top32_jobs = self._maybe_start_top32_locked(state)
        if top32_jobs:
            self.stats['funnel_promoted'] += len(state.top32_selected)
            self._queue_verify_jobs_locked(state.pid, state.round_idx, top32_jobs, priority=False)
            return False
        top16_jobs = self._maybe_start_top16_locked(state)
        if top16_jobs:
            self.stats['funnel_promoted'] += len(state.top16_selected)
            self._queue_verify_jobs_locked(state.pid, state.round_idx, top16_jobs, priority=False)
            return False
        return self._can_finalize_locked(state)


    def _do_generate(self, pid: str, round_idx: int):
        result = self._call_engine()
        self.stats['gen_calls'] += 1
        should_finalize = False
        refresh_done = False
        with self.lock:
            state = self.states.get(pid)
            if state is None or state.round_idx != round_idx:
                return
            state.gen_inflight = max(0, state.gen_inflight - 1)
            state.completed += 1
            if state.finalized:
                refresh_done = True
            elif state.solved:
                should_finalize = True
            else:
                parsed = gvr_v1._parse_proof_output(result['text']) if result.get('text') else {}
                proof_text = (parsed.get('proof') or '').strip()
                finish_reason = result.get('finish_reason', 'unknown')
                if not proof_text:
                    self.stats['dropped_empty'] += 1
                elif len(state.proofs) >= state.target_valid_proofs:
                    self.stats['dropped_over_budget'] += 1
                elif is_garbage_proof_text(proof_text, finish_reason, max_chars=self.args.max_proof_chars, max_tail_repetition=self.args.max_tail_repetition):
                    print(f'  [DROP-GARBAGE] {pid} r{round_idx}: len={len(proof_text)} finish={finish_reason}')
                    self.stats['dropped_garbage'] += 1
                else:
                    proof_id = state.next_proof_id
                    state.next_proof_id += 1
                    cand = ProofCandidate(proof_id=proof_id, proof=proof_text, self_eval=parsed.get('self_eval', ''), self_eval_score=parsed.get('self_eval_score', 0.0), raw_output=result.get('text', ''), finish_reason=finish_reason, usage=result.get('usage', {}), target_verify=self.args.n_verify_initial, verify_pending=self.args.n_verify_initial)
                    state.proofs[proof_id] = cand
                    self.stats['valid_proofs'] += 1
                    self._queue_verify_jobs_locked(pid, round_idx, [proof_id] * self.args.n_verify_initial, priority=False)
                should_finalize = self._process_problem_locked(state)
        if refresh_done:
            self._refresh_done_checkpoint(pid)
            return
        if should_finalize:
            self._finalize_problem(pid, round_idx)

    def _do_verify(self, pid: str, round_idx: int, proof_id: int):
        with self.lock:
            state = self.states.get(pid)
            if state is None or state.round_idx != round_idx:
                return
            cand = state.proofs.get(proof_id)
            if cand is None:
                return
        result = self._call_engine()
        rating = self._normalize_verify_result(result)
        self.stats['verify_calls'] += 1
        should_finalize = False
        refresh_done = False
        with self.lock:
            state = self.states.get(pid)
            if state is None or state.round_idx != round_idx:
                return
            cand = state.proofs.get(proof_id)
            if cand is None:
                return
            if state.finalized:
                cand.verify_pending = max(0, cand.verify_pending - 1)
                refresh_done = True
            elif rating.get('score') is None:
                cand.invalid_verify_streak += 1
                finish = rating.get('finish_reason', 'unknown')
                if cand.invalid_verify_streak >= self.args.max_invalid_verify_retries:
                    cand.ratings.append({'rating': rating.get('rating', ''), 'score': 0.0, 'usage': rating.get('usage', {}), 'finish_reason': 'verify_exhausted'})
                    cand.verify_pending = max(0, cand.verify_pending - 1)
                    cand.invalid_verify_streak = 0
                    print(f'  [VERIFY-EXHAUSTED] {pid} r{round_idx} proof={proof_id}: invalid x{self.args.max_invalid_verify_retries} (last_finish={finish}) -> score=0.0')
                    should_finalize = self._process_problem_locked(state)
                else:
                    print(f'  [VERIFY-RETRY] {pid} r{round_idx} proof={proof_id}: invalid score ({cand.invalid_verify_streak}/{self.args.max_invalid_verify_retries}, finish={finish}), requeued')
                    self._queue_verify_jobs_locked(pid, round_idx, [proof_id], priority=self._candidate_needs_priority_locked(cand))
            else:
                cand.invalid_verify_streak = 0
                cand.ratings.append(rating)
                cand.verify_pending = max(0, cand.verify_pending - 1)
                if not state.solved and cand.ones_count() >= self.args.solve_verify_threshold:
                    state.solved = True
                    state.solved_proof_id = proof_id
                    cand.final_done = True
                should_finalize = self._process_problem_locked(state)
        if refresh_done:
            self._refresh_done_checkpoint(pid)
            return
        if should_finalize:
            self._finalize_problem(pid, round_idx)
