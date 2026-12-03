from .text import strip_think_tags, extract_solution, extract_self_eval, extract_boxed_answers

def _parse_proof_output(raw_text: str) -> dict:
    stripped = strip_think_tags(raw_text)
    try:
        proof = extract_solution(stripped)
        se_text = extract_self_eval(stripped)
        se_scores = [s.strip() for s in extract_boxed_answers(se_text) if s.strip()]
        se_score = float(se_scores[-1]) if se_scores else 0.0
    except Exception as e:
        print(f"  [WARN] _parse_proof_output failed: {e}, using raw text as proof")
        proof = stripped
        se_text = ""
        se_score = 0.0
    return {"proof": proof, "self_eval": se_text, "self_eval_score": se_score}
