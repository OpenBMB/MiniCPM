import re

def extract_boxed_answers(text: str) -> list[str]:
    answers = []
    for piece in text.split("boxed{")[1:]:
        n = 0
        for i in range(len(piece)):
            if piece[i] == "{":
                n += 1
            elif piece[i] == "}":
                n -= 1
                if n < 0:
                    if i + 1 < len(piece) and piece[i + 1] == "%":
                        answers.append(piece[: i + 1])
                    else:
                        answers.append(piece[:i])
                    break
    return answers

def _normalize_prover_output(text: str) -> str:
    text = text.strip()
    text = re.sub(r"(^|\n)\s*\*+\s*Solution\s*\*+\s*\n", "\n## Solution\n", text)
    text = re.sub(r"\n\s*\*+\s*Self Evaluation\s*\*+\s*\n", "\n## Self Evaluation\n", text)
    text = re.sub(r"(^|\n)## Solution\s*\n", "\n## Solution\n", text)
    text = re.sub(r"\n## Self Evaluation\s*\n", "\n## Self Evaluation\n", text)
    return text.strip()

def extract_solution(student: str) -> str:
    student = _normalize_prover_output(student)
    parts = re.split(r"\n## Self Evaluation\s*\n", student)
    if len(parts) > 2:
        solution_part = parts[-2]
    else:
        solution_part = parts[0]
    solution_parts = re.split(r"## Solution\s*\n", solution_part)
    if len(solution_parts) > 1:
        return solution_parts[-1].strip()
    return solution_part.strip()

def extract_self_eval(student: str) -> str:
    student = _normalize_prover_output(student)
    parts = re.split(r"\n## Self Evaluation\s*\n", student)
    if len(parts) > 1:
        return parts[-1].strip()
    return ""

def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> wrapper from model output.

    Handles two cases:
    - Full tags: <think>reasoning</think>answer
    - Closing only: reasoning</think>answer  (when chat template adds <think>)
    """
    text = text.strip()
    if "</think>" in text:
        after_think = text.split("</think>")[-1].strip()
        if after_think:
            return after_think
    if "<think>" in text:
        text = re.sub(r"<think>", "", text).strip()
    return text
