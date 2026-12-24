"""Verifiable math tasks: the prompt template, the answer checker, rewards.

GSM8K references end in "#### <number>". A completion's answer is the last
\\boxed{...} it writes, else the last number in it. Both sides are normalized
the same way (commas, a trailing ".0", a leading "$", surrounding spaces)
before an exact comparison. The checker is the same at training and at
evaluation (DECISIONS.md, D-M-3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# a base model needs the format shown, not asked for; the prompt ends where
# the model starts reasoning (a simplified template, as the zero-RL papers
# use at this size)
TEMPLATE = (
    "Question: {question}\n"
    "Answer: Let's think step by step and put the final answer in \\boxed{{}}.\n"
)

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Problem:
    question: str
    answer: str  # normalized reference answer

    @property
    def prompt(self) -> str:
        return TEMPLATE.format(question=self.question)


def gsm8k_reference(solution: str) -> str:
    """The normalized answer after GSM8K's '####' marker."""
    if "####" not in solution:
        raise ValueError("a GSM8K solution ends in '#### <answer>'")
    return normalize(solution.rsplit("####", 1)[1])


def gsm8k_problems(rows) -> list[Problem]:
    """Problems from rows with 'question' and 'answer' (the HF dataset)."""
    return [Problem(r["question"], gsm8k_reference(r["answer"])) for r in rows]


def last_boxed(text: str) -> str | None:
    """The contents of the last \\boxed{...}, braces balanced; None if none
    closes."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j = i + len("\\boxed{")
    depth = 1
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j:k]
    return None


def normalize(ans: str) -> str:
    """Strip spaces, '$', thousands commas, a trailing '.', and '.0…' on a
    whole number; anything else is compared as written."""
    s = ans.strip().strip("$").strip().rstrip(".").strip()
    if re.fullmatch(r"-?[\d,]+(\.\d+)?", s):
        s = s.replace(",", "")
        if "." in s:
            whole, frac = s.split(".")
            s = whole if set(frac) == {"0"} else s
    return s


def extract(completion: str) -> tuple[str | None, bool]:
    """(the normalized answer or None, whether it came from a \\boxed{})."""
    boxed = last_boxed(completion)
    if boxed is not None:
        return normalize(boxed), True
    nums = _NUM.findall(completion)
    return (normalize(nums[-1]) if nums else None), False


def exact_reward(completion: str, problem: Problem) -> float:
    """1 if the extracted answer equals the reference, else 0 (D-A-4)."""
    ans, _ = extract(completion)
    return 1.0 if ans is not None and ans == problem.answer else 0.0


def format_reward(completion: str, problem: Problem, credit: float = 0.1) -> float:
    """Exact match, plus partial credit for a well-formed \\boxed{} when the
    answer is wrong (D-R-1, arm 2)."""
    r = exact_reward(completion, problem)
    if r:
        return r
    return credit if last_boxed(completion) is not None else 0.0


def length_reward(
    completion: str,
    problem: Problem,
    n_tokens: int,
    free: int = 400,
    cap: int = 512,
    weight: float = 0.5,
) -> float:
    """Exact match minus a penalty linear in the tokens past `free`, reaching
    `weight` at `cap` (D-R-1, arm 3)."""
    over = max(0, n_tokens - free) / max(1, cap - free)
    return exact_reward(completion, problem) - weight * min(1.0, over)
