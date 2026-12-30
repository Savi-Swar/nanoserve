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

# SimpleRL-Zoo's simpler prompt, which it gives Qwen2.5-0.5B (arXiv
# 2503.18892v3, section 2.1), byte for byte as its released training data
# (hkust-nlp/SimpleRL-Zoo-Data, simplelr_abel_level1to4) writes it: no
# \boxed{} asked for (DECISIONS.md, D-P-1)
SIMPLE_TEMPLATE = "Question:\n{question}\nAnswer:\nLet's think step by step.\n"
TEMPLATES = {"boxed": TEMPLATE, "simple": SIMPLE_TEMPLATE}

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Problem:
    question: str
    answer: str  # normalized reference answer
    template: str = TEMPLATE

    @property
    def prompt(self) -> str:
        return self.template.format(question=self.question)


def with_template(problems, name: str) -> list[Problem]:
    """The same problems under the named prompt template."""
    t = TEMPLATES[name]
    return [Problem(p.question, p.answer, t) for p in problems]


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


def math_normalize(ans: str) -> str:
    """A MATH answer in a canonical string form, in the spirit of Hendrycks
    et al.'s strip_string: remove spaces, \\left/\\right, \\! and dollar
    signs; \\dfrac and \\tfrac to \\frac; drop a "\\text{...}" unit; plain
    numbers through normalize(). Equality after this is string equality, not
    symbolic equivalence: "0.5" and "\\frac{1}{2}" stay different (a stated
    limit of the MATH-500 scores)."""
    s = ans.strip()
    # a trailing unit after a value ("5.4 \text{ cents}"); an answer that
    # is only text ("\text{east}") keeps it
    s = re.sub(r"(?<=\S)\s*\\text\{\s*[a-zA-Z ]*\}\s*$", "", s)
    for a, b in (
        ("\\left", ""),
        ("\\right", ""),
        ("\\!", ""),
        ("\\,", ""),
        ("\\;", ""),
        ("\\dfrac", "\\frac"),
        ("\\tfrac", "\\frac"),
        ("^\\circ", ""),
        ("^{\\circ}", ""),
        ("$", ""),
    ):
        s = s.replace(a, b)
    s = s.replace(" ", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    # \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    if s.endswith(".") and not s.endswith("\\."):
        s = s[:-1]
    return normalize(s) if re.fullmatch(r"-?[\d,]+(\.\d+)?", s) else s


def math_reward(completion: str, problem: Problem) -> float:
    """1 if the last \\boxed{} (else last number) matches after
    math_normalize."""
    boxed = last_boxed(completion)
    if boxed is None:
        nums = _NUM.findall(completion)
        boxed = nums[-1] if nums else None
    if boxed is None:
        return 0.0
    return 1.0 if math_normalize(boxed) == problem.answer else 0.0
