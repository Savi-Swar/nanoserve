"""The dataset loader refuses bytes that differ from the pinned hashes and
parses what it accepts (rl/data.py). No network: files are planted in a
temporary cache."""

from __future__ import annotations

import hashlib
import json

import pytest

from rl import data

ROWS = [
    {"question": "A has 2, gets 3. How many?", "answer": "2 + 3 = 5\n#### 5"},
    {"question": "Pay $1,200 twice?", "answer": "#### 2,400"},
]


def test_a_cached_file_with_the_pinned_hash_parses(tmp_path, monkeypatch):
    raw = "".join(json.dumps(r) + "\n" for r in ROWS).encode()
    monkeypatch.setenv("NANOSERVE_RL_DATA", str(tmp_path))
    monkeypatch.setitem(data.GSM8K_SHA256, "test", hashlib.sha256(raw).hexdigest())
    (tmp_path / "gsm8k_test.jsonl").write_bytes(raw)
    probs = data.gsm8k("test")
    assert [p.answer for p in probs] == ["5", "2400"]
    assert probs[0].prompt.startswith("Question: A has 2, gets 3.")


def test_a_file_that_differs_from_the_pin_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOSERVE_RL_DATA", str(tmp_path))
    (tmp_path / "gsm8k_test.jsonl").write_bytes(
        b'{"question": "x", "answer": "#### 1"}\n'
    )
    with pytest.raises(ValueError, match="sha256"):
        data.gsm8k("test")


def test_the_pins_are_the_full_files():
    assert set(data.GSM8K_SHA256) == {"train", "test"}
    assert all(len(h) == 64 for h in [*data.GSM8K_SHA256.values(), data.MATH500_SHA256])


# three real rows of SimpleRL-Zoo's simplelr_abel_level1to4/train.parquet at
# the pinned revision (the first, an expression answer, a fraction)
L14_ROWS = [
    {
        "question": "Find the remainder when $$33818^2 + 33819^2 + 33820^2 + 33821^2"
        " + 33822^2$$is divided by 17.",
        "gt_answer": "0",
    },
    {
        "question": "What is $35_8-74_8?$ Express your answer in base 8.",
        "gt_answer": "-37_8",
    },
    {
        "question": "Kyle knows that $4 = 2^{5r+1}$. What is the value of $r$? Express"
        " your answer as a common fraction.",
        "gt_answer": "\\frac{1}{5}",
    },
    {  # a ground truth written the other way, normalized on reading
        "question": "What is $\\frac{2}{10}$ in lowest terms?",
        "gt_answer": "\\dfrac{1}{5}",
    },
]


def test_math_l14_rows_become_problems_with_math_answers():
    from rl import tasks

    probs = data.math_l14_problems(L14_ROWS)
    assert [p.answer for p in probs] == [
        tasks.math_normalize(r["gt_answer"]) for r in L14_ROWS
    ]
    assert probs[2].answer == tasks.math_normalize("\\frac{1}{5}")
    # the reading normalizes: \\dfrac is stored as \\frac
    assert probs[3].answer == probs[2].answer != L14_ROWS[3]["gt_answer"]
    # the MATH checker credits a boxed or last-number answer against them
    assert tasks.math_reward("so $r = \\boxed{\\frac{1}{5}}$", probs[2]) == 1.0
    assert tasks.math_reward("The remainder is 0.", probs[0]) == 1.0


def test_math_l14_pins_the_release_file_and_its_size():
    repo, name, rev = data.MATH_L14
    assert repo == "hkust-nlp/SimpleRL-Zoo-Data"
    assert name == "simplelr_abel_level1to4/train.parquet"  # the simpler prompt
    assert len(rev) == 40 and len(data.MATH_L14_SHA256) == 64
    assert data.MATH_L14_N == 8139


def test_math_l14_refuses_other_bytes(tmp_path, monkeypatch):
    # runs without pyarrow: the bytes are checked before it is imported
    import sys

    import huggingface_hub

    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)

    f = tmp_path / "train.parquet"
    f.write_bytes(b"not the pinned file")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(f))
    with pytest.raises(ValueError, match="sha256"):
        data.math_l14()
