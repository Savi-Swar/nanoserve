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
