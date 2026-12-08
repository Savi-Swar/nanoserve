"""bench/divergence_probe.py on the tiny CPU model: the fused paged engine,
alone and batched, equals the plain transformers loop, and the served
incremental text equals a plain decode."""

from bench.divergence_probe import first_diff, run
from tests.tiny import tiny_runner


def test_probe_rows_are_equal_on_the_tiny_model():
    m = tiny_runner()
    rows = run(m, ["hello world", "abc", "The quick brown fox jumps"], 12)
    assert [r["alone"]["equal"] for r in rows] == [True] * 3
    assert [r["batch"]["equal"] for r in rows] == [True] * 3
    assert all(r["served_text_equals_decode"] for r in rows)
    assert all(len(r["ref_tokens"]) == 12 for r in rows)


def test_first_diff():
    assert first_diff([1, 2, 3], [1, 2, 3]) is None
    assert first_diff([1, 9, 3], [1, 2, 3]) == 1
    assert first_diff([1, 2], [1, 2, 3]) == 2
