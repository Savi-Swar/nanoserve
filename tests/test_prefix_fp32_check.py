"""bench/prefix_fp32_check.py on the tiny CPU model: a batch of prefix-cache
hits equals the state with no cache, and the hits do come from the cache."""

from bench import prefix_fp32_check
from bench.prefix_fp32_check import cell
from tests.tiny import tiny_runner

PREAMBLE = "You are a careful assistant. " * 6  # 174 bytes: over the 128-token floor


def test_batched_hits_equal_the_no_cache_state_on_the_tiny_model():
    m = tiny_runner()
    ids = [m.encode(PREAMBLE + q) for q in ("Why is the sky blue?", "abc", "Count.")]
    c = cell(m, ids, m.encode(PREAMBLE + "Hello."), 12)
    assert c["rows_equal"] == 3
    assert c["first_diffs"] == [None] * 3
    # every row reused whole blocks of the preamble, so the cached path ran
    assert all(n >= 128 for n in c["cached_tokens"])
    assert all(len(t) == 12 for t in c["ref_tokens"])
    assert c["served_tokens"] == c["ref_tokens"]


def test_a_row_that_leaves_the_no_cache_state_is_counted_and_located(monkeypatch):
    m = tiny_runner()
    ids = [m.encode(PREAMBLE + q) for q in ("Why is the sky blue?", "abc", "Count.")]
    real = prefix_fp32_check._decode

    def altered(state, ids, n):
        toks = [list(t) for t in real(state, ids, n)]
        toks[1][5] += 1  # the no-cache state "decodes" another token here
        return toks

    monkeypatch.setattr(prefix_fp32_check, "_decode", altered)
    c = cell(m, ids, m.encode(PREAMBLE + "Hello."), 12)
    assert c["rows_equal"] == 2
    assert c["first_diffs"] == [None, 5, None]
    # both sides are in the result, so the comparison can be redone from it
    assert c["served_tokens"][1][5] + 1 == c["ref_tokens"][1][5]
    assert c["served_tokens"][0] == c["ref_tokens"][0]


def test_without_a_seeded_preamble_nothing_is_cached():
    m = tiny_runner()
    ids = [m.encode(PREAMBLE + "abc")]
    c = cell(m, ids, m.encode("unrelated"), 4)
    assert c["cached_tokens"] == [0]
    assert c["rows_equal"] == 1
