"""Unit tests for the shared (prefix-caching) block allocator. No model."""

import pytest

from server.paged_cache import OutOfBlocks
from server.prefix_blocks import SharedBlockAllocator

BS = 4


def toks(n: int, start: int = 100) -> list[int]:
    return list(range(start, start + n))


def test_behaves_like_the_plain_allocator_without_sharing():
    a = SharedBlockAllocator(num_blocks=8, block_size=BS)
    t = a.add_seq(0, 10)  # 3 blocks
    assert len(t) == 3 and a.num_used == 3 and a.fill[0] == 2
    assert a.append_token(0) is None and a.append_token(0) is None
    assert a.append_token(0) is not None  # crossed into a 4th block
    assert a.num_used == 4
    a.free_seq(0)
    assert a.num_used == 0 and a.num_free == 8
    assert a.refcount == {}


def test_match_needs_registered_full_blocks_and_leaves_one_token():
    a = SharedBlockAllocator(num_blocks=16, block_size=BS)
    ids = toks(10)
    assert a.match(ids) == []
    a.add_seq(0, 10)
    a.register(0, ids, n_stored=10)  # blocks 0,1 full (8 tokens); block 2 partial
    assert a.match(ids) == a.tables[0][:2]
    # an identical 8-token prompt may reuse only one block: the last token
    # must be computed to get its logits
    assert a.match(ids[:8]) == a.tables[0][:1]
    assert a.match(ids[:9]) == a.tables[0][:2]
    # a different first token: nothing
    assert a.match([1] + ids[1:]) == []
    # same first block, different second: one block
    assert a.match(ids[:4] + toks(6, 900)) == a.tables[0][:1]


def test_shared_blocks_are_refcounted_and_only_the_suffix_is_fresh():
    a = SharedBlockAllocator(num_blocks=16, block_size=BS)
    ids = toks(10)
    a.add_seq(0, 10 + 6)  # whole-span reservation like the engine: 4 blocks
    a.register(0, ids, 10)
    hit = a.match(ids + toks(3, 500))
    assert len(hit) == 2
    used_before = a.num_used
    t1 = a.add_seq(1, 13 + 6, shared=hit)  # 5 blocks, 2 shared, 3 fresh
    assert t1[:2] == hit and len(t1) == 5
    assert a.num_used == used_before + 3
    assert a.refcount[hit[0]] == 2 and a.refcount[hit[1]] == 2
    a.free_seq(0)
    # the shared blocks stay held by seq 1; seq 0's private blocks went free
    assert a.refcount[hit[0]] == 1 and hit[0] not in a.evictable
    assert a.num_used == 5
    a.free_seq(1)
    # now unreferenced but cached: evictable, not on the free list, still hit
    assert hit[0] in a.evictable and hit[1] in a.evictable
    assert a.num_free == 16 and a.num_used == 0 and len(a.free) == 16 - 2
    assert a.match(ids) == hit


def test_evictable_blocks_are_reclaimed_lru_when_the_free_list_is_empty():
    a = SharedBlockAllocator(num_blocks=4, block_size=BS)
    a.add_seq(0, 8)  # 2 blocks
    a.register(0, toks(8), 8)
    old = list(a.tables[0])
    a.free_seq(0)
    a.add_seq(1, 8)
    a.register(1, toks(8, 300), 8)
    newer = list(a.tables[1])
    a.free_seq(1)
    assert a.num_free == 4 and len(a.free) == 0  # all four cached, evictable
    # three fresh blocks: the two LRU (seq 0's) go first, then one of seq 1's
    a.add_seq(2, 12)
    assert a.evictions == 3
    assert a.match(toks(8)) == []  # seq 0's content is gone
    assert len(a.match(toks(8, 300))) <= 1  # one of seq 1's blocks survived
    assert set(a.tables[2]) >= set(old)
    assert set(a.tables[2]) & set(newer)


def test_can_admit_counts_shared_blocks_and_evictable_space():
    a = SharedBlockAllocator(num_blocks=4, block_size=BS)
    a.add_seq(0, 8)
    a.register(0, toks(8), 8)
    a.free_seq(0)
    assert a.can_admit(16)  # evictable space counts as free
    assert not a.can_admit(17)
    assert a.can_admit(17, shared=1)  # 5 blocks needed, 1 shared, 4 free
    with pytest.raises(OutOfBlocks):
        a.add_seq(1, 17)


def test_register_prompt_then_generated_blocks_extends_the_hit():
    a = SharedBlockAllocator(num_blocks=16, block_size=BS)
    prompt = toks(6)
    a.add_seq(0, 6 + 6)  # 3 blocks
    a.register(0, prompt, 6)  # one full block
    assert len(a.match(prompt + toks(4, 700))) == 1
    generated = toks(5, 700)
    stored = prompt + generated  # 11 tokens stored before release
    a.register(0, stored, 11)  # blocks 0,1 full
    a.free_seq(0)
    nxt = stored + toks(3, 800)  # next chat turn: history plus a new question
    assert len(a.match(nxt)) == 2
    a.note(len(nxt), 8)
    assert a.stats()["hits"] == 1 and a.stats()["tokens_reused"] == 8


def test_duplicate_content_keeps_one_indexed_copy():
    a = SharedBlockAllocator(num_blocks=16, block_size=BS)
    ids = toks(8)
    a.add_seq(0, 8)
    a.register(0, ids, 8)
    a.add_seq(1, 8)  # admitted without a hit (e.g. in the same batch)
    a.register(1, ids, 8)
    assert len(a.cached) == 2  # seq 0's two blocks
    assert a.match(ids + [1]) == a.tables[0]
    a.free_seq(0)
    a.free_seq(1)
    assert len(a.free) == 16 - 2 and len(a.evictable) == 2


def test_hash_candidate_is_verified_against_content():
    a = SharedBlockAllocator(num_blocks=8, block_size=BS)
    a.add_seq(0, 8)
    a.register(0, toks(8), 8)
    key = a.cached[a.tables[0][0]]
    # forge an index entry pointing at a block whose content differs
    a.index[key] = a.tables[0][1]
    assert a.match(toks(8)) == []


def test_a_cached_block_shared_again_leaves_the_evictable_set():
    """A sequence that shares a cached block holds it: it is no longer free
    space, and a fresh allocation must not evict it from under the holder."""
    a = SharedBlockAllocator(num_blocks=4, block_size=BS)
    ids = toks(8)
    a.add_seq(0, 8)
    a.register(0, ids, 8)
    a.free_seq(0)
    hit = a.match(ids + [7])  # both blocks; the ninth token is computed
    assert len(hit) == 2 and set(hit) <= set(a.evictable)
    a.add_seq(1, 9, shared=hit)  # 3 blocks: 2 shared, 1 fresh
    assert not set(hit) & set(a.evictable)
    assert a.refcount[hit[0]] == 1 and a.num_used == 3 and a.num_free == 1
    with pytest.raises(OutOfBlocks):  # two blocks wanted, one free
        a.add_seq(2, 8)
    assert a.evictions == 0 and a.tables[1][:2] == hit
    assert a.match(ids + [7]) == hit  # still indexed while held
