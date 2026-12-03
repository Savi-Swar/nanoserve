"""Block-level prefix caching for the paged KV pool (vLLM's automatic prefix
caching and SGLang's RadixAttention, reduced to the block table).

A token's KV depends only on the tokens before it, so two sequences that
start with the same tokens have identical KV for that shared prefix. In a
paged pool the unit of sharing is the full block: block k of a sequence holds
the KV of tokens [k*bs, (k+1)*bs) and is fully determined by tokens
[0, (k+1)*bs). The allocator keeps an index from a chained hash of that
prefix to the block holding it, plus the token content for an exact check,
so a new request whose leading full blocks are already in the pool points
its block table at them and prefills only the suffix.

Blocks are reference counted. A block with no references stays indexed in an
LRU "evictable" set and is reused only when the free list is empty: cached
KV costs nothing until memory is actually needed. Only full blocks are ever
shared, and a full block is never written again, so sharing is read-only and
needs no copy-on-write.

The base allocator (paged_cache.BlockAllocator) is untouched: the perf gate
times it, and every study that imports it keeps its numbers.
"""

from __future__ import annotations

from collections import OrderedDict

from .paged_cache import BlockAllocator, OutOfBlocks


class SharedBlockAllocator(BlockAllocator):
    def __init__(self, num_blocks: int, block_size: int):
        super().__init__(num_blocks, block_size)
        self.refcount: dict[int, int] = {}  # block -> sequences holding it
        self.cached: dict[int, int] = {}  # block -> prefix key
        self.content: dict[int, tuple[int, ...]] = {}  # block -> its tokens
        self.index: dict[int, int] = {}  # prefix key -> block
        self.evictable: OrderedDict[int, None] = OrderedDict()  # LRU, refcount 0
        self.hits = 0
        self.tokens_reused = 0
        self.prompt_tokens = 0
        self.evictions = 0

    # --- capacity (cached-but-unreferenced blocks count as free) ---------
    @property
    def num_free(self) -> int:
        return len(self.free) + len(self.evictable)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    def can_admit(self, n_tokens: int, shared: int = 0) -> bool:
        return self.blocks_for(n_tokens) - shared <= self.num_free

    def _grab(self) -> int:
        if self.free:
            return self.free.pop()
        if self.evictable:
            b, _ = self.evictable.popitem(last=False)  # least recently used
            key = self.cached.pop(b)
            self.content.pop(b, None)
            if self.index.get(key) == b:
                del self.index[key]
            self.evictions += 1
            return b
        raise OutOfBlocks()

    # --- lifecycle ------------------------------------------------------
    def add_seq(self, seq_id: int, n_tokens: int, shared=()) -> list[int]:
        """Allocate a sequence whose first len(shared) blocks are already in
        the pool (from match()); only the rest are drawn fresh."""
        nb = self.blocks_for(n_tokens)
        shared = list(shared)
        if nb < len(shared):
            raise ValueError("shared prefix longer than the sequence")
        if nb - len(shared) > self.num_free:
            raise OutOfBlocks()
        for b in shared:
            self.refcount[b] += 1
            self.evictable.pop(b, None)
        fresh = [self._grab() for _ in range(nb - len(shared))]
        for b in fresh:
            self.refcount[b] = 1
        table = shared + fresh
        self.tables[seq_id] = table
        self.length[seq_id] = n_tokens
        self.fill[seq_id] = n_tokens - (nb - 1) * self.block_size
        return table

    def append_token(self, seq_id: int) -> int | None:
        b = super().append_token(seq_id)
        if b is not None:
            self.refcount[b] = 1
        return b

    def free_seq(self, seq_id: int):
        for b in self.tables.pop(seq_id):
            self.refcount[b] -= 1
            if self.refcount[b] == 0:
                if b in self.cached:
                    self.evictable[b] = None  # keep the KV, reclaim last
                else:
                    del self.refcount[b]
                    self.free.append(b)
        self.length.pop(seq_id, None)
        self.fill.pop(seq_id, None)

    # --- the prefix index -------------------------------------------------
    def _chain(self, key: int, block: tuple[int, ...]) -> int:
        return hash((key, block))

    def match(self, tokens: list[int]) -> list[int]:
        """Blocks already holding the KV of the longest run of leading full
        blocks of `tokens`. Capped so at least one token is always computed
        (the next token needs fresh logits). Exact: the block's stored
        tokens are compared, the hash only finds the candidate."""
        bs = self.block_size
        cap = (len(tokens) - 1) // bs
        blocks, key = [], 0
        for k in range(cap):
            blk = tuple(tokens[k * bs : (k + 1) * bs])
            key = self._chain(key, blk)
            b = self.index.get(key)
            if b is None or self.content.get(b) != blk:
                break
            blocks.append(b)
        return blocks

    def register(self, seq_id: int, tokens: list[int], n_stored: int):
        """Index every full block of seq_id whose KV is written: block k is
        complete once n_stored >= (k+1)*bs. Called after prefill (prompt
        blocks) and before release (prompt plus generated blocks, so the next
        turn of a chat hits on this turn's reply)."""
        bs = self.block_size
        table = self.tables[seq_id]
        n_full = min(n_stored // bs, len(table))
        key = 0
        for k in range(n_full):
            blk = tuple(tokens[k * bs : (k + 1) * bs])
            key = self._chain(key, blk)
            b = table[k]
            if b in self.cached:
                continue  # a shared hit block, already indexed under this key
            other = self.index.get(key)
            if other is not None and other != b and self.content.get(other) == blk:
                continue  # same content already cached elsewhere; keep one copy
            self.index[key] = b
            self.cached[b] = key
            self.content[b] = blk

    def note(self, prompt_len: int, reused: int):
        self.prompt_tokens += prompt_len
        self.tokens_reused += reused
        if reused:
            self.hits += 1

    def stats(self) -> dict:
        return {
            "hits": self.hits,
            "tokens_reused": self.tokens_reused,
            "prompt_tokens": self.prompt_tokens,
            "evictions": self.evictions,
            "cached_blocks": len(self.cached),
            "evictable_blocks": len(self.evictable),
        }
