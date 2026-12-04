"""JSON-schema constrained decoding: a character-level pushdown automaton
compiled from the schema, and token masks derived from it.

The output is forced to be exactly one compact JSON document that validates
against the schema: structural characters and property names are fixed by
the schema, so only the values are the model's choice, and a value is
constrained to its type's grammar (a JSON string with escapes, a JSON
number, one of an enum's alternatives, true/false/null, an array of items
within minItems/maxItems, a nested object). When the document is complete
only EOS is allowed.

Token masks: a token is allowed in a state when every one of its characters
is a valid transition from the state the previous character led to, so a
token may span a value and the structural text after it (`",` closes a
string and starts the next key). Masks are computed per automaton state by
running the vocabulary through the automaton, bucketed by first character
so most of the vocabulary is skipped, and cached per (schema, state); the
same schema across requests shares the cache.

Supported schema subset (anything else raises SchemaError at compile time):
object with `properties` (every listed property is emitted, in order;
`additionalProperties` are never produced), string (`maxLength`, `enum`),
integer, number, boolean, null, array (`items`, `minItems`, `maxItems`),
nested objects and arrays, `const`. Whitespace is canonical (`, ` and `: `).
Tokens that decode to a partial UTF-8 sequence are never allowed.
"""

from __future__ import annotations

import bisect
import json
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass

import torch

log = logging.getLogger("nanoserve.constrained")

DEFAULT_MAX_STRING = 1000
MAX_NUMBER_CHARS = 32
MAX_ARRAY_ITEMS = 10_000
MASK_CACHE = 512  # device masks kept per schema (~150 KB each at vocab 151k)
BRUTE_BELOW = 64  # prefix ranges this small are checked token by token


class SchemaError(ValueError):
    pass


# --------------------------------------------------------------------------
# grammar nodes
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Lit:
    text: str


@dataclass(frozen=True)
class Str:
    max_len: int


@dataclass(frozen=True)
class Num:
    integer: bool


@dataclass(frozen=True)
class Alt:
    options: tuple[str, ...]


@dataclass(frozen=True)
class Seq:
    items: tuple[int, ...]  # node ids


@dataclass(frozen=True)
class Arr:
    item: int  # node id
    min_items: int
    max_items: int


class Compiler:
    def __init__(self):
        self.nodes: list = []

    def add(self, node) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    def value(self, schema: dict) -> list[int]:
        """Node ids for one value; adjacent literals are merged by the caller."""
        if not isinstance(schema, dict):
            raise SchemaError("schema must be an object")
        if "const" in schema:
            return [self.add(Alt((json.dumps(schema["const"], ensure_ascii=False),)))]
        if "enum" in schema:
            opts = tuple(json.dumps(v, ensure_ascii=False) for v in schema["enum"])
            if not opts or len(set(opts)) != len(opts):
                raise SchemaError("enum must be a non-empty list of distinct values")
            if any(a != b and b.startswith(a) for a in opts for b in opts):
                raise SchemaError("enum values must not be prefixes of one another")
            return [self.add(Alt(opts))]
        t = schema.get("type")
        if isinstance(t, list):
            raise SchemaError("type unions are not supported")
        if t == "object":
            props = schema.get("properties") or {}
            if not isinstance(props, dict) or not props:
                raise SchemaError("object needs at least one property")
            ids: list[int] = []
            text = "{"
            for i, (key, sub) in enumerate(props.items()):
                text += (
                    ("" if i == 0 else ", ")
                    + json.dumps(key, ensure_ascii=False)
                    + ": "
                )
                ids.append(self.add(Lit(text)))
                ids.extend(self.value(sub))
                text = ""
            ids.append(self.add(Lit("}")))
            return ids
        if t == "array":
            items = schema.get("items")
            if not isinstance(items, dict):
                raise SchemaError("array needs an items schema")
            item_ids = self.value(items)
            item = item_ids[0] if len(item_ids) == 1 else self.add(Seq(tuple(item_ids)))
            lo = int(schema.get("minItems", 0))
            hi = int(schema.get("maxItems", MAX_ARRAY_ITEMS))
            if lo < 0 or hi < lo:
                raise SchemaError("bad minItems/maxItems")
            return [self.add(Arr(item, lo, hi))]
        if t == "string":
            return [self.add(Str(int(schema.get("maxLength", DEFAULT_MAX_STRING))))]
        if t == "integer":
            return [self.add(Num(True))]
        if t == "number":
            return [self.add(Num(False))]
        if t == "boolean":
            return [self.add(Alt(("true", "false")))]
        if t == "null":
            return [self.add(Alt(("null",)))]
        raise SchemaError(f"unsupported schema: {schema!r}")


def _merge_literals(nodes: list, ids: list[int]) -> list[int]:
    out: list[int] = []
    for i in ids:
        if out and isinstance(nodes[i], Lit) and isinstance(nodes[out[-1]], Lit):
            nodes[out[-1]] = Lit(nodes[out[-1]].text + nodes[i].text)
        else:
            out.append(i)
    return out


# --------------------------------------------------------------------------
# the automaton
# --------------------------------------------------------------------------
# A state is a tuple of frames, innermost last; a frame is (node_id, sub).
# The top frame is always a leaf (Lit, Str, Num, Alt, Arr); Seq frames
# below it hold the index of the child in progress. The empty tuple is the
# final state: the document is complete.

_HEX = set("0123456789abcdefABCDEF")
_BODY_SPECIAL = re.compile(r'["\\\\\x00-\x1f]')  # quote, backslash, control char
_DIGITS = set("0123456789")
# JSON number DFA: state -> {char class: next}; accepting states end a number.
# Classes: "0", "n" (1-9), "d" (any digit), "e" (e or E), and the literal
# characters "-", "+", ".".
_NUM = {
    "S": {"-": "M", "0": "Z", "n": "I"},
    "M": {"0": "Z", "n": "I"},
    "Z": {".": "F", "e": "E"},
    "I": {"d": "I", ".": "F", "e": "E"},
    "F": {"d": "D"},
    "D": {"d": "D", "e": "E"},
    "E": {"+": "X", "-": "X", "d": "Y"},
    "X": {"d": "Y"},
    "Y": {"d": "Y"},
}
_NUM_ACCEPT = {"Z", "I", "D", "Y"}
_CLASS_CHARS = {"0": "0", "n": "123456789", "d": "0123456789", "e": "eE"}


def _num_next(st: str, ch: str, integer: bool):
    """Next DFA state for one character, or None."""
    trans = _NUM[st]
    if ch in _DIGITS:
        classes = ("0", "d") if ch == "0" else ("n", "d")
    elif ch in "eE":
        classes = ("e",)
    else:
        classes = (ch,)
    for cls in classes:
        nxt = trans.get(cls)
        if nxt is not None:
            return None if integer and cls in (".", "e") else nxt
    return None


class JsonAutomaton:
    def __init__(self, schema: dict):
        c = Compiler()
        ids = _merge_literals(c.nodes, c.value(schema))
        self.nodes = c.nodes
        self.root = ids[0] if len(ids) == 1 else c.add(Seq(tuple(ids)))
        self.start = self._enter((), self.root)

    # --- frame construction -------------------------------------------
    def _enter(self, stack: tuple, nid: int) -> tuple:
        """Push the initial frame for node nid; descend into a Seq's first item."""
        node = self.nodes[nid]
        if isinstance(node, Seq):
            return self._enter(stack + ((nid, 0),), node.items[0])
        if isinstance(node, Lit):
            sub = 0
        elif isinstance(node, Str):
            sub = ("open", 0)
        elif isinstance(node, Num):
            sub = ("S", 0)
        elif isinstance(node, Alt):
            sub = (0, tuple(range(len(node.options))))
        else:  # Arr
            sub = ("open", 0)
        return stack + ((nid, sub),)

    def _leave(self, stack: tuple) -> tuple:
        """The top leaf finished: pop it and advance the parent."""
        stack = stack[:-1]
        while stack:
            nid, sub = stack[-1]
            node = self.nodes[nid]
            if isinstance(node, Seq):
                nxt = sub + 1
                if nxt < len(node.items):
                    return self._enter(stack[:-1] + ((nid, nxt),), node.items[nxt])
                stack = stack[:-1]
            else:  # Arr: an item finished, wait for ',' or ']'
                phase, count = sub
                return stack[:-1] + ((nid, ("sep", count)),)
        return ()

    # --- transitions ------------------------------------------------------
    def step(self, state: tuple, ch: str):
        """State after consuming one character, or None if ch is invalid."""
        if not state:
            return None
        nid, sub = state[-1]
        node = self.nodes[nid]
        base = state[:-1]
        if isinstance(node, Lit):
            if node.text[sub] != ch:
                return None
            if sub + 1 == len(node.text):
                return self._leave(state)
            return base + ((nid, sub + 1),)
        if isinstance(node, Str):
            mode, n = sub
            if mode == "open":
                return base + ((nid, ("body", 0)),) if ch == '"' else None
            if mode == "body":
                if ch == '"':
                    return self._leave(state)
                if n >= node.max_len or ord(ch) < 0x20 or ch == "�":
                    return None
                if ch == "\\":
                    return base + ((nid, ("esc", n)),)
                return base + ((nid, ("body", n + 1)),)
            if mode == "esc":  # an escape sequence counts as one character
                if ch in '"\\/bfnrt':
                    return base + ((nid, ("body", n + 1)),)
                if ch == "u":
                    return base + ((nid, ("u1", n)),)
                return None
            if mode in ("u1", "u2", "u3", "u4"):
                if ch not in _HEX:
                    return None
                nxt = {"u1": "u2", "u2": "u3", "u3": "u4", "u4": "body"}[mode]
                return base + ((nid, (nxt, n + (nxt == "body"))),)
            return None
        if isinstance(node, Num):
            st, n = sub
            nxt = _num_next(st, ch, node.integer)
            if nxt is not None and n < MAX_NUMBER_CHARS:
                return base + ((nid, (nxt, n + 1)),)
            if st in _NUM_ACCEPT:
                # the number ended; the character belongs to what follows
                return self.step(self._leave(state), ch)
            return None
        if isinstance(node, Alt):
            pos, alive = sub
            still = tuple(k for k in alive if node.options[k][pos] == ch)
            if not still:
                return None
            if any(len(node.options[k]) == pos + 1 for k in still):
                return self._leave(state)
            return base + ((nid, (pos + 1, still)),)
        # Arr
        phase, count = sub
        if phase == "open":
            if ch != "[":
                return None
            if node.min_items == 0 and node.max_items == 0:
                return base + ((nid, ("close", 0)),)
            return base + ((nid, ("first", 0)),)
        if phase == "first":
            if ch == "]" and node.min_items == 0:
                return self._leave(state)
            inner = self._enter(base + ((nid, ("item", 1)),), node.item)
            return self.step(inner, ch)
        if phase == "sep":
            if ch == "]" and count >= node.min_items:
                return self._leave(state)
            if ch == "," and count < node.max_items:
                return base + ((nid, ("space", count)),)
            return None
        if phase == "space":
            return base + ((nid, ("comma", count)),) if ch == " " else None
        if phase == "comma":
            inner = self._enter(base + ((nid, ("item", count + 1)),), node.item)
            return self.step(inner, ch)
        if phase == "close":
            return self._leave(state) if ch == "]" else None
        return None

    def feed(self, state: tuple, text: str):
        for ch in text:
            state = self.step(state, ch)
            if state is None:
                return None
        return state

    def final(self, state) -> bool:
        """The text consumed so far is a complete document (nothing more is
        required; a trailing number may still be extended)."""
        if state is None:
            return False
        if not state:
            return True
        nid, sub = state[-1]
        node = self.nodes[nid]
        return (
            isinstance(node, Num) and sub[0] in _NUM_ACCEPT and self._leave(state) == ()
        )

    def accepts(self, text: str) -> bool:
        return self.final(self.feed(self.start, text))

    def min_close(self, state) -> int:
        """Characters in the shortest text that completes the document from
        state (0 when it is already complete). Breadth-first over automaton
        states; in a string body the only useful move is the closing quote.
        Single-character tokens exist for every structural character, so
        this is also an upper bound on the tokens needed to finish."""
        if state is None:
            return 1 << 30
        memo = self.__dict__.setdefault("_close_memo", {})
        hit = memo.get(state)
        if hit is not None:
            return hit
        frontier, seen, depth = [state], {state}, 0
        result = 1 << 30
        while frontier and depth < 4096:
            nxt = []
            for st in frontier:
                if self.final(st):
                    result = depth
                    break
                fc = self.first_chars(st)
                for c in sorted(fc) if fc is not None else ['"', "]"]:
                    n2 = self.step(st, c)
                    if n2 is not None and n2 not in seen:
                        seen.add(n2)
                        nxt.append(n2)
            if result != 1 << 30:
                break
            frontier, depth = nxt, depth + 1
        if len(memo) > 200_000:
            memo.clear()
        memo[state] = result
        return result

    def first_chars(self, state: tuple):
        """Characters that are valid next from state, or None meaning 'any
        character the string body accepts' (checked per token instead)."""
        if not state:
            return set()
        nid, sub = state[-1]
        node = self.nodes[nid]
        if isinstance(node, Lit):
            return {node.text[sub]}
        if isinstance(node, Str):
            mode, n = sub
            if mode == "open":
                return {'"'}
            if mode == "body":
                return None
            if mode == "esc":
                return set('"\\/bfnrtu')
            return set(_HEX)
        if isinstance(node, Num):
            st, n = sub
            out = set()
            for cls in _NUM[st]:
                if node.integer and cls in (".", "e"):
                    continue
                out |= set(_CLASS_CHARS.get(cls, cls))
            if st in _NUM_ACCEPT:
                out |= self.first_chars(self._leave(state)) or set()
            return out
        if isinstance(node, Alt):
            pos, alive = sub
            return {node.options[k][pos] for k in alive}
        phase, count = sub
        if phase == "open":
            return {"["}
        if phase == "close":
            return {"]"}
        if phase == "first":
            out = {"]"} if node.min_items == 0 else set()
            inner = self._enter(state[:-1] + ((nid, ("item", 1)),), node.item)
            fc = self.first_chars(inner)
            return None if fc is None else out | fc
        if phase == "sep":
            out = set()
            if count >= node.min_items:
                out.add("]")
            if count < node.max_items:
                out.add(",")
            return out
        if phase == "space":
            return {" "}
        inner = self._enter(state[:-1] + ((nid, ("item", count + 1)),), node.item)
        return self.first_chars(inner)


# --------------------------------------------------------------------------
# token masks
# --------------------------------------------------------------------------
class VocabIndex:
    """The vocabulary as text plus the indexes every schema's masker shares:
    the vocabulary sorted by text (so "every token starting with p" is one
    bisect: the 53k tokens that start with a space collapse to the ~200 that
    start with ` "` once the automaton forces the quote), and per-token facts
    for string bodies. Built once per tokenizer (about 0.1 s at vocab 151k)."""

    def __init__(self, tokenizer=None, texts=None):
        if texts is None:
            special = set(getattr(tokenizer, "all_special_ids", []) or [])
            texts = [
                "" if i in special else tokenizer.decode([i])
                for i in range(len(tokenizer))
            ]
        self.texts = texts
        self.size = len(texts)
        self.longest = max((len(s) for s in texts), default=0)
        usable = [i for i, s in enumerate(texts) if s and "�" not in s]
        self.order = sorted(usable, key=texts.__getitem__)
        self.sorted_texts = [texts[i] for i in self.order]
        # string bodies: a token with no quote, backslash or control character
        # costs exactly its length anywhere in a string; the others need the
        # automaton (the quote may close the string, the backslash starts an
        # escape, a control character is invalid)
        self.plain_cost = torch.full((self.size,), -1, dtype=torch.int32)
        self.body_special: list[int] = []
        for i in usable:
            s = texts[i]
            if _BODY_SPECIAL.search(s):
                self.body_special.append(i)
            else:
                self.plain_cost[i] = len(s)

    def range(self, prefix: str) -> tuple[int, int]:
        lo = bisect.bisect_left(self.sorted_texts, prefix)
        hi = bisect.bisect_left(self.sorted_texts, prefix + "\uffff")
        return lo, hi


class TokenMasker:
    """Per (vocabulary, schema): the automaton and a cache of allowed-token
    index tensors per automaton state."""

    def __init__(self, tokenizer, schema: dict, eos_id: int, texts=None, vocab=None):
        self.auto = JsonAutomaton(schema)
        self.eos_id = eos_id
        self.vi = vocab if vocab is not None else VocabIndex(tokenizer, texts)
        self.texts = self.vi.texts
        self.vocab = self.vi.size
        self.longest = self.vi.longest
        self._cache: dict[tuple, torch.Tensor] = {}
        self._masks: OrderedDict = OrderedDict()  # (canon state, device) -> mask

    def _canon(self, state: tuple) -> tuple:
        """Collapse string positions that cannot change the allowed set: once
        more characters remain than the longest token has, every body
        position allows exactly the same tokens, so the mask is shared."""
        if not state:
            return state
        nid, sub = state[-1]
        node = self.auto.nodes[nid]
        if isinstance(node, Str) and sub[0] != "open":
            cap = max(0, node.max_len - self.longest)
            if sub[1] < cap:  # at least `longest` chars remain: every token fits
                return state[:-1] + ((nid, (sub[0], cap)),)
        return state

    def _string_costs(self, state: tuple) -> torch.Tensor:
        """For a string-body state: per token, how many string characters it
        needs (so it is allowed at position n iff cost <= max_len - n), or -1
        when it is invalid regardless of position. Computed once per string
        context by running the vocabulary from position 0 of the same frame."""
        nid, (mode, _n) = state[-1]
        key = ("costs", state[:-1] + ((nid, ("body", 0)),))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        auto = self.auto
        probe = state[:-1] + ((nid, ("body", 0)),)
        # a wide copy of the node so position never limits the probe
        wide = Str(max_len=1 << 30)
        saved = auto.nodes[nid]
        auto.nodes[nid] = wide
        try:
            cost = self.vi.plain_cost.clone()
            for i in self.vi.body_special:
                st, used = probe, 0
                for ch in self.texts[i]:
                    st = auto.step(st, ch)
                    if st is None:
                        break
                    if st and st[-1][0] == nid:
                        # an escape in progress will add one character
                        mode, k = st[-1][1]
                        used = max(used, k + (mode != "body"))
                cost[i] = used if (st is not None and i != self.eos_id) else -1
        finally:
            auto.nodes[nid] = saved
        self._cache[key] = cost
        return cost

    def _collect(self, state: tuple, prefix: str, ids: list[int]):
        """Append every allowed token whose text starts with prefix, given
        that feeding prefix led to state. Large ranges are narrowed by the
        characters the automaton forces next before tokens are checked."""
        lo, hi = self.vi.range(prefix)
        if hi <= lo:
            return
        feed, texts, n = self.auto.feed, self.texts, len(prefix)
        fc = self.auto.first_chars(state) if hi - lo > BRUTE_BELOW else None
        if fc is None or not fc:
            for i in self.vi.order[lo:hi]:
                if i != self.eos_id and feed(state, texts[i][n:]) is not None:
                    ids.append(i)
            return
        if self.vi.sorted_texts[lo] == prefix:  # the token that is the prefix itself
            ids.append(self.vi.order[lo])
        for c in fc:
            nxt = self.auto.step(state, c)
            if nxt is not None:
                self._collect(nxt, prefix + c, ids)

    def allowed_ids(self, state: tuple) -> torch.Tensor:
        state = self._canon(state)
        hit = self._cache.get(state)
        if hit is not None:
            return hit
        if state:
            nid, sub = state[-1]
            node = self.auto.nodes[nid]
            if isinstance(node, Str) and sub[0] == "body":
                cost = self._string_costs(state)
                remaining = node.max_len - sub[1]
                t = ((cost >= 0) & (cost <= remaining)).nonzero().flatten()
                self._cache[state] = t
                return t
        if not state:
            ids = [self.eos_id]
        else:
            ids = [self.eos_id] if self.auto.final(state) else []
            self._collect(state, "", ids)
        t = torch.tensor(sorted(ids), dtype=torch.long)
        self._cache[state] = t
        return t

    def next_close(self, state: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """(allowed ids, min_close after each) for state, cached: what the
        budget check compares against the tokens left."""
        key = ("close", self._canon(state))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        auto = self.auto
        ids = self.allowed_ids(state)
        cur = auto.min_close(state)
        close = torch.full((len(ids),), cur, dtype=torch.int32)
        body = bool(state) and isinstance(auto.nodes[state[-1][0]], Str)
        if body:
            # plain characters inside a string never change what it takes to
            # finish (the closing quote and everything after it): only tokens
            # with a quote, backslash or control character need the automaton
            sp = torch.tensor(self.vi.body_special, dtype=torch.long)
            check = torch.isin(ids, sp).nonzero().flatten().tolist()
        else:
            check = range(len(ids))
        for j in check:
            i = int(ids[j])
            if i == self.eos_id:
                close[j] = 0
            else:
                close[j] = auto.min_close(auto.feed(state, self.texts[i]))
        self._cache[key] = (ids, close)
        return ids, close

    def mask(self, state: tuple, vocab_size: int, device) -> torch.Tensor:
        """Boolean [vocab_size] mask of allowed tokens, cached on the device."""
        key = (self._canon(state), str(device))
        m = self._masks.get(key)
        if m is not None:
            self._masks.move_to_end(key)
            return m
        ids = self.allowed_ids(state)
        m = torch.zeros(vocab_size, dtype=torch.bool)
        if len(ids):
            m[ids] = True
        m = m.to(device)
        self._masks[key] = m
        if len(self._masks) > MASK_CACHE:
            self._masks.popitem(last=False)
        return m


class TokenConstraint:
    """One request's position in the automaton."""

    def __init__(self, masker: TokenMasker, budget: int | None = None):
        self.masker = masker
        self.state = masker.auto.start
        self.done = False
        self.broken = False  # a sampled token the automaton rejected (a bug)
        # max_tokens: near the end of the budget only tokens after which the
        # document can still be finished in the tokens left are allowed, so a
        # request cut by max_tokens still ends on a complete document
        self.budget = budget
        self.used = 0
        self.forced = 0  # steps where the budget narrowed the mask

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask one row of logits ([vocab]) in place and return it."""
        if self.done:
            return logits
        m = self.masker.mask(self.state, logits.shape[-1], logits.device)
        if self.budget is not None:
            left = self.budget - self.used - 1  # tokens after this one
            ids, close = self.masker.next_close(self.state)
            over = close > left
            if bool(over.any()):
                keep = ids[~over]
                if len(keep):  # else the budget was too small from the start
                    self.forced += 1
                    m = torch.zeros_like(m)
                    m[keep.to(m.device)] = True
        return logits.masked_fill_(~m, float("-inf"))

    def advance(self, token_id: int):
        self.used += 1
        if self.done:
            return
        if token_id == self.masker.eos_id and self.masker.auto.final(self.state):
            self.done = True  # EOS after the document
            return
        text = self.masker.texts[token_id] if token_id < len(self.masker.texts) else ""
        nxt = self.masker.auto.feed(self.state, text)
        if nxt is None:
            # a token outside the mask: the mask and the automaton disagree,
            # which is a bug in the masker. Stop constraining (the output is
            # already invalid) and flag it so the suite and tests see it.
            self.done = self.broken = True
            log.warning(
                "constrained decoding: token %d rejected by the automaton", token_id
            )
            return
        self.state = nxt

    @property
    def complete(self) -> bool:
        return self.masker.auto.final(self.state)


def schema_key(schema: dict) -> str:
    return json.dumps(schema, sort_keys=True, separators=(",", ":"))
