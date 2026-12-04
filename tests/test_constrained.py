"""JSON-schema automaton and token masks, with no model.

The acceptance suite generates random valid instances for a set of schemas,
checks each against the jsonschema library, and asserts the automaton
accepts its compact serialization and rejects mutations of it. The mask
tests use a toy vocabulary so the allowed set can be checked by brute force.
"""

from __future__ import annotations

import json
import random

import jsonschema
import pytest
import torch

from server.constrained import (
    JsonAutomaton,
    SchemaError,
    TokenConstraint,
    TokenMasker,
    schema_key,
)

SCHEMAS = {
    "person": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "maxLength": 20},
            "age": {"type": "integer"},
            "member": {"type": "boolean"},
        },
    },
    "nested": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            "score": {"type": "number"},
            "kind": {"enum": ["a", "bb", "ccc"]},
            "inner": {
                "type": "object",
                "properties": {"x": {"type": "number"}, "ok": {"type": "boolean"}},
            },
            "nothing": {"type": "null"},
        },
    },
    "matrix": {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                },
            },
            "label": {"const": "m"},
        },
    },
    "list": {"type": "array", "items": {"type": "boolean"}, "minItems": 0},
}


def _gen(schema, rng: random.Random):
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return rng.choice(schema["enum"])
    t = schema["type"]
    if t == "object":
        return {k: _gen(v, rng) for k, v in schema["properties"].items()}
    if t == "array":
        lo, hi = schema.get("minItems", 0), schema.get("maxItems", 4)
        return [_gen(schema["items"], rng) for _ in range(rng.randint(lo, min(hi, 4)))]
    if t == "string":
        alphabet = 'ab cZ9_\\"\né中/'
        n = rng.randint(0, min(8, schema.get("maxLength", 8)))
        return "".join(rng.choice(alphabet) for _ in range(n))
    if t == "integer":
        return rng.choice([0, -1, 7, 42, -1000, 123456789])
    if t == "number":
        return rng.choice([0, -0.5, 3.25, 1e10, -2.5e-3, 10, 7.0])
    if t == "boolean":
        return rng.choice([True, False])
    if t == "null":
        return None
    raise AssertionError(t)


def _dump(v) -> str:
    return json.dumps(v, ensure_ascii=False)


def _canonical_valid(text: str, schema) -> bool:
    try:
        v = json.loads(text)
        jsonschema.validate(v, schema)
    except (ValueError, jsonschema.ValidationError):
        return False
    return _dump(v) == text


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_accepts_valid_instances_and_rejects_mutations(name):
    schema = SCHEMAS[name]
    auto = JsonAutomaton(schema)
    rng = random.Random(hash(name) & 0xFFFF)
    for _ in range(250):
        inst = _gen(schema, rng)
        jsonschema.validate(inst, schema)
        text = _dump(inst)
        assert auto.accepts(text), text
        # every proper prefix is a live (non-final, non-rejected) state
        st = auto.start
        for ch in text[:-1]:
            st = auto.step(st, ch)
            assert st is not None and st != (), text
        # mutations: drop a character, insert whitespace, flip a quote
        for mut in (
            text[:-1],
            text[: len(text) // 2] + " " + text[len(text) // 2 :],
            text + "x",
            text.replace("}", "]", 1) if "}" in text else "[" + text,
        ):
            if mut == text or _canonical_valid(mut, schema):
                continue  # a space inside a string value is still a valid document
            assert not auto.accepts(mut), mut


def test_schema_fixes_structure_and_key_order():
    auto = JsonAutomaton(SCHEMAS["person"])
    assert auto.accepts('{"name": "Al", "age": 3, "member": true}')
    assert not auto.accepts('{"age": 3, "name": "Al", "member": true}')
    assert not auto.accepts('{"name": "Al", "age": 3}')  # every property is emitted
    assert not auto.accepts('{"name":"Al", "age": 3, "member": true}')  # no space
    assert not auto.accepts('{"name": "Al", "age": 3.5, "member": true}')  # integer
    assert not auto.accepts('{"name": "Al", "age": 1E3, "member": true}')
    assert not auto.accepts('{"name": "Al", "age": 03, "member": true}')
    assert not auto.accepts('{"name": "Al", "age": 3, "member": true, "x": 1}')


def test_string_rules_escapes_and_max_length():
    auto = JsonAutomaton({"type": "string", "maxLength": 3})
    assert auto.accepts('"abc"') and auto.accepts('""')
    assert not auto.accepts('"abcd"')
    assert auto.accepts('"a\\"b"') and auto.accepts('"\\u00e9"')
    assert not auto.accepts('"a\\xb"') and not auto.accepts('"\\u00g9"')
    assert not auto.accepts('"a\nb"')  # raw control character
    assert not auto.accepts('"a�b"')  # partial UTF-8 token text


def test_numbers_follow_the_json_grammar():
    auto = JsonAutomaton({"type": "number"})
    for ok in ("0", "-0", "12", "1.5", "-0.25", "1e5", "1E-5", "2.5e+10"):
        assert auto.accepts(ok), ok
    # a trailing number can end the document or keep going: EOS and digits
    st = auto.feed(auto.start, "12")
    assert auto.final(st) and not auto.final(auto.feed(auto.start, "12."))
    assert auto.first_chars(st) >= set("0123456789.eE")
    for bad in ("01", "1.", ".5", "+1", "1e", "--1", "0x1", "1.5.2"):
        assert not auto.accepts(bad), bad
    ints = JsonAutomaton({"type": "integer"})
    assert ints.accepts("-12") and not ints.accepts("1.0") and not ints.accepts("1e2")
    assert not ints.accepts("1E2")


def test_arrays_respect_min_and_max_items():
    auto = JsonAutomaton(
        {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2}
    )
    assert auto.accepts("[1]") and auto.accepts("[1, 2]")
    assert not auto.accepts("[]") and not auto.accepts("[1, 2, 3]")
    assert not auto.accepts("[1,2]")
    empty_ok = JsonAutomaton({"type": "array", "items": {"type": "integer"}})
    assert empty_ok.accepts("[]")
    none = JsonAutomaton({"type": "array", "items": {"type": "integer"}, "maxItems": 0})
    assert none.accepts("[]") and not none.accepts("[1]")


def test_unsupported_schemas_are_rejected_at_compile_time():
    for bad in (
        {"type": ["string", "null"]},
        {"type": "object"},
        {"type": "array"},
        {"enum": []},
        {"enum": [1, 12]},
        {"type": "object", "properties": {"a": {"type": "mystery"}}},
        {"anyOf": [{"type": "string"}]},
        [],
    ):
        with pytest.raises(SchemaError):
            JsonAutomaton(bad)


def test_schema_key_is_canonical():
    a = schema_key({"type": "object", "properties": {"a": {"type": "integer"}}})
    b = schema_key({"properties": {"a": {"type": "integer"}}, "type": "object"})
    assert a == b


# --------------------------------------------------------------------------
# token masks over a toy vocabulary
# --------------------------------------------------------------------------
VOCAB = [
    "<eos>",  # 0, special
    "{",
    '{"',
    "name",
    '":',
    ' "',
    "Al",
    "ice",
    '",',
    '"',
    ",",
    " ",
    "age",
    '": ',
    "3",
    "42",
    "-",
    ".",
    "e",
    "}",
    "true",
    "false",
    "tr",
    "ue",
    "�",
    "x�",
    "]",
    "[",
    "\n",
    "\\u",  # an escape start: needs one character of room
    "\\n",
    "\\u00e9",
    "abcdefgh",
]


class _Tok:
    all_special_ids = [0]

    def __len__(self):
        return len(VOCAB)

    def decode(self, ids):
        return "".join(VOCAB[i] for i in ids)


def _brute(auto, state):
    return sorted(
        i
        for i, s in enumerate(VOCAB)
        if i != 0 and "�" not in s and auto.feed(state, s) is not None
    )


def test_masks_match_brute_force_along_a_generation():
    masker = TokenMasker(_Tok(), SCHEMAS["person"], eos_id=0)
    auto = masker.auto
    c = TokenConstraint(masker)
    path = [
        '{"',
        "name",
        '": ',
        ' "'.strip(),
        "Al",
        "ice",
        '",',
        ' "',
        "age",
        '": ',
        "42",
        ",",
        ' "',
        "member",
        '": ',
        "tr",
        "ue",
        "}",
    ]
    # walk the real tokens that exist in the toy vocab; others are fed as text
    state = auto.start
    text = ""
    for piece in path:
        allowed = masker.allowed_ids(state).tolist()
        assert allowed == _brute(auto, state), (text, allowed)
        if piece in VOCAB:
            tid = VOCAB.index(piece)
            assert tid in allowed, (text, piece)
            logits = torch.zeros(len(VOCAB))
            logits[tid] = 5.0
            c.state = state
            out = c.apply(logits)
            assert int(out.argmax()) == tid
            assert torch.isinf(out[0]) and torch.isinf(out[VOCAB.index("�")])
            c.advance(tid)
            state = c.state
        else:
            state = auto.feed(state, piece)
        text += piece
        assert state is not None
    assert state == () and c.complete
    # only EOS once the document is complete
    assert masker.allowed_ids(()).tolist() == [0]
    c.advance(0)
    assert c.done


def test_boundary_spanning_and_partial_tokens():
    masker = TokenMasker(_Tok(), SCHEMAS["person"], eos_id=0)
    auto = masker.auto
    st = auto.feed(auto.start, '{"name": "Al')
    allowed = set(masker.allowed_ids(st).tolist())
    assert VOCAB.index('",') in allowed  # closes the string and starts the next key
    assert VOCAB.index('"') in allowed
    assert VOCAB.index("ice") in allowed  # string content continues
    assert VOCAB.index("\n") not in allowed  # control char inside a string
    assert VOCAB.index("x�") not in allowed
    st = auto.feed(auto.start, '{"name": "Al", "age": ')
    allowed = set(masker.allowed_ids(st).tolist())
    assert {VOCAB.index("3"), VOCAB.index("42"), VOCAB.index("-")} <= allowed
    assert VOCAB.index(".") not in allowed and VOCAB.index("e") not in allowed
    st = auto.feed(st, "42")
    allowed = set(masker.allowed_ids(st).tolist())
    assert VOCAB.index(",") in allowed and VOCAB.index("3") in allowed
    assert VOCAB.index("}") not in allowed  # member is still required


def test_masks_are_cached_per_state():
    masker = TokenMasker(_Tok(), SCHEMAS["list"], eos_id=0)
    a = masker.allowed_ids(masker.auto.start)
    b = masker.allowed_ids(masker.auto.start)
    assert a is b
    m = masker.mask(masker.auto.start, vocab_size=len(VOCAB) + 10, device="cpu")
    assert m.shape == (len(VOCAB) + 10,) and m[VOCAB.index("[")] and not m[0]


def test_string_body_positions_share_one_mask():
    masker = TokenMasker(_Tok(), SCHEMAS["person"], eos_id=0)
    auto = masker.auto
    a = masker.allowed_ids(auto.feed(auto.start, '{"name": "A'))
    b = masker.allowed_ids(auto.feed(auto.start, '{"name": "Alice is'))
    assert a is b  # 20 - longest(6) = 14 remaining chars: same set
    near = masker.allowed_ids(auto.feed(auto.start, '{"name": "' + "x" * 18))
    assert VOCAB.index("ice") not in near.tolist()  # only 2 chars remain
    assert VOCAB.index('",') in near.tolist()
    m1 = masker.mask(auto.feed(auto.start, '{"name": "A'), len(VOCAB), "cpu")
    m2 = masker.mask(auto.feed(auto.start, '{"name": "Al'), len(VOCAB), "cpu")
    assert m1 is m2


def test_string_masks_equal_brute_force_at_every_position():
    schema = {"type": "string", "maxLength": 6}
    masker = TokenMasker(_Tok(), schema, eos_id=0)
    auto = masker.auto
    for n in range(7):
        st = auto.feed(auto.start, '"' + "a" * n)
        assert masker.allowed_ids(st).tolist() == _brute(auto, st), n
    full = auto.feed(auto.start, '"' + "a" * 6)
    allowed = set(masker.allowed_ids(full).tolist())
    assert VOCAB.index("\\u") not in allowed and VOCAB.index("\\u00e9") not in allowed
    assert allowed == {VOCAB.index('"')}
    five = auto.feed(auto.start, '"' + "a" * 5)
    allowed = set(masker.allowed_ids(five).tolist())
    assert {VOCAB.index("\\u"), VOCAB.index("\\u00e9"), VOCAB.index("3")} <= allowed
    assert VOCAB.index("abcdefgh") not in allowed


def test_constraint_flags_a_token_outside_the_mask():
    masker = TokenMasker(_Tok(), SCHEMAS["list"], eos_id=0)
    c = TokenConstraint(masker)
    c.advance(VOCAB.index("}"))
    assert c.broken and c.done


# --------------------------------------------------------------------------
# max_tokens: the document must close within the budget
# --------------------------------------------------------------------------
CHAR_VOCAB = (
    ["<eos>"] + [chr(c) for c in range(32, 127)] + ["999", '{"', '": ', "[[", ", "]
)


class _CharTok:
    all_special_ids = [0]

    def __len__(self):
        return len(CHAR_VOCAB)

    def decode(self, ids):
        return "".join(CHAR_VOCAB[i] for i in ids)


def _greedy_under_budget(schema, budget, prefer):
    """Drive the constraint with a 'model' that always prefers the tokens in
    `prefer` (in order) and otherwise the first allowed token."""
    masker = TokenMasker(_CharTok(), schema, eos_id=0)
    c = TokenConstraint(masker, budget=budget)
    base = torch.zeros(len(CHAR_VOCAB))
    for rank, t in enumerate(prefer):
        base[CHAR_VOCAB.index(t)] = 100.0 - rank
    base[0] = -50.0  # EOS last: the model never wants to stop
    text = ""
    for _ in range(budget):
        logits = c.apply(base.clone())
        tok = int(logits.argmax())
        if tok == 0:
            break
        c.advance(tok)
        text += CHAR_VOCAB[tok]
    return text, c


@pytest.mark.parametrize("budget", [6, 9, 20, 41])
def test_budget_closes_an_endless_integer_array(budget):
    # suite case 359: the model kept extending 32-digit integers until
    # max_tokens cut the array mid-number
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 1}
    text, c = _greedy_under_budget(schema, budget, ["999", "9", ", ", ","])
    assert json.loads(text) and all(isinstance(x, int) for x in json.loads(text))
    assert c.complete and not c.broken and c.used <= budget
    assert c.forced > 0


def test_budget_closes_nested_objects_the_model_keeps_opening():
    schema = SCHEMAS["nested"]
    auto = TokenMasker(_CharTok(), schema, eos_id=0).auto
    need = auto.min_close(auto.start)
    for budget in (need, need + 3, need + 25):
        text, c = _greedy_under_budget(schema, budget, ["[[", "[", '{"', "9", "a"])
        assert c.complete and not c.broken, (budget, text)
        assert auto.accepts(text)
        json.loads(text)


def test_min_close_counts_the_shortest_completion():
    auto = TokenMasker(_CharTok(), SCHEMAS["person"], eos_id=0).auto
    st = auto.feed(auto.start, '{"name": "Al')
    # '"', ', "age": ', a one-digit age, ', "member": ', 'true', '}'
    rest = '", "age": 0, "member": true}'
    assert auto.min_close(st) == len(rest) and auto.accepts('{"name": "Al' + rest)
    assert (
        auto.min_close(auto.feed(auto.start, '{"name": "", "age": 7, "member": true}'))
        == 0
    )
