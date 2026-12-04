"""Incremental detokenization (server.service.detok_step) must give, after
every token, exactly the text the old full re-decode gave:
decode(ids).rstrip(U+FFFD). Byte-level tokens make the hard cases easy to
build: multibyte characters split across tokens, orphan continuation bytes,
truncated sequences, and special ids that decode to nothing."""

from __future__ import annotations

import random

import pytest

from server.service import _Track, detok_step
from tests.tiny import EOS, ByteTokenizer


class _M:
    def __init__(self):
        self.tok = ByteTokenizer()

    def decode_text(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


def _check(ids):
    m, tr = _M(), _Track()
    for i, t in enumerate(ids):
        tr.ids.append(t)
        got = detok_step(m, tr)
        want = m.decode_text(ids[: i + 1]).rstrip("�")
        assert got == want, (i, ids[: i + 1])


@pytest.mark.parametrize(
    "text",
    ["hello world", "naïve café", "日本語のテキスト", "emoji 🙂🚀 mix", "áé"],
)
def test_text_matches_full_decode_at_every_token(text):
    _check(list(text.encode("utf-8")))


def test_invalid_and_special_bytes():
    _check([0x80, 0x61, 0xE2, 0x61, 0xF0, 0x9F, EOS, 0x99, 0x82, 0x62, 0xC3])


def test_random_byte_streams():
    rng = random.Random(0)
    pieces = ["a", "é", "日", "🙂", "\n"]
    for _ in range(200):
        ids = []
        for _ in range(rng.randint(1, 30)):
            r = rng.random()
            if r < 0.1:
                ids.append(rng.randint(0x80, 0xFF))  # stray high byte
            elif r < 0.15:
                ids.append(EOS)
            else:
                ids.extend(rng.choice(pieces).encode("utf-8"))
        _check(ids)


def test_window_stays_short():
    """The point of the change: each step decodes a tail, not the whole
    output."""
    m, tr = _M(), _Track()
    for t in ("x" * 500).encode():
        tr.ids.append(t)
        detok_step(m, tr)
        assert len(tr.ids) - tr.prefix <= 2
