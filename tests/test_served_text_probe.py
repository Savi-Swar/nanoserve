"""bench/served_text_probe.py: the penalty, the greedy loop against the
divergence probe's reference, and the lookup of text hashes in a result
file."""

import json
from types import SimpleNamespace

import torch

from bench.divergence_probe import reference
from bench.served_text_probe import (
    greedy,
    penalize,
    run_case,
    served_hashes,
    summarize,
    text_sha,
)
from tests.tiny import tiny_runner


def test_penalty_divides_positive_and_multiplies_negative_seen_logits():
    logits = torch.tensor([2.0, -2.0, 2.0, -2.0, 0.0])
    seen = torch.tensor([True, True, False, False, True])
    out = penalize(logits, seen, 2.0)
    assert out.tolist() == [1.0, -4.0, 2.0, -2.0, 0.0]
    assert logits.tolist() == [2.0, -2.0, 2.0, -2.0, 0.0]  # not in place
    assert penalize(logits, seen, 1.0) is logits


def test_plain_greedy_is_the_reference_loop_and_a_penalty_changes_it():
    m = tiny_runner()
    ids = m.encode("The quick brown fox")
    plain, first = greedy(m.model, ids, 16)
    assert plain == reference(m.model, ids, 16)
    assert first["top2"][0] == plain[0] and first["top2_gap"] >= 0
    # a penalty this large bars every token already seen
    barred, _ = greedy(m.model, ids, 16, penalty=1e6)
    assert barred != plain
    assert len(set(barred)) == 16 and not set(barred) & set(ids)


class _FixedLogits(torch.nn.Module):
    """A model whose next-token logits are the same at every position."""

    def __init__(self, logits):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(logits))
        self.config = SimpleNamespace(vocab_size=len(logits))

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        b, t = input_ids.shape
        return SimpleNamespace(
            logits=self.w.detach().expand(b, t, -1), past_key_values=past_key_values
        )


def test_the_penalty_covers_the_prompts_tokens_and_then_the_outputs():
    # token 1 leads token 2 by less than the penalty takes off it
    model = _FixedLogits([0.0, 5.0, 4.9, 1.0])
    assert greedy(model, [1], 3)[0] == [1, 1, 1]
    # token 1 is in the prompt: 5.0 / 1.1 = 4.55 loses to 4.9 at once. Then 2
    # has been generated: 4.9 / 1.1 = 4.45 loses to 4.55, and so on.
    toks, first = greedy(model, [1], 3, penalty=1.1)
    assert toks == [2, 1, 1]
    assert first["top2"] == [2, 1]
    # with token 1 out of the prompt, the first step is not penalised
    assert greedy(model, [3], 3, penalty=1.1)[0] == [1, 2, 1]


def test_served_hashes_leave_out_errored_samples_and_other_concurrencies(tmp_path):
    def sample(pid, sha, error=None):
        return {"prompt_id": pid, "text_sha": sha, "error": error}

    cells = [
        {
            "server": "vllm/cuda",
            "concurrency": 1,
            "runs": [
                {"samples": [sample(0, "a"), sample(1, "bad", "HTTP 500")]},
                {"samples": [sample(0, "b"), sample(1, None)]},
            ],
        },
        {
            "server": "vllm/cuda",
            "concurrency": 8,
            "runs": [{"samples": [sample(0, "c")]}],
        },
    ]
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"cells": cells}))
    assert served_hashes(str(path)) == {"vllm/cuda": {0: {"a", "b"}}}
    assert served_hashes(str(path), concurrency=8) == {"vllm/cuda": {0: {"c"}}}


def _result_file(tmp_path, texts):
    """A bench.compare result with one run per server at concurrency 1."""
    cells = [
        {
            "server": server,
            "concurrency": c,
            "runs": [
                {
                    "samples": [
                        {"prompt_id": i, "text_sha": text_sha(t), "error": None}
                        for i, t in enumerate(ts)
                    ]
                }
            ],
        }
        for server, by_c in texts.items()
        for c, ts in by_c.items()
    ]
    path = tmp_path / "compare.json"
    path.write_text(json.dumps({"cells": cells}))
    return str(path)


def test_each_server_is_matched_to_the_decoding_that_gives_its_text(tmp_path):
    m = tiny_runner()
    prompts = ["hello world", "abc abc abc", "The quick brown fox", "1 2 3 4 5 6"]
    n, penalty = 12, 1e6
    toks = {
        kind: [greedy(m.model, m.encode(p), n, pen)[0] for p in prompts]
        for kind, pen in (("plain", 1.0), ("penalty", penalty))
    }
    text = {kind: [m.decode_text(t) for t in ts] for kind, ts in toks.items()}
    # the tiny model repeats itself on some prompts and not on others: where
    # it does not, the penalty changes nothing and both decodings give one
    # text (two token sequences can also decode to one text)
    same_toks = sum(a == b for a, b in zip(toks["plain"], toks["penalty"]))
    same_text = sum(a == b for a, b in zip(text["plain"], text["penalty"]))
    assert same_text < len(prompts), "no prompt tells the two decodings apart"
    path = _result_file(
        tmp_path,
        {
            "vllm/cuda": {1: text["penalty"], 8: text["plain"]},
            "nanoserve/paged_fused_graph_compiled": {1: text["plain"]},
        },
    )
    served = served_hashes(path)  # concurrency 1 only
    rows = run_case(m, prompts, served, n, penalty)
    assert summarize(rows) == {
        "vllm_is_plain": same_text,
        "vllm_is_penalty": len(prompts),
        "nanoserve_is_plain": len(prompts),
        "nanoserve_is_penalty": same_text,
        "penalty_changes_tokens": len(prompts) - same_toks,
        "prompts": len(prompts),
    }
    assert all(r["vllm_texts"] == 1 and r["nanoserve_texts"] == 1 for r in rows)
    # a row is attributed by its own text, not by the case's majority
    for i, r in enumerate(rows):
        assert r["vllm_is_plain"] == (text["plain"][i] == text["penalty"][i])
        assert (r["penalty_first_diff"] is None) == (
            toks["plain"][i] == toks["penalty"][i]
        )
