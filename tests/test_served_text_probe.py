"""bench/served_text_probe.py: the penalty, the greedy loop against the
divergence probe's reference, and the lookup of text hashes in a result
file."""

import json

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
