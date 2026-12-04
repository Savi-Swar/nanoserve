"""The quant study's per-load isolation: argument defaults and the merge of
child results (no model load; the end-to-end run is in the study itself)."""

from bench.weight_quant_study import merge, parse_args


def test_isolation_is_the_default():
    assert parse_args([]).isolate is True
    assert parse_args(["--no-isolate"]).isolate is False


def test_merge_keeps_rep0_quality_and_appends_speed_per_batch():
    results: dict = {}
    rep0 = {
        "bytes": 10,
        "perplexity": 2.0,
        "top1_agreement": [1.0],
        "speed": {"1": {"tok_s": 5.0}, "8": {"tok_s": 30.0}},
    }
    rep1 = {"speed": {"1": {"tok_s": 6.0}, "8": {"tok_s": 31.0}}}
    merge(results, "int8", rep0)
    merge(results, "int8", rep1)
    r = results["int8"]
    assert r["bytes"] == 10 and r["perplexity"] == 2.0
    assert [x["tok_s"] for x in r["speed"]["1"]] == [5.0, 6.0]
    assert [x["tok_s"] for x in r["speed"]["8"]] == [30.0, 31.0]
