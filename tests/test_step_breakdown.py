"""bench/step_breakdown.py over the committed T4 results: the split adds up,
the step counts are the counters', and the served step time is a request's
decode time over its steps."""

from __future__ import annotations

import pytest

from bench import step_breakdown as sb


@pytest.fixture(scope="module")
def res():
    return sb.build()


def test_split_adds_up_to_the_served_control_step(res):
    for c in ("c1", "c4"):
        split = res["breakdown"][c]["split_of_the_recent3_control_ms"]
        parts = sum(v for k, v in split.items() if not k.startswith("total"))
        # verify + host phases + serving == served step, up to the offline
        # profile's unattributed 'other' time
        assert parts == pytest.approx(split["total (served control step)"])


def test_steps_per_request_are_the_counters():
    d = sb._load("beat_policy_t4_vllm_first")
    # 3 runs x 32 requests at concurrency 1
    assert sb.steps_per_request(d, "nanoserve/spec_graph+earliest2-6") == 5214 / 96
    assert sb.steps_per_request(d, "nanoserve/spec_graph+recent3") == 6474 / 96
    assert sb.steps_per_request(d, sb.NG) == 5409 / 96
    g = sb._load("beat_graph_t4_vllm_first")
    assert sb.steps_per_request(g, "vllm/cuda") == 255  # 256 tokens, no drafts


def test_served_step_is_decode_time_over_steps():
    d = sb._load("beat_policy_t4_vllm_first")
    s = sb.served_step_ms(d, "nanoserve/spec_graph+earliest2-6", 1)
    cell = sb._cell(d, "nanoserve/spec_graph+earliest2-6", 1)
    r0 = cell["runs"][0]["samples"]
    want = 1e3 * sum(x["t_end"] - x["t_first"] for x in r0) / len(r0) / (5214 / 96)
    assert s["min"] <= want <= s["max"]
    assert 20 < s["mean"] < 30


def test_gap_and_serving_share_at_concurrency_1(res):
    r = res["breakdown"]["c1"]
    assert r["gap_ms"] == pytest.approx(
        r["spec_graph_earliest2_6_step_ms"] - r["vllm_ngram_step_ms_upper_bound"]
    )
    serving = r["split_of_the_recent3_control_ms"][
        "serving (served minus offline step)"
    ]
    # the finding the JSON records: serving is larger than the whole gap
    assert serving > r["gap_ms"]
