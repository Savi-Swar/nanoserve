"""bench/constrained_t4_summary.py on hand-made sessions, the prediction doc
(docs/constrained_t4.md) against the scorer's bands and the committed files
it cites, and the Kaggle script (scripts/kaggle_constrained_t4.py), read
without running it."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

from bench import constrained_suite as cs
from bench import constrained_t4_summary as qs
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "constrained_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_constrained_t4.py"
SHA = "d" * 40


def _rounds(ratios=None, equal=True):
    ratios = ratios or [0.67] * 8
    out = []
    for r, x in enumerate(ratios):
        out.append(
            {
                "round": r,
                "first": ("constrained", "plain")[r % 2],
                "ratio": x,
                "constrained": {"tokens": 100},
                "plain": {"tokens": 100 if equal else 99},
            }
        )
    return out


def _session(
    tmp_path,
    *,
    violations=0,
    errors=0,
    length_stops=1,
    ratios=None,
    equal=True,
    host_us=900.0,
    broken=0,
    args=None,
    host_args=None,
    cases=1000,
    per_case=None,
    setup=None,
    tests_ok=True,
    rc=None,
    drop=(),
):
    d = tmp_path / "out"
    d.mkdir(parents=True, exist_ok=True)
    rounds = _rounds(ratios, equal)
    by = {
        a: sum(x["ratio"] for x in rounds if x["first"] == a) / 4
        for a in ("constrained", "plain")
    }
    suite = {
        "args": {**qs.ARGS, "label": None, "out": "x", **(args or {})},
        "summary": {
            "cases": cases,
            "violations": violations,
            "errors": errors,
            "length_stops": length_stops,
            "constrained_tok_s": 300.0,
        },
        "per_case": [{"id": i} for i in range(cases if per_case is None else per_case)],
        "ab": {
            "rounds": rounds,
            "ratio_mean": sum(x["ratio"] for x in rounds) / len(rounds),
            "ratio_by_first": by,
            "tokens_equal": equal,
        },
    }
    host = {
        "args": {**qs.HOST_ARGS, "label": None, **(host_args or {})},
        "host_cost": {"cases": 200, "per_token_us": host_us, "broken": broken},
    }
    files = {
        "setup.result.json": {
            "sha": SHA,
            "dirty": "",
            **{k: 0 for k in qs.SETUP_RCS},
            **(setup or {}),
        },
        "tests.result.json": {"rc": 0, "ok": tests_ok},
        "host.result.json": {"rc": 0},
        "suite.result.json": {
            "rc": rc if rc is not None else (1 if violations or errors else 0)
        },
        qs.SUITE_JSON: suite,
        qs.HOST_JSON: host,
    }
    for name, obj in files.items():
        if name not in drop:
            (d / name).write_text(json.dumps(obj))
    return str(d)


def _score(tmp_path, **kw):
    return qs.summarize(_session(tmp_path, **kw), SHA[:12])


def test_a_session_as_predicted_hits_every_item(tmp_path):
    res = _score(tmp_path)
    assert {k: v["hit"] for k, v in res["items"].items()} == {
        str(i): True for i in range(1, 7)
    }, res["items"]
    assert res["row"]["row"] == qs.PREDICTED_ROW == "met"


@pytest.mark.parametrize(
    "kw,check",
    [
        ({"setup": {"sha": "e" * 40}}, "sha"),
        ({"setup": {"dirty": " M x"}}, "clean"),
        ({"setup": {"rc_sync": 1}}, "setup_rc"),
        ({"tests_ok": False}, "tests"),
        ({"rc": 124}, "rc"),
        ({"drop": (qs.SUITE_JSON,)}, "file"),
        ({"args": {"concurrency": 4}}, "as_written"),
        ({"args": {"engine": "paged"}}, "as_written"),
        ({"args": {"device": "mps"}}, "as_written"),
        ({"cases": 999}, "cases"),
        ({"per_case": 999}, "cases"),
        ({"ratios": [0.67] * 7}, "rounds"),
        ({"host_args": {"host_cost": 20}}, "host"),
        ({"drop": (qs.HOST_JSON,)}, "host"),
    ],
)
def test_each_check_of_item_1_fails_alone(tmp_path, kw, check):
    res = _score(tmp_path, **kw)
    checks = res["items"]["1"]["checks"]
    failing = [k for k, v in checks.items() if not v]
    # a missing suite file also leaves its args, cases and rounds unread
    assert failing == (
        [check]
        if kw != {"drop": (qs.SUITE_JSON,)}
        else ["file", "as_written", "cases", "rounds"]
    ), checks
    assert res["row"]["row"] == "not called"


@pytest.mark.parametrize("kw", [{"violations": 1}, {"errors": 1}])
def test_one_violation_or_error_misses_the_row(tmp_path, kw):
    res = _score(tmp_path, **kw)
    assert res["items"]["1"]["hit"], res["items"]["1"]  # rc 1 is as written
    assert not res["items"]["2"]["hit"]
    assert res["row"]["row"] == "missed" and not res["items"]["6"]["hit"]


def test_the_cost_items_do_not_decide_the_row(tmp_path):
    res = _score(tmp_path, length_stops=11, ratios=[0.3] * 8, host_us=2000.0)
    assert not any(res["items"][k]["hit"] for k in ("3", "4", "5"))
    assert res["row"]["row"] == "met"


def test_a_ratio_that_holds_in_one_order_only_misses_item_4(tmp_path):
    # constrained-first rounds at 0.95, plain-first at 0.55: the mean (0.75)
    # is in the band, one order is not
    res = _score(tmp_path, ratios=[0.95, 0.55] * 4)
    it = res["items"]["4"]
    assert it["ratio_mean"] == pytest.approx(0.75) and not it["hit"]
    assert it["constrained_first"] == pytest.approx(0.95)
    assert it["plain_first"] == pytest.approx(0.55)


def test_unequal_tokens_miss_item_4(tmp_path):
    assert not _score(tmp_path, equal=False)["items"]["4"]["hit"]


def test_band_edges(tmp_path):
    lo, hi = qs.RATIO
    assert _score(tmp_path / "a", ratios=[lo] * 8)["items"]["4"]["hit"]
    assert _score(tmp_path / "b", ratios=[hi] * 8)["items"]["4"]["hit"]
    assert _score(tmp_path / "c", length_stops=10)["items"]["3"]["hit"]
    assert not _score(tmp_path / "d", host_us=900.0, broken=1)["items"]["5"]["hit"]


def test_a_missing_session_is_not_called_and_does_not_raise(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    res = qs.summarize(str(d), SHA[:12])
    assert res["row"]["row"] == "not called"


# --- the Kaggle script, read ------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location("kaggle_constrained_t4", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_script_runs_the_suite_as_the_scorer_expects():
    m = _script()
    a = vars(cs.parse_args(m.SUITE_ARGS.split()))
    assert {k: a[k] for k in qs.ARGS} == qs.ARGS
    h = vars(cs.parse_args(m.HOST_ARGS.split()))
    assert {k: h[k] for k in qs.HOST_ARGS} == qs.HOST_ARGS
    assert (m.SUITE_JSON, m.HOST_JSON) == (qs.SUITE_JSON, qs.HOST_JSON)
    assert m.SHA == "__SHA__"
    assert [m.CAPS_S[k] // 60 for k in ("tests", "host", "suite")] == [12, 10, 40]


# --- the doc ------------------------------------------------------------------


def _prediction() -> str:
    text = DOC.read_text()
    i = text.find("\n## 20")  # the first dated addendum, once there is one
    return text if i < 0 else text[:i]


def _flat() -> str:
    return re.sub(r" +\|", " |", " ".join(_prediction().split()))


def test_the_docs_table_has_the_scorers_items():
    items = re.findall(r"^\| (\d+) +\|", _prediction(), re.M)
    assert items == [str(i) for i in range(1, 7)]


def test_the_doc_states_the_scorers_bands():
    flat = _flat()
    lo, hi = qs.LENGTH_STOPS
    for text in (
        "| 2 | 0 schema violations and 0 errors over the 1,000 cases |",
        f"| 3 | {lo} to {hi} outputs cut by `max_tokens` |",
        f"plain over constrained wall time is {qs.RATIO[0]:.2f} to "
        f"{qs.RATIO[1]:.2f} in the mean and in each order (point estimate 0.67)",
        f"host cost is {qs.HOST_US[0]:,.0f} to {qs.HOST_US[1]:,.0f} us per "
        "constrained token",
        f"| 6 | the row: {qs.PREDICTED_ROW} |",
        "**met on the served T4 engine**: items 1 and 2 hold",
        "The parts' caps (12 + 10 + 40 minutes)",
    ):
        assert text in flat, text


def test_the_docs_session_is_the_scripts():
    m = _script()
    session = _prediction().split("## The session")[1].split("## The prediction")[0]
    listed = re.findall(r"`(tests/test_[a-z0-9_]+\.py)`", session)
    assert listed == re.findall(r"tests/test_[a-z0-9_]+\.py", m.TESTS)
    flat = " ".join(session.split())
    for f in m.SUITE_ARGS.split():
        if f.startswith("--") and f != "--model":
            assert f in flat, f
    assert f"with `{qs.MODEL}`, `max_tokens` 160 and seed 0" in flat
    assert "--host-cost 200" in flat


def test_the_docs_mac_figures_are_the_committed_runs():
    d = json.loads((ROOT / "results" / "constrained_suite.json").read_text())
    s = d["summary"]
    assert (s["cases"], s["violations"], s["length_stops"]) == (1000, 0, 1)
    assert (f"{s['constrained_tok_s']:.1f}", f"{s['unconstrained_tok_s']:.1f}") == (
        "24.8",
        "25.3",
    )
    assert d["args"]["device"] == "mps" and d["args"]["engine"] == "paged"
    flat = _flat()
    assert "1 output cut by `max_tokens`" in flat
    assert "constrained decoding at 24.8 tokens/s against 25.3 unconstrained" in flat
    h = json.loads((ROOT / "results" / "constrained_host_cost_mac.json").read_text())
    c = h["host_cost"]
    assert h["environment"]["git"] == "494eaeda" and not h["environment"]["git_dirty"]
    assert (c["cases"], c["tokens"], c["broken"]) == (200, 3914, 0)
    got = (f"{c['per_token_us']:.0f}", f"{c['apply_us']:.0f}", f"{c['advance_us']:.0f}")
    assert got == ("593", "592", "1")
    assert (
        "at `494eaed` it took 593 us per constrained token over 200 cases (3,914"
        in flat
    )
    assert "(`apply` 592 us, `advance` 1 us)" in flat
    fc = dict(h["environment"]["foreign_cpu"])
    assert f"{fc['Python']:.0f}" == "84" and "using 84% of one core" in flat


def test_the_docs_estimate_follows_from_the_committed_files():
    f = json.loads((ROOT / "results" / "fused_default" / "summary.json").read_text())
    tps = f["session"]["cells"]["8"]["vllm_first"]["default"]["mean"]
    assert f"{tps:.1f}" == "490.6"
    step = 8 / tps * 1e3
    assert f"{step:.1f}" == "16.3"
    h = json.loads((ROOT / "results" / "constrained_host_cost_mac.json").read_text())
    us = h["host_cost"]["per_token_us"]
    lo, hi = 8 * us / 1e3, 8 * us * 2.5 / 1e3
    assert (f"{lo:.1f}", f"{hi:.1f}") == ("4.7", "11.9")
    slow, fast = step / (step + hi + 2.0), step / (step + lo)
    point = step / (step + 8 * us * 1.5 / 1e3 + 1.0)
    assert (f"{slow:.2f}", f"{fast:.2f}", f"{point:.2f}") == ("0.54", "0.77", "0.67")
    flat = _flat()
    for text in (
        "serve 490.6 tokens/s at concurrency 8",
        "a plain step of 8 rows takes about 16.3 ms",
        "8 x 593 us is 4.7 ms",
        "so 4.7 to 11.9 ms, plus up to about 2 ms",
        "about 0.54 to 0.77, point estimate 0.67",
    ):
        assert text in flat, text
    assert qs.RATIO[0] < slow and fast < qs.RATIO[1]
    assert qs.HOST_US[0] < us < qs.HOST_US[1] and qs.HOST_US[1] > us * 2.5


# --- the outcome ----------------------------------------------------------------

PREDICTION_BYTES = 6996
PUSHED = "826cb0479be861ac7dbca6a4d38bd292b6f49123"
# sha256 of the doc at PUSHED (git show PUSHED:docs/constrained_t4.md | shasum -a 256)
PREDICTION_SHA256 = "4ee3695cce3bc2775c7fe169876469fcfe5adac3e2adaacf370e40445a4adf99"
RES = ROOT / "results" / "constrained_t4"


def _outcome() -> str:
    text = DOC.read_text()
    return " ".join(text[text.index("## 2026-12-23: the outcome") :].split())


def test_the_prediction_is_the_pushed_bytes_and_the_outcome_follows_it():
    import hashlib

    data = DOC.read_bytes()
    assert data.index(b"\n## 2026-12-23: the outcome") == PREDICTION_BYTES
    assert hashlib.sha256(data[:PREDICTION_BYTES]).hexdigest() == PREDICTION_SHA256
    s = json.loads((RES / "session" / "setup.result.json").read_text())
    assert s["sha"] == s["sha_pinned"] == PUSHED and s["dirty"] == ""


def test_the_committed_summary_is_the_scorers_output():
    got = qs.summarize(str(RES / "session"), PUSHED[:12])
    assert json.loads((RES / "summary.json").read_text()) == json.loads(json.dumps(got))
    hits = {k: v["hit"] for k, v in got["items"].items()}
    assert hits == {"1": True, "2": True, "3": True, "4": False, "5": False, "6": True}
    assert got["row"]["row"] == "met"


def test_the_outcomes_figures_are_the_sessions():
    got = qs.summarize(str(RES / "session"), PUSHED[:12])
    it = got["items"]
    suite = json.loads((RES / "session" / qs.SUITE_JSON).read_text())
    rounds = suite["ab"]["rounds"]
    gap = [
        100 * (1 - r["constrained"]["tokens"] / r["plain"]["tokens"]) for r in rounds
    ]
    per_tok = [r["constrained"]["tok_s"] / r["plain"]["tok_s"] for r in rounds]
    host = json.loads((RES / "session" / qs.HOST_JSON).read_text())["host_cost"]
    mac = json.loads((ROOT / "results" / "constrained_host_cost_mac.json").read_text())
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    assert tests["last"].startswith("60 passed")
    # the plain arm decoded exactly the suite pass's counts
    lengths = {c["id"]: c["tokens"] for c in suite["per_case"]}
    assert all(
        r["plain"]["tokens"] == sum(lengths[i] for i in r["cases"]) for r in rounds
    )
    assert all(g > 0 for g in gap)
    fig = {
        "ratio_mean": f"{it['4']['ratio_mean']:.3f}",
        "cf": f"{it['4']['constrained_first']:.3f}",
        "pf": f"{it['4']['plain_first']:.3f}",
        "gap": (f"{min(gap):.1f}", f"{max(gap):.1f}"),
        "wall": (
            f"{min(r['ratio'] for r in rounds):.3f}",
            f"{max(r['ratio'] for r in rounds):.3f}",
        ),
        "per_tok": (
            f"{sum(per_tok) / 8:.3f}",
            f"{sum(per_tok[0::2]) / 4:.3f}",
            f"{sum(per_tok[1::2]) / 4:.3f}",
        ),
        "host": (
            f"{host['per_token_us']:,.0f}",
            f"{host['apply_us']:,.0f}",
            f"{host['advance_us']:.0f}",
        ),
        "times": f"{host['per_token_us'] / mac['host_cost']['per_token_us']:.1f}",
        "tok_s": f"{suite['summary']['constrained_tok_s']:.1f}",
    }
    assert fig == {
        "ratio_mean": "0.689",
        "cf": "0.630",
        "pf": "0.748",
        "gap": ("3.7", "6.0"),
        "wall": ("0.554", "0.782"),
        "per_tok": ("0.657", "0.597", "0.716"),
        "host": ("1,892", "1,885", "7"),
        "times": "3.2",
        "tok_s": "114.4",
    }
    o = _outcome()
    for text in (
        "plain over constrained wall time 0.689 in the mean, 0.630 constrained first and 0.748 plain first | miss |",
        "| 5 | 1,892 us per constrained token, no broken constraint | miss |",
        "decoded 3.7% to 6.0% fewer tokens than the plain arm in every round",
        "(rounds 0.554 to 0.782)",
        "0.657 in the mean (0.597 constrained first, 0.716 plain first)",
        "(`apply` 1,885 us, `advance` 7 us), 3.2 times this Mac's 593",
        "decoded 114.4 constrained tokens/s",
        "60 tests passed",
        "The row is **met on the served T4 engine**, as predicted.",
    ):
        assert text in o, text
    readme = " ".join((ROOT / "README.md").read_text().split())
    # README.md rounds against nanoserve, where the outcome above keeps the
    # nearest: plain's share of the constrained wall time down, the token
    # shortfall (the harness defect) up
    readme_fig = {
        k: directed(it["4"][k], "{:.3f}", "down")
        for k in ("ratio_mean", "constrained_first", "plain_first")
    } | {
        "gap": (directed(min(gap), "{:.1f}", "up"), directed(max(gap), "{:.1f}", "up"))
    }
    assert readme_fig == {
        "ratio_mean": "0.688",
        "constrained_first": "0.629",
        "plain_first": "0.747",
        "gap": ("3.7", "6.1"),
    }
    assert (
        "plain decoding took 0.688 of the constrained wall time in the mean "
        "(0.629 and 0.747 by first arm)" in readme
    )
    assert "3.7% to 6.1% fewer tokens than plain in each round" in readme


ITEM4 = (
    "That fix came after this run and applies to later runs only: these figures "
    "are from the old code, and item 4 stays scored as a miss."
)
ITEM5 = (
    "That is above the band's cap of 1,600 us; the estimate behind the band took a "
    "Kaggle core as 1.0 to 2.5 times slower than this Mac. Item 5 is a miss."
)


def test_the_outcome_keeps_items_4_and_5_as_misses():
    o = _outcome()
    assert "**Item 4 missed, and the cause was a harness defect.**" in o
    assert ITEM4 in o and ITEM5 in o
    assert f"cap of {qs.HOST_US[1]:,.0f} us" in ITEM5
    assert "taken here as 1.0 to 2.5 times" in " ".join(_prediction().split())
    soft = (
        "would", "though", "only on", "narrowly", "in substance", "not on the ratio",
        "counts as met", "as a hit", "nearly", "almost", "effectively",
    )  # fmt: skip
    for w in soft:
        assert w not in o.lower(), w


def test_the_outcomes_counts_and_terms_are_the_files():
    got = json.loads((RES / "summary.json").read_text())
    it = got["items"]
    hits = [k for k, v in it.items() if v["hit"]]
    misses = [k for k, v in it.items() if not v["hit"]]
    words = {3: "Three", 4: "Four", 5: "Five", 6: "Six"}
    suite = json.loads((RES / "session" / qs.SUITE_JSON).read_text())
    summ, args = suite["summary"], suite["args"]
    res = json.loads((RES / "session" / "suite.result.json").read_text())
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    host = json.loads((RES / "session" / qs.HOST_JSON).read_text())["host_cost"]
    n_tests = tests["last"].split()[0]
    o = _outcome()
    for text in (
        f"all parts in {res['minutes']} minutes",
        f"{words[len(hits)]} of six items hit, items {misses[0]} and {misses[1]} missed.",
        f"{n_tests} tests passed, the suite returned rc {res['rc']} with all "
        f"{summ['cases']:,} cases and {args['ab_rounds']} rounds in order, the host "
        f"run covered {host['cases']} cases | hit |",
        f"| 2 | {summ['violations']} schema violations and {summ['errors']} errors "
        f"over the {summ['cases']:,} cases | hit |",
        f"| 3 | {summ['length_stops']} output cut by `max_tokens` | hit |",
        f"| 6 | the row: {got['row']['row']} | hit |",
        f"the `{args['engine']}` engine, {args['concurrency']} requests at a time: "
        f"{summ['violations']} violations and {summ['errors']} errors over the "
        f"suite's {summ['cases']:,} random nested schemas",
        f"{summ['length_stops']} output cut by `max_tokens`. The suite pass decoded",
        f"across the {args['max_batch']} rows",
        f"about {res['minutes'] / 60:.1f} GPU-hours of Kaggle quota",
        f"The same {host['cases']} cases took",
    ):
        assert text in o, text
    assert (hits, misses) == (["1", "2", "3", "6"], ["4", "5"])
    assert res["rc"] == 0 and tests["rc"] == 0


def test_the_readmes_t4_sentence_is_the_files():
    suite = json.loads((RES / "session" / qs.SUITE_JSON).read_text())
    summ, args = suite["summary"], suite["args"]
    readme = " ".join((ROOT / "README.md").read_text().split())
    text = (
        f"On a T4 with the served engine (`{args['engine']}`, CUDA graphs and the "
        f"Triton attention kernel), {args['concurrency']} requests at a time, the "
        f"same {summ['cases']:,} schemas give {summ['violations']} violations and "
        f"{summ['errors']} errors, with {summ['length_stops']} output cut by "
        "`max_tokens` ([docs/constrained_t4.md](docs/constrained_t4.md)"
    )
    assert text in readme, text
    assert args["device"] == "cuda" and args["engine"] == "paged_fused_graph"


ITEMS_4_AND_5 = (
    "**Item 4 missed, and the cause was a harness defect.** The A/B rounds gave the "
    "constrained arm `max_tokens` equal to the case's own token count from the suite "
    "pass, where the suite had used 160. That number is also the constraint's budget, "
    "and near the end of a budget the constraint narrows the mask to tokens that close "
    "the document. With no room to spare it closed documents early: the constrained "
    "arm decoded 3.7% to 6.0% fewer tokens than the plain arm in every round, while "
    "the plain arm decoded exactly the suite pass's counts. The ratios themselves fell "
    "inside the band in the mean and in each order (rounds 0.554 to 0.782). Per token, "
    "constrained over plain decode rate was 0.657 in the mean (0.597 constrained "
    "first, 0.716 plain first), because the constrained arm did less work in the same "
    "rounds. The CPU test of equal tokens passed on the tiny byte-level model: the old "
    "code gave its constrained outputs the same exact budget, but there the narrowing "
    "never shortened a document. The constrained arm now gets the suite's "
    "`max_tokens`, and a stand-in service that models the budget fails the old code "
    "(`tests/test_constrained_suite_ab.py`). " + ITEM4 + " **Item 5 missed: the "
    "Kaggle CPU was slower than allowed for.** The same 200 cases took 1,892 us per "
    "constrained token there (`apply` 1,885 us, `advance` 7 us), 3.2 times this Mac's "
    "593. " + ITEM5 + " **What the row now says.**"
)


def test_the_item_4_and_5_paragraphs_are_pinned_whole():
    # nothing may be added to, or reworded in, the two paragraphs: each runs
    # from its heading straight to the next one
    o = _outcome()
    i = o.index("**Item 4 missed")
    j = o.index("**What the row now says.**") + len("**What the row now says.**")
    assert o[i:j] == ITEMS_4_AND_5
