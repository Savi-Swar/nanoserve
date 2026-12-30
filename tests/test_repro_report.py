"""docs/report.md is generated from, and checked against, results/repro_t4/
(the first session) and results/repro_t4_fused/ (the second).

- each summary.json is what bench.repro_summary builds from its committed
  run files;
- the report's two table blocks are render_md() of those summaries, byte for
  byte;
- every number in the report's prose is either computed below from the
  summary or the run files, or a literal with its reason. A number the
  report gains without an entry here fails the test, as does an entry the
  report no longer uses.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from functools import cache
from pathlib import Path

import pytest

from bench import repro_summary as rs
from tests.test_readme_numbers import directed, readme_numbers

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results" / "repro_t4"
FUSED = ROOT / "results" / "repro_t4_fused"
FUSED_BLOCK = "repro-fused-tables"
REPORT = ROOT / "docs" / "report.md"
NS = rs.NANOSERVE_PREFIX


@cache
def S() -> dict:
    return json.loads((RUN / "summary.json").read_text())


@cache
def j(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def H(c, o):
    return S()["headline"][str(c)][o]


@cache
def FS() -> dict:
    return json.loads((FUSED / "summary.json").read_text())


def FH(c, o):
    return FS()["headline_fused"][str(c)][o]


def predicted(c, o) -> float:
    """The first report's cross-file estimate: headline ratio times fused
    attention's ablation gain."""
    return H(c, o)["ratio"] * V("fused_attn", c)["ratio"]


def prediction_gap_ceiling() -> int:
    """The measured fused ratios' largest distance from the estimate, in
    whole percent rounded up."""
    return math.ceil(
        max(
            abs(100 * (FH(c, o)["ratio"] / predicted(c, o) - 1))
            for c in (8, 32)
            for o in rs.ORDERS
        )
    )


def fused_runs():
    for p in sorted(FUSED.glob("*.json")):
        if p.name.endswith((".result.json", "summary.json")):
            continue
        for cell in json.loads(p.read_text())["cells"]:
            yield from cell["runs"]


def fused_temp_max() -> float:
    return max(
        x[side]["gpu"]["temp_c_max"]
        for c in (8, 32)
        for o in rs.ORDERS
        for x in [FH(c, o)]
        for side in ("vllm", "nanoserve_prefix")
    )


def A(n, c):
    return S()["ablate"][n][str(c)]


def V(n, c):
    return A(n, c)["vs_full"]


def gpu_groups() -> list[dict]:
    """Every group of runs the GPU table shows."""
    out = []
    for c in ("8", "32"):
        for o in rs.ORDERS:
            x = S()["headline"][c][o]
            out += [x["vllm"]["gpu"], x["nanoserve_prefix"]["gpu"]]
        out += [S()["ablate"][n][c]["gpu"] for n in rs.CHANGES]
    return out


def earlier(order: str, server: str) -> float:
    """Mean tok/s at c32 in the README's rerun session (PR 34)."""
    d = j(f"results/plain_t4_shared_{order}.json")
    (cell,) = [
        x for x in d["cells"] if x["server"] == server and x["concurrency"] == 32
    ]
    return statistics.fmean(r["tokens_per_s"] for r in cell["runs"])


def ratio_vs_earlier(server: str) -> list[float]:
    now = {"vllm/cuda": "vllm", NS: "nanoserve_prefix"}[server]
    return [100 * (H(32, o)[now]["mean"] / earlier(o, server) - 1) for o in rs.ORDERS]


def texts_other(c: int) -> list[int]:
    return [
        V(n, c)["same_text"]["same"] for n in ("no_gprefill", "no_prefix", "no_compile")
    ]


def odd_run_min() -> float:
    mins = [
        r["gpu_during"]["sm_mhz_min"]
        for p in sorted(RUN.glob("*.json"))
        if not p.name.endswith((".result.json", "summary.json"))
        for cell in json.loads(p.read_text())["cells"]
        for r in cell["runs"]
    ]
    (odd,) = [m for m in mins if m != rs.IDLE_MHZ]
    return odd


def setup_field(i: int) -> str:
    return S()["setup"]["nvidia_smi"].split(", ")[i]


F1, F3, F0 = "{:.1f}", "{:.3f}", "{:.0f}"
C1, C0 = "{:,.1f}", "{:,.0f}"

# token -> list of (expr, fmt); every expr must format to the token
NUMBERS: dict[str, list[tuple[str, str]]] = {
    # the second session: fused attention against vLLM
    "1.110": [("FH(32,'vllm_first')['ratio']", F3)],
    "1.109": [("FH(32,'nanoserve_first')['ratio']", F3)],
    "1.002": [("FH(8,'vllm_first')['ratio']", F3)],
    "1.007": [("FH(8,'nanoserve_first')['ratio']", F3)],
    # "the 1.11 lead"
    "1.11": [
        ("FH(32,'vllm_first')['ratio']", "{:.2f}"),
        ("FH(32,'nanoserve_first')['ratio']", "{:.2f}"),
    ],
    "1.093": [("predicted(32,'vllm_first')", F3)],
    "1.091": [("predicted(32,'nanoserve_first')", F3)],
    "1.009": [("predicted(8,'vllm_first')", F3)],
    "1.006": [("predicted(8,'nanoserve_first')", F3)],
    "1,221.4": [("FH(32,'vllm_first')['nanoserve_prefix']['mean']", C1)],
    "1,217.9": [("FH(32,'nanoserve_first')['nanoserve_prefix']['mean']", C1)],
    "1,100.7": [("FH(32,'vllm_first')['vllm']['mean']", C1)],
    "1,098.4": [("FH(32,'nanoserve_first')['vllm']['mean']", C1)],
    "24.4": [
        ("FH(32,'vllm_first')['nanoserve_prefix']['tpot_p50_ms']['mean']", F1),
        ("FH(32,'nanoserve_first')['nanoserve_prefix']['tpot_p50_ms']['mean']", F1),
    ],
    "27.3": [("FH(32,'vllm_first')['vllm']['tpot_p50_ms']['mean']", F1)],
    "27.5": [("FH(32,'nanoserve_first')['vllm']['tpot_p50_ms']['mean']", F1)],
    "16.7": [
        ("FH(8,'vllm_first')['nanoserve_prefix']['tpot_p50_ms']['mean']", F1),
        ("FH(8,'nanoserve_first')['nanoserve_prefix']['tpot_p50_ms']['mean']", F1),
    ],
    "17.0": [
        ("FH(8,'vllm_first')['vllm']['tpot_p50_ms']['mean']", F1),
        ("FH(8,'nanoserve_first')['vllm']['tpot_p50_ms']['mean']", F1),
    ],
    "18.2": [
        ("H(8,'vllm_first')['nanoserve_prefix']['tpot_p50_ms']['mean']", F1),
        ("H(8,'nanoserve_first')['nanoserve_prefix']['tpot_p50_ms']['mean']", F1),
    ],
    "17.3": [
        ("H(8,'vllm_first')['vllm']['tpot_p50_ms']['mean']", F1),
        ("H(8,'nanoserve_first')['vllm']['tpot_p50_ms']['mean']", F1),
    ],
    "209.9": [("FH(32,'vllm_first')['nanoserve_prefix']['ttft_p50_ms']['mean']", F1)],
    "211.9": [
        ("FH(32,'nanoserve_first')['nanoserve_prefix']['ttft_p50_ms']['mean']", F1)
    ],
    "153.5": [("FH(32,'vllm_first')['vllm']['ttft_p50_ms']['mean']", F1)],
    "146.2": [("FH(32,'nanoserve_first')['vllm']['ttft_p50_ms']['mean']", F1)],
    "218.4": [("H(32,'vllm_first')['nanoserve_prefix']['ttft_p50_ms']['mean']", F1)],
    "231.0": [
        ("H(32,'nanoserve_first')['nanoserve_prefix']['ttft_p50_ms']['mean']", F1)
    ],
    "148.1": [("H(32,'vllm_first')['vllm']['ttft_p50_ms']['mean']", F1)],
    "151.1": [("H(32,'nanoserve_first')['vllm']['ttft_p50_ms']['mean']", F1)],
    # "spreads from 55.3 to 150.0 ms": vLLM at 8 over both orders
    "55.3": [("min(FH(8,o)['vllm']['ttft_p50_ms']['min'] for o in rs.ORDERS)", F1)],
    "150.0": [("max(FH(8,o)['vllm']['ttft_p50_ms']['max'] for o in rs.ORDERS)", F1)],
    "14": [("FH(32,'nanoserve_first')['same_text']['same']", F0)],
    "16": [("FH(32,'nanoserve_first')['vllm']['self_text']['same']", F0)],
    "29": [("FH(8,'vllm_first')['same_text']['overlap']", F0)],
    "30": [("FH(8,'nanoserve_first')['same_text']['overlap']", F0)],
    "31": [("FH(32,'vllm_first')['same_text']['overlap']", F0)],
    "24": [("FS()['gpu_census']['runs']", F0)],
    "39.0": [("fused_temp_max()", F1)],
    "19.2": [("j('results/repro_t4_fused/done.result.json')['minutes']", F1)],
    "1.053": [("H(32,'vllm_first')['ratio']", F3)],
    "1.051": [("H(32,'nanoserve_first')['ratio']", F3)],
    "0.942": [("H(8,'vllm_first')['ratio']", F3)],
    "0.939": [("H(8,'nanoserve_first')['ratio']", F3)],
    "0.714": [("V('no_prefix',32)['ratio']", F3)],
    "0.879": [("V('no_prefix',8)['ratio']", F3)],
    "0.952": [("V('no_compile',32)['ratio']", F3)],
    "0.938": [("V('no_compile',8)['ratio']", F3)],
    "0.999": [("V('no_gprefill',32)['ratio']", F3)],
    "0.996": [("V('no_gprefill',8)['ratio']", F3)],
    "1.038": [("V('fused_attn',32)['ratio']", F3)],
    "1.071": [("V('fused_attn',8)['ratio']", F3)],
    "3.8": [("100*(V('fused_attn',32)['ratio']-1)", F1)],
    "7.1": [("100*(V('fused_attn',8)['ratio']-1)", F1)],
    # "the 5% lead"
    "5": [
        ("100*(H(32,'vllm_first')['ratio']-1)", F0),
        ("100*(H(32,'nanoserve_first')['ratio']-1)", F0),
    ],
    "4.8": [("100*(1-V('no_compile',32)['ratio'])", F1)],
    "6.2": [("100*(1-V('no_compile',8)['ratio'])", F1)],
    "23": [("A('full',8)['self_text']['same']", F0)],
    "1,365": [("H(32,'vllm_first')['vllm']['gpu']['sm_mhz_mean_loaded']", C0)],
    "1,371": [("H(32,'nanoserve_first')['vllm']['gpu']['sm_mhz_mean_loaded']", C0)],
    "1,331": [
        ("H(32,'vllm_first')['nanoserve_prefix']['gpu']['sm_mhz_mean_loaded']", C0)
    ],
    "1,345": [
        ("H(32,'nanoserve_first')['nanoserve_prefix']['gpu']['sm_mhz_mean_loaded']", C0)
    ],
    "814.6": [("A('no_prefix',32)['mean']", F1)],
    "1,075.3": [("H(32,'vllm_first')['vllm']['mean']", C1)],
    "1,076.5": [("H(32,'nanoserve_first')['vllm']['mean']", C1)],
    "1,132.7": [("H(32,'vllm_first')['nanoserve_prefix']['mean']", C1)],
    "1,131.5": [("H(32,'nanoserve_first')['nanoserve_prefix']['mean']", C1)],
    "1,111.9": [("earlier('vllm_first', NS)", C1)],
    "1,115.1": [("earlier('nanoserve_first', NS)", C1)],
    "1,061.9": [("earlier('vllm_first', 'vllm/cuda')", C1)],
    "1,063.2": [("earlier('nanoserve_first', 'vllm/cuda')", C1)],
    # "1% to 2% faster": every server and order, rounded
    "1": [("min(ratio_vs_earlier(NS)+ratio_vs_earlier('vllm/cuda'))", F0)],
    "2": [
        ("max(ratio_vs_earlier(NS)+ratio_vs_earlier('vllm/cuda'))", F0),
        # "within 2% of those"
        ("prediction_gap_ceiling()", F0),
    ],
    # "1.05 there": the earlier session's two ratios, to two decimals
    "1.05": [
        ("earlier('vllm_first', NS)/earlier('vllm_first','vllm/cuda')", "{:.2f}"),
        (
            "earlier('nanoserve_first', NS)/earlier('nanoserve_first','vllm/cuda')",
            "{:.2f}",
        ),
    ],
    "19": [
        ("V('fused_attn',8)['same_text']['same']", F0),
        ("FH(32,'vllm_first')['vllm']['self_text']['same']", F0),
    ],
    "17": [
        ("V('fused_attn',32)['same_text']['same']", F0),
        ("FH(32,'vllm_first')['same_text']['same']", F0),
    ],
    # "17 is one below that ceiling": full's agreement with itself at 32 is 18 (below)
    "22": [("min(texts_other(8))", F0), ("max(texts_other(8))", F0)],
    "18": [
        ("min(texts_other(32))", F0),
        ("max(texts_other(32))", F0),
        ("A('full',32)['self_text']['same']", F0),
    ],
    "84": [("S()['gpu_census']['runs']", F0)],
    "83": [
        ("S()['gpu_census']['min_at_idle_clock']", F0),
        ("S()['gpu_census']['one_sample_not_slowed']", F0),
    ],
    "585": [("rs.IDLE_MHZ", F0)],
    "690": [("odd_run_min()", F0)],
    "65.6": [("min(g['power_w_mean'] for g in gpu_groups())", F1)],
    "67.9": [("max(g['power_w_mean'] for g in gpu_groups())", F1)],
    "1,177": [("min(g['sm_mhz_mean'] for g in gpu_groups())", C0)],
    "1,375": [("max(g['sm_mhz_mean'] for g in gpu_groups())", C0)],
    "1,590": [("float(setup_field(3).split()[0])", C0)],
    "70": [("float(setup_field(4).split()[0])", F0)],
    "47.5": [("max(g['temp_c_max'] for g in gpu_groups())", F1)],
    "1,311": [("H(32,'vllm_first')['vllm']['gpu']['sm_mhz_mean']", C0)],
    "1,315": [("H(32,'nanoserve_first')['vllm']['gpu']['sm_mhz_mean']", C0)],
    "1,273": [("H(32,'vllm_first')['nanoserve_prefix']['gpu']['sm_mhz_mean']", C0)],
    "1,288": [
        ("H(32,'nanoserve_first')['nanoserve_prefix']['gpu']['sm_mhz_mean']", C0)
    ],
    "15,360": [("float(setup_field(1).split()[0])", C0)],
    "20": [
        ("S()['setup']['nproc']", F0),
        ("FH(8,'vllm_first')['same_text']['same']", F0),
        ("FH(8,'nanoserve_first')['same_text']['same']", F0),
    ],
    "26": [("S()['cuda']['tests']", F0)],
    "0": [
        ("S()['cuda']['skipped']", F0),
        ("max(r['load_1m_before'] for r in all_runs())", F0),
    ],
    "60.8": [("j('results/repro_t4/done.result.json')['minutes']", F1)],
    "128": [("max_tokens()", F0)],
    "3": [("H(32,'vllm_first')['vllm']['runs']", F0)],
    "6": [("A('full',32)['runs']", F0)],
}

LITERALS = {
    "0.5": "GpuWatch's sampling interval (bench/compare.py), a setting",
    "4": "CPU cores Modal reserves for a T4C4 container, a platform setting",
    "8": "a concurrency and the --warmup count the script passes, settings",
    "32": "a concurrency and the workload's prompt count, settings",
    "300": "the preamble's approximate length, from bench/compare.py's comment",
    "1.15": "the roadmap target (1.15x vLLM's tokens/s): a goal, not a measurement",
}


def all_runs():
    for p in sorted(RUN.glob("*.json")):
        if p.name.endswith((".result.json", "summary.json")):
            continue
        for cell in json.loads(p.read_text())["cells"]:
            yield from cell["runs"]


def max_tokens() -> int:
    (n,) = {
        j(f"results/repro_t4/{p.name}")["args"]["max_tokens"] for p in _compare_files()
    }
    return n


def _compare_files():
    return [
        p
        for p in sorted(RUN.glob("*.json"))
        if not p.name.endswith((".result.json", "summary.json"))
    ]


def prose() -> str:
    doc = REPORT.read_text()
    for block in (rs.BLOCK, FUSED_BLOCK):
        start, end = rs.markers(block)
        doc = re.sub(re.escape(start) + ".*?" + re.escape(end), " ", doc, flags=re.S)
    return doc


def test_the_committed_summary_is_what_the_run_files_give():
    built = json.loads(json.dumps(rs.build(str(RUN))))
    assert built == S()
    assert S()["missing"] == []


def test_the_report_tables_are_rendered_from_the_summary():
    doc = REPORT.read_text()
    assert rs.fill(doc, S()) == doc


def test_every_prose_number_is_mapped_and_nothing_extra():
    found = readme_numbers(prose())
    mapped = set(NUMBERS) | set(LITERALS)
    assert not set(NUMBERS) & set(LITERALS)
    assert found - mapped == set(), "unmapped numbers in docs/report.md"
    assert mapped - found == set(), "manifest entries the report no longer uses"


@pytest.mark.parametrize("token", sorted(NUMBERS))
def test_prose_number_matches_its_source(token):
    env = {
        **globals(),
        "NS": NS,
    }
    for expr, fmt in NUMBERS[token]:
        got = fmt.format(eval(expr, env))
        assert got == token, f"{token}: {expr} gives {got}"


def test_every_run_was_on_one_card_at_one_commit():
    assert S()["setup"]["sha"].startswith("eb370b4") and S()["setup"]["dirty"] == ""
    assert S()["cuda"]["rc"] == 0 and S()["cuda"]["skipped"] == 0
    assert S()["gpu_census"]["slowed_by"] == ["sw_power_cap"]


def test_every_request_generated_max_tokens_without_errors():
    runs = list(all_runs())
    assert len(runs) == S()["gpu_census"]["runs"]
    assert all(r["errors"] == 0 for r in runs)
    assert all(r["completion_tokens"] == r["requests"] * max_tokens() for r in runs)


def test_fused_attention_shares_a_text_with_full_on_every_prompt():
    # "On every one of the 32 prompts ... at least one of its texts is also
    # one of full's"
    for c in (8, 32):
        t = V("fused_attn", c)["same_text"]
        assert t["overlap"] == t["prompts"] == 32
    # and "17 is one below that ceiling": full with itself at 32
    assert (
        V("fused_attn", 32)["same_text"]["same"]
        == A("full", 32)["self_text"]["same"] - 1
    )
    # a pair can never agree more often than either side agrees with itself
    for n in rs.CHANGES:
        for c in (8, 32):
            x = A(n, c)
            if "vs_full" in x:
                pair = x["vs_full"]["same_text"]["same"]
                assert pair <= x["self_text"]["same"]
                assert pair <= A("full", c)["self_text"]["same"]


# --- the second session: fused attention against vLLM ---


def test_the_fused_summary_is_what_its_run_files_give():
    built = json.loads(json.dumps(rs.build(str(FUSED))))
    assert built == FS()
    # that session ran only the fused comparison
    assert FS()["missing"] == [f"headline_{o} c{c}" for o in rs.ORDERS for c in (8, 32)]
    assert FS()["ablate"] == {} and FS()["cuda"] is None


def test_the_fused_tables_are_rendered_from_its_summary():
    doc = REPORT.read_text()
    assert rs.fill(doc, FS(), FUSED_BLOCK) == doc


def test_the_fused_session_ran_clean_on_one_card():
    setup = FS()["setup"]
    assert setup["sha"].startswith("2b914d3") and setup["dirty"] == ""
    # "same driver, same torch and vLLM builds"
    for k in ("nanoserve", "vllm", "nvidia_smi"):
        assert setup[k] == S()["setup"][k]
    census = FS()["gpu_census"]
    assert census["slowed_by"] == ["sw_power_cap"]
    assert census["runs"] == census["min_at_idle_clock"]
    assert census["runs"] == census["one_sample_not_slowed"]
    runs = list(fused_runs())
    assert len(runs) == census["runs"]
    assert all(r["errors"] == 0 for r in runs)
    assert all(r["completion_tokens"] == r["requests"] * max_tokens() for r in runs)
    for o in rs.ORDERS:
        name = f"headline_fused_{o}.result.json"
        assert j(f"results/repro_t4_fused/{name}")["env"]["NANOSERVE_FUSED_ATTN"] == "1"


def said(*phrases: str, doc: str | None = None) -> None:
    """Each sentence that states a checked fact, verbatim, so a change to its
    wording fails with the fact it carries (prose wraps at any space)."""
    text = " ".join((doc if doc is not None else REPORT.read_text()).split())
    for ph in phrases:
        assert ph in text, f"the report no longer says: {ph!r}"


def test_fused_attention_verdicts_the_prose_states():
    said(
        "1.110 and 1.109 times vLLM's tokens per second at 32, ranges apart in "
        "both orders",
        "At 8 it serves 1.002 and 1.007, ranges overlapping: level with vLLM, "
        "not ahead.",
        "That is still short of the roadmap's 1.15.",
        "The measured ratios are within 2% of those.",
    )
    for o in rs.ORDERS:
        assert FH(32, o)["apart"] and FH(32, o)["ratio"] > 1  # ahead at 32
        assert not FH(8, o)["apart"]  # level at 8
        assert FH(32, o)["ratio"] < 1.15  # short of the roadmap
        # "within 2%" of the cross-file estimate, at both concurrencies
        for c in (8, 32):
            assert abs(FH(c, o)["ratio"] / predicted(c, o) - 1) < 0.02


def test_latency_claims():
    said(
        "At 32 nanoserve's time to first token is the higher one, in both "
        "sessions and both orders.",
        "TTFT p50 at 32 is 209.9 and 211.9 ms for nanoserve against 153.5 and "
        "146.2 for vLLM, apart in both orders",
        "(218.4 and 231.0 against 148.1 and 151.1)",
        "TPOT p50 at 32 is 24.4 ms for nanoserve in both orders against 27.3 "
        "and 27.5 for vLLM, and 16.7 against 17.0 at 8, apart in every cell.",
        "nanoserve's TPOT p50 at 8 was the higher one (18.2 against 17.3)",
    )
    said(
        "1.001 and 1.006 at 8, ranges overlapping, so level there",
        "TPOT p50 at 32 is 24.4 ms against 27.3 and 27.4",
        "Time to first token at 32 is vLLM's, 210 and 212 ms for nanoserve "
        "against 153 and 146",
        "level with vLLM at concurrency 8",
        "The roadmap's 1.15 is still not met.",
        doc=(ROOT / "README.md").read_text(),
    )
    # the README's rounded TTFTs and the report's are the same order; the
    # README rounds vLLM's in its favour (down)
    assert [
        directed(FH(32, o)["vllm"]["ttft_p50_ms"]["mean"], "{:.0f}", "down")
        for o in rs.ORDERS
    ] == ["153", "146"]
    for o in rs.ORDERS:
        for x in (H(32, o), FH(32, o)):
            # TTFT at 32 is vLLM's, apart, in both sessions and orders
            assert x["latency_apart"]["ttft_p50_ms"]
            ns, vl = x["nanoserve_prefix"], x["vllm"]
            assert ns["ttft_p50_ms"]["min"] > vl["ttft_p50_ms"]["max"]
        # fused: nanoserve's TPOT is the lower one, apart, at 8 and 32
        for c in (8, 32):
            x = FH(c, o)
            assert x["latency_apart"]["tpot_p50_ms"]
            assert (
                x["nanoserve_prefix"]["tpot_p50_ms"]["max"]
                < x["vllm"]["tpot_p50_ms"]["min"]
            )
        # at 8 the fused session's TTFT ranges overlap
        assert not FH(8, o)["latency_apart"]["ttft_p50_ms"]
        # the first session at 8: nanoserve's TPOT the higher one
        assert (
            H(8, o)["nanoserve_prefix"]["tpot_p50_ms"]["min"]
            > H(8, o)["vllm"]["tpot_p50_ms"]["max"]
        )


def test_headline_text_never_exceeds_either_sides_ceiling():
    for x in [H(c, o) for c in (8, 32) for o in rs.ORDERS] + [
        FH(c, o) for c in (8, 32) for o in rs.ORDERS
    ]:
        pair = x["same_text"]["same"]
        assert pair <= x["vllm"]["self_text"]["same"]
        assert pair <= x["nanoserve_prefix"]["self_text"]["same"]
    said(
        "Same text on 20 of 32 prompts at 8 in both orders, and 17 and 14 at 32.",
        "at 32 it is 19 and 16, so 14 is two below vLLM's own ceiling.",
        "A text in common on 29 and 30 prompts at 8 and 31 and 32 at 32.",
    )
    # "14 is two below vLLM's own ceiling", and vLLM's is the lower ceiling
    for o in rs.ORDERS:
        x = FH(32, o)
        assert (
            x["vllm"]["self_text"]["same"] < x["nanoserve_prefix"]["self_text"]["same"]
        )
    assert [FH(32, o)["vllm"]["self_text"]["same"] for o in rs.ORDERS] == [19, 16]
    x = FH(32, "nanoserve_first")
    assert x["same_text"]["same"] == x["vllm"]["self_text"]["same"] - 2


def test_the_second_card_was_cooler_and_both_servers_faster():
    said(
        "no run went above 39.0 °C, against 47.5 °C in the first session.",
        "here against 1,075.3 and 1,076.5 there.",
    )
    first_max = max(g["temp_c_max"] for g in gpu_groups())
    assert fused_temp_max() < first_max
    for o in rs.ORDERS:
        for side in ("vllm", "nanoserve_prefix"):
            assert FH(32, o)[side]["mean"] > H(32, o)[side]["mean"]
