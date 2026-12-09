"""The Result section of docs/one_gpu_7b.md is checked against
results/one_gpu_7b/, the 7B run on one L4.

- summary.json is what bench.repro_summary builds from the committed run
  files, and the section's tables are render_md() of it, byte for byte;
- every number in the section's prose is computed below from the summary,
  the run files or the server logs; or quoted from the Prediction section
  (and found there); or a literal with its reason. A number the section
  gains without an entry fails, as does an entry it no longer uses;
- the Prediction section above it is the one committed before the run.
"""

from __future__ import annotations

import json
import re
import subprocess
from functools import cache
from pathlib import Path

import pytest

from bench import repro_summary as rs
from tests.test_readme_numbers import readme_numbers

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results" / "one_gpu_7b"
DOC = ROOT / "docs" / "one_gpu_7b.md"
BLOCK = "one-gpu-7b-tables"
RESULT = "\n## Result\n"
PREDICTED_AT = "7499ead23743"  # the commit the run measured
PARTS = ("short_fused", "headline_fused")
CS = ("8", "32")


@cache
def S() -> dict:
    return json.loads((RUN / "summary.json").read_text())


@cache
def j(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def X(part: str, c, o: str) -> dict:
    return S()[part][str(c)][o]


def cells():
    for p in PARTS:
        for c in CS:
            for o in rs.ORDERS:
                yield p, c, o, X(p, c, o)


def tpot(x: dict, side: str) -> float:
    return x[side]["tpot_p50_ms"]["mean"]


def share(x: dict, c, side: str = "vllm") -> float:
    """Tokens/s served as a share of concurrency / TPOT."""
    return x[side]["mean"] * tpot(x, side) / 1000 / int(c)


def gap(p: str, c, o: str) -> float:
    x = X(p, c, o)
    return tpot(x, "nanoserve_prefix") - tpot(x, "vllm")


def longer(c, o: str, side: str) -> float:
    """What the shared-prefix context adds to a side's step."""
    return tpot(X("headline_fused", c, o), side) - tpot(X("short_fused", c, o), side)


def ttft_x(p: str, o: str) -> float:
    x = X(p, 32, o)
    return (
        x["nanoserve_prefix"]["ttft_p50_ms"]["mean"] / x["vllm"]["ttft_p50_ms"]["mean"]
    )


def vllm_side(fn, c) -> list[float]:
    return [fn(X(p, c, o)["vllm"]) for p in PARTS for o in rs.ORDERS]


def gpus() -> list[dict]:
    return [
        x[side]["gpu"] for *_, x in cells() for side in ("vllm", "nanoserve_prefix")
    ]


def logs(server: str) -> list[str]:
    return [p.read_text() for p in sorted(RUN.glob(f"logs/*/{server}_c*.log"))]


def vllm_kv() -> list[tuple[int, float]]:
    """(tokens, GiB) of every vLLM start's KV cache, from its log."""
    out = []
    for t in logs("vllm"):
        (tok,) = re.findall(r"GPU KV cache size: ([\d,]+) tokens", t)
        (gib,) = re.findall(r"Extended KV cache to \d+ blocks \(([\d.]+) GiB\)", t)
        out.append((int(tok.replace(",", "")), float(gib)))
    return out


def pool(part: str, o: str, c) -> int:
    t = (RUN / f"logs/{part}_{o}/nanoserve_prefix_c{c}.log").read_text()
    (n,) = set(re.findall(r"(?m)^nanoserve_kv_blocks_total (\d+)$", t))
    return int(n)


def elapsed(name: str) -> float:
    return j(f"results/one_gpu_7b/{name}.result.json")["minutes"]


def session_minutes() -> list[float]:
    """Each compare session's own minutes: the parts ran in this order, and
    `minutes` is the time since the second invocation started."""
    order = ["cuda"] + [
        f"{p}_{o}" for p in ("headline_fused", "short_fused") for o in rs.ORDERS
    ]
    ts = [elapsed(n) for n in order]
    return [b - a for a, b in zip(ts, ts[1:])]


def t4(md: str, server: str, c: int) -> float:
    """TPOT p50 mean from a T4 session's table."""
    for line in (ROOT / f"results/{md}.md").read_text().splitlines():
        f = [x.strip() for x in line.split("|")]
        if len(f) > 6 and f[1] == str(c) and f[2].startswith(server):
            return float(f[6].split()[0])
    raise AssertionError(f"{md}: no {server} row at {c}")


def t4_gaps() -> list[float]:
    return [
        round(t4(md, "nanoserve", c) - t4(md, "vllm", c), 1)
        for md in ("gprefill_t4_short_on_vllm", "gprefill_t4_short_vllm_on")
        for c in (8, 32)
    ]


T4F = "results/repro_t4_fused/summary.json"
F0, F1, F2, F3, C0 = "{:.0f}", "{:.1f}", "{:.2f}", "{:.3f}", "{:,.0f}"
LO = lambda xs: min(xs)  # noqa: E731
HI = lambda xs: max(xs)  # noqa: E731
NS = "nanoserve_prefix"
O1, O2 = rs.ORDERS

NUMBERS: dict[str, list[tuple[str, str]]] = {
    "0": [("j('results/one_gpu_7b/done.result.json')['rc']['summary']", F0)],
    "34": [("S()['cuda']['tests']", F0)],
    "23,034": [("float(re.search(r'(\\d+) MiB', S()['setup']['nvidia_smi'])[1])", C0)],
    "72": [("float(re.search(r'([\\d.]+) W', S()['setup']['nvidia_smi'])[1])", F0)],
    "16": [("len(logs('vllm')) + len(logs('nanoserve_prefix'))", F0)],
    "0.970": [("X('short_fused',32,O1)['ratio']", F3)],
    "0.967": [("X('short_fused',32,O2)['ratio']", F3)],
    "0.921": [("X('headline_fused',32,O1)['ratio']", F3)],
    "0.922": [("X('headline_fused',32,O2)['ratio']", F3)],
    "0.981": [
        ("X('short_fused',8,O1)['ratio']", F3),
        ("LO(share(X(p,8,o),8) for p in PARTS for o in rs.ORDERS)", F3),
    ],
    "0.980": [("X('short_fused',8,O2)['ratio']", F3)],
    "0.965": [
        ("X('headline_fused',8,O1)['ratio']", F3),
        ("LO(share(X(p,32,o),32) for p in PARTS for o in rs.ORDERS)", F3),
    ],
    "0.966": [("X('headline_fused',8,O2)['ratio']", F3)],
    "0.912": [
        (
            "LO(X('headline_fused',32,o)[NS]['min'] / X('headline_fused',32,o)['vllm']['max'] for o in rs.ORDERS)",
            F3,
        )
    ],
    "0.984": [("HI(share(X(p,8,o),8) for p in PARTS for o in rs.ORDERS)", F3)],
    "0.972": [("HI(share(X(p,32,o),32) for p in PARTS for o in rs.ORDERS)", F3)],
    "3.28": [("LO(g for _, g in vllm_kv())", F2)],
    "3.72": [("HI(g for _, g in vllm_kv())", F2)],
    "61,440": [("LO(t for t, _ in vllm_kv())", C0)],
    "69,632": [("HI(t for t, _ in vllm_kv())", C0)],
    "576": [(f"pool('short_fused','{o}',32)", F0) for o in rs.ORDERS],
    "1,600": [(f"pool('headline_fused','{o}',32)", C0) for o in rs.ORDERS],
    "63.0": [("LO(vllm_side(lambda v: v['tpot_p50_ms']['mean'], 32))", F1)],
    "64.4": [("HI(vllm_side(lambda v: v['tpot_p50_ms']['mean'], 32))", F1)],
    "57.7": [("LO(vllm_side(lambda v: v['tpot_p50_ms']['mean'], 8))", F1)],
    "58.1": [("HI(vllm_side(lambda v: v['tpot_p50_ms']['mean'], 8))", F1)],
    "479.7": [("LO(vllm_side(lambda v: v['mean'], 32))", F1)],
    "493.8": [("HI(vllm_side(lambda v: v['mean'], 32))", F1)],
    "135.1": [("LO(vllm_side(lambda v: v['mean'], 8))", F1)],
    "136.5": [("HI(vllm_side(lambda v: v['mean'], 8))", F1)],
    # "up to 0.3 ms below the band": the band's floor, 58, less the lowest
    "0.3": [("58 - LO(vllm_side(lambda v: v['tpot_p50_ms']['mean'], 8))", F1)],
    # "2 points low", "3 points low": against the 0.95 point
    "2": [
        (f"100 * (X('short_fused',32,'{o}')['ratio'] - 0.95)", F0) for o in rs.ORDERS
    ],
    "3": [(f"100 * (X('short_fused',8,'{o}')['ratio'] - 0.95)", F0) for o in rs.ORDERS],
    "1.27": [("ttft_x('short_fused',O1)", F2)],
    "1.32": [
        ("ttft_x('short_fused',O2)", F2),
        ("HI(longer(8,o,NS) for o in rs.ORDERS)", F2),
    ],
    "1.58": [("ttft_x('headline_fused',O1)", F2)],
    "1.45": [("ttft_x('headline_fused',O2)", F2)],
    "8": [("sum(1 for _ in cells())", F0)],
    "5.7": [("S()['setup']['minutes']", F1)],
    "61.8": [("j('results/one_gpu_7b/done.result.json')['minutes']", F1)],
    "14.3": [("LO(session_minutes())", F1)],
    "17.1": [("HI(session_minutes())", F1)],
    "5.0": [("LO(gap('headline_fused',32,o) for o in rs.ORDERS)", F1)],
    "5.1": [("HI(gap('headline_fused',32,o) for o in rs.ORDERS)", F1)],
    "1.6": [
        ("LO(gap('short_fused',32,o) for o in rs.ORDERS)", F1),
        ("HI(t4_gaps())", F1),
    ],
    "1.7": [("HI(gap('short_fused',32,o) for o in rs.ORDERS)", F1)],
    "0.8": [("LO(gap('short_fused',8,o) for o in rs.ORDERS)", F1)],
    "0.9": [("HI(gap('short_fused',8,o) for o in rs.ORDERS)", F1)],
    "4.73": [(f"longer(32,'{o}',NS)", F2) for o in rs.ORDERS],
    "1.30": [("LO(longer(32,o,'vllm') for o in rs.ORDERS)", F2)],
    "1.36": [("HI(longer(32,o,'vllm') for o in rs.ORDERS)", F2)],
    "1.31": [("LO(longer(8,o,NS) for o in rs.ORDERS)", F2)],
    "0.30": [("LO(longer(8,o,'vllm') for o in rs.ORDERS)", F2)],
    "0.43": [("HI(longer(8,o,'vllm') for o in rs.ORDERS)", F2)],
    "24.4": [
        (f"j('{T4F}')['headline_fused']['32']['{o}'][NS]['tpot_p50_ms']['mean']", F1)
        for o in rs.ORDERS
    ],
    "27.3": [
        (
            f"j('{T4F}')['headline_fused']['32']['{O1}']['vllm']['tpot_p50_ms']['mean']",
            F1,
        )
    ],
    "27.5": [
        (
            f"j('{T4F}')['headline_fused']['32']['{O2}']['vllm']['tpot_p50_ms']['mean']",
            F1,
        )
    ],
    "1.4": [
        ("LO(t4_gaps())", F1),
        (
            "t4('gprefill_t4_short_on_vllm','nanoserve',32) - t4('gprefill_t4_short_on_vllm','vllm',32)",
            F1,
        ),
    ],
    "24.9": [("t4('gprefill_t4_short_on_vllm','nanoserve',32)", F1)],
    "23.5": [("t4('gprefill_t4_short_on_vllm','vllm',32)", F1)],
    "48": [("S()['gpu_census']['runs']", F0)],
    "69.6": [("LO(g['power_w_mean'] for g in gpus())", F1)],
    "71.0": [("HI(g['power_w_mean'] for g in gpus())", F1)],
    "1,314": [("LO(g['sm_mhz_mean'] for g in gpus())", C0)],
    "1,659": [("HI(g['sm_mhz_mean'] for g in gpus())", C0)],
    "20": [("S()['setup']['nproc']", F0)],
}

# numbers the Result section quotes from the setup and prediction above it
QUOTED = {
    "15.5", "16.5", "3", "4", "55,000", "75,000", "60", "68", "58", "64",
    "442", "507", "120", "135", "0.95", "0.88", "1.00", "1.03", "1.10",
    "0.94", "1.06", "1.2", "1.8", "75", "30", "150", "0.96", "0.98", "1.5",
    "1.6", "24", "300", "32", "8",
}  # fmt: skip

LITERALS = {
    "1": "a prediction's item number in the scoring table",
    "5": "a prediction's item number",
    "6": "a prediction's item number",
    "7": "a prediction's item number",
    "9": "a prediction's item number",
}


def prose() -> str:
    doc = DOC.read_text()
    res = doc[doc.index(RESULT) :]
    a, b = rs.markers(BLOCK)
    return re.sub(re.escape(a) + ".*?" + re.escape(b), " ", res, flags=re.S)


def prediction() -> str:
    doc = DOC.read_text()
    return doc[: doc.index(RESULT)]


def test_the_committed_summary_is_what_the_run_files_give():
    assert json.loads(json.dumps(rs.build(str(RUN)))) == S()
    # this run measured only the two fused comparisons
    assert S()["missing"] == [f"headline_{o} c{c}" for o in rs.ORDERS for c in (8, 32)]
    assert S()["ablate"] == {}


def test_the_tables_are_rendered_from_the_summary():
    doc = DOC.read_text()
    assert rs.fill(doc, S(), BLOCK) == doc


def test_every_prose_number_is_mapped_and_nothing_extra():
    found = readme_numbers(prose())
    mapped = set(NUMBERS) | QUOTED | set(LITERALS)
    assert found - mapped == set(), "unmapped numbers in the Result section"
    assert mapped - found == set(), "entries the Result section no longer uses"


@pytest.mark.parametrize("token", sorted(NUMBERS))
def test_prose_number_matches_its_source(token):
    for expr, fmt in NUMBERS[token]:
        got = fmt.format(eval(expr, globals()))  # noqa: S307 (this file's table)
        assert got == token, f"{token}: {expr} gives {got}"


def test_quoted_numbers_are_the_predictions_own():
    said = readme_numbers(prediction())
    assert QUOTED - said == set()


def test_the_prediction_is_the_one_committed_before_the_run():
    shallow = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    if shallow != "false":
        pytest.skip("needs the full history")
    before = subprocess.run(
        ["git", "show", f"{PREDICTED_AT}:docs/one_gpu_7b.md"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    assert S()["setup"]["sha"].startswith(PREDICTED_AT)
    assert DOC.read_text().startswith(before.rstrip("\n") + "\n")


def test_the_run_was_clean_on_one_card_at_one_commit():
    setup = S()["setup"]
    assert setup["dirty"] == "" and setup["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert setup["nvidia_smi"].startswith("NVIDIA L4,")
    assert S()["cuda"]["rc"] == 0 and S()["cuda"]["skipped"] == 0
    assert all(v == 0 for v in j("results/one_gpu_7b/done.result.json")["rc"].values())
    assert S()["gpu_census"]["slowed_by"] == ["sw_power_cap"]
    # "every one of the 48 runs ... was held at the card's power limit"
    assert all(g["runs_slowed"] == g["runs_sampled"] == 3 for g in gpus())
    for p in PARTS:
        for o in rs.ORDERS:
            r = j(f"results/one_gpu_7b/{p}_{o}.result.json")
            assert r["rc"] == 0 and r["engine"] == "paged_fused_graph_compiled"
            assert r["env"] == {
                "NANOSERVE_GRAPH_PREFILL": "1",
                "NANOSERVE_FUSED_ATTN": "1",
            }
            d = j(f"results/one_gpu_7b/{p}_{o}.json")
            assert d["environment"]["model"] == setup["model"]
            assert d["environment"]["git"] == setup["sha"][:7]
            for cell in d["cells"]:
                for run in cell["runs"]:
                    assert run["errors"] == 0
                    assert (
                        run["completion_tokens"]
                        == run["requests"] * d["args"]["max_tokens"]
                    )


def test_the_roadmap_row_is_met_on_both_workloads():
    # 90% of vLLM's tokens/s at concurrency 32, worst run against best
    for p in PARTS:
        for o in rs.ORDERS:
            x = X(p, 32, o)
            assert x[NS]["min"] / x["vllm"]["max"] > 0.90


def test_vllm_is_ahead_in_every_cell_with_ranges_apart():
    for *_, x in cells():
        assert x["apart"] and x["ratio"] < 1


def test_predictions_scored_as_the_section_says():
    # 2: met at 32, missed at 8 (TPOT under 58 on short prompts, tok/s over 135)
    assert all(60 <= t <= 68 for t in vllm_side(lambda v: v["tpot_p50_ms"]["mean"], 32))
    assert all(442 <= t <= 507 for t in vllm_side(lambda v: v["mean"], 32))
    assert all(v > 135 for v in vllm_side(lambda v: v["mean"], 8))
    assert all(tpot(X("short_fused", 8, o), "vllm") < 58 for o in rs.ORDERS)
    # 3, 4, 6 within their intervals; 5 below its interval
    for o in rs.ORDERS:
        assert 0.88 <= X("short_fused", 32, o)["ratio"] <= 1.00
        assert 0.88 <= X("short_fused", 8, o)["ratio"] <= 1.00
        assert X("headline_fused", 32, o)["ratio"] < 0.95
        assert 0.94 <= X("headline_fused", 8, o)["ratio"] <= 1.06
    # 7: TTFT at 32 within 1.2 to 1.8 times vLLM's, ranges apart
    for p in PARTS:
        for o in rs.ORDERS:
            assert 1.2 <= ttft_x(p, o) <= 1.8
            assert X(p, 32, o)["latency_apart"]["ttft_p50_ms"]
    # 8: the pair never agrees more often than either side with itself
    for *_, x in cells():
        pair = x["same_text"]["same"]
        assert pair <= x["vllm"]["self_text"]["same"]
        assert pair <= x[NS]["self_text"]["same"]
    # 9: each compare session under its 30-minute cap
    assert all(m < 30 for m in session_minutes())


def test_counted_claims_state_their_counts():
    # a count whose token also means something else in the section is
    # checked in its sentence, so "all 8 cells" cannot drift to another number
    text = " ".join(prose().split())
    runs = S()["gpu_census"]["runs"]
    servers = len(logs("vllm")) + len(logs("nanoserve_prefix"))
    for phrase in (
        f"Holds in all {sum(1 for _ in cells())} cells",
        f"Every one of the {runs} runs",
        f"all {servers} server logs",
        f"All {servers} server starts",
        f"ran {S()['cuda']['tests']} tests with none skipped",
        # the T4 gap the prediction misstated, in its sentence
        "nanoserve's {:.1f} ms was {:.1f} above vLLM's {:.1f}".format(
            t4("gprefill_t4_short_on_vllm", "nanoserve", 32),
            t4("gprefill_t4_short_on_vllm", "nanoserve", 32)
            - t4("gprefill_t4_short_on_vllm", "vllm", 32),
            t4("gprefill_t4_short_on_vllm", "vllm", 32),
        ),
    ):
        assert phrase in text, phrase


def score_table() -> dict[int, list[str]]:
    """The "Scored against the prediction" table: item number -> cells."""
    rows = {}
    for line in prose().splitlines():
        f = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(f) == 4 and f[0].isdigit():
            rows[int(f[0])] = f
    return rows


def expected_verdicts() -> dict[int, str]:
    """Each row's verdict, as the data gives it: how the cell must begin."""

    def band(lo, hi, xs):
        return all(lo <= x <= hi for x in xs)

    def within(p, c, lo, hi):
        rs_ = [X(p, c, o)["ratio"] for o in rs.ORDERS]
        return "Within the interval" if band(lo, hi, rs_) else "**Missed**"

    tp = lambda c: vllm_side(lambda v: v["tpot_p50_ms"]["mean"], c)  # noqa: E731
    tk = lambda c: vllm_side(lambda v: v["mean"], c)  # noqa: E731
    ok32 = band(60, 68, tp(32)) and band(442, 507, tk(32))
    ok8 = band(58, 64, tp(8)) and band(120, 135, tk(8))
    fit = all(v == 0 for v in j("results/one_gpu_7b/done.result.json")["rc"].values())
    ttft = all(
        1.2 <= ttft_x(p, o) <= 1.8 and X(p, 32, o)["latency_apart"]["ttft_p50_ms"]
        for p in PARTS
        for o in rs.ORDERS
    )
    text = all(
        x["same_text"]["same"] <= min(x[s]["self_text"]["same"] for s in ("vllm", NS))
        for *_, x in cells()
    )
    timed = all(m < 30 for m in session_minutes())
    met = lambda ok: "Met" if ok else "**Missed**"  # noqa: E731
    return {
        1: "Fit met" if fit else "**Missed**",
        2: ("Met at 32" if ok32 else "**Missed at 32**")
        + ". "
        + ("Met at 8" if ok8 else "**Missed at 8**"),
        3: within("short_fused", 32, 0.88, 1.00),
        4: within("short_fused", 8, 0.88, 1.00),
        5: within("headline_fused", 32, 0.95, 1.10),
        6: within("headline_fused", 8, 0.94, 1.06),
        7: met(ttft),
        8: met(text),
        9: met(timed),
    }


def test_every_verdict_in_the_score_table_is_the_datas():
    rows = score_table()
    want = expected_verdicts()
    assert sorted(rows) == sorted(want) == list(range(1, 10))
    for n, verdict in want.items():
        got = rows[n][3]
        assert got.startswith(verdict), (
            f"prediction {n}: {got!r}, data says {verdict!r}"
        )
        # a verdict says met or within only when it does not also say missed
        if not verdict.startswith("**"):
            assert "Missed" not in got or n == 2, (n, got)
    # 6 is within its interval but behind, which the row must say
    assert all(X("headline_fused", 8, o)["ratio"] < 1 for o in rs.ORDERS)
    assert "a deficit" in rows[6][3]


def test_the_cuda_part_ran_the_7b_shape_and_skipped_nothing():
    xml = (RUN / "cuda_tests.xml").read_text()
    (suite,) = re.findall(r"<testsuite [^>]*>", xml)
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', suite))
    assert int(attrs["tests"]) == S()["cuda"]["tests"]
    assert attrs["skipped"] == attrs["failures"] == attrs["errors"] == "0"
    assert len(re.findall(r"<testcase ", xml)) == S()["cuda"]["tests"]
    assert "<skipped" not in xml and "<failure" not in xml
    # 28 query heads over 4 KV heads, head dim 128: the 7B's attention
    assert "B3H28kv4D128" in xml
