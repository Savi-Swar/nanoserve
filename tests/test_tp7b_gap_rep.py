"""The replication of the 7B two-GPU gap session (docs/tp7b_gap.md, "The
replication"), its frozen scorer, its kernel script, and the clocks section
written before it, checked against the committed sessions."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import re
import statistics

import pytest

from bench import tp7b_gap_rep_summary as r
from bench import tp7b_gap_summary as g
from bench import tp7b_vllm_summary as v
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "tp7b_gap.md").read_text()
GAP = ROOT / "results" / "tp7b_gap" / "session"
PR108 = ROOT / "results" / "tp7b_vllm" / "session"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _script("kaggle_tp7b_gap_rep")
ks = _script("kaggle_tp7b_gap")


def _primary(k):
    return json.loads((GAP / f"{k}.json").read_text())


def _log(k):
    return (GAP / "logs" / k / g.NV_LOG).read_text()


ON = {"vocab_head_on": "True"}


def _inputs():
    rounds = {k: _primary(k) for k in r.ROUNDS}
    return rounds, {k: _log(k) for k in r.ROUNDS}


# --- the scorer -------------------------------------------------------------


def test_the_primary_rounds_one_and_two_would_replicate():
    rounds, logs = _inputs()
    res = r.score(rounds, logs, ON)
    assert res["called"] and res["verdict"] == "replicates"
    prim = json.loads((ROOT / "results" / "tp7b_gap" / "summary.json").read_text())
    for k in r.ROUNDS:
        assert res["ratios"][k] == pytest.approx(prim["ratios"][k])
    # this host's clock ratio puts both rounds in the far band
    assert all(c["ratio"] < r.FAR_CLOCKS for c in res["clocks"].values())
    assert res["clock_bands"] == {k: r.BAND_FAR for k in r.ROUNDS}
    assert res["items_hit"] == 5


def test_rounds_run_one_in_each_order():
    assert r.ROUNDS == {"round_1": "nanoserve_first", "round_2": "vllm_first"}
    assert rs.ROUNDS == {"round_1": f"{rs.NV} {rs.VL}", "round_2": f"{rs.VL} {rs.NV}"}
    assert (rs.NV, rs.VL) == (ks.NV, ks.VL)


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda rd, lg, s: rd.pop("round_2"), "valid rounds"),
        (lambda rd, lg, s: lg.pop("round_1"), "split head served"),
        (lambda rd, lg, s: s.update(vocab_head_on="False"), "setup head on False"),
        (lambda rd, lg, s: rd["round_1"].update(complete=False), "valid rounds"),
    ],
)
def test_not_called(change, why):
    rounds, logs = _inputs()
    setup = dict(ON)
    change(rounds, logs, setup)
    res = r.score(rounds, logs, setup)
    assert not res["called"] and res["verdict"] == "not called" and why in res["why"]


def _scale_vllm(d, f):
    d = copy.deepcopy(d)
    for c in d["cells"]:
        if v.arm(c["server"]) == v.VL:
            for run in c["runs"]:
                run["tokens_per_s"] *= f
    return d


def test_a_round_below_target_does_not_replicate():
    rounds, logs = _inputs()
    rounds["round_2"] = _scale_vllm(rounds["round_2"], 1.08)
    res = r.score(rounds, logs, ON)
    assert res["called"] and res["ratios"]["round_2"] < r.TARGET
    assert res["verdict"] == "does not replicate" and not res["items"]["1_replicates"]


def test_a_failed_gate_does_not_replicate():
    rounds, logs = _inputs()
    d = copy.deepcopy(rounds["round_1"])
    for c in d["cells"]:
        if v.arm(c["server"]) == v.VL:
            for smp in c["runs"][0]["samples"]:
                if smp.get("text") is not None:
                    smp["text"] = "zz" + smp["text"]
    rounds["round_1"] = d
    res = r.score(rounds, logs, ON)
    assert (
        res["called"] and not res["gate_ok"] and res["verdict"] == "does not replicate"
    )


@pytest.mark.parametrize(
    "ratio, band",
    [(0.95, r.BAND_CLOSE), (0.90, r.BAND_CLOSE), (0.899, r.BAND_MID), (0.751, r.BAND_MID),
     (0.75, r.BAND_FAR), (0.65, r.BAND_FAR)],
)  # fmt: skip
def test_clock_band_edges(ratio, band):
    assert r.clock_band(ratio) == band


def test_item_4_reads_each_rounds_own_band():
    rounds, logs = _inputs()
    # vLLM 3% faster in round 1: R near 0.92, outside the far band this host
    # gives, so item 4 misses while item 2 holds
    rounds["round_1"] = _scale_vllm(rounds["round_1"], 1.03)
    res = r.score(rounds, logs, ON)
    assert (
        res["items"]["2_each_ratio_in_band"]
        and not res["items"]["4_ratio_in_its_clock_band"]
    )


CSV = """2026/12/24 10:00:00.100, 0, 1590, 5000, 30.5, 60, 0x0000000000000000, P0
2026/12/24 10:00:00.100, 1, 1590, 5000, 29.0, 58, 0x0000000000000001, P0
2026/12/24 10:00:01.100, 0, 900, 5000, 69.9, 80, 0x0000000000000004, P0
2026/12/24 10:00:01.100, 1, 1100, 5000, 66.0, 77, 0x0000000000000024, P0
2026/12/24 10:00:02.100, 0, 700, 5000, 70.1, 82, 0x0000000000000004, P0
2026/12/24 10:00:02.100, 1, [N/A], 5000, 66.0, 77, 0x0000000000000004, P0
not, a, row
2026/12/24 10:00:03.100, 0, 1500, 5000, 20.0, 70, 0x0000000000000001, P8
"""


def test_gpu_csv_and_window():
    rows = r.read_gpu_csv(CSV)
    assert len(rows) == 6  # the [N/A] clock row and the junk row are skipped
    w = r.gpu_window(rows, "2026/12/24 10:00:01.000", "2026/12/24 10:00:02.500")
    assert set(w) == {"0", "1"}
    assert w["0"]["n"] == 2 and w["0"]["sm_mhz_mean"] == 800
    assert w["0"]["power_w_max"] == 70.1 and w["0"]["temp_c_max"] == 82
    assert w["0"]["throttle_seen"] == ["sw_power_cap"] and w["0"]["throttle_share"] == 1
    assert w["1"]["n"] == 1 and w["1"]["throttle_seen"] == [
        "sw_power_cap",
        "sw_thermal",
    ]
    whole = r.gpu_window(rows, "2026/12/24 09:00:00.000", "2026/12/24 11:00:00.000")
    assert whole["0"]["throttle_share"] == 0.5  # idle-only samples do not count
    assert whole["0"]["throttle_seen"] == ["sw_power_cap"]  # gpu_idle is not a throttle
    assert r.gpu_window(rows, None, "x") == {}


def test_load_dir_reads_what_the_script_writes(tmp_path):
    for k in r.ROUNDS:
        (tmp_path / f"{k}.json").write_text(json.dumps(_primary(k)))
        (tmp_path / "logs" / k).mkdir(parents=True)
        (tmp_path / "logs" / k / g.NV_LOG).write_text(_log(k))
        (tmp_path / f"{k}.result.json").write_text(
            json.dumps(
                {
                    "smi_start": "2026/12/24 10:00:01.000",
                    "smi_end": "2026/12/24 10:00:02.500",
                }
            )
        )
    (tmp_path / "setup.result.json").write_text(json.dumps(ON))
    (tmp_path / "tests.result.json").write_text(json.dumps({"ok": True}))
    (tmp_path / "gpu.csv").write_text(CSV)
    res = r.score(*r.load_dir(str(tmp_path)))
    assert res["verdict"] == "replicates" and res["tests_ok"] is True
    assert res["clocks"]["round_1"]["both_gpus"]["0"]["sm_mhz_mean"] == 800
    assert r.main([str(tmp_path), "--out", str(tmp_path / "s.json")]) == 0
    assert json.loads((tmp_path / "s.json").read_text())["verdict"] == "replicates"


# --- the script -------------------------------------------------------------


def test_the_script_logs_what_the_scorer_reads():
    src = (ROOT / "scripts" / "kaggle_tp7b_gap_rep.py").read_text()
    fields = re.search(r"--query-gpu=([a-z_.,]+)", rs.SMI.replace('" "', "")).group(1)
    assert fields.split(",") == [
        "timestamp", "index", "clocks.sm", "clocks.mem", "power.draw",
        "temperature.gpu", "clocks_throttle_reasons.active", "pstate",
    ]  # fmt: skip
    assert "noheader,nounits" in rs.SMI and "-lms 1000" in rs.SMI
    assert 'f"{OUT}/gpu.csv"' in src
    assert '"smi_start": smi_start' in src and '"smi_end": smi_end' in src
    assert re.fullmatch(r"\d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d{3}", rs.smi_now())
    assert "smi.terminate()" in src and "step_part" not in src


def test_the_script_runs_the_primary_sessions_code_and_caps():
    assert rs.SESSION_S == 2880 and rs.SESSION_S / 3600 == 0.8
    assert rs.CAPS_S == {"tests": 480, "round_1": 1080, "round_2": 1080}
    assert {k: ks.CAPS_S[k] for k in rs.CAPS_S} == rs.CAPS_S
    assert rs.TESTS == ks.TESTS and rs.SHA == ks.SHA == "__SHA__"
    assert rs.VLLM_VERSION == ks.VLLM_VERSION and rs.REVISION == ks.REVISION
    assert rs.BUNDLE != ks.BUNDLE


# --- the doc ----------------------------------------------------------------


def _sec(title, end=None):
    i = DOC.index(title)
    j = DOC.index(end, i) if end else len(DOC)
    return DOC[i:j]


def test_the_preregistration_states_the_scorers_bands():
    pre = _sec("## The replication (pre-registered 2026-12-23, secondary)")
    assert "| 2 | each R_k | 0.88 to 0.97 |" in pre and r.RATIO_BAND == (0.88, 0.97)
    assert (
        "| 4 | each R_k, by that round's clock ratio | 0.89 to 0.93 if the clock ratio is "
        "at least 0.90; 0.93 to 0.97 if at most 0.75; 0.89 to 0.97 between |"
    ) in pre
    assert (r.CLOSE_CLOCKS, r.FAR_CLOCKS) == (0.90, 0.75)
    assert (r.BAND_CLOSE, r.BAND_FAR, r.BAND_MID) == (
        (0.89, 0.93),
        (0.93, 0.97),
        (0.89, 0.97),
    )
    assert "both R_k are at least 0.90" in pre and r.TARGET == 0.90
    assert "`SESSION_S` is 0.8 session hours" in pre
    m = json.loads((GAP / "round_2.result.json").read_text())["minutes"]
    assert f"took {m} minutes" in pre
    assert "about 2,950 s, 0.82 session hours" in pre and round(2950 / 3600, 2) == 0.82
    assert "at most about 1.76 of its 2.0" in pre and round(0.94 + 0.82, 2) == 1.76


def _per_run(sess):
    out = []
    for k in g.ROUNDS:
        for c in json.loads((sess / f"{k}.json").read_text())["cells"]:
            for run in c["runs"]:
                out.append(run["gpu_during"])
    return out


def _ratios(sess):
    return [
        r.cell_clock(d, v.VL) / r.cell_clock(d, v.NV)
        for d in (json.loads((sess / f"{k}.json").read_text()) for k in g.ROUNDS)
    ]


def test_the_clocks_section_matches_the_sessions():
    c = _sec("## The clocks (2026-12-23", "## The replication")
    new, old = _per_run(GAP), _per_run(PR108)
    for runs in (new, old):
        assert all(x["throttle_seen"] == ["sw_power_cap"] for x in runs)
    others = ROOT / "results"
    for f in ("tp7b_vllm/rehearsal/round_a.json", "tp7b_vllm/rehearsal/round_b.json",
              "tp7b_gap/profile/loopprof_compare.json"):  # fmt: skip
        d = json.loads((others / f).read_text())
        seen = [
            run["gpu_during"]["throttle_seen"]
            for cc in d["cells"]
            for run in cc["runs"]
        ]
        assert seen and all(s == ["sw_power_cap"] for s in seen)

    def pw(xs):
        return min(x["power_w_mean"] for x in xs), max(x["power_w_mean"] for x in xs)

    def tc(xs):
        return min(x["temp_c_max"] for x in xs), max(x["temp_c_max"] for x in xs)

    assert (
        "{:.1f} to {:.1f} W here and {:.1f} to {:.1f} W".format(*pw(new), *pw(old)) in c
    )
    assert (
        "{:.0f} to {:.0f} °C here and {:.0f} to\n  {:.0f} °C".format(*tc(new), *tc(old))
        in c
    )
    ro, rn = _ratios(PR108), _ratios(GAP)
    assert (
        f"{min(ro):.2f}\n  to {max(ro):.2f} in PR 108's session and {min(rn):.2f} to {max(rn):.2f} here"
        in c
    )
    assert (
        f"({max(x['temp_c_max'] for x in new):.0f} against {max(x['temp_c_max'] for x in old):.0f} °C)"
        in c
    )
    for sess, label in ((PR108, "1,138"), (GAP, "653")):
        vl = [
            x
            for k in g.ROUNDS
            for x in [r.cell_clock(json.loads((sess / f"{k}.json").read_text()), v.VL)]
        ]
        assert f"{statistics.fmean(vl):,.0f}" == label and label in c
    s = json.loads((ROOT / "results" / "tp7b_gap" / "summary.json").read_text())
    x = s["gemm_saved_ms"] - s["steps"]["step_on"]["allgather_ms"]
    assert f"X is {x:.1f} ms" in c and f"({s['gemm_saved_ms']:.2f} ms)" in c
    assert f"the gather ({s['steps']['step_on']['allgather_ms']:.2f} ms)" in c
    se = s["step_saved_each_ms"]
    assert f"{se[0]:.2f} and {se[1]:.2f} ms against the two replicated runs" in c


# --- the fixes after Verifier 2's review of 4211468 --------------------------


@pytest.mark.parametrize(
    "size, digest",
    [
        (21160, "cc96d3fddef1daf65778ea8fd34c24607329a7438374339e9c4cf2195f2afd63"),
        (26760, "029b247bd348af201e08f9e93b78132f40a19df56240b29adba9cad06d90c320"),
    ],
    ids=["f387567", "4211468"],
)
def test_each_pushed_doc_is_a_byte_prefix(size, digest):
    import hashlib

    raw = (ROOT / "docs" / "tp7b_gap.md").read_bytes()
    assert hashlib.sha256(raw[:size]).hexdigest() == digest


def test_a_ratio_outside_item_2s_band_misses_item_2_only():
    rounds, logs = _inputs()
    # vLLM 5% slower: R near 1.0, above 0.97; it still replicates
    for k in r.ROUNDS:
        rounds[k] = _scale_vllm(rounds[k], 0.95)
    res = r.score(rounds, logs, ON)
    assert res["verdict"] == "replicates"
    assert all(x > r.RATIO_BAND[1] for x in res["ratios"].values())
    assert not res["items"]["2_each_ratio_in_band"]
    rounds, logs = _inputs()
    rounds["round_1"] = _scale_vllm(rounds["round_1"], 0.95)  # one round out
    assert not r.score(rounds, logs, ON)["items"]["2_each_ratio_in_band"]


def test_missing_clock_samples_make_item_4_false():
    rounds, logs = _inputs()
    d = copy.deepcopy(rounds["round_2"])
    for c in d["cells"]:
        if v.arm(c["server"]) == v.VL:
            for run in c["runs"]:
                run.pop("gpu_during")
    rounds["round_2"] = d
    res = r.score(rounds, logs, ON)
    assert res["verdict"] == "replicates" and res["clocks"]["round_2"]["ratio"] is None
    assert res["clock_bands"]["round_2"] is None
    assert not res["items"]["4_ratio_in_its_clock_band"]


def test_the_sampler_covers_both_gpus_from_before_the_rounds():
    src = (ROOT / "scripts" / "kaggle_tp7b_gap_rep.py").read_text()
    assert " -i " not in rs.SMI and "--id" not in rs.SMI  # every GPU
    assert rs.SMI_CMD[:2] == ["stdbuf", "-oL"] and rs.SMI_CMD[2:] == rs.SMI.split()
    main = src[src.index("def main() -> int:") :]
    assert main.index('emit(\n        "tests"') < main.index("smi = subprocess.Popen(")
    assert main.index("smi = subprocess.Popen(") < main.index("round_part(name")
    assert "smi.wait(timeout=10)" in main
    rp = src[src.index("def round_part(") : src.index("def main() -> int:")]
    assert (
        rp.index("smi_start = smi_now()")
        < rp.index("bench.compare")
        < rp.index("smi_end = smi_now()")
        < rp.index("clear_gpus()")
    )


def test_setup_is_clipped_and_a_backstop_ends_the_session(monkeypatch):
    src = (ROOT / "scripts" / "kaggle_tp7b_gap_rep.py").read_text()
    assert (rs.SETUP_S, rs.HARD_S) == (2700, rs.SESSION_S + 60)
    setup = src[src.index("def main() -> int:") : src.index('emit(\n        "setup"')]
    # every setup step's timeout goes through left()
    calls = re.findall(r"sh\((?:[^()]|\([^()]*\))*\)", setup, re.S)
    assert len(calls) == 8 and all("left(" in c for c in calls), calls
    assert "dl.communicate(timeout=left(1200))" in setup
    assert "stop.daemon = True" in setup and "hard_stop" in setup
    # armed before setup's first command
    assert setup.index("stop.start()") < setup.index("sh(")
    monkeypatch.setattr(rs, "T0", rs.time.time() - 2600)
    assert rs.left(1200) == pytest.approx(100, abs=2)
    assert rs.left(60) == 60
    monkeypatch.setattr(rs, "T0", rs.time.time() - 9999)
    assert rs.left(1200) == 1.0
    assert rs.left(1200, rs.SESSION_S) == 1.0
    calls_made = []
    monkeypatch.setattr(rs, "bundle", lambda tmp=".tmp": calls_made.append(tmp))

    def fake_exit(code):
        calls_made.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(rs.os, "_exit", fake_exit)
    with pytest.raises(SystemExit):
        rs.hard_stop()
    assert calls_made == [".hard", 3]


def test_out_gives_up_after_its_timeout():
    # prints only after the timeout: without it, out() returns "late"
    assert rs.out("sleep 2; echo late", cwd="/", timeout=0.2) == ""
    assert rs.out("echo hi", cwd="/") == "hi"


def _corr():
    return _sec("## Corrections before the replication (2026-12-23)")


def test_the_corrections_quote_the_sessions():
    c = _corr()
    acc = {}
    for sess, tag in ((PR108, "old"), (GAP, "new")):
        for k in g.ROUNDS:
            for cell in json.loads((sess / f"{k}.json").read_text())["cells"]:
                a = "nv" if cell["server"].startswith("nanoserve/") else "vl"
                for run in cell["runs"]:
                    acc.setdefault((tag, a), []).append(run["gpu_during"])
    p = {
        key: statistics.fmean(x["power_w_mean"] for x in xs) for key, xs in acc.items()
    }
    f = {key: statistics.fmean(x["sm_mhz_mean"] for x in xs) for key, xs in acc.items()}
    assert round(p["new", "nv"], 1) == round(p["new", "vl"], 1) == 64.6
    assert "64.6 W\n  each, with vLLM at 653 MHz and nanoserve at 991" in c
    assert f"{f['new', 'vl']:.0f}" == "653" and f"{f['new', 'nv']:.0f}" == "991"
    assert (
        f"nanoserve drew {p['old', 'nv']:.1f} W at {f['old', 'nv']:,.0f} MHz and vLLM\n  {p['old', 'vl']:.1f} W at {f['old', 'vl']:,.0f}"
        in c
    )
    assert f"not {p['old', 'nv'] - p['old', 'vl']:.1f} W less" in c
    # the model: equal power here forces a_vl/a_nv = (991/653)^p, and then
    # PR 108's nanoserve-minus-vLLM power would need a negative a_nv
    for pw in (0.5, 1, 2, 3):
        k = (f["new", "nv"] / f["new", "vl"]) ** pw
        bracket = f["old", "nv"] ** pw - k * f["old", "vl"] ** pw
        assert bracket < 0 < p["old", "nv"] - p["old", "vl"]
    s = json.loads((ROOT / "results" / "tp7b_gap" / "summary.json").read_text())
    gather = s["steps"]["step_on"]["allgather_ms"]
    each = [x - gather for x in s["gemm_saved_each_ms"]]
    st = s["steps"]
    drift = (
        st["step_off_1"]["clean_step_median_ms"]
        - st["step_off_2"]["clean_step_median_ms"]
    )
    se = s["step_saved_each_ms"]
    assert (
        f"saved {se[0]:.2f} ms against the first\n  replicated run and {se[1]:.2f} ms"
        in c
    )
    assert f"differ by {drift:.2f} ms" in c
    assert (
        f"{s['gemm_saved_ms']:.2f} ms of GEMM less\n  the {gather:.2f} ms gather" in c
    )
    assert f"it is {each[0]:.2f} and\n  {each[1]:.2f} ms, so about 1.4 to 2.2" in c
    assert round(min(each), 1) == 1.4 and round(max(each), 1) == 2.2
    assert f"gap ({s['tpot_gap_ms']:.2f} ms)" in c
    assert (
        f"**Item 8 missed** on the gather: {gather:.2f} ms, above the 0.2 to 1.2 ms band"
        in c
    )
    assert not s["items"]["8_gemm_saved_and_gather_in_band"]
    assert (
        g.GATHER_BAND_MS == (0.2, 1.2)
        and g.GEMM_SAVED_BAND_MS[0] <= s["gemm_saved_ms"] <= g.GEMM_SAVED_BAND_MS[1]
    )


def test_the_corrections_state_the_new_bounds():
    c = _corr()
    assert "`SETUP_S`,\n  0.75 h" in c and rs.SETUP_S / 3600 == 0.75
    assert f"`HARD_S` ({rs.HARD_S:,} s)" in c and "`SESSION_S` plus 60 s" in c
    k1 = (GAP / "kernel.log").read_text()
    kp = (ROOT / "results" / "tp7b_gap" / "profile" / "kernel.log").read_text()
    gaps = []
    for k in (kp, k1):
        stamps = [float(x) for x in re.findall(r'"time":([0-9.]+)', k)]
        done = float(re.search(r'"time":([0-9.]+),"data":"ALL DONE', k).group(1))
        gaps.append(stamps[-1] - done)
    assert (
        all(6 <= x <= 7.5 for x in gaps)
        and "(6 to 7 s in this row's two\nsessions)" in c
    )
    assert "about 2,960 s, 0.82 session hours" in c and round(2960 / 3600, 2) == 0.82
    assert "at\nmost about 1.76 of its 2.0" in c
    assert "about 4,240 s\n(1.18 h)" in c and round(4240 / 3600, 2) == 1.18
    assert "about 2.12 of its 2.0" in c and round(0.94 + 1.18, 2) == 2.12


def test_the_band_sources_are_the_sessions():
    pre = _sec("## The replication (pre-registered", "## Corrections before")
    old = json.loads((ROOT / "results" / "tp7b_vllm" / "summary.json").read_text())
    new = json.loads((ROOT / "results" / "tp7b_gap" / "summary.json").read_text())
    rs_old = [x["ratio"] for x in old["rounds"].values()]
    half = (max(rs_old) - min(rs_old)) / 2
    assert f"its median of {old['ratio_median']:.3f} before the" in pre
    assert f"(±{half:.3f})" in pre
    prof = json.loads(
        (ROOT / "results" / "tp7b_gap" / "profile" / "tp_stepprof.json").read_text()
    )
    step = prof["summary"]["0"]["clean_step_ms"]["median"]
    assert f"1.8 ms of a {step:.0f} ms step (about {100 * 1.8 / step:.0f}%)" in pre
    assert f"to about\n  {old['ratio_median'] * (1 + 1.8 / step):.2f}" in pre
    assert (
        f"primary\n  session's {new['ratio_min']:.3f} to {new['ratio_max']:.3f}" in pre
    )
    rn, ro = _ratios(GAP), _ratios(PR108)
    assert f"(clock ratio {min(rn):.2f} to {max(rn):.2f})" in pre
    assert f"PR 108's** ({min(ro):.2f} to {max(ro):.2f})" in pre


def test_the_clocks_section_pins_nanoserves_clocks():
    c = _sec("## The clocks (2026-12-23", "## The replication")
    for sess, label in ((PR108, "1,209"), (GAP, "991")):
        nv = [
            r.cell_clock(json.loads((sess / f"{k}.json").read_text()), v.NV)
            for k in g.ROUNDS
        ]
        assert f"{statistics.fmean(nv):,.0f}" == label
    assert "nanoserve at 1,209 and 991" in c


def test_item_5_needs_both_rounds():
    rounds, logs = _inputs()
    d = copy.deepcopy(rounds["round_2"])
    for c in d["cells"]:
        if v.arm(c["server"]) == v.VL:
            for run in c["runs"]:
                run["tpot_p50_ms"] *= 1.2  # vLLM slower per token in round 2
    rounds["round_2"] = d
    res = r.score(rounds, logs, ON)
    assert res["tpot_gaps_ms"]["round_1"] > 0 > res["tpot_gaps_ms"]["round_2"]
    assert not res["items"]["5_nanoserve_tpot_above_vllm_both_rounds"]


# --- the replication's outcome -----------------------------------------------

REP = ROOT / "results" / "tp7b_gap" / "replication"
CLEARED = "a00fe9c94769bb0ccea22021e4ea2db36b9f1483"


def test_the_replications_scorer_script_and_doc_are_the_cleared_bytes():
    import hashlib

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    assert sha((ROOT / "bench" / "tp7b_gap_rep_summary.py").read_bytes()) == (
        "4c532c205736e6ef9b78f2c7288c8eef5395d560677109b7fbdb32a0360d583e"
    )
    assert sha((ROOT / "scripts" / "kaggle_tp7b_gap_rep.py").read_bytes()) == (
        "4f00cad6d9d84c5e07602c90a3f57f2041454c5b2290a92cbfaa0c819eee75a8"
    )
    raw = (ROOT / "docs" / "tp7b_gap.md").read_bytes()
    assert sha(raw[:30518]) == (
        "67b0b79556b6802e6c7c7b4fd5599acd599363a4af8408b2d5bf7285f0a2b5be"
    )


def _rep_summary():
    return json.loads(
        (ROOT / "results" / "tp7b_gap" / "replication_summary.json").read_text()
    )


def test_the_committed_summary_is_the_scorers_output_on_the_session():
    got = r.score(*r.load_dir(str(REP)))
    assert json.loads(json.dumps(got, sort_keys=True)) == _rep_summary()


def test_the_replication_ran_the_cleared_commit_to_the_end():
    s = json.loads((REP / "setup.result.json").read_text())
    assert s["sha"] == s["sha_pinned"] == CLEARED and s["dirty"] == ""
    assert s["vllm"] == "0.34.0" and s["gpus"] == "2" and s["vocab_head_on"] == "True"
    assert not any(v for k, v in s.items() if k.startswith("rc_"))
    t = json.loads((REP / "tests.result.json").read_text())
    assert t["ok"] and t["last"].startswith("52 passed")
    for k in r.ROUNDS:
        d = json.loads((REP / f"{k}.result.json").read_text())
        assert d["rc"] == 0 and d["complete"] and d["gpu_left_after"] == ""
    k = (REP / "kernel.log").read_text()
    assert "HARD STOP" not in k and "ALL DONE" in k


def _rep_out():
    return DOC[DOC.index("## The replication's outcome (2026-12-23, secondary)") :]


def test_the_replications_outcome_as_scored():
    s, out = _rep_summary(), _rep_out()
    assert s["called"] and s["verdict"] == "does not replicate" and s["items_hit"] == 2
    assert [k for k, v in s["items"].items() if v] == [
        "3_gate_passes_both_rounds",
        "5_nanoserve_tpot_above_vllm_both_rounds",
    ]
    r1, r2 = s["ratios"]["round_1"], s["ratios"]["round_2"]
    assert max(r1, r2) < r.TARGET
    assert (
        f"R_k is {r1:.3f} with nanoserve first and {r2:.3f} with vLLM\n  first" in out
    )
    i1, i2 = (s["rounds"][k]["gate"]["identical"] for k in r.ROUNDS)
    assert f"{i1} and {i2} of 32 prompts gave\n  identical texts" in out
    assert f"| {r1:.3f}, {r2:.3f} | no |" in out
    assert f"| {i1} and {i2} of 32 | yes |" in out
    g1, g2 = (s["tpot_gaps_ms"][k] for k in r.ROUNDS)
    assert f"| {g1:.2f} and {g2:.2f} ms above | yes |" in out
    c1, c2 = (s["clocks"][k]["ratio"] for k in r.ROUNDS)
    assert r.clock_band(c1) == r.BAND_MID and r.clock_band(c2) == r.BAND_CLOSE
    assert f"(ratio {c1:.2f}), 0.89 to 0.93 (ratio {c2:.2f})" in out
    assert f"was {c1:.2f} in round 1 and {c2:.2f} in\n  round 2" in out
    heads = s["served_heads"]
    assert all(h["split"] for h in heads.values()) and s["setup_vocab_head_on"]
    k = (REP / "kernel.log").read_text()
    stamps = [float(x) for x in re.findall(r'"time":([0-9.]+)', k)]
    done = float(re.search(r'"time":([0-9.]+),"data":"ALL DONE', k).group(1))
    assert f"ran {stamps[-1]:,.1f} s (the script's ALL DONE at {done:,.1f} s)" in out
    assert f"{stamps[-1] / 3600:.2f} session hours" in out
    row = (752.0 + 2615.9 + stamps[-1]) / 3600
    assert f"used {row:.2f}\n  of its 2.0" in out
    old = json.loads((ROOT / "results" / "tp7b_vllm" / "summary.json").read_text())
    assert f"(median {old['ratio_median']:.3f})" in out


def test_the_replications_hosts_as_quoted():
    out = _rep_out()
    nv, vl, power, temps = [], [], [], []
    for k in r.ROUNDS:
        d = json.loads((REP / f"{k}.json").read_text())
        for c in d["cells"]:
            for run in c["runs"]:
                gd = run["gpu_during"]
                assert gd["throttle_seen"] == ["sw_power_cap"]
                (nv if v.arm(c["server"]) == v.NV else vl).append(gd["sm_mhz_mean"])
                power.append(gd["power_w_mean"])
                temps.append(gd["temp_c_max"])
            if v.arm(c["server"]) == v.VL:
                xs = [round(run["gpu_during"]["sm_mhz_mean"]) for run in c["runs"]]
                assert xs == sorted(xs, reverse=True)  # falls run by run
    assert (
        f"nanoserve's GPU 0 mean SM clock was {min(nv):,.0f} to\n  {max(nv):,.0f} MHz and vLLM's {min(vl):,.0f} to {max(vl):,.0f}"
        in out
    )
    assert f"{min(power):.1f} to {max(power):.1f} W" in out
    assert f"peaked at {min(temps):.0f} to {max(temps):.0f} °C" in out
    assert "(1,099\n  → 1,042 MHz, then 1,068 → 962)" in out
    smi = (REP / "nvidia-smi.log").read_text()
    idle = [int(t) for t in re.findall(r"\|\s+N/A\s+(\d+)C\s+P8", smi)]
    assert idle == [49, 49] and "both GPUs idled at 49 °C at session start" in out
    rows = r.read_gpu_csv((REP / "gpu.csv").read_text())
    gaps = []
    for k in r.ROUNDS:
        d = json.loads((REP / f"{k}.result.json").read_text())
        w = [x for x in rows if d["smi_start"] <= x["t"] <= d["smi_end"]]
        busy = {
            gpu: [
                x
                for x in w
                if x["gpu"] == gpu and x["pstate"] == "P0" and x["power_w"] > 40
            ]
            for gpu in (0, 1)
        }
        for gpu in (0, 1):
            assert busy[gpu] and {x["mem_mhz"] for x in busy[gpu]} == {5000.0}
        m = {gpu: statistics.fmean(x["sm_mhz"] for x in busy[gpu]) for gpu in (0, 1)}
        gaps.append(round(m[1]) - round(m[0]))
        assert set(r.gpu_window(rows, d["smi_start"], d["smi_end"])) == {"0", "1"}
        for gw in r.gpu_window(rows, d["smi_start"], d["smi_end"]).values():
            assert gw["throttle_seen"] == ["sw_power_cap"]
    assert f"GPU 1 ran\n  {min(gaps)} to {max(gaps)} MHz above GPU 0" in out


def test_both_engines_ran_faster_per_token_than_on_pr108s_host():
    """'on this one both engines ran faster per token than on PR 108's at
    similar or lower SM clocks'."""
    assert (
        "both engines ran faster per\n  token than on PR 108's at similar or lower SM clocks"
        in _rep_out()
    )
    old = json.loads((ROOT / "results" / "tp7b_vllm" / "summary.json").read_text())
    new = _rep_summary()

    def tpot(s, a):
        return statistics.fmean(x[a]["tpot_p50_ms"] for x in s["rounds"].values())

    def clock(sess, arm):
        xs = [r.cell_clock(json.loads((sess / f"{k}.json").read_text()), arm) for k in g.ROUNDS
              if (sess / f"{k}.json").exists()]  # fmt: skip
        return statistics.fmean(xs)

    for a, arm in (("nanoserve", v.NV), ("vllm", v.VL)):
        assert tpot(new, a) < tpot(old, a)
        assert clock(REP, arm) <= clock(PR108, arm) * 1.02


# The primary session's ratio as README.md states it (rounded down), 0.946 to
# 0.956, with or without "x", a bare "0.95 of vLLM" or "95% of vLLM"; not
# "0.95 ms" or 0.9561
CITE = re.compile(
    r"(?<![\d.])(?:0\.9(?:4[6-9]|5[0-6])x?|0\.95x|0\.95 of vLLM|95% of vLLM)(?![\d])"
)
# sentences that hold a number in that range and are not this row (other
# rows' measurements), quoted whole so any edit to them is checked again
NOT_THIS_ROW = (
    "Without the prefix cache nanoserve serves 0.715 of the full configuration "
    "at 32, and without torch.compile 0.953, both apart.",
    "Nanoserve serves 0.970 and 0.972 of vLLM's tokens per second at concurrency "
    "1 (66.2 and 66.3 against 68.3 and 68.2), 0.969 and 0.974 at 8 (490.5 and "
    "491.6 against 506.2 and 504.8) and 0.963 and 0.952 at 32 (1,389.0 and "
    "1,374.0 against 1,442.4 and 1,443.0).",
    # the concurrency-4 repeat-prompt cell (results/stepsplit_t4_summary.json),
    # 0.95 once rounded down
    "At concurrency 1 nanoserve is level (parity within noise); at concurrency "
    "4 it is 0.95 of vLLM when every prompt repeats and vLLM likely serves it "
    "from its prefix cache, and on repeated prompts vLLM's time to first token "
    "is the lower one (44.6 ms against 69.1).",
)


def readme_sentences(text):
    """Table cells and prose sentences: bold markers dropped, lines joined,
    a sentence ending at [.!?] then whitespace (so "0.956x." ends one and
    "0.956" does not), and a table cell never running into the next."""
    out = []
    for block in re.split(r"\n\s*\n", text.replace("**", "")):
        for cell in block.split("|"):
            flat = " ".join(cell.split())
            out += [x for x in re.split(r"(?<=[.!?])\s+", flat) if x]
    return out


def uncited(text):
    return [
        x
        for x in readme_sentences(text)
        if CITE.search(x)
        and "not replicated" not in x.lower()
        and x not in NOT_THIS_ROW
    ]


def test_the_readme_never_cites_the_primary_ratio_without_not_replicated():
    """Control: outside the results table the row is not met, and the
    primary session's ratio is never cited without 'not replicated' in the
    same sentence."""
    readme = (ROOT / "README.md").read_text()
    assert uncited(readme) == []
    sents = readme_sentences(readme)
    assert sum(bool(CITE.search(x)) for x in sents) == 5  # 2 cited, 3 other rows
    for x in NOT_THIS_ROW:
        assert x in sents, x
    assert (
        "- **The 7B row is not met: 90% reached on one host, not replicated on a second.**"
        in readme
    )
    assert "consistent with the host" in readme and "hit was that host's" not in readme
    status = DOC[DOC.index("## The row's status (2026-12-23, after the replication)") :]
    assert "counts as not met" in status and "0.73 of 2.0" in status
    assert round(2.0 - 1.27, 2) == 0.73


BULLET = (
    "- **The 7B row is not met: 90% reached on one host, not replicated on a second.**"
)


@pytest.mark.parametrize(
    "plant",
    [
        # Verifier 2's eleven, and the "0.95 ms" that must not count
        ("bullet", "\n- A new bullet: nanoserve serves 0.956x of vLLM."),
        ("bullet_sentence", " It serves 0.953 of vLLM's tok/s."),
        ("bullet_sentence", " That is 0.95 of vLLM's tok/s."),
        (
            "bullet_sentence",
            " Here it served 0.951.\n  It was not replicated on\n  another host.",
        ),
        ("bullet_sentence", " It was not replicated. It served 0.947."),
        ("bullet_sentence", " It served 0.956x. Later it was slower."),
        ("bullet_sentence", " That is 95% of vLLM's tok/s."),
        ("bullet_sentence", " It served 0.950x."),
        ("bullet_sentence", " It served 0.946x."),
        ("other_cell", "0.947x"),
        ("row24_caveat", " It served 0.953x"),
        ("heading", None),
    ],
)
def test_the_citation_check_catches_planted_citations(plant):
    readme = (ROOT / "README.md").read_text()
    where, text = plant
    if where == "bullet":
        i = readme.index(BULLET)
        bad = readme[:i] + text.lstrip("\n") + "\n" + readme[i:]
    elif where == "bullet_sentence":
        i = readme.index("No further 7B sessions are planned for this row.")
        i += len("No further 7B sessions are planned for this row.")
        bad = readme[:i] + text + readme[i:]
    elif where == "other_cell":
        i = readme.index("| Short prompts vs vLLM")
        j = readme.index(" | ", i + 3)
        bad = readme[: j + 3] + text + " " + readme[j + 3 :]
    elif where == "row24_caveat":
        i = readme.index("| vLLM `0.34.0`, same session each time;")
        j = readme.index(" |", i + 3)
        bad = readme[:j] + text + readme[j:]
    else:
        bad = readme.replace(
            BULLET, "- **The 7B row is met: 90% reached on one host.**"
        )
        assert BULLET not in bad
        return
    assert bad != readme and uncited(bad)


def test_the_citation_check_ignores_other_numbers():
    readme = (ROOT / "README.md").read_text()
    i = readme.index("No further 7B sessions are planned for this row.")
    for ok in (" The gather takes 0.95 ms.", " It served 0.9561 of nothing.",
               " It served 0.945x.", " It served 0.957x."):  # fmt: skip
        assert uncited(readme[:i] + ok + readme[i:]) == []


WORDS = {2: "two", 3: "three", 4: "four"}


def test_row_24_and_the_bullet_state_both_sessions_as_measured():
    """Every figure in the README's row 24 and the 7B bullet, formatted from
    the committed summaries, so a figure off by one digit fails here even
    where the positional registry would let it pass."""
    readme = (ROOT / "README.md").read_text()
    row = next(
        x for x in readme.splitlines() if x.startswith("| 7B on two T4s vs vLLM")
    )
    bullet = readme[readme.index(BULLET) : readme.index("- **On a 7B model on one L4")]
    flat = " ".join(bullet.split())
    p = json.loads((ROOT / "results" / "tp7b_gap" / "summary.json").read_text())
    old = json.loads((ROOT / "results" / "tp7b_vllm" / "summary.json").read_text())
    s = _rep_summary()

    # against nanoserve (tests/readme_numbers.json): every ratio to vLLM
    # rounds down, the TPOT gaps up, and the replication's clock ratios as
    # recorded there (round 1 up, round 2 down)
    def down(x):
        return directed(x, "{:.3f}", "down")

    lo, hi = (down(x) for x in sorted(s["ratios"].values()))
    pmin, pmax, pmed = (down(p[k]) for k in ("ratio_min", "ratio_max", "ratio_median"))
    assert (
        f"**Not met: 90% reached on one host, not replicated on a second: {pmin}x to "
        f"{pmax}x vLLM's tok/s over {WORDS[len(p['ratios'])]} rounds (median "
        f"{pmed}x) in the primary session; {lo}x and {hi}x in "
        "the secondary replication**"
    ) in row
    ident = [v["gate"]["identical"] for v in p["rounds"].values()] + [
        v["gate"]["identical"] for v in s["rounds"].values()
    ]
    assert all(v["gate"]["prompts"] == 32 for v in s["rounds"].values())
    assert (
        f"greedy texts identical on {min(ident)} to {max(ident)} of 32 prompts" in row
    )
    c1, c2 = (s["clocks"][k]["ratio"] for k in r.ROUNDS)
    c1, c2 = directed(c1, "{:.2f}", "up"), directed(c2, "{:.2f}", "down")
    assert f"(vLLM at {c1} and {c2} of nanoserve's)" in row
    assert (
        f"({down(old['ratio_min'])}x to {down(old['ratio_max'])}x, median "
        f"{down(old['ratio_median'])}x)"
    ) in row
    assert (
        f"Predictions: primary {p['items_hit']} of {len(p['items'])} items, "
        f"replication {s['items_hit']} of {len(s['items'])}"
    ) in row
    assert (
        f"{pmin} to {pmax} of vLLM's tok/s on one host, in "
        f"both orders, and that was not replicated on a second host at the same "
        f"code, where it served {lo} and {hi}"
    ) in flat
    assert f"(median {down(old['ratio_median'])})" in flat

    def up(x):
        return directed(x, "{:.1f}", "up")

    g = sorted(s["tpot_gaps_ms"].values())
    assert f"{up(g[0])} to {up(g[1])} ms above it on the replication's" in flat
    pg = sorted(p["tpot_gaps_ms"].values())
    assert f"{up(pg[0])} to {up(pg[-1])} ms above vLLM's on the primary host" in flat


def test_the_temperature_correction():
    rows = r.read_gpu_csv((REP / "gpu.csv").read_text())
    peaks = []
    for k in r.ROUNDS:
        d = json.loads((REP / f"{k}.result.json").read_text())
        w = [x for x in rows if d["smi_start"] <= x["t"] <= d["smi_end"]]
        peaks.append([max(x["temp_c"] for x in w if x["gpu"] == gpu) for gpu in (0, 1)])
    (a0, a1), (b0, b1) = peaks
    tail = DOC[DOC.index("**Additions after Verifier 2's review (2026-12-23):**") :]
    assert (
        f"GPU 1 peaked at {a1:.0f} and {b1:.0f} °C in\n  the two rounds, against GPU 0's {a0:.0f} and {b0:.0f}."
        in tail
    )
    assert "written before the ruling and stay as pushed" in tail


def test_the_readme_no_longer_calls_the_7b_row_open():
    readme = (ROOT / "README.md").read_text()
    assert "stays open: a 7B model in fp16" not in readme
    assert "against vLLM was run on two T4s, where it is not met" in readme
