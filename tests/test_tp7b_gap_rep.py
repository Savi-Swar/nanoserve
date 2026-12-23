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
    assert rs.out("sleep 5", cwd="/", timeout=0.2) == ""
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
