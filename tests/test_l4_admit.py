"""The admission run on the L4 (docs/l4_admit.md): the wrapper, the repro
part it runs, and the figures the prediction quotes, recomputed from the run
files they come from."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import statistics
import subprocess
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_admit.md"
RUN = "results/l4_tc_serve"
ORDERS = ("vllm_first", "nanoserve_first")
WORK = {"headline_tc": "shared prefix", "short_tc": "short prompts"}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _j(path):
    return json.loads((ROOT / path).read_text())


def flat() -> str:
    return " ".join(DOC.read_text().split())


def clusters(ts: list[float], gap: float = 0.008) -> list[list[float]]:
    """First-token times grouped where consecutive ones are under gap apart."""
    ts = sorted(ts)
    out = [[ts[0]]]
    for t in ts[1:]:
        (out[-1].append(t) if t - out[-1][-1] < gap else out.append([t]))
    return out


def waves(wl: str, c: int):
    """nanoserve's waves at concurrency c: (first send, clusters) per wave."""
    for o in ORDERS:
        for cell in _j(f"{RUN}/{wl}_{o}.json")["cells"]:
            if cell["concurrency"] != c or not cell["server"].startswith("nanoserve"):
                continue
            for r in cell["runs"]:
                s = sorted(r["samples"], key=lambda x: x["t_send"])
                for w in range(len(s) // c):
                    wave = s[w * c : (w + 1) * c]
                    yield (
                        min(x["t_send"] for x in wave),
                        clusters([x["t_first"] for x in wave]),
                    )


def step8() -> float:
    rows = _j(f"{RUN}/stepprof_f3.json")["results"]
    (r,) = [r for r in rows if r["B"] == 8 and r["ctx_tokens"] == 80]
    return r["step_ms_mean"]


def test_wrapper_runs_setup_fetches_weights_then_admitprof(monkeypatch, tmp_path):
    w = _load("l4_admit")
    assert w.PARTS == "admitprof"
    assert w.MODEL == "Qwen/Qwen2.5-7B-Instruct" and w._is_sha(w.REF)
    assert w.OUT.endswith("l4_admit_out")
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setattr(w, "BASE", str(tmp_path))
    monkeypatch.setattr(w, "REPO", str(repo))
    w.ENV["NANOSERVE_SHA"] = ""
    calls = []
    monkeypatch.setattr(
        w, "run", lambda c, env=None, cwd=None: calls.append((c, env)) or 0
    )
    monkeypatch.setattr(
        w.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="b" * 40)
    )
    assert w.main() == 0
    assert ["git", "checkout", "-q", w.REF] in [c for c, _ in calls]
    i = [k for k, (c, _) in enumerate(calls) if "snapshot_download" in " ".join(c)]
    repro = [
        k for k, (c, _) in enumerate(calls) if c[-1].endswith("scripts/repro_t4.py")
    ]
    assert len(i) == 1 and repro[0] < i[0] < repro[1]
    assert [calls[k][1]["NANOSERVE_PARTS"] for k in repro] == ["setup", w.PARTS]
    assert f"`{w.PARTS}`" in DOC.read_text()
    assert "`scripts/l4_admit.py`" in DOC.read_text()


def test_wrapper_ref_is_a_commit_in_this_history():
    w = _load("l4_admit")

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
    # the pinned commit has the rule and the bench the run measures
    for path in ("bench/admitprof.py", "server/engine.py"):
        assert git("cat-file", "-e", f"{w.REF}:{path}").returncode == 0
    eng = git("show", f"{w.REF}:server/engine.py").stdout
    assert "NANOSERVE_PREFILL_FIRST" in eng and "def _admit_again" in eng


def test_repro_runs_admitprof_as_served(tmp_path):
    code = f"""
import importlib.util, json
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
shells = []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: shells.append([cmd, k.get("env")]) or 0
m.compare = lambda *a: 1 / 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps(shells))
"""
    w = _load("l4_admit")
    env = {
        **{k: v for k, v in w.ENV.items() if k != "NANOSERVE_SHA"},
        "NANOSERVE_PARTS": w.PARTS,
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    shells = json.loads(got.stdout.strip().splitlines()[-1])
    (prof,) = [(c, e) for c, e in shells if "bench.admitprof" in c]
    cmd, e = prof
    assert "--model Qwen/Qwen2.5-7B-Instruct --device cuda" in cmd
    assert "--engine paged_fused_graph_compiled" in cmd and "admitprof.json" in cmd
    # the bench's defaults are the design the prediction describes
    # (tests/test_admitprof.py); the part overrides none of them
    for flag in ("--spread-ms", "--burst-", "--concurrency", "--batches", "--reps"):
        assert flag not in cmd
    assert e == {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}


def test_the_ttft_table_quotes_the_run():
    s, f = _j(f"{RUN}/summary.json"), flat()
    for wl, name in WORK.items():
        for c in ("32", "8"):
            cells = [s[wl][c][o] for o in ORDERS]
            ns = " / ".join(
                f"{x['nanoserve_prefix']['ttft_p50_ms']['mean']:.1f}" for x in cells
            )
            vl = " / ".join(f"{x['vllm']['ttft_p50_ms']['mean']:.1f}" for x in cells)
            assert f"| {name} | {c} | {ns} | {vl} |" in f
    c8 = [s[wl]["8"][o]["ratio"] for wl in WORK for o in ORDERS]
    assert f"ratio is {min(c8):.3f} to {max(c8):.3f}" in f
    assert all(s[wl]["8"][o]["apart"] for wl in WORK for o in ORDERS)
    n_after = _j(f"{RUN}/headline_tc_vllm_first.json")["args"]["max_tokens"] - 1
    req = [
        (x["ttft_p50_ms"]["mean"] + n_after * x["tpot_p50_ms"]["mean"]) / 1000
        for wl in WORK
        for o in ORDERS
        for x in [s[wl]["8"][o]["nanoserve_prefix"]]
    ]
    assert f"takes {min(req):.1f} to {max(req):.1f} s" in f
    assert f"plus {n_after} times the time per token" in f


def test_every_wave_came_in_two_clusters():
    f = flat()
    allw = [(wl, c, w) for wl in WORK for c in (8, 32) for w in waves(wl, c)]
    assert len(allw) == 72 and "nanoserve's 72 waves" in f
    assert {len(cl) for _, _, (_, cl) in allw} == {2}
    first = {len(cl[0]) for _, _, (_, cl) in allw}
    assert (min(first), max(first)) == (1, 3)
    assert "exactly two clusters. The first cluster held 1 to 3 requests" in f
    # arrival at the server is not recorded: the first cluster is not
    # always the earliest senders
    off = 0
    for wl in WORK:
        for c in (8, 32):
            for o in ORDERS:
                for cell in _j(f"{RUN}/{wl}_{o}.json")["cells"]:
                    if cell["concurrency"] != c or not cell["server"].startswith(
                        "nanoserve"
                    ):
                        continue
                    for r in cell["runs"]:
                        s = sorted(r["samples"], key=lambda x: x["t_send"])
                        for w in range(len(s) // c):
                            wave = s[w * c : (w + 1) * c]
                            k = len(clusters([x["t_first"] for x in wave])[0])
                            by_first = sorted(wave, key=lambda x: x["t_first"])[:k]
                            off += {id(x) for x in by_first} != {
                                id(x) for x in wave[:k]
                            }
    assert (
        f"In {off} of the 72 waves the first cluster was not the earliest senders" in f
    )
    assert "That is an inference about arrival" in f


def test_the_quoted_cluster_times_and_prefill_medians():
    f, st = flat(), step8()
    assert f"takes {st:.2f} ms" in f and f"minus one {st:.2f} ms step" in f
    sh = list(waves("short_tc", 32))
    big = [(cl[1][0] - t0) * 1e3 for t0, cl in sh]
    one = [(cl[0][0] - t0) * 1e3 for t0, cl in sh]
    assert f"lands {min(big):.1f} to {max(big):.1f} ms after" in f
    assert f"token at {min(one):.1f} to {max(one):.1f} ms" in f
    med = {
        (wl, c): statistics.median(
            (cl[1][0] - cl[0][0]) * 1e3 - st for _, cl in waves(wl, c)
        )
        for wl in WORK
        for c in (8, 32)
    }
    assert (
        f"Its median is {med[('short_tc', 32)]:.0f} ms at concurrency 32 and "
        f"{med[('short_tc', 8)]:.0f} ms at 8 on short prompts" in f
    )
    assert (
        f"On shared prefix it is {med[('headline_tc', 32)]:.0f} and {med[('headline_tc', 8)]:.0f} ms"
        in f
    )


def test_the_prediction_has_ten_items_and_ranges_that_hold_the_estimates():
    sec = DOC.read_text().split("## Prediction")[1].split("What the result decides")[0]
    items = re.findall(r"^(\d+)\. ", sec, flags=re.M)
    assert items == [str(i) for i in range(1, 11)]
    st = step8()
    # the batch-1 step reads the same weights as the batch-8 one
    assert "takes 54 to 62 ms" in sec and 54 <= st <= 62
    # the served medians sit inside the admission ranges
    med = {
        (wl, c): statistics.median(
            (cl[1][0] - cl[0][0]) * 1e3 - st for _, cl in waves(wl, c)
        )
        for wl in WORK
        for c in (8, 32)
    }
    assert 160 <= med[("short_tc", 32)] <= 240 and 60 <= med[("short_tc", 8)] <= 110
    assert 190 <= med[("headline_tc", 32)] <= 280
