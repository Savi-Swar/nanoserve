"""The attention-per-prompt run on the L4 (docs/l4_pack_attn.md): the
wrapper, the commit it pins, and the figures and estimates the prediction
quotes, recomputed from the run files they come from."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_pack_attn.md"
LAST = ROOT / "results" / "l4_packed"
OLD = ROOT / "results" / "l4_admit" / "admitprof.json"
NEW = LAST / "admitprof_packed.json"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flat(text: str | None = None) -> str:
    return " ".join((DOC.read_text() if text is None else text).split())


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def until_results(path: str) -> str:
    """The commit that first added the run's results, or HEAD while they
    are not committed."""
    added = git("log", "--diff-filter=A", "--format=%H", "--", path).stdout.split()
    return added[-1] if added else "HEAD"


def full_history():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")


def split(which: str, path: str, B: int) -> dict:
    d = json.loads((NEW if which == "new" else OLD).read_text())
    (r,) = [r for r in d["split"] if r["path"] == path and r["B"] == B]
    return r


def fmha(r: dict) -> float:
    return sum(k["gpu_ms"] for k in r["top_kernels"] if "fmha" in k["kernel"])


def admit(which, path, B) -> float:
    return split(which, path, B)["admit_ms_median"]


# --- the wrapper and the pin ------------------------------------------------


def test_wrapper_runs_setup_fetches_weights_then_the_parts(monkeypatch, tmp_path):
    w = _load("l4_pack_attn")
    assert w.PARTS == "admitprof_abba,short_pp,headline_pp,summary"
    assert w.MODEL == "Qwen/Qwen2.5-7B-Instruct" and w._is_sha(w.REF)
    assert w.OUT.endswith("l4_pack_attn_out")
    assert w.ENV["NANOSERVE_COMPARE_CAP_S"] == "2700"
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
    f = flat()
    assert f"`{w.PARTS}`" in f and "`scripts/l4_pack_attn.py`" in f
    assert f"(`{w.REF}`)" in f


def test_the_pin_has_the_change_and_the_parts():
    full_history()
    w = _load("l4_pack_attn")
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
    cmp = git("show", f"{w.REF}:bench/compare.py").stdout
    assert '"nanoserve_prefix_pp"' in cmp and '"nanoserve_prefix_default"' in cmp
    assert "def per_prompt_attention_forward" in (
        git("show", f"{w.REF}:server/packed_attention.py").stdout
    )
    repro = git("show", f"{w.REF}:scripts/repro_t4.py").stdout
    assert "admitprof_abba" in repro and "headline_pp" in repro
    assert '"packed_attn"' in git("show", f"{w.REF}:server/service.py").stdout
    # after the pin only the prediction, its tests and the wrapper change,
    # so the run executes the code the prediction describes
    files = git(
        "diff", "--name-only", w.REF, until_results("results/l4_pack_attn")
    ).stdout.split()
    assert all(
        f.startswith(("docs/", "tests/", "results/l4_pack_attn/"))
        or f == "scripts/l4_pack_attn.py"
        for f in files
    ), files


# --- the figures the doc quotes ---------------------------------------------


def test_the_why_quotes_the_packed_result():
    f = flat()
    o, n = split("old", "hit", 31), split("new", "hit", 31)
    gemm_old = o["gemm_ms"] - fmha(o)  # the old profiler filed fmha as GEMM
    assert o["attention_ms"] == 0
    assert f"lost {gemm_old - n['gemm_ms']:.1f} ms of GEMM" in f
    assert f"gained {fmha(n) - fmha(o):.1f} ms of attention" in f
    suf = [p - c for p, c in zip(n["prompt_tokens"], n["cached_tokens"])]
    assert sum(suf) == 368 and "put 368 suffix queries" in f
    pasts = sorted(set(n["cached_tokens"]))
    assert pasts == [320, 336] and sum(pasts) + sum(suf) == 1024
    assert f"{368 * 1024 / 1e3:.1f}k" == "376.8k" and "376.8k query-key pairs" in f
    assert f"{31 * 16 * 352 / 1e3:.1f}k" == "174.6k" and "held 174.6k" in f


def card() -> float:
    """The captured batch of 7, untouched by packing: how much faster the
    packed run's card ran it."""
    return 1 - admit("new", "miss", 7) / admit("old", "miss", 7)


def est() -> dict:
    c = card()
    d_hit, d_miss = (
        admit("old", "hit", 31) * (1 - c),
        admit("old", "miss", 31) * (1 - c),
    )
    hit = (
        admit("new", "hit", 31)
        - fmha(split("new", "hit", 31))
        + fmha(split("old", "hit", 31))
        + 5
    )
    miss = (
        admit("new", "miss", 31)
        - fmha(split("new", "miss", 31))
        + fmha(split("old", "miss", 31))
        + 1
    )
    d7 = admit("old", "hit", 7) * (1 - c)
    pp7 = (
        admit("new", "hit", 7)
        - fmha(split("new", "hit", 7))
        + fmha(split("old", "hit", 7))
    )
    share = 29.6 / (d_miss - admit("new", "miss", 31))
    return dict(
        card=c, d_hit=d_hit, d_miss=d_miss, hit=hit, miss=miss, d7=d7, pp7=pp7,
        share=share,
    )  # fmt: skip


def test_the_estimates_are_the_arithmetic_on_the_run_files():
    f, e = flat(), est()
    o, n = split("old", "hit", 31), split("new", "hit", 31)
    assert f"ran {100 * e['card']:.2f}% faster" in f
    assert f"took {admit('old', 'hit', 31):.1f} ms, or about {e['d_hit']:.1f} ms" in f
    assert f"took {admit('new', 'hit', 31):.1f} ms, {fmha(n):.1f} ms of it" in f
    assert f"that attention took {fmha(o):.1f} ms" in f
    assert (
        f"{admit('new', 'hit', 31):.1f} − {fmha(n):.1f} + {fmha(o):.1f} + 5 = "
        f"{e['hit']:.1f} ms, {e['hit'] / e['d_hit']:.3f} of the default"
    ) in f
    # the gather: 31 rows of their own past and suffix, keys and values
    suf = [p - c for p, c in zip(n["prompt_tokens"], n["cached_tokens"])]
    assert (min(suf), max(suf)) == (2, 16) and "rows of 2 to 16 suffix" in f
    K = max(n["cached_tokens"]) + max(suf)
    assert K == 352 and "up to 352 keys" in f
    gb = 31 * K * 4 * 128 * 2 * 2 * 28 / 1e9
    assert round(gb, 1) == 0.6 and "about 0.6 GB per forward" in f
    mo, mn = split("old", "miss", 31), split("new", "miss", 31)
    assert f"mask took {admit('new', 'miss', 31):.1f} ms, {fmha(mn):.1f} ms" in f
    assert f"against {fmha(mo):.1f} padded" in f
    assert (
        f"{admit('new', 'miss', 31):.1f} − {fmha(mn):.1f} + {fmha(mo):.1f} + 1 = "
        f"{e['miss']:.1f} ms, against about {e['d_miss']:.1f} for the default: "
        f"{e['miss'] / e['d_miss']:.3f}"
    ) in f
    h7o, h7n = split("old", "hit", 7), split("new", "hit", 7)
    assert f"mask took {admit('new', 'hit', 7):.1f} ms" in f
    assert f"about {e['d7']:.1f} ms" in f
    assert f"({fmha(h7n):.1f} ms against {fmha(h7o):.1f})" in f
    assert f"the {fmha(h7n) - fmha(h7o):.1f} ms the mask added" in f
    assert f"about {e['pp7'] / e['d7']:.2f} of the default" in f
    saved = e["d_miss"] - admit("new", "miss", 31)
    assert f"about {saved:.1f} ms on one card" in f
    assert f"({e['d_miss']:.1f} to {admit('new', 'miss', 31):.1f})" in f
    assert f"fell 29.6 ms, {e['share']:.2f} of that saving" in f
    hit_saving, miss_saving = e["d_hit"] - e["hit"], e["d_miss"] - e["miss"]
    assert (
        f"hit saving ({hit_saving:.1f} ms) is about {e['share'] * hit_saving:.1f}" in f
    )
    assert (
        f"miss saving ({miss_saving:.1f} ms) is about {e['share'] * miss_saving:.1f}"
    ) in f


def test_the_served_figures_quoted_are_the_last_sessions():
    """29.6 ms (short prompts at 32, packed against the rule) and vLLM's
    spread on shared prefix at 8, from the packed run's summary."""
    s = json.loads((LAST / "summary.json").read_text())
    p = s["short_ps"]["32"]["pooled"]["ps_vs_pf"]
    assert round(p["ttft_p50_ms_diff"], 1) == -29.6
    v = s["headline_ps"]["8"]["pooled"]["vllm"]["ttft_p50_ms"]
    assert (
        f"({v['min']:.1f} to {v['max']:.1f} ms on shared prefix at concurrency 8)"
        in flat()
    )


# --- the prediction holds its own estimates ---------------------------------


def last(stem: str, c: int) -> dict:
    return json.loads((LAST / "summary.json").read_text())[stem][str(c)]


def test_the_prediction_has_nine_items_and_the_order_rule():
    sec = DOC.read_text().split("## Prediction")[1].split("What the result decides")[0]
    assert re.findall(r"^(\d+)\. ", sec, flags=re.M) == [str(i) for i in range(1, 10)]
    f = flat(sec)
    assert "An item holds only if it holds in each order and pooled." in f
    assert "each ABBA pair (`d1` with `pp1`, and `pp2` with `d2`)" in f
    assert "within 120 minutes" in f


def test_the_in_process_ranges_hold_the_estimates():
    e = est()
    f = flat()
    assert 0.74 <= e["hit"] / e["d_hit"] <= 0.90
    assert 0.74 <= e["miss"] / e["d_miss"] <= 0.90
    assert "0.74 to 0.90 on the hit path and 0.74 to 0.90 on the miss path" in f
    # the band holds the estimate without the card correction too
    raw_hit = e["hit"] / admit("old", "hit", 31)
    raw_miss = e["miss"] / admit("old", "miss", 31)
    assert 0.74 <= raw_hit <= 0.90 and 0.74 <= raw_miss <= 0.90
    assert (
        f"{raw_hit:.3f} of the default on the hit path and {raw_miss:.3f} on the miss"
    ) in f
    assert (
        0.98 <= e["pp7"] / e["d7"] <= 1.08 and "at hit 7, `pp`/`d` is 0.98 to 1.08" in f
    )
    # item 3: GEMM, the packed run's against the padded (old card, fmha out)
    o, n = split("old", "hit", 31), split("new", "hit", 31)
    cut = 1 - n["gemm_ms"] / ((o["gemm_ms"] - fmha(o)) * (1 - e["card"]))
    assert 0.25 <= cut <= 0.45 and "GEMM time is 25% to 45% below" in f


def test_the_served_ranges_hold_the_estimates():
    e, f = est(), flat()
    hit = e["share"] * (e["d_hit"] - e["hit"])
    miss = e["share"] * (e["d_miss"] - e["miss"])
    assert 20 <= miss <= 45 and "short prompts at 32: −20 to −45 ms" in f
    assert 15 <= hit <= 60 and "shared prefix at 32: −15 to −60 ms" in f
    # item 7: d is the rule-on server with the skip; the skip's tokens/s gain
    # is ps/pf where packing does little (both workloads at 8, shared at 32)
    skip = [last(s, c)["pooled"]["ps_vs_pf"]["ratio"] for s, c in
            (("headline_ps", 8), ("short_ps", 8), ("headline_ps", 32))]  # fmt: skip
    g = sum(skip) / len(skip)
    for stem in ("headline_ps", "short_ps"):
        for c, lo, hi in ((8, 0.988, 0.999), (32, 1.000, 1.022)):
            r = last(stem, c)["pooled"]["pf_vs_vllm"]["ratio"] * g
            assert lo <= r <= hi, (stem, c, r)
    assert "0.988 to 0.999 at concurrency 8 and 1.000 to 1.022 at 32" in f
    # d's time to first token is the rule-on server's (the skip moves the tail)
    dt = {(s, c): last(s, c)["pooled"]["pf_vs_vllm"]["ttft_p50_ms_diff"]
          for s in ("headline_ps", "short_ps") for c in (8, 32)}  # fmt: skip
    assert dt[("headline_ps", 8)] < 0 and dt[("short_ps", 8)] < 0
    assert -10 <= dt[("short_ps", 32)] <= 40 and 50 <= dt[("headline_ps", 32)] <= 125
    assert "−10 to +40 ms from vLLM's mean on short prompts" in f
    assert "+50 to +125 ms above it on shared prefix" in f
    # item 8: pp is d less the served saving
    assert dt[("short_ps", 32)] - miss < 0
    assert 20 <= dt[("headline_ps", 32)] - hit <= 90 and "20 to 90 ms above it" in f
    for stem in ("headline_ps", "short_ps"):
        r = last(stem, 32)["pooled"]["pf_vs_vllm"]["ratio"] * g
        assert 1.002 <= r * 1.002 and r * 1.006 <= 1.030
    assert "1.002 to 1.030 in both workloads" in f
