"""Where a served speculative step goes on the T4, from committed results only.

Inputs (no new GPU run):
- results/beat_policy_t4_{vllm,nanoserve}_first.json: the served runs at
  commit 42848d8. vLLM with n-gram speculation, spec_graph with earliest2-6,
  and spec_graph with recent3 as the same-session control, c1 and c4, 3 runs.
- results/beat_graph_t4_{vllm,nanoserve}_first.json (beat-graph3, commit
  64b70df): the plain compiled engine, vLLM without speculation and
  spec_graph with recent3, 5 runs.
- results/stepprof_t4_spec.json (commit 64b70df): spec_graph's step with no
  server, split by phase (lookup, build, verify, accept), and the plain
  compiled engine's step, at batch 1 and 4.

Served step time: each request's decode time over the verify steps it took.
Decode time is client side: from the first token to the end of the stream
(bench/compare.py stops the clock at `data: [DONE]`, for every server). In
these runs nanoserve sent [DONE] up to 250 ms after its last token (the stream
reader's poll, fixed by the end marker in server/service.py), so its decode
time holds that tail; vLLM's does not. The steps per request are the
same at every concurrency (drafts depend only on the row's own context), so
nanoserve's come from its forward counter at concurrency 1 (one row per
forward), and vLLM's from its draft counter. vLLM counts a draft round only
when it proposes, so its step count is a lower bound and its step time an
upper bound. For the plain engines a step is one token.

The split of a served nanoserve step:
- verify: the graph replay, which includes the upload of the virtual rows,
  the forward, the final norm, the LM head and the argmax with its one sync
  (stepprof's 'verify' phase; sampling cannot be separated from the forward
  without a profiler, and is a single argmax);
- lookup, build and accept: stepprof's host phases;
- serving: everything the server adds, i.e. served step minus offline step.
  It holds the stream-close tail (250 ms over 67.4 steps per request is
  3.7 ms per step for the recent3 control at c1), the HTTP and streaming
  path, detokenization, the scheduler loop,
  and at concurrency 4 the prefills of newly admitted requests that stall the
  batch. A profiler pass is needed to split it further.

The offline profile ran recent3 (3.4 tokens per step at batch 1), so the
served recent3 control is the like-for-like row; earliest2-6 adds a larger
verify (more virtual rows) on top.

    python -m bench.step_breakdown
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY = ("beat_policy_t4_vllm_first", "beat_policy_t4_nanoserve_first")
GRAPH = ("beat_graph_t4_vllm_first", "beat_graph_t4_nanoserve_first")
PROF = "stepprof_t4_spec"
NG = "vllm/cuda+ngram"


def _load(name: str) -> dict:
    with open(os.path.join(ROOT, "results", f"{name}.json")) as f:
        return json.load(f)


def _cell(d: dict, server: str, c: int) -> dict | None:
    for x in d["cells"]:
        if x["server"] == server and x["concurrency"] == c:
            return x
    return None


def steps_per_request(d: dict, server: str) -> float | None:
    """Verify steps one request takes: the forward (nanoserve) or draft
    (vLLM) counter at concurrency 1 over the requests it served; 1 token
    per step (len - 1 steps) without speculation."""
    c1 = _cell(d, server, 1)
    if c1 is None:
        return None
    n_req = sum(len(r["samples"]) for r in c1["runs"])
    sc = c1.get("spec_counters") or {}
    if "nanoserve_spec_forwards_total" in sc:
        return sc["nanoserve_spec_forwards_total"] / n_req
    if "vllm:spec_decode_num_drafts_total" in sc:
        return sc["vllm:spec_decode_num_drafts_total"] / n_req
    toks = [s["completion_tokens"] for r in c1["runs"] for s in r["samples"]]
    return statistics.fmean(toks) - 1


def served_step_ms(d: dict, server: str, c: int) -> dict | None:
    cell = _cell(d, server, c)
    spr = steps_per_request(d, server)
    if cell is None or not spr:
        return None
    per_run = []
    for r in cell["runs"]:
        dec = [s["t_end"] - s["t_first"] for s in r["samples"]]
        per_run.append(1e3 * statistics.fmean(dec) / spr)
    ttft = [
        1e3 * (s["t_first"] - s["t_send"]) for r in cell["runs"] for s in r["samples"]
    ]
    return {
        "mean": statistics.fmean(per_run),
        "min": min(per_run),
        "max": max(per_run),
        "steps_per_request": spr,
        "ttft_mean_ms": statistics.fmean(ttft),
        "tok_s_mean": statistics.fmean(r["tokens_per_s"] for r in cell["runs"]),
    }


def offline(prof: dict, engine: str, B: int) -> dict:
    rows = [r for r in prof["results"] if r["engine"] == engine and r["B"] == B]
    if not rows:
        raise KeyError(f"{engine} B={B} not in the step profile")

    def mean(f):
        return statistics.fmean(f(r) for r in rows)

    out = {
        "step_ms": mean(lambda r: r["step_ms_mean"]),
        "gpu_busy_ms": mean(lambda r: r["gpu_busy_ms_per_step"]),
        "gemm_ms": mean(lambda r: r["gemm_ms_per_step"]),
        "tokens_per_step": mean(lambda r: r["tokens_per_step"]),
        "repeats": len(rows),
    }
    for k in ("lookup", "build", "verify", "accept"):
        if k in rows[0]["phases_ms"]:
            out[f"{k}_ms"] = mean(lambda r, k=k: r["phases_ms"][k])
    return out


def build() -> dict:
    prof = _load(PROF)
    pol = {n: _load(n) for n in POLICY}
    graph = {n: _load(n) for n in GRAPH}
    servers = {
        "vllm_ngram": (pol, NG),
        "spec_graph+earliest2-6": (pol, "nanoserve/spec_graph+earliest2-6"),
        "spec_graph+recent3 (control)": (pol, "nanoserve/spec_graph+recent3"),
        "spec_graph recent3 (beat-graph3)": (graph, "nanoserve/spec_graph"),
        "vllm (no speculation, beat-graph3)": (graph, "vllm/cuda"),
        "nanoserve compiled (no speculation, beat-graph3)": (
            graph,
            "nanoserve/paged_fused_graph_compiled",
        ),
    }
    served = {}
    for label, (files, server) in servers.items():
        served[label] = {
            c: {n: served_step_ms(d, server, c) for n, d in files.items()}
            for c in (1, 4)
        }

    def both(label, c):
        xs = [v["mean"] for v in served[label][c].values() if v]
        return statistics.fmean(xs)

    rows = {}
    for c, B in ((1, 1), (4, 4)):
        sg = offline(prof, "spec_graph", B)
        plain = offline(prof, "paged_fused_graph_compiled", B)
        ctrl = both("spec_graph+recent3 (control)", c)
        new = both("spec_graph+earliest2-6", c)
        vllm = both("vllm_ngram", c)
        plain_served = both("nanoserve compiled (no speculation, beat-graph3)", c)
        rows[f"c{c}"] = {
            "vllm_ngram_step_ms_upper_bound": vllm,
            "spec_graph_earliest2_6_step_ms": new,
            "gap_ms": new - vllm,
            "split_of_the_recent3_control_ms": {
                "verify (graph replay: upload, forward, LM head, argmax, sync)": sg[
                    "verify_ms"
                ],
                "lookup": sg["lookup_ms"],
                "build": sg["build_ms"],
                "accept": sg["accept_ms"],
                "offline step not in a phase": sg["step_ms"]
                - sum(sg[f"{k}_ms"] for k in ("verify", "lookup", "build", "accept")),
                "serving (served minus offline step)": ctrl - sg["step_ms"],
                "total (served control step)": ctrl,
            },
            "earliest2_6_minus_control_ms": new - ctrl,
            "offline_spec_graph_step_ms": sg["step_ms"],
            "offline_gpu_busy_ms": sg["gpu_busy_ms"],
            "offline_gemm_ms": sg["gemm_ms"],
            "plain_compiled": {
                "offline_step_ms": plain["step_ms"],
                "served_step_ms": plain_served,
                "serving_ms": plain_served - plain["step_ms"],
            },
        }
    return {
        "sources": {
            "served": [f"results/{n}.json" for n in POLICY + GRAPH],
            "offline": f"results/{PROF}.json",
        },
        "method": __doc__.split("Served step time:")[1].split("    python")[0].strip(),
        "served": served,
        "breakdown": rows,
        "serving_share_found_on_cpu": (
            "Most of the serving share is the stream-close tail: nanoserve sent "
            "[DONE] up to 250 ms after a stream's last token, because the stream "
            "reader polled its queue every 250 ms. bench.hostprof (the real "
            "server and spec engine loop around a fixed-latency stub forward, "
            "Apple M4, earliest2-6 at 54.3 steps per request) measured 5.00 ms "
            "of host time per step at c1 with the old close "
            "(results/hostprof_mac_before.json), against 4.6 ms for the tail "
            "alone (250/54.3), and 0.37 ms with the end marker "
            "(results/hostprof_mac_after.json). On the T4 the like-for-like "
            "figure is the recent3 control's 5.0 ms at 67.4 steps per request, "
            "of which the tail is 3.7 ms; the T4 effect of the fix is "
            "unmeasured until the stepsplit run."
        ),
        "not_separable_without_a_profiler": [
            "sampling (one argmax) from the verify forward: both are inside the graph replay",
            "the serving share among HTTP/streaming, detokenization and the scheduler loop",
            "at c4, prefills of newly admitted requests from the decode steps they stall",
            "vLLM's own step split: only its totals and draft counters are recorded",
            "whether spec_graph's verify buckets run compiled layers: the server logs show "
            "torch._dynamo hitting its recompile limit (64) during capture",
        ],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", default=os.path.join(ROOT, "results", "step_breakdown_t4.json")
    )
    a = p.parse_args(argv)
    res = build()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for c, r in res["breakdown"].items():
        print(
            f"{c}: vLLM+ngram <= {r['vllm_ngram_step_ms_upper_bound']:.1f} ms/step, "
            f"spec_graph+earliest2-6 {r['spec_graph_earliest2_6_step_ms']:.1f} "
            f"(gap {r['gap_ms']:.1f})"
        )
        for k, v in r["split_of_the_recent3_control_ms"].items():
            print(f"    {k:66s} {v:6.2f}")
        print(
            f"    earliest2-6 minus control {r['earliest2_6_minus_control_ms']:.2f}; "
            f"plain compiled serving overhead {r['plain_compiled']['serving_ms']:.2f}"
        )
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
