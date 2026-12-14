"""The per-phase breakdown of the time-to-first-token profile session
(docs/ttft_profile.md) from its files.

    python -m bench.ttft_profile_summary results/ttft_profile/session \\
        --out results/ttft_profile/breakdown.json

Every number is read from the session's own files; nothing is measured here.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

ORDERS = ("ttft_spans_a", "ttft_spans_b")
NANOSERVE_ARMS = (
    "nanoserve_default",
    "nanoserve_default_gprefill",
    "nanoserve_prefix_default",
)
VLLM_ARMS = ("vllm", "vllm_nopc")
FLAGS = ("stepprof_b1_f0_a", "stepprof_b1_f1_a", "stepprof_b1_f1_b", "stepprof_b1_f0_b")


def _j(d, *p):
    with open(os.path.join(d, *p)) as f:
        return json.load(f)


def _r(x, n=3):
    return None if x is None else round(x, n)


def spans(d: str) -> dict:
    out: dict = {}
    for order in ORDERS:
        for arm in (*NANOSERVE_ARMS, *VLLM_ARMS):
            r = _j(d, order, f"{arm}.json")
            s = r["summary"]
            row = {
                "position": r["position"],
                "requests": s["requests"],
                "errors": s["errors"],
                "ttft_ms_p50": _r(s["ttft_ms_p50"]),
                "floor_ms_p50": _r(r["floor_ms_p50"]),
            }
            if "legs_ms_p50" in s:
                row["joined"] = s["joined"]
                row["out_of_order"] = s["out_of_order"]
                row["legs_ms_p50"] = {k: _r(v) for k, v in s["legs_ms_p50"].items()}
            if "vllm_means" in r:
                m = r["vllm_means"]
                ttfts = [
                    (x["client"]["first"] - x["client"]["send"]) * 1e3
                    for x in r["rows"]
                    if not x["client"]["error"]
                ]
                mean = statistics.fmean(ttfts)
                row["ttft_ms_mean"] = _r(mean)
                row["engine_means_ms"] = {k: _r(v["mean_ms"]) for k, v in m.items()}
                row["engine_n"] = {k: v["n"] for k, v in m.items()}
                row["outside_frontend_ms_mean"] = _r(mean - m["ttft"]["mean_ms"])
            out.setdefault(arm, {})[order] = row
    for arm in NANOSERVE_ARMS:
        for order in ORDERS:
            row = out[arm][order]
            row["ratio_to_vllm_p50"] = _r(
                row["ttft_ms_p50"] / out["vllm"][order]["ttft_ms_p50"]
            )
    return out


def admission(d: str) -> dict:
    out = {}
    for name in ("admitprof_b1", "admitprof_b1_gprefill"):
        r = _j(d, f"{name}.json")
        miss = next(s for s in r["split"] if s["path"] == "miss" and s["B"] == 1)
        fwd = {k: v for k, v in miss["phases_ms"].items() if k.startswith("forward")}
        ((fk, fv),) = fwd.items()
        out[name] = {
            "prompt_tokens": miss["prompt_tokens"],
            "admit_ms_median": _r(miss["admit_ms_median"]),
            "phases_ms": {k: _r(v) for k, v in miss["phases_ms"].items()},
            "forward": fk,
            "gpu_busy_ms": _r(miss["gpu_busy_ms"]),
            "gemm_ms": _r(miss["gemm_ms"]),
            "attention_ms": _r(miss["attention_ms"]),
            "rest_ms": _r(miss["rest_ms"]),
            "kernels_per_admit": miss["kernels_per_admit"],
            # the admission's wall less its GPU busy time: the host's share
            "admit_less_gpu_ms": _r(miss["admit_ms_median"] - miss["gpu_busy_ms"]),
            "step_b1_ms_median": _r(r["step_b1"]["step_ms_median"]),
        }
    return out


def vllm_engine(d: str) -> dict:
    out = {}
    for cache in ("on", "off"):
        for row in _j(d, f"vllm_b1_cache_{cache}.json")["results"]:
            key = f"cache_{cache}_B{row['B']}_ctx{row['ctx_tokens']}"
            out[key] = {
                "first_token_ms": _r(row["first_token_ms"]),
                "first_token_gpu_busy_ms": _r(row["first_token_gpu_busy_ms"]),
                "first_token_kernel_calls": row["first_token_kernel_calls"],
                "step_ms": _r(row["step_ms"]),
                "gpu_busy_ms_per_step": _r(row["gpu_busy_ms_per_step"]),
            }
    return out


def decode(d: str) -> dict:
    rows: dict = {}
    for name in FLAGS:
        flag = name.split("_f")[1][0]
        for r in _j(d, f"{name}.json")["results"]:
            rows.setdefault(r["B"], {}).setdefault(flag, []).append(r)
    out = {}
    for B, by in sorted(rows.items()):

        def m(flag, k, by=by):
            return statistics.fmean(r[k] for r in by[flag])

        out[f"B{B}"] = {
            f"fused_{f}": {
                "runs": len(by[f]),
                "gpu_busy_ms_per_step": _r(m(f, "gpu_busy_ms_per_step")),
                "gemm_ms_per_step": _r(m(f, "gemm_ms_per_step")),
                "step_ms_min": _r(min(r["step_ms_min"] for r in by[f])),
            }
            for f in ("0", "1")
        }
        out[f"B{B}"]["fused_saves_gpu_ms_per_step"] = _r(
            m("0", "gpu_busy_ms_per_step") - m("1", "gpu_busy_ms_per_step")
        )
        out[f"B{B}"]["gemm_share_unfused"] = _r(
            m("0", "gemm_ms_per_step") / m("0", "gpu_busy_ms_per_step")
        )
    return out


def summarize(d: str) -> dict:
    setup = _j(d, "setup.result.json")
    done = _j(d, "done.result.json")
    return {
        "session": {
            "sha": setup["sha"],
            "gpu": setup["nvidia_smi"],
            "nproc": setup["nproc"],
            "nproc_cmd": setup["nproc_cmd"],
            "vllm": setup["vllm"],
            "setup_minutes": setup["minutes"],
            "parts_minutes": done["minutes"],
            "rc": done["rc"],
        },
        "ttft_c1_short": spans(d),
        "admission_b1_23_tokens": admission(d),
        "vllm_engine_first_token": vllm_engine(d),
        "decode_step_ctx80": decode(d),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("session")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = summarize(a.session)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
