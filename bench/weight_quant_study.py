"""Weight-only int8 / int4: what they cost in quality and buy in speed.

For each mode (unquantized, int8, int4) the model is loaded fresh and
measured on the same inputs:

- bytes: parameters + buffers, and the decoder linear layers before/after.
- quality, against the unquantized model on the same device:
  perplexity on a fixed passage (teacher forced), and top-1 agreement:
  the unquantized model greedily continues each prompt, then every mode is
  teacher-forced on that continuation and scored on how often its argmax
  equals the reference token (free-running match would compound one early
  difference into a total mismatch).
- speed: decode step time at each batch size through the paged engine
  (bench.stepprof.profile_batch: device-synced wall per step, mean and
  min-max over --steps), so tokens/s = B / step.

Run order alternates between repetitions so drift does not favour a mode.
Records load average and foreign processes at start and end.

Each load runs in its own interpreter by default (`--no-isolate` to turn it
off): the reference pass, then one subprocess per (repetition, mode). On a
16 GB Mac the 3B in fp16 (5.9 GB) ran out of GPU memory on its second load
in one process even after `empty_cache`; a fresh process starts from an
empty allocator every time, and the parent only merges JSON.

    uv run python -m bench.weight_quant_study --device mps --model Qwen/Qwen2.5-1.5B-Instruct
    uv run python -m bench.weight_quant_study --device cpu --model Qwen/Qwen2.5-0.5B \\
        --batches 1 --steps 3 --gen 16 --label smoke
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics

import torch

PASSAGE = (
    "The lighthouse stood at the end of a narrow spit of rock, and for most of "
    "the year the only visitors were gulls and the men who brought oil and "
    "bread once a month. The keeper kept a log of every ship he saw, the "
    "direction of the wind at dawn and dusk, and the height of the swell. In "
    "winter the storms came in from the west and the spray reached the lamp "
    "room, eighty feet above the water. He trimmed the wick every four hours, "
    "polished the lens until it threw the light twenty miles out to sea, and "
    "wound the clockwork that turned it. When the relief boat could not land, "
    "he rationed the flour and wrote longer entries in the log, describing the "
    "colour of the sky and the shapes of the clouds. Years later the log was "
    "found in an archive, and a meteorologist used it to reconstruct the "
    "weather of that decade, hour by hour, more precisely than any instrument "
    "of the time had recorded it."
)
PROMPTS = [
    "Explain how a hash table handles collisions.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Summarize the causes of the French Revolution in three sentences.",
    "What should I pack for a week of hiking in the mountains?",
]


@torch.no_grad()
def perplexity(m, text: str) -> float:
    ids = torch.tensor([m.encode(text)], device=m.device)
    logits = m.model(input_ids=ids).logits[0, :-1].float()
    nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="mean")
    return float(torch.exp(nll))


@torch.no_grad()
def greedy(m, prompt_ids: list[int], n: int) -> list[int]:
    logits, kv, cur = m.prefill(prompt_ids)
    out = [int(logits.argmax(-1))]
    while len(out) < n:
        logits, kv, cur = m.decode(out[-1], kv, cur)
        out.append(int(logits.argmax(-1)))
    return out


@torch.no_grad()
def agreement(m, prompt_ids: list[int], ref: list[int]) -> float:
    ids = torch.tensor([prompt_ids + ref[:-1]], device=m.device)
    logits = m.model(input_ids=ids).logits[0, len(prompt_ids) - 1 :]
    pred = logits.argmax(-1).tolist()
    return sum(int(p == r) for p, r in zip(pred, ref)) / len(ref)


def render(tok, prompt: str) -> list[int]:
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tok(text, add_special_tokens=False)["input_ids"]


def free(m):
    del m
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--modes", nargs="+", default=["none", "int8", "int4"])
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--reps", type=int, default=2, help="speed repetitions per mode")
    p.add_argument("--gen", type=int, default=64, help="reference continuation length")
    p.add_argument("--label", default=None)
    p.add_argument(
        "--isolate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="one subprocess per model load (default on)",
    )
    # internal: what a child process does, and where it reads/writes state
    p.add_argument("--_role", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_mode", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_rep", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--_state", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_out", default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _load(a, mode):
    from server.model import ModelRunner

    return ModelRunner(
        a.model,
        device=a.device,
        quant=None if mode == "none" else mode,
        group_size=a.group_size,
    )


def reference(a) -> dict:
    """The unquantized pass every mode is scored against."""
    from bench.stepprof import environment

    m = _load(a, "none")
    env = environment(a, m)
    prompts = [render(m.tokenizer, p) for p in PROMPTS]
    refs = [greedy(m, p, a.gen) for p in prompts]
    ctx_ids = m.encode(PASSAGE)[:64]
    free(m)
    return {"env": env, "prompts": prompts, "refs": refs, "ctx_ids": ctx_ids}


def measure_cell(a, mode: str, rep: int, state: dict) -> dict:
    """Load `mode` once; quality on rep 0, decode speed at every batch."""
    from bench.stepprof import profile_batch
    from server.weight_quant import model_bytes

    m = _load(a, mode)
    m.warmup()
    cell: dict = {"speed": {}}
    if rep == 0:
        cell["bytes"] = model_bytes(m.model)
        cell["quant_report"] = m.quant_report
        cell["perplexity"] = perplexity(m, PASSAGE)
        cell["top1_agreement"] = [
            agreement(m, p, ref) for p, ref in zip(state["prompts"], state["refs"])
        ]
        print(
            f"{mode}: {cell['bytes'] / 2**20:.0f} MiB, ppl {cell['perplexity']:.3f}, "
            f"agreement {statistics.fmean(cell['top1_agreement']):.3f}",
            flush=True,
        )
    from bench.quiet import gate

    for B in a.batches:
        g = gate(f"rep {rep} {mode} B={B}")
        row = profile_batch(m, "paged", B, state["ctx_ids"], a.steps, 3, 4)
        cell["speed"][str(B)] = {
            "step_ms_mean": row["step_ms_mean"],
            "step_ms_min": row["step_ms_min"],
            "step_ms_max": row["step_ms_max"],
            "tok_s": row["tok_s"],
            "load_avg": os.getloadavg()[0],
            "gate": g,
        }
        print(
            f"  rep {rep} {mode} B={B}: {row['step_ms_mean']:.1f} ms/step "
            f"({row['step_ms_min']:.1f}-{row['step_ms_max']:.1f}), "
            f"{row['tok_s']:.1f} tok/s, load {os.getloadavg()[0]:.1f}",
            flush=True,
        )
    free(m)
    return cell


def _child(a, argv, role: str, state_path: str, out: str, mode=None, rep=0):
    """Run one role in a fresh interpreter; raise if it fails."""
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "bench.weight_quant_study", *argv]
    cmd += ["--no-isolate", "--_role", role, "--_state", state_path, "--_out", out]
    if mode is not None:
        cmd += ["--_mode", mode, "--_rep", str(rep)]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rc = subprocess.call(cmd, cwd=root)
    if rc != 0:
        raise SystemExit(f"{role} {mode or ''} rep {rep} exited {rc}")
    with open(out) as f:
        return json.load(f)


def merge(results: dict, mode: str, cell: dict) -> None:
    r = results.setdefault(mode, {"speed": {}})
    for k, v in cell.items():
        if k != "speed":
            r[k] = v
    for B, row in cell["speed"].items():
        r["speed"].setdefault(B, []).append(row)


def main(argv=None) -> int:
    import sys
    import tempfile

    a = parse_args(argv)
    if a._role == "reference":
        with open(a._out, "w") as f:
            json.dump(reference(a), f)
        return 0
    if a._role == "cell":
        with open(a._state) as f:
            state = json.load(f)
        with open(a._out, "w") as f:
            json.dump(measure_cell(a, a._mode, a._rep, state), f)
        return 0

    raw = list(sys.argv[1:] if argv is None else argv)
    results: dict = {}
    with tempfile.TemporaryDirectory(prefix="wq_") as tmp:
        sp = os.path.join(tmp, "state.json")
        if a.isolate:
            state = _child(a, raw, "reference", sp, sp)
        else:
            state = reference(a)
        env = state["env"]
        env["isolated_loads"] = a.isolate
        print("environment:", json.dumps(env), flush=True)
        for rep in range(a.reps):
            modes = a.modes if rep % 2 == 0 else list(reversed(a.modes))
            for mode in modes:
                if a.isolate:
                    out = os.path.join(tmp, f"{mode}_{rep}.json")
                    cell = _child(a, raw, "cell", sp, out, mode, rep)
                else:
                    cell = measure_cell(a, mode, rep, state)
                merge(results, mode, cell)

    base = results.get("none")
    print(
        "\n| mode | weights MiB | perplexity | top-1 agreement | "
        + " | ".join(f"B={B} tok/s" for B in a.batches)
        + " |"
    )
    print("|---|---|---|---|" + "---|" * len(a.batches))
    for mode, r in results.items():
        cells = []
        for B in a.batches:
            runs = r["speed"][str(B)]
            ts = [x["tok_s"] for x in runs]
            cells.append(f"{statistics.fmean(ts):.1f} ({min(ts):.1f}–{max(ts):.1f})")
        agree = statistics.fmean(r["top1_agreement"])
        ppl = r["perplexity"]
        dppl = (
            f" ({(ppl / base['perplexity'] - 1) * 100:+.1f}%)"
            if base and mode != "none"
            else ""
        )
        print(
            f"| {mode} | {r['bytes'] / 2**20:.0f} | {ppl:.3f}{dppl} | {agree:.3f} | "
            + " | ".join(cells)
            + " |"
        )
    env["load_avg_end"] = os.getloadavg()
    out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"weight_quant{'_' + a.label if a.label else ''}.json",
    )
    with open(out, "w") as f:
        json.dump(
            {"environment": env, "args": vars(a), "results": results}, f, indent=2
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
