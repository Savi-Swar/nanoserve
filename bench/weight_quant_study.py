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
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    from bench.stepprof import environment, profile_batch
    from server.model import ModelRunner
    from server.weight_quant import model_bytes

    def load(mode):
        return ModelRunner(
            a.model,
            device=a.device,
            quant=None if mode == "none" else mode,
            group_size=a.group_size,
        )

    ref_model = load("none")
    env = environment(a, ref_model)
    print("environment:", json.dumps(env), flush=True)
    prompts = [render(ref_model.tokenizer, p) for p in PROMPTS]
    refs = [greedy(ref_model, p, a.gen) for p in prompts]
    free(ref_model)

    ctx_ids = None
    results = {}
    for rep in range(a.reps):
        modes = a.modes if rep % 2 == 0 else list(reversed(a.modes))
        for mode in modes:
            m = load(mode)
            m.warmup()
            r = results.setdefault(mode, {"speed": {}})
            if rep == 0:
                r["bytes"] = model_bytes(m.model)
                r["quant_report"] = m.quant_report
                r["perplexity"] = perplexity(m, PASSAGE)
                r["top1_agreement"] = [
                    agreement(m, p, ref) for p, ref in zip(prompts, refs)
                ]
                print(
                    f"{mode}: {r['bytes'] / 2**20:.0f} MiB, ppl {r['perplexity']:.3f}, "
                    f"agreement {statistics.fmean(r['top1_agreement']):.3f}",
                    flush=True,
                )
            if ctx_ids is None:
                ctx_ids = m.encode(PASSAGE)[:64]
            for B in a.batches:
                row = profile_batch(m, "paged", B, ctx_ids, a.steps, 3, 4)
                r["speed"].setdefault(str(B), []).append(
                    {
                        "step_ms_mean": row["step_ms_mean"],
                        "step_ms_min": row["step_ms_min"],
                        "step_ms_max": row["step_ms_max"],
                        "tok_s": row["tok_s"],
                        "load_avg": os.getloadavg()[0],
                    }
                )
                print(
                    f"  rep {rep} {mode} B={B}: {row['step_ms_mean']:.1f} ms/step "
                    f"({row['step_ms_min']:.1f}-{row['step_ms_max']:.1f}), "
                    f"{row['tok_s']:.1f} tok/s, load {os.getloadavg()[0]:.1f}",
                    flush=True,
                )
            free(m)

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
