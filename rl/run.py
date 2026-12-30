"""Command line for the RL runs (docs/rl_plan.md).

    python -m rl.run train --out runs/x [--backend nanoserve|hf] [--steps N] ...
    python -m rl.run bench --out runs/b [--rounds R] ...

**train:** GRPO on GSM8K train, with the trainer on --train-device and the
engine on --roll-device.
- It evaluates greedily on the held-out sets at the steps in --eval-at
  (step 0 is the base model).
- It writes steps.jsonl (one record per step, as each finishes),
  evals.jsonl (one record per evaluation, with per-problem results),
  config.json, and checkpoints at --save-at (fp16, or fp32 with
  --save-dtype fp32; into --save-dir, else --out).

**bench:** the two rollout backends on the same prompts, the same weights and
the same sampling settings.
- Rounds alternate nanoserve and HF in A B B A order inside each round.
- It reports completion tokens/s and seconds per batch, and writes one
  record per arm per round to bench.jsonl as each finishes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch


def _write(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _truncate(model, layers: int):
    """Keep the first `layers` decoder layers (a smoke test of the real
    tokenizer, embeddings and code paths at a fraction of the memory)."""
    if layers:
        model.model.layers = model.model.layers[:layers]
        model.config.num_hidden_layers = layers
        if getattr(model.config, "layer_types", None):
            model.config.layer_types = model.config.layer_types[:layers]
    return model


def _engine(model_name: str, device: str, dtype, layers: int = 0):
    from server.model import ModelRunner

    r = ModelRunner(model_name, device=device, dtype=dtype)
    _truncate(r.model, layers)
    return r


def _backend(name: str, runner, args):
    from rl import rollout

    if name == "nanoserve":
        return rollout.NanoserveRollout(
            runner,
            num_blocks=args.num_blocks,
            block_size=16,
            stop_every=args.stop_every,
        )
    if name == "hf":
        return rollout.HFRollout(runner.model, runner.tokenizer, batch=args.hf_batch)
    raise ValueError(name)


def _reward(name: str, train_set: str = "gsm8k"):
    from rl import tasks

    if name == "exact" and train_set == "math_l14":
        # MATH answers are expressions: the MATH checker (DECISIONS.md, D-P-1)
        return lambda text, prob, n: tasks.math_reward(text, prob)
    if name == "exact":
        return lambda text, prob, n: tasks.exact_reward(text, prob)
    if name == "format":
        return lambda text, prob, n: tasks.format_reward(text, prob)
    if name == "length":
        return lambda text, prob, n: tasks.length_reward(text, prob, n)
    raise ValueError(name)


def build_sets(args, source=None):
    """(training problems, {eval name: (problems, checker)}): the training set
    and the evaluation sets, each under args.prompt's template. ``source`` is
    rl.data unless a test passes its own loaders."""
    from rl import data, tasks

    source = source or data
    raw = source.math_l14() if args.train_set == "math_l14" else source.gsm8k("train")
    train_set = tasks.with_template(raw, args.prompt)
    evals = {
        "gsm8k": (
            tasks.with_template(source.gsm8k("test"), args.prompt),
            lambda t, p: tasks.exact_reward(t, p),
        )
    }
    if args.math500:
        evals["math500"] = (
            tasks.with_template(source.math500(), args.prompt),
            tasks.math_reward,
        )
    if args.eval_limit:
        evals = {k: (v[0][: args.eval_limit], v[1]) for k, v in evals.items()}
    return train_set, evals


def eval_settings(args, base: str, sampled: bool) -> tuple[str, float, float]:
    """(record name, temperature, top-p) of one evaluation: greedy under the
    set's own name, or sampled under <name>_sampled."""
    if sampled:
        return f"{base}_sampled", args.sample_temperature, args.sample_top_p
    return base, 0.0, 1.0


def cmd_train(args) -> int:
    from transformers import AutoModelForCausalLM

    from rl import evaluate, train

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = train.Config(
        prompts=args.prompts,
        group=args.group,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        lr=args.lr,
        clip=args.clip,
        micro=args.micro,
        seed=args.seed,
        steps=args.steps,
        std_norm=args.std_norm,
        dr_norm=not args.std_norm,
    )
    (out / "config.json").write_text(
        json.dumps({"args": vars(args), "cfg": asdict(cfg)}, indent=1)
    )
    half = (
        torch.float16 if args.roll_device.startswith(("cuda", "mps")) else torch.float32
    )
    engine = _engine(args.model, args.roll_device, half, args.layers)
    policy = _truncate(
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32),
        args.layers,
    ).to(args.train_device)
    backend = _backend(args.backend, engine, args)
    trainer = train.GRPOTrainer(
        policy,
        engine.tokenizer,
        backend,
        engine,
        _reward(args.reward, args.train_set),
        cfg,
    )
    # the in-loop comparison: the HF arm on its own engine, both synced every
    # step; steps alternate in A B B A blocks of --block steps
    schedule = []
    if args.alternate_steps:
        hf_engine = _engine(args.model, args.roll_device, half, args.layers)
        trainer.add_backend("hf", _backend("hf", hf_engine, args), hf_engine)
        names = ("main", "hf", "hf", "main")
        schedule = [names[(s // args.block) % 4] for s in range(args.alternate_steps)]
    train_set, evals = build_sets(args)
    eval_at = {int(s) for s in args.eval_at.split(",") if s != ""}
    sampled_at = {int(s) for s in args.sampled_at.split(",") if s != ""}
    save_at = {int(s) for s in args.save_at.split(",") if s != ""}
    save_dir = Path(args.save_dir) if args.save_dir else out
    save_dir.mkdir(parents=True, exist_ok=True)
    # evaluation always uses nanoserve greedy: the fast path, and the same
    # engine for every checkpoint. nanoserve switches its model's attention
    # implementation, so an HF-backend run evaluates on a second engine,
    # synced from the policy before each evaluation
    if args.backend == "nanoserve":
        ev_backend, ev_sync = backend, None
    else:
        from rl.sync import WeightSync

        ev_engine = _engine(args.model, args.roll_device, half, args.layers)
        ev_backend = _backend("nanoserve", ev_engine, args)
        ev_sync = WeightSync(policy, ev_engine, ev_backend.state)

    def run_evals(step: int, sampled: bool = False):
        if ev_sync is not None:
            ev_sync.sync()
        for base, (probs, fn) in evals.items():
            name, temperature, top_p = eval_settings(args, base, sampled)
            res = evaluate.evaluate(
                ev_backend,
                engine.tokenizer,
                probs,
                fn,
                name,
                args.eval_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            lo, hi = evaluate.bootstrap_ci(res.correct)
            rec = {
                "step": step,
                "set": name,
                "temperature": temperature,
                "top_p": top_p,
                "accuracy": res.accuracy,
                "ci95": [lo, hi],
                "n": len(res.correct),
                "mean_len": res.mean_len,
                "boxed_rate": res.boxed_rate,
                "seconds": res.seconds,
                "correct": res.correct,
            }
            _write(out / "evals.jsonl", rec)
            print(
                f"eval step {step} {name}: {res.accuracy:.4f} [{lo:.4f}, {hi:.4f}]",
                flush=True,
            )

    def save(step: int):
        tied = getattr(policy.config, "tie_word_embeddings", False)
        dtype = torch.float32 if args.save_dtype == "fp32" else torch.float16
        sd = {
            k: v.detach().to(dtype).cpu()
            for k, v in policy.state_dict().items()
            if not (tied and k == "lm_head.weight")  # the embedding, again
        }
        torch.save(sd, save_dir / f"policy_step{step}.pt")

    t_start = time.perf_counter()
    if 0 in eval_at:
        run_evals(0)
    if 0 in sampled_at:
        run_evals(0, sampled=True)
    for s in range(cfg.steps):
        trainer.use(schedule[s] if s < len(schedule) else "main")
        rec = trainer.step(s, train_set)
        d = asdict(rec)
        d["wall_s"] = time.perf_counter() - t_start
        if torch.cuda.is_available():
            d["mem_gb"] = {
                str(i): torch.cuda.max_memory_allocated(i) / 2**30
                for i in range(torch.cuda.device_count())
            }
        _write(out / "steps.jsonl", d)
        print(
            f"step {s} reward {rec.reward_mean:.3f} acc {rec.accuracy:.3f} len {rec.completion_len_mean:.0f}"
            f" roll {rec.rollout_s:.1f}s train {rec.train_s:.1f}s sync {rec.sync_s:.2f}s",
            flush=True,
        )
        if s + 1 in save_at:
            save(s + 1)
        if s + 1 in eval_at:
            run_evals(s + 1)
        if s + 1 in sampled_at:
            run_evals(s + 1, sampled=True)
        if args.deadline_s and time.perf_counter() - t_start > args.deadline_s:
            print(f"deadline: stopped after step {s}", flush=True)
            break
    return 0


def _gpu_mem(device) -> dict:
    """GPU memory on the rollout device, in GB: what is allocated and
    reserved now, and the peaks since the last reset (a batch's own peak
    when reset before it). Empty off CUDA."""
    if not str(device).startswith("cuda"):
        return {}
    g = 1 << 30
    return {
        "allocated_gb": torch.cuda.memory_allocated(device) / g,
        "reserved_gb": torch.cuda.memory_reserved(device) / g,
        "max_allocated_gb": torch.cuda.max_memory_allocated(device) / g,
        "max_reserved_gb": torch.cuda.max_memory_reserved(device) / g,
    }


def _reset_peak(device) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)


def cmd_bench(args) -> int:
    from rl import data, tasks
    from server.request import SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    half = (
        torch.float16 if args.roll_device.startswith(("cuda", "mps")) else torch.float32
    )
    engine = _engine(args.model, args.roll_device, half, args.layers)
    # each arm its own copy of the weights: nanoserve switches its model's
    # attention implementation, and HF must run the stock one
    hf_engine = _engine(args.model, args.roll_device, half, args.layers)
    arms = {
        "nanoserve": _backend("nanoserve", engine, args),
        "hf": _backend("hf", hf_engine, args),
    }
    probs = data.gsm8k("train")
    rng = random.Random(args.seed)
    params = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature)
    (out / "config.json").write_text(json.dumps({"args": vars(args)}, indent=1))
    # warm-up: full-size batches, the arms alternating, until warm_s has
    # passed (at least one batch per arm); recorded, not measured
    t_warm = time.perf_counter()
    k = 0
    while k < 2 or time.perf_counter() - t_warm < args.warm_s:
        arm = ("nanoserve", "hf")[k % 2]
        batch = rng.sample(probs, args.prompts)
        ids = [engine.tokenizer(p.prompt)["input_ids"] for p in batch]
        _reset_peak(engine.device)
        _, st = arms[arm].generate(ids, args.group, params)
        _write(
            out / "warm.jsonl",
            {
                "k": k,
                "arm": arm,
                "seconds": st.seconds,
                "t": time.perf_counter() - t_warm,
                "mem": _gpu_mem(engine.device),
            },
        )
        k += 1
    for rnd in range(args.rounds):
        batch = rng.sample(probs, args.prompts)
        ids = [engine.tokenizer(p.prompt)["input_ids"] for p in batch]
        for pos, arm in enumerate(("nanoserve", "hf", "hf", "nanoserve")):
            torch.manual_seed(args.seed * 1000 + rnd)
            if str(engine.device).startswith("cuda"):
                torch.cuda.synchronize()
            _reset_peak(engine.device)
            comps, st = arms[arm].generate(ids, args.group, params)
            rec = {
                "round": rnd,
                "pos": pos,
                "arm": arm,
                "seconds": st.seconds,
                "completion_tokens": st.completion_tokens,
                "generated_tokens": st.generated_tokens,
                "prompt_tokens": st.prompt_tokens,
                "tok_per_s": st.tok_per_s,
                "steps": st.steps,
                "rows": len(comps),
                "accuracy": sum(
                    tasks.exact_reward(
                        engine.tokenizer.decode(c, skip_special_tokens=True),
                        batch[i // args.group],
                    )
                    for i, c in enumerate(comps)
                )
                / len(comps),
                "mem": _gpu_mem(engine.device),
            }
            _write(out / "bench.jsonl", rec)
            print(
                f"round {rnd} {arm}: {st.seconds:.2f}s {st.tok_per_s:.0f} tok/s",
                flush=True,
            )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rl.run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
        p.add_argument(
            "--roll-device",
            default="cuda:1" if torch.cuda.device_count() > 1 else "cpu",
        )
        p.add_argument("--prompts", type=int, default=64)
        p.add_argument("--group", type=int, default=8)
        p.add_argument("--max-tokens", type=int, default=512)
        p.add_argument("--temperature", type=float, default=1.0)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument(
            "--num-blocks",
            type=int,
            default=int(os.environ.get("NANOSERVE_RL_BLOCKS", "8192")),
        )
        p.add_argument("--hf-batch", type=int, default=128)
        p.add_argument("--stop-every", type=int, default=8)
        p.add_argument("--layers", type=int, default=0, help="smoke: keep N layers")
    t = sub.choices["train"]
    t.add_argument(
        "--train-device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    t.add_argument("--backend", default="nanoserve", choices=["nanoserve", "hf"])
    t.add_argument("--reward", default="exact", choices=["exact", "format", "length"])
    t.add_argument("--steps", type=int, default=100)
    t.add_argument("--lr", type=float, default=1e-6)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--micro", type=int, default=4)
    t.add_argument(
        "--std-norm", action="store_true", help="the original GRPO normalizations"
    )
    t.add_argument("--eval-at", default="0")
    t.add_argument("--eval-limit", type=int, default=0)
    t.add_argument("--eval-tokens", type=int, default=512)
    t.add_argument("--math500", action="store_true")
    t.add_argument("--train-set", default="gsm8k", choices=["gsm8k", "math_l14"])
    t.add_argument("--prompt", default="boxed", choices=["boxed", "simple"])
    t.add_argument(
        "--sampled-at", default="", help="steps with a sampled evaluation too"
    )
    t.add_argument("--sample-temperature", type=float, default=1.0)
    t.add_argument("--sample-top-p", type=float, default=0.95)
    t.add_argument("--save-at", default="")
    t.add_argument("--save-dtype", default="fp16", choices=["fp16", "fp32"])
    t.add_argument("--save-dir", default="", help="checkpoints here, not --out")
    t.add_argument("--deadline-s", type=float, default=0)
    t.add_argument(
        "--alternate-steps", type=int, default=0, help="A B B A backends first"
    )
    t.add_argument("--block", type=int, default=2, help="steps per backend block")
    b = sub.choices["bench"]
    b.add_argument("--rounds", type=int, default=6)
    b.add_argument("--warm-s", type=float, default=0.0)
    args = ap.parse_args(argv)
    return cmd_train(args) if args.cmd == "train" else cmd_bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
