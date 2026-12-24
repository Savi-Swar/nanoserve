"""Go/no-go check for an EAGLE-style draft head (docs/spec_eagle_check_t4.md).

Speculative decoding's best measured row drafts with a whole 0.5B model: 6.08
ms a drafted token on a T4, which is most of a round. An EAGLE-style head
(server/spec_eagle.py) drafts with one decoder layer on the target's own
last feature. Whether that is worth building into the engine is two numbers:
how many of its drafts the target accepts, and what a head step costs. This
script measures both without building the engine.

    data    the target's greedy continuations (EOS ignored, as the served
            measure decodes) of prompts from three public datasets, with the
            feature at every position
    costs   CUDA only (--part costs). Through the engine's compiled graphed decode step:
            the target's plain step without and with the skinny-GEMM table,
            its verify forward of 1 .. k + 1 rows with the table, and a
            one-layer cut of the target with the table (the head's shape
            without its fuse projection)
    train   the head on those features for a fixed time, replayed on held-out
            prompts every --eval-every seconds
    final   an offline replay of speculative rounds on the nine scored
            prompts of bench.spec_draft_study and on held-out prompts of each
            dataset: tokens a round at draft lengths 2 .. 6

Each part writes its JSON as it finishes; result.json holds all of them and is
scored by bench/spec_eagle_check_summary.py. No dataset text is written.

    uv run python scripts/spec_eagle_check.py --device cuda --out results/x
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# (group, dataset, revision, file): pinned, public, read at run time only
SOURCES = (
    (
        "code",
        "sahil2801/CodeAlpaca-20k",
        "152bb5e9a29651266b018106053980070a0521a1",
        "code_alpaca_20k.json",
    ),
    (
        "sql",
        "b-mc2/sql-create-context",
        "9d80a6a118b838d9defc3798d659a54a2ac2ff37",
        "sql_create_context_v4.json",
    ),
    (
        "prose",
        "databricks/databricks-dolly-15k",
        "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        "databricks-dolly-15k.jsonl",
    ),
)
KS = (2, 3, 4, 5, 6)
CURVE_K = 4  # the draft length the training curve is read at
WORD = re.compile(r"[a-z]{5,}")


def source_prompts(group: str, rows: list[dict]) -> list[str]:
    """One user prompt per dataset row, in file order."""
    out = []
    for r in rows:
        if group == "code":
            extra = (r.get("input") or "").strip()
            if extra.replace(" ", "").lower() == "<noinput>":
                extra = ""  # the dataset's marker for no input
            text = r["instruction"].strip() + (f"\n\n{extra}" if extra else "")
        elif group == "sql":
            text = (
                f"Write a SQL query that answers this question: {r['question'].strip()}"
                f"\nTables: {r['context'].strip()}"
            )
        else:
            if (r.get("context") or "").strip():
                continue  # the answer is read off a passage: mostly copying
            text = r["instruction"].strip()
        if text:
            out.append(text)
    return out


def read_rows(path: pathlib.Path) -> list[dict]:
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def words(text: str) -> frozenset[str]:
    return frozenset(WORD.findall(text.lower()))


def near(prompt: str, scored: list[frozenset[str]]) -> bool:
    """True when the prompt shares at least half of some scored prompt's
    words of five letters or more: too close to a prompt the check scores."""
    w = words(prompt)
    return any(s and 2 * len(w & s) >= len(s) for s in scored)


def count_near(prompts, scored) -> int:
    """How many of the prompts equal a scored prompt or are near one."""
    sw = [words(s) for s in scored]
    exact = set(scored)
    return sum(1 for p in prompts if p in exact or near(p, sw))


def pick(prompts, n_train: int, n_held: int, seed: int, scored, length, max_len: int):
    """Shuffle with `seed`, drop repeats, prompts near a scored one and
    prompts over max_len tokens; the first n_train are trained on, the next
    n_held held out."""
    order = list(range(len(prompts)))
    random.Random(seed).shuffle(order)
    sw = [words(s) for s in scored]
    seen, kept = set(), []
    for i in order:
        if len(kept) == n_train + n_held:
            break
        p = prompts[i]
        if p in seen or near(p, sw) or length(p) > max_len:
            continue
        seen.add(p)
        kept.append(p)
    return kept[:n_train], kept[n_train : n_train + n_held]


def load_sources(cache_dir: str | None) -> dict[str, list[str]]:
    from huggingface_hub import hf_hub_download

    out = {}
    for group, repo, rev, name in SOURCES:
        path = hf_hub_download(
            repo, name, repo_type="dataset", revision=rev, cache_dir=cache_dir
        )
        out[group] = source_prompts(group, read_rows(pathlib.Path(path)))
    return out


def collect(runner, prompts: list[list[int]], max_tokens: int, batch: int) -> list:
    """Greedy continuations (EOS ignored, max_tokens each) and the feature at
    every position. One dict per prompt, in order: tokens [T], feats [T, d]
    (the model's dtype, on its device), labels [T] (the LM head's argmax on
    each feature), start (the first generated index)."""
    import torch

    hf = runner.model
    dev = hf.get_input_embeddings().weight.device
    pad = runner.tokenizer.pad_token_id or 0
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list = [None] * len(prompts)
    with torch.no_grad():
        for lo in range(0, len(order), batch):
            idx = order[lo : lo + batch]
            L = max(len(prompts[i]) for i in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long, device=dev)
            mask = torch.zeros((len(idx), L), dtype=torch.long, device=dev)
            for r, i in enumerate(idx):
                n = len(prompts[i])
                ids[r, L - n :] = torch.tensor(prompts[i], device=dev)
                mask[r, L - n :] = 1
            # the body, then the LM head on the last position alone: the
            # whole model would write vocabulary-wide logits for every
            # prompt position
            o = hf.model(input_ids=ids, attention_mask=mask, use_cache=True)
            past = o.past_key_values
            nxt = hf.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
            gen = [nxt]
            for _ in range(max_tokens - 1):
                mask = torch.cat([mask, mask.new_ones((len(idx), 1))], dim=1)
                o = hf.model(
                    input_ids=nxt[:, None],
                    attention_mask=mask,
                    past_key_values=past,
                    use_cache=True,
                )
                past = o.past_key_values
                nxt = hf.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
                gen.append(nxt)
            gen = torch.stack(gen, dim=1)
            del past, o
            # the features, teacher-forced over prompt + continuation with
            # the padding moved to the right (a causal model never reads it)
            T = L + max_tokens
            full = torch.full((len(idx), T), pad, dtype=torch.long, device=dev)
            for r, i in enumerate(idx):
                n = len(prompts[i])
                full[r, :n] = ids[r, L - n :]
                full[r, n : n + max_tokens] = gen[r]
            feats = hf.model(input_ids=full).last_hidden_state
            for r, i in enumerate(idx):
                n = len(prompts[i]) + max_tokens
                f = feats[r, :n].clone()
                labels = torch.cat(
                    [hf.lm_head(f[c : c + 512]).argmax(-1) for c in range(0, n, 512)]
                )
                out[i] = {
                    "tokens": full[r, :n].clone(),
                    "feats": f,
                    "labels": labels,
                    "start": len(prompts[i]),
                }
            if lo and (lo // batch) % 10 == 0:
                print(f"collect: {lo}/{len(order)} prompts", flush=True)
    return out


def tf_agreement(data: list) -> float:
    """Share of generated tokens that the teacher-forced features' argmax
    gives back: under 1 only through float ties between the two forwards."""
    hit = n = 0
    for d in data:
        s = d["start"]
        hit += int((d["labels"][s - 1 : -1] == d["tokens"][s:]).sum())
        n += d["tokens"].shape[0] - s
    return hit / max(n, 1)


def batches(data: list, batch_tokens: int, rng: random.Random):
    """Shuffled batches of whole sequences, about batch_tokens positions
    each, right-padded: feats, tokens, labels, mask."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    order = list(range(len(data)))
    rng.shuffle(order)
    group, n = [], 0
    for i in order + [None]:
        if i is not None:
            group.append(data[i])
            n += data[i]["tokens"].shape[0]
            if n < batch_tokens:
                continue
        if group:
            lens = torch.tensor([d["tokens"].shape[0] for d in group])
            mask = torch.arange(int(lens.max()))[None, :] < lens[:, None]
            yield (
                pad_sequence([d["feats"] for d in group], batch_first=True),
                pad_sequence([d["tokens"] for d in group], batch_first=True),
                pad_sequence([d["labels"] for d in group], batch_first=True),
                mask.to(group[0]["tokens"].device),
            )
        group, n = [], 0


def replay_groups(head, lm, embed, groups: dict, ks) -> dict:
    """bench-style totals per group and draft length: rounds, tokens,
    accept_at, and tokens_per_round."""
    from server.spec_eagle import replay

    out = {}
    for g, seqs in groups.items():
        tot = {
            k: {"rounds": 0, "tokens": 0, "accept_at": [[0, 0] for _ in range(k)]}
            for k in ks
        }
        for d in seqs:
            got = replay(
                head, lm, embed, d["feats"].float(), d["tokens"], d["start"], ks
            )
            for k in ks:
                tot[k]["rounds"] += got[k]["rounds"]
                tot[k]["tokens"] += got[k]["tokens"]
                for j, (h, t) in enumerate(got[k]["accept_at"]):
                    tot[k]["accept_at"][j][0] += h
                    tot[k]["accept_at"][j][1] += t
        for k in ks:
            tot[k]["tokens_per_round"] = tot[k]["tokens"] / max(tot[k]["rounds"], 1)
        out[g] = {str(k): tot[k] for k in ks}
    return out


def train(head, lm_w, embed, data, held: dict, a, write) -> dict:
    """Train the head for a.train_seconds (or a.max_steps), replaying the
    held-out groups at CURVE_K every a.eval_every seconds. `write` gets the
    curve after every evaluation."""
    import torch
    import torch.nn.functional as F

    from server.spec_eagle import eagle_loss, head_inputs

    dev = lm_w.device
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    opt = torch.optim.AdamW(
        head.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0
    )
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    # the features' spread, for the input noise (EAGLE trains the head on
    # features with uniform noise, so its own errors at draft time are less
    # foreign to it)
    sample = torch.cat([d["feats"][-64:].float() for d in data[:64]])
    f_std = float(sample.std())

    def lm(x):
        return F.linear(x.to(lm_w.dtype) if not amp else x, lm_w)

    def lm_eval(x):
        return F.linear(x.to(lm_w.dtype), lm_w)

    curve, log = [], []
    t0 = time.time()
    next_eval = a.eval_every
    step = epoch = 0
    done = False
    while not done:
        epoch += 1
        for feats, tokens, labels, mask in batches(data, a.batch_tokens, rng):
            elapsed = time.time() - t0
            frac = (
                step / a.max_steps if a.max_steps else elapsed / max(a.train_seconds, 1)
            )
            if frac >= 1:
                done = True
                break
            warm = min(1.0, (step + 1) / max(a.warmup, 1))
            lr = a.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            fi, ei, fo = head_inputs(feats.float(), tokens, embed)
            if a.noise:
                fi = fi + (torch.rand_like(fi) - 0.5) * 2 * a.noise * f_std
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                pred = head(fi, ei.float())
                loss, st = eagle_loss(
                    pred, fo, lm, mask[:, 1:], labels=labels[:, 1:], chunk=a.chunk
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head.parameters(), a.clip)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % a.log_every == 0 or step == 1:
                row = {
                    "step": step,
                    "epoch": epoch,
                    "s": round(time.time() - t0, 1),
                    "lr": lr,
                    "loss": float(loss.detach()),
                    **st,
                }
                log.append(row)
                print("train:", json.dumps(row), flush=True)
            if not a.max_steps and time.time() - t0 >= next_eval:
                next_eval += a.eval_every
                head.eval()
                te = time.time()
                got = replay_groups(head, lm_eval, embed, held, (CURVE_K,))
                head.train()
                curve.append(
                    {
                        "step": step,
                        "s": round(te - t0, 1),
                        "eval_s": round(time.time() - te, 1),
                        "tokens_per_round": {
                            g: v[str(CURVE_K)]["tokens_per_round"]
                            for g, v in got.items()
                        },
                    }
                )
                print("curve:", json.dumps(curve[-1]), flush=True)
                write({"k": CURVE_K, "curve": curve, "log": log})
    return {
        "steps": step,
        "epochs": epoch,
        "seconds": round(time.time() - t0, 1),
        "feature_std": f_std,
        "k": CURVE_K,
        "curve": curve,
        "log": log,
    }


def measure_costs(runner, name: str, ids: list[int], reps: int, write) -> dict:
    """The engine's compiled graphed forwards on one context (CUDA). Each
    cell is written as it lands; a cell that fails records its error."""
    import torch
    from spec_draft_profile import graph_costs, verify_costs

    from server import decode_gemm
    from server.model import ModelRunner
    from server.spec_draft import GraphedDrafter, GraphedVerifier
    from server.spec_eagle import one_layer

    out: dict = {"reps": reps, "context_len": len(ids) + 64}

    def cell(key, fn):
        try:
            out[key] = fn()
        except Exception as e:  # recorded; the scorer voids a missing cell
            out[f"{key}_error"] = f"{type(e).__name__}: {e}"[:400]
        print("costs:", key, json.dumps(out.get(key, out.get(f"{key}_error")))[:300])
        write(out)
        torch.cuda.empty_cache()

    def plain(m):
        g = GraphedDrafter(m, compile=True)
        try:
            return graph_costs(g, ids, reps, warm=64)["draft_step_ms"]
        finally:
            g.release()

    def verify():
        v = GraphedVerifier(runner, max_k=max(KS), compile=True)
        v.release()
        return verify_costs(v, ids, max(KS) + 1, reps, warm=64)["verify_ms"]

    def table(m):
        h = decode_gemm.apply(m, merge=False)
        return {
            "entries": h.table_entries,
            "default": h.table_default,
            "modules": len(h.gemv_modules),
            "notes": list(h.notes),
        }

    def head_step():
        one = one_layer(ModelRunner(name, device=runner.device, dtype=runner.dtype))
        out["head_gemv"] = table(one)
        return plain(one)

    cell("plain_step_ms", lambda: plain(runner))
    cell("gemv", lambda: table(runner))
    cell("plain_step_table_ms", lambda: plain(runner))
    cell("verify_table_ms", verify)
    cell("head_step_ms", head_step)
    # the baseline once more, last: the scorer voids a session where the two
    # table-on medians disagree (bench/spec_eagle_check_summary.py)
    cell("plain_step_table_again_ms", lambda: plain(runner))
    return out


def environment() -> dict:
    from spec_draft_profile import gpu_name

    from bench.provenance import git_state

    return {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu_name(),
        "load_avg": os.getloadavg(),
        **git_state(),
    }


def run(runner, sources: dict[str, list[str]], scored: dict, a) -> dict:
    """Every part on a loaded target. sources: {group: [prompt text]};
    scored: {group: [prompt text]} (bench.spec_draft_study.PROMPTS)."""
    import torch

    from bench.spec_draft_study import render
    from server.spec_eagle import EagleHead

    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def write(name):
        def go(doc):
            (out_dir / name).write_text(json.dumps(doc, indent=1) + "\n")

        return go

    tok, hf = runner.tokenizer, runner.model
    res: dict = {"args": vars(a), "environment": environment(), "ks": list(KS)}
    flat = [p for ps in scored.values() for p in ps]
    counts = {"code": a.train_code, "sql": a.train_sql, "prose": a.train_prose}
    t0 = time.time()
    train_ids, held_ids, picked, trained_on = [], {}, {}, []
    for g, prompts in sources.items():
        tr, he = pick(
            prompts,
            counts[g],
            a.held,
            a.seed,
            flat,
            lambda p: len(render(tok, p)),
            a.max_prompt_tokens,
        )
        picked[g] = {"available": len(prompts), "train": len(tr), "held": len(he)}
        trained_on += tr
        train_ids += [render(tok, p) for p in tr]
        held_ids[f"held_{g}"] = [render(tok, p) for p in he]
    data = collect(runner, train_ids, a.max_tokens, a.gen_batch)
    held = {
        g: collect(runner, ids, a.max_tokens, a.gen_batch)
        for g, ids in held_ids.items()
    }
    for g, ps in scored.items():
        held[f"scored_{g}"] = collect(
            runner, [render(tok, p) for p in ps], a.max_tokens, a.gen_batch
        )
    res["data"] = {
        "picked": picked,
        "train_sequences": len(data),
        # counted here against every scored prompt, not inside pick
        "train_near_scored": count_near(trained_on, flat),
        "train_positions": sum(d["tokens"].shape[0] for d in data),
        "train_generated": len(data) * a.max_tokens,
        "held_sequences": {g: len(v) for g, v in held.items()},
        "teacher_forced_agreement": tf_agreement(data),
        "teacher_forced_agreement_scored": tf_agreement(
            [d for g, v in held.items() if g.startswith("scored_") for d in v]
        ),
        "seconds": round(time.time() - t0, 1),
    }
    print("data:", json.dumps(res["data"]), flush=True)
    write("data.json")(res["data"])

    dev = hf.get_input_embeddings().weight.device
    embed = hf.get_input_embeddings()
    amp = dev.type == "cuda"
    lm_w = hf.lm_head.weight.detach()
    if not amp:
        lm_w = lm_w.float()  # no gradient scaling off CUDA: a float32 copy
    torch.manual_seed(a.seed)
    head = EagleHead(hf.config).init_from(hf, last_layer=a.init_last_layer).to(dev)
    res["head_params"] = sum(p.numel() for p in head.parameters())
    res["train"] = train(head, lm_w, embed, data, held, a, write("curve.json"))
    head.eval()

    def lm_eval(x):
        return torch.nn.functional.linear(x.to(lm_w.dtype), lm_w)

    t0 = time.time()
    res["replay"] = replay_groups(head, lm_eval, embed, held, KS)
    res["replay_seconds"] = round(time.time() - t0, 1)
    for g, v in res["replay"].items():
        print(
            "replay:",
            g,
            json.dumps({k: round(x["tokens_per_round"], 3) for k, x in v.items()}),
            flush=True,
        )
    if a.save_head:
        torch.save({k: v.half() for k, v in head.state_dict().items()}, a.save_head)
    write("result.json")(res)
    return res


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-code", type=int, default=2400)
    p.add_argument("--train-sql", type=int, default=1200)
    p.add_argument("--train-prose", type=int, default=1200)
    p.add_argument("--held", type=int, default=24, help="held-out prompts a dataset")
    p.add_argument("--max-prompt-tokens", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--gen-batch", type=int, default=32)
    p.add_argument("--train-seconds", type=float, default=1500.0)
    p.add_argument("--max-steps", type=int, default=0, help="steps, not seconds")
    p.add_argument("--eval-every", type=float, default=300.0)
    p.add_argument("--batch-tokens", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=2048, help="LM-head rows at once")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--init-last-layer", action="store_true")
    p.add_argument(
        "--part",
        choices=("check", "costs", "all"),
        default="all",
        help="check: data, train and replay; costs: the timed forwards (CUDA); "
        "all: check, then costs. A session runs costs in its own process "
        "first, so the model the data comes from is untouched",
    )
    p.add_argument("--save-head", default=None, help="write the head here (fp16)")
    p.add_argument("--data-cache", default=None, help="where the datasets download")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    from bench.spec_draft_study import PROMPTS, render
    from server.model import ModelRunner

    runner = ModelRunner(a.target, device=a.device)
    runner.warmup()
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.part != "costs":
        run(runner, load_sources(a.data_cache), PROMPTS, a)
    if a.part != "check":
        if not str(runner.device).startswith("cuda"):
            raise SystemExit("--part costs needs CUDA")
        first = render(runner.tokenizer, next(iter(PROMPTS.values()))[0])

        def write(doc):
            doc = {"environment": environment(), **doc}
            (out_dir / "costs.json").write_text(json.dumps(doc, indent=1) + "\n")

        measure_costs(runner, a.target, first, a.reps, write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
