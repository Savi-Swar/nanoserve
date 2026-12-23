"""Schema-violation suite for constrained decoding.

Generates N (prompt, schema) cases from a random schema generator (nested
objects, arrays with bounds, strings with maxLength, integers, numbers,
booleans, null, enums, const), decodes each through the real service with
`response_format`-style constraints, and validates every output with the
jsonschema library. The headline is the violation count, which must be 0;
the report also gives how many outputs were cut by max_tokens before the
document closed (a length stop is still schema-valid only by luck, so it is
reported separately), the constrained vs unconstrained decode rate, and the
machine state (load average, foreign processes) alongside.

    uv run python -m bench.constrained_suite --cases 1000 --device mps
    uv run python -m bench.constrained_suite --cases 20 --device cpu --model Qwen/Qwen2.5-0.5B

--concurrency N issues N requests at a time, so constrained rows share a
batch (the service batches them; a constrained row turns off the engine's
pipelined step for its batch). --ab-rounds R then times constrained against
plain decoding over the same cases: each round takes the next --ab-cases
cases, and runs them constrained and plain (ignore_eos, max_tokens = the
token count that case's constrained output had in the suite pass), so both
arms decode the same tokens per case. Even rounds run constrained first,
odd rounds plain first; the paired ratio per round is plain-over-constrained
wall time, reported per order.

    uv run python -m bench.constrained_suite --device cuda \\
        --engine paged_fused_graph --concurrency 8 --ab-rounds 8 --ab-cases 64

--host-cost N measures the constraint's host work alone, with no model: the
model's tokenizer, a fresh masker per case (as a fresh schema per request
runs), and random logits on the CPU, masked, argmaxed and advanced as the
engine does per row, for N cases. It reports microseconds per constrained
token, split into the mask lookup (apply) and the automaton step (advance).

    uv run python -m bench.constrained_suite --host-cost 200 --label mac
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import jsonschema

PROMPTS = [
    "Describe a person as JSON.",
    "The weather today.",
    "Write a poem about the sea.",
    "Summarize the meeting.",
    "List three colors.",
    "Give me a recipe.",
    "Tell me about Paris.",
    "What happened in 1969?",
    "Explain quicksort.",
    "Return the sensor reading.",
    "Who won the match?",
    "Describe your favorite book.",
]

KEYS = [
    "name", "age", "id", "title", "tags", "score", "ok", "city", "count",
    "items", "value", "kind", "label", "notes", "temperature", "active",
    "year", "author", "rating", "status", "meta", "lines", "x", "y",
]  # fmt: skip
WORDS = ["alpha", "beta", "gamma", "red", "green", "blue", "on", "off", "n/a"]


def random_schema(rng: random.Random, depth: int = 0) -> dict:
    """One schema inside the supported subset; nesting bounded by depth."""
    kinds = ["string", "integer", "number", "boolean", "null", "enum", "const"]
    if depth < 2:
        kinds += ["object", "object", "array"]
    k = rng.choice(kinds)
    if k == "string":
        return {"type": "string", "maxLength": rng.choice([8, 20, 60])}
    if k in ("integer", "number", "boolean", "null"):
        return {"type": k}
    if k == "enum":
        n = rng.randint(2, 4)
        pool = rng.choice([WORDS, [2, 3, 7, 42, 100], [True, False, None]])
        return {"enum": rng.sample(pool, min(n, len(pool)))}
    if k == "const":
        return {"const": rng.choice(WORDS + [0, 1, True, None])}
    if k == "array":
        lo = rng.choice([0, 0, 1, 2])
        return {
            "type": "array",
            "items": random_schema(rng, depth + 1),
            "minItems": lo,
            "maxItems": lo + rng.choice([0, 1, 2, 3]),
        }
    props = {}
    for key in rng.sample(KEYS, rng.randint(1, 4)):
        props[key] = random_schema(rng, depth + 1)
    return {"type": "object", "properties": props}


def make_cases(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        s = random_schema(rng)
        if s.get("type") not in ("object", "array"):
            s = {"type": "object", "properties": {rng.choice(KEYS): s}}
        cases.append({"id": i, "prompt": rng.choice(PROMPTS), "schema": s})
    return cases


def machine() -> dict:
    env = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
        "load_avg": os.getloadavg(),
    }
    from bench.provenance import git_state

    env.update(git_state())
    try:
        from bench.compare import foreign_processes, memory_state

        env["foreign_cpu"], env["foreign_mem"] = foreign_processes()
        env["swap_used_mb"], env["mem_available_mb"] = memory_state()
    except Exception:  # noqa: BLE001 - best effort
        pass
    return env


def _map(fn, items: list, concurrency: int) -> list:
    """fn over items, concurrency at a time; results in the items' order."""
    if concurrency <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(fn, items))


def run_suite(svc, cases: list[dict], max_tokens: int, concurrency: int = 1) -> dict:
    out = {"violations": [], "length_stops": 0, "errors": [], "per_case": []}
    toks = 0
    t0 = time.perf_counter()
    rs = _map(
        lambda c: svc.generate(c["prompt"], max_tokens=max_tokens, schema=c["schema"]),
        cases,
        concurrency,
    )
    for c, r in zip(cases, rs):
        toks += r.get("tokens", 0)
        rec = {
            "id": c["id"],
            "finish": r.get("finish_reason"),
            "status": r["status"],
            "tokens": r.get("tokens", 0),
        }
        if r["status"] != "done":
            out["errors"].append({**rec, "detail": r})
        try:
            doc = json.loads(r["text"])
            jsonschema.validate(doc, c["schema"])
        except (ValueError, jsonschema.ValidationError) as e:
            rec["violation"] = str(e)[:200]
            rec["text"] = r["text"]
            out["violations"].append(rec)
        if r.get("finish_reason") == "length":
            out["length_stops"] += 1
        out["per_case"].append(rec)
    out["seconds"] = time.perf_counter() - t0
    out["completion_tokens"] = toks
    out["tok_s"] = toks / out["seconds"] if out["seconds"] else 0.0
    return out


def _arm(
    svc,
    cases: list[dict],
    lengths: dict,
    constrained: bool,
    concurrency: int,
    max_tokens: int,
):
    """One timed pass over cases: constrained with the schema and the suite's
    max_tokens (the constraint's budget, so it decodes what the suite did),
    or plain with ignore_eos for exactly the tokens that output had."""

    def one(c):
        if constrained:
            return svc.generate(c["prompt"], max_tokens=max_tokens, schema=c["schema"])
        return svc.generate(c["prompt"], max_tokens=lengths[c["id"]], ignore_eos=True)

    t0 = time.perf_counter()
    rs = _map(one, cases, concurrency)
    sec = time.perf_counter() - t0
    toks = sum(r.get("tokens", 0) for r in rs)
    return {"seconds": sec, "tokens": toks, "tok_s": toks / sec if sec else 0.0}


AB_ORDER = (("constrained", "plain"), ("plain", "constrained"))


def ab_rounds(
    svc,
    cases: list[dict],
    lengths: dict,
    rounds: int,
    k: int,
    concurrency: int,
    max_tokens: int,
) -> dict:
    """Constrained against plain over the same cases, round r on cases
    [r*k, (r+1)*k), the first arm alternating by round. ratio is plain wall
    time over constrained wall time for the round: 1.0 means no cost."""
    out = []
    for r in range(rounds):
        part = cases[(r * k) % len(cases) :][:k]
        order = AB_ORDER[r % 2]
        arms = {
            a: _arm(svc, part, lengths, a == "constrained", concurrency, max_tokens)
            for a in order
        }
        out.append(
            {
                "round": r,
                "first": order[0],
                "cases": [c["id"] for c in part],
                **arms,
                "ratio": arms["plain"]["seconds"] / arms["constrained"]["seconds"],
            }
        )

    def mean(xs):
        return statistics.fmean(xs) if xs else None

    return {
        "rounds": out,
        "ratio_mean": mean([x["ratio"] for x in out]),
        "ratio_by_first": {
            a: mean([x["ratio"] for x in out if x["first"] == a])
            for a in ("constrained", "plain")
        },
        "tokens_equal": all(
            x["plain"]["tokens"] == x["constrained"]["tokens"] for x in out
        ),
    }


def host_cost(tokenizer, eos_id: int, cases: list[dict], max_tokens: int, seed=0):
    """Per constrained token, the host time of TokenConstraint.apply and
    .advance on random CPU logits, a fresh masker per case (cold cache). No
    model: what a row's constraint costs the engine's host thread per step."""
    import torch

    from server.constrained import TokenConstraint, TokenMasker, VocabIndex

    vocab = VocabIndex(tokenizer)
    gen = torch.Generator().manual_seed(seed)
    apply_s = advance_s = 0.0
    toks = 0
    per_case = []
    for c in cases:
        con = TokenConstraint(
            TokenMasker(None, c["schema"], eos_id, vocab=vocab), budget=max_tokens
        )
        n = 0
        while not con.done and n < max_tokens:
            logits = torch.randn(vocab.size, generator=gen)
            t0 = time.perf_counter()
            con.apply(logits)
            t1 = time.perf_counter()
            tok = int(logits.argmax())
            t2 = time.perf_counter()
            con.advance(tok)
            t3 = time.perf_counter()
            apply_s += t1 - t0
            advance_s += t3 - t2
            n += 1
        toks += n
        per_case.append({"id": c["id"], "tokens": n, "broken": con.broken})
    return {
        "cases": len(cases),
        "tokens": toks,
        "apply_us": 1e6 * apply_s / toks,
        "advance_us": 1e6 * advance_s / toks,
        "per_token_us": 1e6 * (apply_s + advance_s) / toks,
        "broken": sum(r["broken"] for r in per_case),
        "per_case": per_case,
    }


def baseline_rate(svc, cases: list[dict], max_tokens: int, n: int) -> float:
    toks, t0 = 0, time.perf_counter()
    for c in cases[:n]:
        r = svc.generate(c["prompt"], max_tokens=max_tokens, ignore_eos=True)
        toks += r.get("tokens", max_tokens)
    return toks / (time.perf_counter() - t0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--engine", default="paged")
    p.add_argument("--cases", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--baseline", type=int, default=20, help="unconstrained cases timed")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--ab-rounds", type=int, default=0)
    p.add_argument("--ab-cases", type=int, default=64)
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--host-cost", type=int, default=0, help="cases; no model")
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    import torch

    from server.model import ModelRunner
    from server.service import InferenceService

    cases = make_cases(a.cases, a.seed)
    env = machine()
    print("environment:", json.dumps(env), flush=True)
    if a.host_cost:
        return host_main(a, cases, env)
    m = ModelRunner(a.model, device=a.device)
    m.warmup()
    svc = InferenceService(m, engine=a.engine, max_batch=a.max_batch, num_blocks=512)
    ab = None
    try:
        res = run_suite(svc, cases, a.max_tokens, a.concurrency)
        base = (
            baseline_rate(svc, cases, a.max_tokens, a.baseline) if a.baseline else None
        )
        if a.ab_rounds:
            lengths = {r["id"]: max(1, r["tokens"]) for r in res["per_case"]}
            ab = ab_rounds(
                svc,
                cases,
                lengths,
                a.ab_rounds,
                a.ab_cases,
                a.concurrency,
                a.max_tokens,
            )
            print(
                f"ab: plain/constrained wall {ab['ratio_mean']:.3f} "
                f"(by first arm {ab['ratio_by_first']}), tokens equal "
                f"{ab['tokens_equal']}",
                flush=True,
            )
    finally:
        svc.stop()
    env_end = os.getloadavg()
    print(
        f"{a.cases} cases: {len(res['violations'])} schema violations, "
        f"{res['length_stops']} cut by max_tokens, {len(res['errors'])} errors; "
        f"constrained {res['tok_s']:.1f} tok/s"
        + (f" vs unconstrained {base:.1f} tok/s" if base else "")
        + f"; load {env['load_avg'][0]:.1f} -> {env_end[0]:.1f}",
        flush=True,
    )
    for v in res["violations"][:10]:
        print("  violation:", v)
    depth = statistics.fmean(len(json.dumps(c["schema"])) for c in cases)
    report = {
        "environment": {**env, "load_avg_end": env_end, "torch": torch.__version__},
        "args": vars(a),
        "summary": {
            "cases": a.cases,
            "violations": len(res["violations"]),
            "length_stops": res["length_stops"],
            "errors": len(res["errors"]),
            "constrained_tok_s": res["tok_s"],
            "unconstrained_tok_s": base,
            "mean_schema_chars": depth,
            "engine": getattr(svc, "engine_name", a.engine),
        },
        "ab": ab,
        "violations": res["violations"],
        "errors": res["errors"],
        "per_case": res["per_case"],
    }
    out = a.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"constrained_suite{'_' + a.label if a.label else ''}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {out}")
    return 1 if res["violations"] or res["errors"] else 0


def host_main(a, cases: list[dict], env: dict) -> int:
    import platform

    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    eos = tok.eos_token_id
    res = host_cost(tok, eos, cases[: a.host_cost], a.max_tokens, a.seed)
    print(
        f"host cost over {res['cases']} cases, {res['tokens']} tokens: "
        f"{res['per_token_us']:.0f} us per constrained token (apply "
        f"{res['apply_us']:.0f}, advance {res['advance_us']:.0f}); "
        f"{res['broken']} broken",
        flush=True,
    )
    report = {
        "environment": {
            **env,
            "load_avg_end": os.getloadavg(),
            "torch": torch.__version__,
            "cpu": platform.processor() or platform.machine(),
        },
        "args": vars(a),
        "host_cost": res,
    }
    out = a.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"constrained_host_cost{'_' + a.label if a.label else ''}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {out}")
    return 1 if res["broken"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
