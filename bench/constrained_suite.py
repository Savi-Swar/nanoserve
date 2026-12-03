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
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import statistics
import subprocess
import time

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
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            cwd=os.path.dirname(__file__),
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    env["git"] = git
    try:
        from bench.compare import foreign_processes, memory_state

        env["foreign_cpu"], env["foreign_mem"] = foreign_processes()
        env["swap_used_mb"], env["mem_available_mb"] = memory_state()
    except Exception:  # noqa: BLE001 - best effort
        pass
    return env


def run_suite(svc, cases: list[dict], max_tokens: int) -> dict:
    out = {"violations": [], "length_stops": 0, "errors": [], "per_case": []}
    toks = 0
    t0 = time.perf_counter()
    for c in cases:
        r = svc.generate(c["prompt"], max_tokens=max_tokens, schema=c["schema"])
        toks += r.get("tokens", 0)
        rec = {"id": c["id"], "finish": r.get("finish_reason"), "status": r["status"]}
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
    m = ModelRunner(a.model, device=a.device)
    m.warmup()
    svc = InferenceService(m, engine=a.engine, max_batch=8, num_blocks=512)
    try:
        res = run_suite(svc, cases, a.max_tokens)
        base = (
            baseline_rate(svc, cases, a.max_tokens, a.baseline) if a.baseline else None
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
        },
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


if __name__ == "__main__":
    raise SystemExit(main())
