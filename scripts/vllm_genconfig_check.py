"""What vLLM decodes with when a request sets only temperature 0.

bench.compare's requests set temperature 0, max_tokens and ignore_eos and
nothing else, so every other sampling parameter is the server's default.
vLLM takes those defaults from the model's generation_config.json unless it
is started with --generation-config vllm. Two checks, neither needs a GPU:

resolve (run it in the vLLM venv): asks vLLM's own code. For each of
--generation-config auto (vLLM's default) and vllm it builds the ModelConfig,
reads the default sampling parameters vLLM takes from it
(get_diff_sampling_param), and resolves two /v1/completions requests to
their SamplingParams: one that sets only temperature 0 (what bench.compare
sent before), and one that also sets repetition_penalty 1.0 (what it sends
to vLLM now).

    /path/to/venv-vllm/bin/python scripts/vllm_genconfig_check.py resolve \\
        --out results/vllm_genconfig_check.json

scan: reads saved vLLM server logs for the warning vLLM prints at startup
when a model's generation_config.json overrides its defaults, and records
the line from each log that has it.

    python scripts/vllm_genconfig_check.py scan DIR [DIR ...] \\
        --out results/vllm_genconfig_warnings.json
"""

from __future__ import annotations

import argparse
import json
import os
import re

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODES = ("auto", "vllm")
FIELDS = ("repetition_penalty", "temperature", "top_p", "top_k")
WARNING = "sampling parameters have been overridden by the model's"
_PARAMS = re.compile(r"`(\{.*?\})`")


def resolve(model: str) -> dict:
    """mode -> the defaults vLLM takes from the model, and the sampling
    parameters of a temperature-0 completion request under them."""
    from vllm.config import ModelConfig
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest

    out = {}
    for mode in MODES:
        defaults = ModelConfig(model=model, generation_config=mode)
        defaults = defaults.get_diff_sampling_param()
        req = CompletionRequest(
            model=model, prompt="hi", temperature=0, max_tokens=8, ignore_eos=True
        )
        sp = req.to_sampling_params(8, defaults)
        # the same request with the penalty named, as bench.compare sends it
        pin = CompletionRequest(
            model=model,
            prompt="hi",
            temperature=0,
            max_tokens=8,
            ignore_eos=True,
            repetition_penalty=1.0,
        ).to_sampling_params(8, defaults)
        out[mode] = {
            "server_defaults": dict(defaults),
            "request": {k: getattr(sp, k) for k in FIELDS},
            "request_pinned": {k: getattr(pin, k) for k in FIELDS},
        }
    return out


def warning_line(path: str) -> str | None:
    """The first line of a server log carrying vLLM's override warning."""
    with open(path, errors="replace") as f:
        for line in f:
            if WARNING in line:
                return line.strip()
    return None


def scan(dirs: list[str]) -> dict:
    """Every vllm*.log under `dirs`: its warning line, or None. Paths are
    recorded relative to the directory they were found under."""
    logs = []
    for d in dirs:
        base = os.path.dirname(os.path.abspath(d))
        for root, _, files in sorted(os.walk(d)):
            for name in sorted(files):
                if name.startswith("vllm") and name.endswith(".log"):
                    path = os.path.join(root, name)
                    line = warning_line(path)
                    m = _PARAMS.search(line or "")
                    logs.append(
                        {
                            "log": os.path.relpath(path, base),
                            "warning": line,
                            "params": m.group(1) if m else None,
                        }
                    )
    return {
        "logs": logs,
        "n_logs": len(logs),
        "n_with_warning": sum(x["warning"] is not None for x in logs),
        "n_sessions": len({x["log"].split(os.sep)[0] for x in logs}),
        "params_seen": sorted({x["params"] for x in logs if x["params"]}),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve")
    r.add_argument("--model", default=MODEL)
    r.add_argument("--out", required=True)
    s = sub.add_parser("scan")
    s.add_argument("dirs", nargs="+")
    s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "resolve":
        import vllm

        res = {
            "vllm": vllm.__version__,
            "model": args.model,
            "modes": resolve(args.model),
        }
    else:
        res = scan(args.dirs)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "logs"}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
