"""Host-side cost of a served speculative step, measured without a GPU.

The T4 runs put spec_graph's served step well above its offline step
(results/step_breakdown_t4.json): the verify forward is about 18 ms at batch 1,
while a served step takes about 24.6 ms. This bench measures what the host adds,
on a CPU, by keeping every host-side piece real and replacing only the GPU:

- the real HTTP server (ThreadingHTTPServer + make_handler), InferenceService
  (tokenize, detokenize, streaming, metrics) and BatchedSpecEngine's loop
  (admission, streaming, eviction) run in a server subprocess, and the real
  load client (bench.compare.closed_loop) drives it from this process;
- the state keeps spec_graph's host code (prompt lookup, virtual rows,
  acceptance), but the verify forward is a fixed wait and its argmax comes
  from an oracle: the greedy reference output of each prompt
  (results/grounded_edit_ref_cpu.json, which replays to the served T4 step
  counts). So acceptance and tokens per step are the T4's, exactly.

The wait either releases the GIL (time.sleep) or holds it (libc usleep
through ctypes.PyDLL). Which one a CUDA sync does depends on the call, so the
two bound the real case: holding it serializes the HTTP threads behind the
forward, releasing it lets them overlap.

Per step it reports the served interval (a request's decode time over its
verify steps), the same loop without the server (engine only), and the
forward wait itself; served minus wait is the host cost per step, and
served minus engine-only is what the server adds on top of the engine.

    python -m bench.hostprof --label mac
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "results", "grounded_edit_ref_cpu.json")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# spec_graph's verify step on a T4 (results/stepprof_t4_spec.json, the
# 'verify' phase, mean over repeats) at batch 1 and 4
FORWARD_MS = {1: 17.7, 4: 25.9}
# no prefill wait by default: the host cost alone (on the T4 a prefill also
# stalls the batch at concurrency 4; results/step_breakdown_t4.json counts
# that inside its serving share)
PREFILL_MS = 0.0


def _usleep_holding_gil():
    try:
        f = ctypes.PyDLL(None).usleep
    except (AttributeError, OSError):  # pragma: no cover - no libc usleep
        return None
    f.argtypes = [ctypes.c_uint]
    return f


_USLEEP = _usleep_holding_gil()


def wait(seconds: float, hold_gil: bool) -> float:
    """A stand-in for a GPU forward: about `seconds` of wall time, with the
    GIL released (time.sleep) or held (usleep called with the GIL). Returns
    the time it really took: timer slack stretches short sleeps (on macOS a
    20 ms sleep takes about 30 ms, and about 200 ms at background QoS), so
    the host cost is taken against the measured wait, not the nominal one."""
    if seconds <= 0:
        return 0.0
    t = time.perf_counter()
    if hold_gil and _USLEEP is not None:
        _USLEEP(int(seconds * 1e6))
    else:
        time.sleep(seconds)
    return time.perf_counter() - t


class StubRunner:
    """The parts of server.model.ModelRunner that the service and the
    speculative engine touch, with the real tokenizer and no weights."""

    def __init__(self, model_name: str = MODEL, tokenizer=None):
        import torch

        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.name = self.model_name = model_name
        self.tokenizer = tokenizer
        self.eos_id = tokenizer.eos_token_id
        self.device = torch.device("cpu")
        self.dtype = torch.float16
        self.weights_dtype = torch.float16
        self.quant = None
        self.tp = 1
        self.pipeline = False

    def encode(self, prompt: str) -> list[int]:
        return self.tokenizer(prompt, return_tensors=None)["input_ids"]

    def decode_text(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def sync(self):
        pass


def load_refs(path: str = REF) -> dict[tuple[int, ...], list[int]]:
    with open(path) as f:
        refs = json.load(f)
    return {
        tuple(p): list(o)
        for p, o in zip(refs["prompt_ids"], refs["output_ids"], strict=True)
    }


class OracleSpecState:
    """spec_graph's batch state with the forward replaced: drafts come from
    the real prompt lookup, the virtual rows and acceptance are
    SpecGraphState's own code, and the argmax of virtual row q of a row that
    has emitted m tokens is reference token m + q."""

    def __init__(
        self,
        model,
        refs,
        forward_s: float,
        prefill_s: float,
        hold_gil: bool,
        lookup: str | None = None,
        draft: int = 8,
        ngram: int = 3,
    ):
        from server.spec_draft import parse_lookup

        self.m = model
        self.refs = refs
        self.forward_s = forward_s
        self.prefill_s = prefill_s
        self.hold_gil = hold_gil
        self.draft_len = draft
        self.lookup = lookup or f"recent{ngram}"
        self._pick, self._n_max, self._n_min = parse_lookup(self.lookup)
        self.reqs, self.true_len, self.last_tok, self.active = [], [], [], []
        self.context: list[list[int]] = []
        self._out: list[list[int]] = []
        self.forwards = self.committed_tokens = 0
        self.draft_proposed = self.draft_accepted = 0
        self.graph_steps = 0
        self.row_steps = 0  # verify steps summed over rows
        self.wait_s = 0.0  # measured forward waits
        self.prefill_wait_s = 0.0

    # the host code under test, borrowed unchanged
    from server.spec_batched import SpecPagedState as _SP
    from server.spec_graph import SpecGraphState as _SG

    _lookup = _SP._lookup
    _virtual_rows = _SG._virtual_rows
    _accept = _SG._accept
    del _SP, _SG

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def any_active(self) -> bool:
        return any(self.active)

    def can_admit(self, req) -> bool:
        return True

    def add(self, reqs):
        for r in reqs:
            ids = list(r.input_ids(self.m))
            out = self.refs.get(tuple(ids))
            if out is None:
                raise KeyError("prompt not in the reference outputs")
            self.prefill_wait_s += wait(self.prefill_s, self.hold_gil)
            r.output_tokens.append(out[0])
            r.first_token_time = time.perf_counter()
            self.reqs.append(r)
            self.true_len.append(len(ids))
            self.last_tok.append(out[0])
            self.active.append(True)
            self.context.append(ids + [out[0]])
            self._out.append(out)

    def evict(self, rows):
        drop = set(rows)
        keep = [i for i in range(self.size) if i not in drop]
        for name in ("reqs", "true_len", "last_tok", "active", "context", "_out"):
            v = getattr(self, name)
            setattr(self, name, [v[i] for i in keep])

    def _drafts(self) -> list[list[int]]:
        out = []
        for i in range(self.size):
            r = self.reqs[i]
            d = self._lookup(self.context[i]) if self.active[i] else []
            out.append(d[: max(0, r.sampling.max_tokens - r.num_output - 1)])
        return out

    def step(self) -> list[int]:
        drafts = self._drafts()
        self.draft_proposed += sum(len(d) for d in drafts)
        tok, pos, src = self._virtual_rows(drafts)
        preds = []
        for i, d in enumerate(drafts):
            m, out = self.reqs[i].num_output, self._out[i]
            preds.extend(
                out[m + q] if m + q < len(out) else self.m.eos_id
                for q in range(1 + len(d))
            )
        self.row_steps += sum(self.active)
        self.wait_s += wait(self.forward_s, self.hold_gil)
        self.forwards += 1
        return self._accept(drafts, preds)


def oracle_engine(refs, forward_s, prefill_s, hold_gil):
    """An engine class the service can build by name: BatchedSpecEngine's
    loop over an OracleSpecState."""
    from server.engine import Engine
    from server.spec_batched import BatchedSpecEngine

    class OracleSpecEngine(BatchedSpecEngine):
        name = "spec_graph"

        def __init__(
            self,
            model,
            on_finish=None,
            on_token=None,
            on_event=None,
            max_batch=16,
            draft=8,
            ngram=3,
            lookup=None,
            **_,
        ):
            Engine.__init__(self, model, on_finish, on_token, on_event)
            self.max_batch = max_batch
            self.state = OracleSpecState(
                model, refs, forward_s, prefill_s, hold_gil, lookup, draft, ngram
            )

    return OracleSpecEngine


# --------------------------------------------------------------------------
# server subprocess
# --------------------------------------------------------------------------
def legacy_stream_close(service) -> None:
    """The stream close before the end marker: finish() only sets status and
    `done`, so the reader notices at its next poll timeout (up to
    _Stream.POLL after the last token). Lets one committed tree measure the
    fix's before and after."""

    def finish(self, status: str) -> None:
        self.status = status
        self.done.set()

    service._Stream.finish = finish


def server_cmd(a, gil: str, C: int, forward_ms: float) -> list[str]:
    """The stub server's command line for one (GIL mode, concurrency) cell."""
    cmd = [
        sys.executable, "-m", "bench.hostprof", "--serve",
        "--port", str(a.port), "--max-batch", str(C),
        "--forward-ms", str(forward_ms), "--prefill-ms", str(a.prefill_ms),
        "--gil", gil, "--lookup", a.lookup, "--refs", a.refs,
        "--model", a.model,
    ]  # fmt: skip
    if a.legacy_stream_close:
        cmd.append("--legacy-stream-close")
    return cmd


def serve(a) -> int:
    from http.server import ThreadingHTTPServer

    import server.service as service

    if a.legacy_stream_close:
        legacy_stream_close(service)
    refs = load_refs(a.refs)
    eng = oracle_engine(refs, a.forward_ms / 1e3, a.prefill_ms / 1e3, a.gil == "hold")
    service.ENGINES = {**service.ENGINES, "spec_graph": eng}
    svc = service.InferenceService(
        StubRunner(a.model),
        engine="spec_graph",
        max_batch=a.max_batch,
        max_queue=4 * a.max_batch + 8,
        num_blocks=64,
        spec_lookup=a.lookup,
    )
    base = service.make_handler(svc)

    class Handler(base):
        def do_GET(self):  # noqa: N802 - http.server's name
            if self.path != "/hostprof":
                return super().do_GET()
            st = svc.engine.state
            body = json.dumps(
                {
                    "forwards": st.forwards,
                    "row_steps": st.row_steps,
                    "wait_s": st.wait_s,
                    "prefill_wait_s": st.prefill_wait_s,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer.request_queue_size = 128
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    httpd.daemon_threads = True
    print(
        f"hostprof stub on {a.port} (max_batch={a.max_batch}, gil={a.gil})", flush=True
    )
    try:
        httpd.serve_forever()
    finally:
        svc.stop()
    return 0


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------
def replay_steps(refs: dict, lookup: str, draft: int = 8) -> int:
    """Verify steps over all prompts under `lookup` (bench.draft_sim.replay):
    the row-steps a served run takes, at any concurrency."""
    from bench.draft_sim import replay
    from server.spec_draft import match_lookup, parse_lookup

    pick, n_max, n_min = parse_lookup(lookup)

    def propose(ctx):
        return match_lookup(ctx, n_max, n_min, draft, pick)

    return sum(replay(list(p), o, propose)["steps"] for p, o in refs.items())


def engine_only(refs, C, forward_s, prefill_s, lookup, max_tokens) -> dict:
    """The same state and engine bookkeeping with no server: C rows kept
    full until every prompt is done; per-step wall time and the wait."""
    from server.request import Request, SamplingParams

    m = StubRunner.__new__(StubRunner)
    m.eos_id = -1
    st = OracleSpecState(m, refs, forward_s, prefill_s, False, lookup)
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)
    todo = [Request(i, "", sp, prompt_ids=list(p)) for i, p in enumerate(refs)]
    steps, t0 = 0, time.perf_counter()
    while todo or st.size:
        while todo and st.size < C:
            st.add([todo.pop(0)])
        done = st.step()
        steps += 1
        if done:
            st.evict(done)
    wall = time.perf_counter() - t0
    host = wall - st.wait_s - st.prefill_wait_s
    return {"steps": steps, "wall_s": wall, "host_ms_per_step": 1e3 * host / steps}


def measure(a) -> dict:
    from bench.compare import WORKLOADS, Server, ServerSpec, closed_loop

    refs = load_refs(a.refs)
    prompts = WORKLOADS["grounded-edit"]
    row_steps = replay_steps(refs, a.lookup)
    ok, mem = memory_gate()
    print(f"memory: {mem}", flush=True)
    if not ok and not a.ignore_memory:
        raise SystemExit(
            f"memory gate: {mem} (need >= 20% free and compressor <= 4 GB); "
            "wait, or --ignore-memory"
        )
    if not a.port:
        a.port = free_port()
    elif not port_is_free(a.port):
        # a live server there would answer the readiness check and take the load
        raise SystemExit(f"port {a.port} is in use")
    out = {
        "args": vars(a),
        "replay_row_steps": row_steps,
        "environment": {**_env(), "memory_at_start": mem},
        "cells": [],
    }
    for gil in a.gil_modes:
        for C in a.concurrency:
            fwd = FORWARD_MS[C] if C in FORWARD_MS else FORWARD_MS[4]
            cmd = server_cmd(a, gil, C, fwd)
            spec = ServerSpec(f"stub/{gil}", cmd, a.port)
            log = os.path.join(a.logdir, f"hostprof_{gil}_c{C}.log")
            runs = []
            with Server(spec, log) as srv:
                closed_loop(a.port, a.model, 1, a.warmup, a.max_tokens, 120, prompts)
                before = srv.spec_counters()
                for r in range(a.runs):
                    h0 = _hostprof(a.port)
                    samples, wall = closed_loop(
                        a.port, a.model, C, len(prompts), a.max_tokens, 300, prompts
                    )
                    bad = [s for s in samples if s.error]
                    if bad:
                        raise SystemExit(f"stub run failed: {bad[0].error}")
                    h1 = _hostprof(a.port)
                    dec = [s.t_end - s.t_first for s in samples]
                    per_req_steps = row_steps / len(prompts)
                    step_ms = 1e3 * statistics.fmean(dec) / per_req_steps
                    nf = h1["forwards"] - h0["forwards"]
                    wait_ms = 1e3 * (h1["wait_s"] - h0["wait_s"]) / nf
                    runs.append(
                        {
                            "run": r,
                            "wall_s": wall,
                            "forwards": nf,
                            "served_step_ms": step_ms,
                            "measured_wait_ms": wait_ms,
                            "host_ms_per_step": step_ms - wait_ms,
                            "ttft_p50_ms": 1e3
                            * statistics.median(s.t_first - s.t_send for s in samples),
                            "tokens": sum(s.completion_tokens for s in samples),
                        }
                    )
                    print(
                        f"  {gil} c{C} run {r}: served step {step_ms:.2f} ms "
                        f"(wait {wait_ms:.2f} ms, host {step_ms - wait_ms:.2f} ms)",
                        flush=True,
                    )
                ctr = {
                    k: v - before.get(k, 0.0) for k, v in srv.spec_counters().items()
                }
            eo = engine_only(
                refs, C, fwd / 1e3, a.prefill_ms / 1e3, a.lookup, a.max_tokens
            )
            hs = [x["host_ms_per_step"] for x in runs]
            out["cells"].append(
                {
                    "gil": gil,
                    "concurrency": C,
                    "forward_ms": fwd,
                    "prefill_ms": a.prefill_ms,
                    "runs": runs,
                    "host_ms_per_step": {
                        "mean": statistics.fmean(hs),
                        "min": min(hs),
                        "max": max(hs),
                    },
                    "engine_only": eo,
                    "spec_counters": ctr,
                }
            )
    return out


def memory_gate() -> tuple[bool, str]:
    """BENCH-PROTOCOL's memory rule: wait while `memory_pressure` reports
    under 20% free or the compressor holds more than 4 GB (low "unused" alone
    is normal on macOS: it is file cache). On Linux, MemAvailable under 20%
    of MemTotal."""
    import re
    import subprocess

    try:
        with open("/proc/meminfo") as f:
            kb = {ln.split(":")[0]: int(ln.split()[1]) for ln in f if ln.split()[1:]}
        pct = 100 * kb.get("MemAvailable", 0) / max(1, kb.get("MemTotal", 1))
        return pct >= 20, f"MemAvailable {pct:.0f}%"
    except OSError:
        pass

    def run(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout

    try:
        mp = run(["memory_pressure"])
        top = next(
            ln
            for ln in run(["top", "-l", "1"]).splitlines()
            if ln.startswith("PhysMem")
        )
    except (OSError, StopIteration, subprocess.SubprocessError):
        return True, "unknown"
    m = re.search(r"free percentage: (\d+)%", mp)
    free = int(m.group(1)) if m else 100
    c = re.search(r"(\d+)([MG]) compressor", top)
    comp = float(c.group(1)) * (1024 if c.group(2) == "G" else 1) if c else 0.0
    return free >= 20 and comp <= 4096, f"free {free}%, {top.strip()}"


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_is_free(port: int) -> bool:
    import socket

    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def _hostprof(port: int) -> dict:
    import http.client

    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/hostprof")
    out = json.loads(c.getresponse().read())
    c.close()
    return out


def _cpu_model() -> str:
    """The host CPU's model name (lscpu's 'Model name' on Linux, sysctl's
    brand string on macOS): a Kaggle CPU kernel may not run on the same
    CPU as a T4 kernel, so results name it."""
    import subprocess

    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _env() -> dict:
    import platform

    from bench.provenance import git_state

    return {
        "date": time.strftime("%Y-%m-%dT%H:%M%z"),
        "cpu_model": _cpu_model(),
        "python_implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "load_avg": os.getloadavg(),
        **git_state(),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--serve", action="store_true", help="run the stub server")
    p.add_argument(
        "--port", type=int, default=0, help="0 = a free port picked at start"
    )
    p.add_argument("--max-batch", type=int, default=1)
    p.add_argument("--forward-ms", type=float, default=FORWARD_MS[1])
    p.add_argument("--prefill-ms", type=float, default=PREFILL_MS)
    p.add_argument("--gil", choices=["hold", "release"], default="release")
    p.add_argument("--gil-modes", nargs="+", default=["release", "hold"])
    p.add_argument("--lookup", default="earliest2-6")
    p.add_argument("--refs", default=REF)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--label", default=None)
    p.add_argument(
        "--legacy-stream-close",
        action="store_true",
        help="serve with the pre-fix stream close (reader waits out its poll)",
    )
    p.add_argument("--ignore-memory", action="store_true", help="skip the memory gate")
    p.add_argument("--logdir", default=os.path.join(ROOT, "results", "compare_logs"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.serve:
        return serve(a)
    os.makedirs(a.logdir, exist_ok=True)
    res = measure(a)
    sfx = f"_{a.label}" if a.label else ""
    path = os.path.join(ROOT, "results", f"hostprof{sfx}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    for c in res["cells"]:
        h = c["host_ms_per_step"]
        print(
            f"{c['gil']:7s} c{c['concurrency']}: host {h['mean']:.2f} ms/step "
            f"({h['min']:.2f}-{h['max']:.2f}); engine only "
            f"{c['engine_only']['host_ms_per_step']:.2f} ms/step"
        )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
