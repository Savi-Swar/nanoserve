"""Build the static results page (GitHub Pages) from the committed results.

    python3 bench/site.py --out _site [--commit SHA]

Writes ``_site/index.html`` and copies every results file the page reads into
``_site/results/``, so each number on the page can be traced to a file. Every
number is computed from committed JSON in ``results/``; nothing is typed in.

Where the README states the same quantity, the page computes it with the
README's own expression: ``tests/readme_numbers.json`` maps each README number
to an ``expr`` over committed files and a ``fmt``. The page builds the same
expression strings, and when one is in the manifest it formats the value with
the manifest's ``fmt``, so the page and the README agree by construction.
``tests/test_site.py`` checks that, plus the Mac table against the README's
generated block.

A missing results file turns its section into "not recorded yet" instead of
failing the build. Standard library only, so the Pages job needs no torch.
"""

from __future__ import annotations

import argparse
import datetime
import decimal
import html
import json
import re
import shutil
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/Savi-Swar/nanoserve"
UPTIME_STATUS = f"{REPO}/blob/uptime/uptime/STATUS.md"

STYLE = """
body{font:15px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1b1f23}
h1{font-size:1.7rem}h4{font-size:.95rem;margin:1rem 0 .2rem}h2{font-size:1.25rem;margin-top:2.2rem;border-bottom:1px solid #e1e4e8;padding-bottom:.3rem}h3{font-size:1.05rem;margin-top:1.4rem}
table{border-collapse:collapse;width:100%;margin:.8rem 0}th,td{border:1px solid #e1e4e8;padding:.35rem .6rem;text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{background:#f6f8fa}td.l{text-align:left}
.meta{color:#586069;font-size:.9rem}.missed{color:#b31d28;font-weight:600}.met{color:#22863a;font-weight:600}.other{color:#6a737d;font-weight:600}
.missing{color:#6a737d;font-style:italic}code{background:#f6f8fa;padding:.1rem .3rem;border-radius:3px}
"""


class Missing(Exception):
    """A results file the page needs is not committed."""

    def __init__(self, path: str):
        super().__init__(path)
        self.path = path


def esc(x: object) -> str:
    return html.escape(str(x))


# ---------------------------------------------------------------------------
# Reading results through the README manifest's expressions
# ---------------------------------------------------------------------------


class Ctx:
    """Loads results under ``root`` and formats numbers.

    ``n(expr, fmt)`` evaluates an expression in the README manifest's language
    (``j(path)`` loads JSON). If the README manifest holds the identical
    expression, its ``fmt`` wins, so the string equals the README's text.
    Every call is logged in ``used`` for the consistency test, and every file
    read is logged in ``read`` so the build can copy it next to the page."""

    def __init__(self, root: Path):
        self.root = root
        self.read: set[str] = set()
        self.used: list[tuple[str, str, str]] = []
        self._cache: dict[str, object] = {}
        self.manifest: dict[str, tuple[str, str]] = {}
        # the README's rounding direction per expression (the first entry
        # that holds it): "down", "up", or None for nearest
        self.way: dict[str, str | None] = {}
        mpath = root / "tests" / "readme_numbers.json"
        if mpath.exists():
            for e in json.loads(mpath.read_text())["numbers"]:
                exprs = e.get("expr", [])
                exprs = exprs if isinstance(exprs, list) else [exprs]
                ways = e.get("round")
                ways = ways if isinstance(ways, list) else [ways] * len(exprs)
                for x, w in zip(exprs, ways):
                    if x in self.manifest:
                        continue
                    self.manifest[x] = (e["text"], e["fmt"])
                    self.way[x] = w if w in ("down", "up") else None

    def j(self, path: str):
        if path not in self._cache:
            p = self.root / path
            if not p.exists():
                raise Missing(path)
            self._cache[path] = json.loads(p.read_text())
            self.read.add(path)
        return self._cache[path]

    def rx(self, path: str, pattern: str) -> float:
        p = self.root / path
        if not p.exists():
            raise Missing(path)
        self.read.add(path)
        m = re.search(pattern, p.read_text())
        if not m:
            raise ValueError(f"{pattern!r} not found in {path}")
        return float(m.group(1).replace(",", ""))

    def evaluate(self, expr: str):
        env = {
            "j": self.j,
            "rx": self.rx,
            "S": "results/summary.txt",
            "min": min,
            "max": max,
            "sum": sum,
            "len": len,
        }
        return eval(expr, {"__builtins__": {}}, env)  # noqa: S307 (expressions built here)

    def n(
        self, expr: str | list[str], fmt: str = "{:.1f}", way: str | None = None
    ) -> str:
        """Format expr; given a list of equivalent spellings, the first one the
        README manifest holds is used, so the page ties to the README. ``way``
        ("down" or "up") rounds against nanoserve; the manifest's own fmt and
        direction win for an expression it holds."""
        if isinstance(expr, list):
            expr = next((x for x in expr if x in self.manifest), expr[0])
        if expr in self.manifest:
            fmt = self.manifest[expr][1]
            way = self.way.get(expr)
        v = self.evaluate(expr)
        s = directed_fmt(v, fmt, way) if way else fmt.format(v)
        self.used.append((expr, fmt, s))
        return s

    # expression builders: the same strings tests/readme_numbers.json uses

    def cell(self, f: str, server: str, conc: int) -> dict:
        for c in self.j(f"results/{f}.json")["cells"]:
            if c["server"] == server and c["concurrency"] == conc:
                return c
        raise KeyError(f"{f}: no cell {server} at concurrency {conc}")

    def _gen(self, f: str, server: str, conc: int, key: str) -> str:
        return (
            f"r['{key}'] for c in j('results/{f}.json')['cells'] "
            f"if c['server']=='{server}' and c['concurrency']=={conc} for r in c['runs']"
        )

    def mean(self, f: str, server: str, conc: int, key: str = "tokens_per_s") -> str:
        k = len(self.cell(f, server, conc)["runs"])
        return f"(sum({self._gen(f, server, conc, key)})/{k})"

    def ext(
        self, op: str, f: str, server: str, conc: int, key: str = "tokens_per_s"
    ) -> str:
        return f"{op}({self._gen(f, server, conc, key)})"

    def pct(self, f: str, ours: str, ref: str, conc: int) -> str:
        return f"100*{self.mean(f, ours, conc)}/{self.mean(f, ref, conc)}"

    def ratio(self, f: str, num: str, den: str, conc: int) -> str:
        return f"{self.mean(f, num, conc)}/{self.mean(f, den, conc)}"

    def mac_mean(self, server: str, conc: int, key: str) -> list[str]:
        """Mean over runs of a results/compare.json cell, in both spellings the
        README manifest uses for that file (with and without outer parens)."""
        k = len(self.cell("compare", server, conc)["runs"])
        inner = (
            f"sum([r['{key}'] for x in j('results/compare.json')['cells'] "
            f"if x['server']=='{server}' and x['concurrency']=={conc} "
            f"for r in x['runs']])/{k}"
        )
        return [f"({inner})", inner]

    def runs(self, f: str, server: str, conc: int, key: str = "tokens_per_s"):
        return [r[key] for r in self.cell(f, server, conc)["runs"]]


def overlap(a: list[float], b: list[float]) -> bool:
    return min(a) <= max(b) and min(b) <= max(a)


def link(path: str, label: str | None = None) -> str:
    """Link to a copied results file (on the site) and its source on GitHub."""
    name = label or Path(path).name
    return f'<a href="{esc(path)}">{esc(name)}</a>'


def gh(path: str, label: str | None = None) -> str:
    return f'<a href="{REPO}/blob/main/{esc(path)}">{esc(label or path)}</a>'


def env_of(d: dict) -> tuple[str, dict]:
    for k in ("environment", "env"):
        if isinstance(d.get(k), dict):
            return k, d[k]
    return "", {}


def meta(ctx: Ctx, path: str, extra: str = "") -> str:
    """Date, commit, machine and load as recorded in the file."""
    d = ctx.j(path)
    ek, e = env_of(d)
    if not e:
        return (
            f'<p class="meta">{link(path)} records no date, commit, machine or '
            f"load.{(' ' + extra) if extra else ''}</p>"
        )
    base = f"j('{path}')['{ek}']"
    parts = []
    if e.get("date"):
        parts.append(esc(e["date"]))
    if e.get("git"):
        dirty = e.get("git_dirty")
        flag = {True: ", dirty tree", False: ", clean tree"}.get(
            dirty, ", no dirty flag recorded"
        )
        parts.append(f"commit <code>{esc(e['git'])}</code>{flag}")
    machine = [str(e[k]) for k in ("gpu", "chip") if e.get(k) and e.get(k) != "x86_64"]
    if e.get("cores"):
        machine.append(f"{e['cores']} cores")
    elif d.get("cpu_count"):
        machine.append(f"{d['cpu_count']} host cores")
    if e.get("device"):
        machine.append(str(e["device"]))
    if e.get("torch"):
        machine.append(f"torch {e['torch']}")
    if e.get("vllm"):
        machine.append(f"vLLM {e['vllm']}")
    if machine:
        parts.append(esc(", ".join(machine)))
    for key in ("load_avg_at_start", "load_avg"):
        if isinstance(e.get(key), list):
            parts.append(f"1-minute load at start {ctx.n(f'{base}[{key!r}][0]')}")
            break
    for key in ("swap_used_mb", "swap_used_mb_at_start"):
        if e.get(key):
            parts.append(f"swap in use {ctx.n(f'{base}[{key!r}]/1024')} GiB")
            break
    for key in ("foreign_cpu", "foreign_cpu_at_start"):
        if e.get(key):
            busy = ", ".join(
                f"{esc(name)} at {ctx.n(f'{base}[{key!r}][{i}][1]')}% CPU"
                for i, (name, _) in enumerate(e[key])
            )
            parts.append(f"other processes: {busy}")
            break
    if "cells" in d and all("runs" in c for c in d["cells"]):
        expr = (
            f"max(r['load_1m_before'] for c in j('{path}')['cells'] for r in c['runs'])"
        )
        # a bound: rounded up, so it holds at the exact value
        parts.append(
            f"every run started at a 1-minute load of {ctx.n(expr, way='up')} or below"
        )
    text = "; ".join(parts)
    return f'<p class="meta">{link(path)}: {text}.{(" " + extra) if extra else ""}</p>'


def table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{c}</th>" for c in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{body}</table>"


def missing(path: str) -> str:
    return f'<p class="missing">not recorded yet: <code>{esc(path)}</code> is not committed.</p>'


def guarded(fn, ctx: Ctx) -> str:
    try:
        return fn(ctx)
    except Missing as m:
        return missing(m.path)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def fmt_range(m: float, lo: float, hi: float, nd: int = 1) -> str:
    """bench/compare.py's cell format, so the Mac table matches the README's."""
    if lo == hi:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ({lo:.{nd}f}–{hi:.{nd}f})"


def _stat(cell: dict, key: str) -> tuple[float, float, float]:
    xs = [r[key] for r in cell["runs"]]
    return statistics.fmean(xs), min(xs), max(xs)


def directed_fmt(value: float, fmt: str, way: str) -> str:
    """``fmt`` applied after rounding ``value`` ``way`` at its precision, as
    the README's checker does (tests/test_readme_numbers.py)."""
    m = re.search(r"\.(\d+)f", fmt)
    places = int(m.group(1)) if m else 0
    d = decimal.Decimal(repr(float(value))).quantize(
        decimal.Decimal("1e-10"), rounding=decimal.ROUND_HALF_EVEN
    )
    mode = decimal.ROUND_FLOOR if way == "down" else decimal.ROUND_CEILING
    q = d.quantize(decimal.Decimal(1).scaleb(-places), rounding=mode)
    return fmt.format(float(q)) if m else fmt.format(int(q))


def mac_rows(d: dict) -> list[list[str]]:
    """The README benchmark table's rows, cell for cell, as bench.fill_readme
    renders them (rounded against nanoserve)."""
    try:
        from bench import fill_readme
    except ModuleNotFoundError:
        # Pages runs this file as a script (python3 bench/site.py), with
        # bench/ on the path in place of the repository root
        import fill_readme  # type: ignore[no-redef]

    rows = fill_readme.table(d).splitlines()[2:]
    return [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]


def sec_mac(ctx: Ctx) -> str:
    p = "results/compare.json"
    d = ctx.j(p)
    e = d["environment"]
    rows = mac_rows(d)
    ref = d["reference"]
    spread = max(
        (lambda m, lo, hi: (hi - lo) / m * 100)(*_stat(c, "tokens_per_s"))
        for c in d["cells"]
        if c["server"] == ref
    )
    return (
        meta(ctx, p) + f"<p>Serving <code>{esc(e['model'])}</code> in fp16 with greedy "
        f"{esc(e['max_tokens'])}-token completions, the same GGUF weights for "
        f"llama.cpp ({esc((e.get('llama_cpp') or '').removeprefix('version: '))}), the same client, "
        f"{esc(d['args']['runs'])} runs per cell, {e['memory_gb']:.0f} GB of memory.</p>"
        + table(
            [
                "Concurrency",
                "Server",
                "Output tok/s mean (min–max)",
                "TTFT p50 ms",
                "TTFT p99 ms",
                "TPOT p50 ms",
                "vs llama.cpp",
            ],
            [[esc(c) for c in r] for r in rows],
        )
        + f'<p class="meta">Noise floor: llama.cpp against itself spreads up to '
        f"{spread:.1f}% of its mean tokens/s across runs. A ratio is marked "
        "“within noise” when the two servers' min–max ranges overlap. "
        f"Source table: {_copied(ctx, 'results/compare.md')}.</p>" + _mac_notes(ctx, d)
    )


def _mac_ttft(ctx: Ctx, d: dict) -> list[tuple[int, str, str, str, bool]]:
    """(concurrency, ours, reference, percent above, within 10%) for TTFT p50."""
    ref = d["reference"]
    ours = sorted({c["server"] for c in d["cells"]} - {ref})[0]
    out = []
    for conc in sorted({c["concurrency"] for c in d["cells"]}):
        o, r = (
            ctx.mac_mean(ours, conc, "ttft_p50_ms"),
            ctx.mac_mean(ref, conc, "ttft_p50_ms"),
        )
        above = f"100*({o[0]}/{r[0]}-1)"
        ok = float(ctx.evaluate(above)) <= 10
        out.append(
            (
                conc,
                ctx.n(o, "{:.0f}", "up"),  # our latency
                ctx.n(r, "{:.0f}", "down"),  # the reference's, in its favour
                ctx.n(above, "{:.0f}", "up"),  # our cost over it
                ok,
            )
        )
    return out


def _mac_notes(ctx: Ctx, d: dict) -> str:
    ref = d["reference"]
    ours = sorted({c["server"] for c in d["cells"]} - {ref})[0]
    J = "j('results/compare.json')['cells']"

    def swap(server: str, op: str) -> str:
        return ctx.n(
            f"{op}([r['swap_used_mb']/1024 for x in {J} if x['server']=='{server}' "
            "for r in x['runs']])",
            "{:.1f}",
        )

    cmax = max(c["concurrency"] for c in d["cells"])
    t = f"[r['ttft_p50_ms'] for x in {J} if x['server']=='{ref}' and x['concurrency']=={cmax} for r in x['runs']]"
    ttft = "; ".join(
        f"concurrency {c}: {o} against {r} ms ({a}% above, "
        f"{'inside' if ok else 'outside'} the roadmap's 10%)"
        for c, o, r, a, ok in _mac_ttft(ctx, d)
    )
    return (
        "<p>What the table does not show. Swap in use was uneven between the "
        f"servers: {esc(ref)}'s runs started with {swap(ref, 'min')} to "
        f"{swap(ref, 'max')} GiB and {esc(ours)}'s with {swap(ours, 'min')} to "
        f"{swap(ours, 'max')} GiB. Each latency cell is the mean of the runs' own "
        f"percentiles; at concurrency {cmax} one llama.cpp run had a TTFT p50 of "
        f"{ctx.n(f'max({t})', '{:.0f}')} ms and the others "
        f"{ctx.n(f'min({t})', '{:.0f}')} to {ctx.n(f'max(({t})[1:])', '{:.0f}')} ms.</p>"
        f"<p>TTFT p50 against llama.cpp: {ttft}.</p>"
    )


def _t4_table(ctx: Ctx, f: str) -> str:
    p = f"results/{f}.json"
    d = ctx.j(p)
    ref = d["reference"]
    ours = sorted({c["server"] for c in d["cells"]} - {ref})[0]
    rows = []
    for conc in sorted({c["concurrency"] for c in d["cells"]}):
        o, v = ctx.runs(f, ours, conc), ctx.runs(f, ref, conc)
        pct = ctx.n(ctx.pct(f, ours, ref, conc), "{:.0f}") + "%"
        rows.append(
            [
                str(conc),
                f"{ctx.n(ctx.mean(f, ours, conc), '{:,.1f}')} ({min(o):,.1f}–{max(o):,.1f})",
                f"{ctx.n(ctx.mean(f, ref, conc), '{:,.1f}')} ({min(v):,.1f}–{max(v):,.1f})",
                pct + (" (within noise)" if overlap(o, v) else ""),
                ctx.n(ctx.mean(f, ours, conc, "ttft_p50_ms"), "{:,.0f}")
                + " / "
                + ctx.n(ctx.mean(f, ref, conc, "ttft_p50_ms"), "{:,.0f}"),
                ctx.n(ctx.mean(f, ours, conc, "tpot_p50_ms"))
                + " / "
                + ctx.n(ctx.mean(f, ref, conc, "tpot_p50_ms")),
            ]
        )
    runs = f"{d['args']['runs']} runs per cell."
    return meta(ctx, p, runs) + table(
        [
            "Concurrency",
            f"{esc(ours)} tok/s (min–max)",
            f"{esc(ref)} tok/s (min–max)",
            "% of vLLM",
            "TTFT p50 ms (ours / vLLM)",
            "TPOT p50 ms (ours / vLLM)",
        ],
        rows,
    )


def _first_session(ctx: Ctx) -> str:
    out = []
    for f, label in (
        ("compare_t4_vllm_first", "vLLM first"),
        ("compare_t4_nanoserve_first", "nanoserve first"),
    ):
        d = ctx.j(f"results/{f}.json")
        ref = d["reference"]
        ours = sorted({c["server"] for c in d["cells"]} - {ref})[0]
        concs = sorted({c["concurrency"] for c in d["cells"]})
        cells = ", ".join(
            f"{ctx.n(ctx.pct(f, ours, ref, c), '{:.0f}')}% at {c}" for c in concs
        )
        out.append(f"{label} ({link(f'results/{f}.json')}): {cells}")
    e = env_of(ctx.j("results/compare_t4_vllm_first.json"))[1]
    return (
        f"<p>The first session, commit <code>{esc(e.get('git'))}</code> (before CUDA "
        "graphs covered the larger batches), measured nanoserve at "
        + "; ".join(out)
        + " of vLLM's tokens/s.</p>"
    )


def _match(ctx: Ctx) -> str:
    p = "results/match.json"
    d = ctx.j(p)
    w = ctx.j("results/vllm_m0.json")
    M = "j('results/match.json')"
    no, vr = d["nanoserve"]["runs"], d["vllm"]["runs"]
    rows = [
        [
            f"nanoserve <code>{esc(d['nanoserve']['engine'])}</code>",
            ctx.n(f"{M}['nanoserve']['mean']"),
            "±" + ctx.n(f"{M}['nanoserve']['ci']"),
            f"{min(no):.1f}–{max(no):.1f}",
            str(len(no)),
        ],
        [
            "vLLM",
            ctx.n(f"{M}['vllm']['mean']"),
            "±" + ctx.n(f"{M}['vllm']['ci']"),
            f"{min(vr):.1f}–{max(vr):.1f}",
            str(len(vr)),
        ],
    ]
    lo = ctx.n(f"{M}['ratio_interval'][0]", "{:.2f}")
    hi = ctx.n(f"{M}['ratio_interval'][1]", "{:.2f}")
    lo_v, hi_v = d["ratio_interval"]
    parity = (
        "so parity is not excluded"
        if lo_v <= 1 <= hi_v
        else ("so nanoserve is slower" if hi_v < 1 else "so nanoserve is faster")
    )
    noise = "overlap" if overlap(no, vr) else "do not overlap"
    ratio = ctx.n(M + "['ratio']", "{:.2f}")
    first = ctx.n(f"{M}['vllm']['runs'][0]")
    rest = ctx.n(
        f"100*({M}['vllm']['runs'][0]/(sum({M}['vllm']['runs'][1:])/{len(vr) - 1})-1)",
        "{:.0f}",
    )
    # the per-run files match.json was computed from (bench/match_compare.py)
    srcs = sorted(x.name for x in (ctx.root / "results").glob("vllm_m*.json"))
    v_src = [ctx.j(f"results/{s}")["throughput"] for s in srcs]
    rep = ctx.j("results/repeat.json")["engines"].get(d["nanoserve"]["engine"], {})
    same = v_src == vr and rep.get("throughputs") == no
    return (
        f'<p class="meta">{link(p)}, computed from {link("results/repeat.json")} '
        f"(nanoserve) and {', '.join(link('results/' + s) for s in srcs)} (vLLM); its "
        f"runs {'equal' if same else 'do NOT equal'} those files' throughputs. T4, "
        f"<code>{esc(w['model'])}</code>, open-loop load at {w['rate']:.0f} req/s, "
        f"{w['n']} requests, {w['max_tokens']}-token outputs. The files record no "
        "commit or load.</p>"
        + table(["System", "tok/s mean", "interval", "min–max", "runs"], rows)
        + f"<p>Interval: {esc(d.get('interval', 'as stored in the file'))}. Ratio of "
        f"means {ratio}, "
        f"interval [{lo}, {hi}], {parity}. The two min–max ranges {noise}. vLLM's "
        f"spread comes mostly from its first run, {first} tok/s, {rest}% above the "
        "mean of its other runs.</p>"
    )


def _scale3b(ctx: Ctx) -> str:
    v = ctx.j("results/vllm_3B.json")
    ours = ctx.n("j('results/scale_serve.json')['measured']['3B']['paged_fused_graph']")
    theirs = ctx.n("j('results/vllm_3B.json')['throughput']")
    ratio = ctx.n("j('results/scale_serve.json')['vllm_ratios']['3B']", "{:.2f}")
    return (
        f"<p>At 3B, one run per system: nanoserve {ours} tok/s against vLLM's "
        f"{theirs} ({ratio} of vLLM; "
        f"vLLM at {v['rate']:.0f} req/s, {v['n']} requests, {v['max_tokens']}-token outputs; "
        f"{link('results/scale_serve.json')}, {link('results/vllm_3B.json')}). "
        "Single runs, so no interval.</p>"
    )


def _session(ctx: Ctx, tag: str) -> str:
    out = ""
    for order, label in (("vllm", "vLLM first"), ("nanoserve", "nanoserve first")):
        out += f"<h4>{label}</h4>" + guarded(
            lambda c, f=f"compare_t4_{order}_first_{tag}": _t4_table(c, f), ctx
        )
    return out


def sec_t4(ctx: Ctx) -> str:
    return (
        "<p>Prior measurements on a Kaggle T4, not this Mac: vLLM does not run on "
        "macOS. <code>Qwen/Qwen2.5-1.5B-Instruct</code> in fp16, the same harness as "
        "the Mac table (the run count per cell is shown with each table), run "
        "twice per session with the server order swapped. Every table in this "
        "section is from 2026-12-04. Until 2026-12-08 the harness served vLLM "
        "with a repetition penalty of 1.1, so these tables compare nanoserve's "
        "greedy decoding with vLLM's penalized decoding, not greedy with greedy. "
        "The later sessions, with vLLM decoding plain greedy, decide the targets "
        '<a href="#targets">above</a>.</p>'
        "<h3>Session of 2026-12-04: the compiled graph step</h3>"
        "<p>The engine <code>paged_fused_graph_compiled</code> described "
        '<a href="#compiled">below</a>, at commit <code>3f9a49c</code>, which '
        "includes the serving-loop changes. A different Kaggle session from the "
        "one below, so the change between the two mixes the engine with drift "
        "between sessions.</p>"
        + _session(ctx, "compiled")
        + "<h3>Earlier session: incremental detokenization and the overlapped step</h3>"
        "<p>The engine after the serving-loop changes described "
        '<a href="#loop">below</a>.</p>'
        + _session(ctx, "v8")
        + "<h3>Earlier session: CUDA graphs up to the batch limit</h3>"
        + _session(ctx, "v6")
        + guarded(_first_session, ctx)
        + "<h3>Qwen2.5-0.5B on a matched offered load</h3>"
        + guarded(_match, ctx)
        + guarded(_scale3b, ctx)
    )


def sec_stepprof(ctx: Ctx) -> str:
    p, q = "results/stepprof_t4_v7.json", "results/stepprof_t4_vllm_v7.json"
    ns, vl = ctx.j(p), ctx.j(q)
    v6 = "compare_t4_vllm_first_v6"
    gs = "nanoserve/paged_fused_graph"
    i8 = next(
        i
        for i, r in enumerate(ns["results"])
        if r["engine"] == "paged_fused_graph" and r["B"] == 8
    )
    i32 = next(
        i
        for i, r in enumerate(ns["results"])
        if r["engine"] == "paged_fused_graph" and r["B"] == 32
    )
    v8 = next(i for i, r in enumerate(vl["results"]) if r["B"] == 8)
    v32 = next(i for i, r in enumerate(vl["results"]) if r["B"] == 32)
    N, V = f"j('{p}')['results']", f"j('{q}')['results']"
    nk, vk = ns["results"][i8]["top_kernels"], vl["results"][v8]["top_kernels"]
    same = nk[0]["kernel"] == vk[0]["kernel"]
    rest_n = f"({N}[{i8}]['gpu_busy_ms_per_step']-{N}[{i8}]['top_kernels'][0]['gpu_ms_per_step']-{N}[{i8}]['top_kernels'][1]['gpu_ms_per_step'])"
    rest_v = f"({V}[{v8}]['gpu_busy_ms_per_step']-{V}[{v8}]['top_kernels'][0]['gpu_ms_per_step']-{V}[{v8}]['top_kernels'][1]['gpu_ms_per_step'])"
    tpot = {
        (s, b): ctx.mean(v6, s, b, "tpot_p50_ms")
        for s in (gs, "vllm/cuda")
        for b in (8, 32)
    }
    rows = [
        [
            "top GEMM kernel, ms per step",
            ctx.n(f"{N}[{i8}]['top_kernels'][0]['gpu_ms_per_step']", "{:.2f}"),
            ctx.n(f"{V}[{v8}]['top_kernels'][0]['gpu_ms_per_step']", "{:.2f}"),
        ],
        [
            "its calls per step",
            ctx.n(f"{N}[{i8}]['top_kernels'][0]['calls_per_step']", "{:.0f}"),
            ctx.n(f"{V}[{v8}]['top_kernels'][0]['calls_per_step']", "{:.0f}"),
        ],
        [
            "attention, ms per step",
            ctx.n(f"{N}[{i8}]['top_kernels'][1]['gpu_ms_per_step']", "{:.2f}"),
            ctx.n(f"{V}[{v8}]['top_kernels'][1]['gpu_ms_per_step']", "{:.2f}"),
        ],
        [
            "rest of the GPU work, ms per step",
            ctx.n(rest_n, "{:.2f}"),
            ctx.n(rest_v, "{:.2f}"),
        ],
        [
            "measured decode step, ms",
            ctx.n(f"{N}[{i8}]['step_ms_mean']"),
            ctx.n(f"{V}[{v8}]['step_ms']"),
        ],
        [
            "served TPOT p50 at concurrency 8, ms (vLLM-first session)",
            ctx.n(tpot[(gs, 8)]),
            ctx.n(tpot[("vllm/cuda", 8)]),
        ],
        [
            "served TPOT minus step, ms",
            ctx.n(f"({tpot[(gs, 8)]}-{N}[{i8}]['step_ms_mean'])"),
            ctx.n(f"({tpot[('vllm/cuda', 8)]}-{V}[{v8}]['step_ms'])"),
        ],
    ]
    rows32 = [
        [
            "measured decode step, ms",
            ctx.n(f"{N}[{i32}]['step_ms_mean']"),
            ctx.n(f"{V}[{v32}]['step_ms']"),
        ],
        [
            "served TPOT p50 at concurrency 32, ms",
            ctx.n(tpot[(gs, 32)]),
            ctx.n(tpot[("vllm/cuda", 32)]),
        ],
        [
            "served TPOT minus step, ms",
            ctx.n(f"({tpot[(gs, 32)]}-{N}[{i32}]['step_ms_mean'])"),
            ctx.n(f"({tpot[('vllm/cuda', 32)]}-{V}[{v32}]['step_ms'])"),
        ],
    ]
    over = ctx.n(f"({V}[{v8}]['gpu_busy_ms_per_step']-{V}[{v8}]['step_ms'])", "{:.2f}")
    ve = vl.get("environment", {})
    return (
        meta(ctx, p) + f'<p class="meta">{link(q)}: vLLM {esc(ve.get("vllm", ""))}, '
        f"torch {esc(ve.get('torch', ''))}, {esc(ve.get('gpu', ''))}; "
        f"method: {esc(ve.get('method', ''))}. The file records no date, commit or load.</p>"
        "<p>One decode step of <code>paged_fused_graph</code> profiled on the same T4 "
        f"as vLLM. The top GEMM kernel is {'the same' if same else 'a different'} "
        f"kernel on both (<code>{esc(nk[0]['kernel'][:60])}{'…' if len(nk[0]['kernel']) > 60 else ''}</code>). The remaining "
        "gap is small unfused kernels (RMSNorm, rotary, residual adds, KV writes) "
        "against vLLM's compiled fusions, plus time in the serving loop outside the "
        "step, which this profile does not time directly.</p>"
        "<h3>Batch 8</h3>"
        + table(["", "nanoserve", "vLLM"], rows)
        + f'<p class="meta">vLLM\'s kernel total exceeds its measured step by {over} ms, '
        "so its residual is no finer than that.</p>"
        "<h3>Batch 32</h3>" + table(["", "nanoserve", "vLLM"], rows32)
    )


LOOP_STEPS = {
    "d4a78aa": "before",
    "fd348bc": "incremental detokenization",
    "a42ca28": "plus the overlapped step",
}


def sec_loop(ctx: Ctx) -> str:
    base = ctx.root / "results" / "loopprof_t4"
    if not base.is_dir():
        raise Missing("results/loopprof_t4/")
    commits = sorted(
        (d.name for d in base.iterdir() if (d / "compare_c32.json").exists()),
        key=lambda c: ctx.j(f"results/loopprof_t4/{c}/compare_c32.json")["environment"][
            "date"
        ],
    )
    if not commits:
        raise Missing("results/loopprof_t4/<commit>/compare_c32.json")

    def served(c: str, conc: int, key: str) -> str:
        f = f"results/loopprof_t4/{c}/compare_c{conc}.json"
        n = sum(len(x["runs"]) for x in ctx.j(f)["cells"])
        fmt = "{:,.1f}" if key == "tokens_per_s" else "{:.1f}"
        return ctx.n(
            f"(sum(r['{key}'] for c in j('{f}')['cells'] for r in c['runs'])/{n})", fmt
        )

    def prof(c: str, b: int, key: str, fmt: str) -> str:
        return ctx.n(
            f"j('results/loopprof_t4/{c}/c{b}.json')['by_batch']['{b}']['{key}']", fmt
        )

    rows32, rows8 = [], []
    for c in commits:
        label = f"<code>{esc(c)}</code> {esc(LOOP_STEPS.get(c, ''))}"
        rows32.append(
            [
                label,
                prof(c, 32, "deliver_ms", "{:.2f}"),
                prof(c, 32, "step_ms", "{:.1f}"),
                prof(c, 32, "loop_ms", "{:.1f}"),
                served(c, 32, "tpot_p50_ms"),
                served(c, 32, "tokens_per_s"),
            ]
        )
        rows8.append(
            [
                label,
                prof(c, 8, "deliver_ms", "{:.2f}"),
                prof(c, 8, "step_ms", "{:.1f}"),
                prof(c, 8, "loop_ms", "{:.1f}"),
                served(c, 8, "tpot_p50_ms"),
                served(c, 8, "tokens_per_s"),
            ]
        )
    runs = sum(
        len(x["runs"])
        for x in ctx.j(f"results/loopprof_t4/{commits[-1]}/compare_c32.json")["cells"]
    )
    head = [
        "Commit",
        "deliver ms/pass",
        "wait for step ms/pass",
        "whole pass ms",
        "served TPOT p50 ms",
        "served tok/s",
    ]
    return (
        "<p>An opt-in timer (<code>server/loopprof.py</code>) splits each pass of "
        "the serving loop into admission, eviction, the step and delivery (the "
        "per-row callbacks that detokenize and stream). Two changes followed: "
        "incremental detokenization, and an overlapped step (the next step is "
        "issued before the host waits for the previous step's tokens). One Kaggle "
        f"T4 session ran the commits one after another, nanoserve alone, {runs} runs "
        "each. They ran in sequence on one card, so drift over the session is not "
        "separated from the changes.</p>"
        + meta(ctx, f"results/loopprof_t4/{commits[-1]}/compare_c32.json")
        + "<h3>Concurrency 32</h3>"
        + table(head, rows32)
        + "<h3>Concurrency 8</h3>"
        + table(head, rows8)
        + "<p>The last commit against vLLM in the same session is the latest T4 "
        'session <a href="#t4">above</a>.</p>'
    )


def sec_compiled(ctx: Ctx) -> str:
    p = "results/graph_compile_check_t4.json"
    d = ctx.j(p)
    R = f"j('{p}')['results']"
    rows = []
    for i, r in enumerate(d["results"]):
        g, c = r["graph_tok_s"], r["compiled_tok_s"]
        cm = ctx.n(f"{R}[{i}]['compiled_tok_s']['mean']", "{:,.1f}")
        gm = ctx.n(f"{R}[{i}]['graph_tok_s']['mean']", "{:,.1f}")
        rows.append(
            [
                str(r["batch"]),
                f"{cm} ({c['min']:,.1f}–{c['max']:,.1f})",
                f"{gm} ({g['min']:,.1f}–{g['max']:,.1f})",
                ctx.n(f"{R}[{i}]['speedup']", "{:.2f}")
                + "x"
                + (" (within noise)" if r["ranges_overlap"] else ""),
                f"{r['rows_token_exact']} of {r['rows']}",
                ctx.n(f"{R}[{i}]['build_s']['compiled']", "{:.1f}")
                + " / "
                + ctx.n(f"{R}[{i}]['build_s']['graph']", "{:.1f}"),
            ]
        )
    out = (
        "<p>The engine <code>paged_fused_graph_compiled</code> runs each decoder "
        "layer and the final norm through <code>torch.compile</code> while the CUDA "
        "graph is captured, so the graph replays inductor's fused kernels; "
        "compilation stops at paged attention. Measured against the plain graphed "
        "engine in the same Kaggle T4 session. Its run against vLLM is the latest "
        'T4 session <a href="#t4">above</a>.</p>'
        + meta(ctx, p)
        + "<h3>Direct engine</h3>"
        + table(
            [
                "Batch",
                "compiled tok/s (min–max)",
                "graphed tok/s (min–max)",
                "speedup",
                "rows token-exact",
                "first capture s (compiled / graphed)",
            ],
            rows,
        )
    )

    def served(ctx: Ctx) -> str:
        rows = []
        for order in ("graph", "compiled"):
            for conc in (8, 32):
                cells = []
                for eng in ("paged_fused_graph_compiled", "paged_fused_graph"):
                    f = f"results/compare_t4_fuse_{order}_first_{eng}.json"
                    n = len(
                        [
                            r
                            for c in ctx.j(f)["cells"]
                            if c["concurrency"] == conc
                            for r in c["runs"]
                        ]
                    )
                    gen = f"for c in j('{f}')['cells'] if c['concurrency']=={conc} for r in c['runs'])/{n})"
                    cells.append(ctx.n(f"(sum(r['tokens_per_s'] {gen}", "{:,.1f}"))
                    cells.append(ctx.n(f"(sum(r['tpot_p50_ms'] {gen}", "{:.1f}"))
                rows.append([f"{order} engine first", str(conc), *cells])
        f0 = "results/compare_t4_fuse_graph_first_paged_fused_graph_compiled.json"
        return (
            "<h3>Served alone, both engine orders</h3>"
            + meta(ctx, f0)
            + table(
                [
                    "Order",
                    "Concurrency",
                    "compiled tok/s",
                    "compiled TPOT p50 ms",
                    "graphed tok/s",
                    "graphed TPOT p50 ms",
                ],
                rows,
            )
        )

    def prof(ctx: Ctx) -> str:
        q = "results/stepprof_t4_compiled.json"
        sp = ctx.j(q)
        idx = {(r["engine"], r["B"]): i for i, r in enumerate(sp["results"])}
        g, c = idx[("paged_fused_graph", 8)], idx[("paged_fused_graph_compiled", 8)]
        S = f"j('{q}')['results']"

        def rest(i: int) -> str:
            return ctx.n(
                f"({S}[{i}]['gpu_busy_ms_per_step']-{S}[{i}]['top_kernels'][0]['gpu_ms_per_step']"
                f"-{S}[{i}]['top_kernels'][1]['gpu_ms_per_step'])",
                "{:.2f}",
            )

        def kern(i: int, k: int, key: str, fmt: str) -> str:
            return ctx.n(f"{S}[{i}]['top_kernels'][{k}]['{key}']", fmt)

        return (
            "<h3>Step profile at batch 8</h3>"
            + meta(ctx, q)
            + table(
                ["", "graphed", "compiled"],
                [
                    [
                        "GPU work outside GEMM and attention, ms per step",
                        rest(g),
                        rest(c),
                    ],
                    [
                        "third-largest kernel, launches per step",
                        kern(g, 2, "calls_per_step", "{:.0f}"),
                        kern(c, 2, "calls_per_step", "{:.0f}"),
                    ],
                    [
                        "third-largest kernel, ms per step",
                        kern(g, 2, "gpu_ms_per_step", "{:.2f}"),
                        kern(c, 2, "gpu_ms_per_step", "{:.2f}"),
                    ],
                ],
            )
            + f'<p class="meta">Third-largest kernel: <code>{esc(sp["results"][g]["top_kernels"][2]["kernel"][:50])}</code> '
            f"(graphed), <code>{esc(sp['results'][c]['top_kernels'][2]['kernel'][:50])}</code> (compiled).</p>"
        )

    return out + guarded(served, ctx) + guarded(prof, ctx)


def sec_prefix(ctx: Ctx) -> str:
    out = []
    for f, label in (
        ("compare_t4_prefix_vllm_first", "vLLM first"),
        ("compare_t4_prefix_nanoserve_first", "nanoserve first"),
    ):
        p = f"results/{f}.json"
        d = ctx.j(p)
        ref = d["reference"]
        a, b = "nanoserve/paged", "nanoserve/paged+prefix"
        rows = []
        for conc in sorted({c["concurrency"] for c in d["cells"]}):
            ra, rb = ctx.runs(f, a, conc), ctx.runs(f, b, conc)
            apart = "apart" if not overlap(ra, rb) else "overlap"
            rows.append(
                [
                    str(conc),
                    ctx.n(ctx.mean(f, a, conc, "ttft_p50_ms"), "{:,.0f}")
                    + " → "
                    + ctx.n(ctx.mean(f, b, conc, "ttft_p50_ms"), "{:,.0f}"),
                    ctx.n(ctx.mean(f, a, conc, "ttft_p99_ms"), "{:,.0f}")
                    + " → "
                    + ctx.n(ctx.mean(f, b, conc, "ttft_p99_ms"), "{:,.0f}"),
                    ctx.n(ctx.mean(f, a, conc))
                    + " → "
                    + ctx.n(ctx.mean(f, b, conc))
                    + f" (ranges {apart})",
                    ctx.n(ctx.pct(f, a, ref, conc), "{:.0f}")
                    + "% / "
                    + ctx.n(ctx.pct(f, b, ref, conc), "{:.0f}")
                    + "%",
                    ctx.n(ctx.mean(f, ref, conc, "ttft_p50_ms"), "{:,.0f}"),
                ]
            )
        out.append(
            f"<h3>{label}</h3>"
            + meta(ctx, p)
            + table(
                [
                    "Concurrency",
                    "TTFT p50 ms, off → on",
                    "TTFT p99 ms, off → on",
                    "tok/s, off → on",
                    "% of vLLM, off / on",
                    "vLLM TTFT p50 ms",
                ],
                rows,
            )
        )
    return (
        "<p>T4, <code>Qwen/Qwen2.5-1.5B-Instruct</code>, the 32 prompts behind one "
        "long shared system preamble, on 2026-12-04. The prefix cache then needed "
        "the gather engine (<code>paged</code>), so both nanoserve rows run it, "
        "without and with <code>--prefix-cache</code>; vLLM caches prefixes by "
        "default. The gather engine is not the fast one, so the percent-of-vLLM "
        "here measures that engine, not the cache, and vLLM ran a repetition "
        "penalty (see the T4 section). The cache has since run on the fused and "
        "graphed engines; that later shared-prefix result, against vLLM decoding "
        'plain greedy, is in the 1.15x row of the <a href="#targets">targets</a>.</p>'
        + "".join(out)
    )


def sec_spec(ctx: Ctx) -> str:
    p, h = "results/spec_draft.json", "results/spec_draft_hybrid.json"
    d = ctx.j(p)
    hy = ctx.j(h)
    a = d["args"]

    def spd(base: str) -> str:
        m = ctx.n(base + "['speedup']['mean']", "{:.2f}")
        lo = ctx.n(base + "['speedup']['min']", "{:.2f}")
        hi = ctx.n(base + "['speedup']['max']", "{:.2f}")
        return f"{m}x ({lo}–{hi})"

    rows = []
    for g in d["results"]:
        r = d["results"][g]
        div = r["first_divergence_min"]
        exact = f"{r['rows_exact_min']} of {r['runs'][0]['rows']}" + (
            f", first divergence at token {div}" if div is not None else ""
        )
        rows.append(
            [
                esc(g),
                spd(f"j('{p}')['results']['{g}']"),
                spd(f"j('{h}')['results']['{g}']")
                if g in hy["results"]
                else "not recorded yet",
                f"{r['accept_rate']['mean']:.2f}",
                exact,
            ]
        )
    gate = ctx.n(f"j('{p}')['results']['code']['runs'][0]['gates']['spec']['max_load']")
    prose_load = ctx.n(
        f"max(r['load_avg'] for r in j('{p}')['results']['prose']['runs'])"
    )
    return (
        meta(
            ctx,
            p,
            f"Each timed pass started only once the 1-minute load was under {gate}; during the prose passes it rose to {prose_load}.",
        )
        + meta(ctx, h)
        + f"<p>Apple M4, <code>{esc(a['draft'])}</code> drafting for "
        f"<code>{esc(a['target'])}</code> at batch 1, k = {esc(a['k'])}, "
        f"{esc(a['runs'])} runs per group, speedup over plain greedy decoding. The "
        f"hybrid column tries prompt lookup ({esc(hy['args']['lookup'])} tokens) "
        "before calling the draft model.</p>"
        + table(
            [
                "Prompt group",
                "draft model (min–max)",
                "lookup, then draft (min–max)",
                "acceptance",
                "rows token-exact vs plain greedy (fp16)",
            ],
            rows,
        )
        + "<p>Speculation is lossless in exact arithmetic and the CPU fp32 oracle "
        "test is token-exact. In fp16 on MPS it is not always: verifying several "
        "tokens in one forward rounds differently from one token at a time, and the "
        "column above shows where that changed the output.</p>"
    )


def sec_quant(ctx: Ctx) -> str:
    def block(p: str, speeds: bool) -> str:
        d = ctx.j(p)
        res = d["results"]
        R = f"j('{p}')['results']"
        rows = []
        for m in res:
            ppl = ctx.n(f"{R}['{m}']['perplexity']", "{:.3f}")
            dppl = "baseline"
            if m != "none":
                dppl = ctx.n(
                    f"100*({R}['{m}']['perplexity']/{R}['none']['perplexity']-1)",
                    "{:.1f}",
                )
                dppl = ("" if dppl.startswith("-") else "+") + dppl + "%"
            row = [
                "fp16" if m == "none" else esc(m),
                ctx.n(f"{R}['{m}']['bytes']/2**20", "{:.0f}"),
                ppl,
                dppl,
            ]
            if speeds:
                for b in d["args"]["batches"]:
                    reps = res[m]["speed"][str(b)]
                    if len(reps) == 2:
                        expr = (
                            f"({R}['{m}']['speed']['{b}'][0]['tok_s']/2 + "
                            f"{R}['{m}']['speed']['{b}'][1]['tok_s']/2)"
                        )
                    else:
                        expr = f"(sum(x['tok_s'] for x in {R}['{m}']['speed']['{b}'])/{len(reps)})"
                    row.append(ctx.n(expr))
            rows.append(row)
        head = ["Weights", "MiB", "held-out perplexity", "vs fp16"]
        if speeds:
            head += [f"decode tok/s, batch {b}" for b in d["args"]["batches"]]
        return table(head, rows)

    p, q = "results/weight_quant.json", "results/weight_quant_3b.json"
    d = ctx.j(p)
    out = (
        meta(ctx, p)
        + f"<p>Weight-only quantization of <code>{esc(d['args']['model'])}</code> on "
        f"Apple M4 (MPS). Lossy by design, so it is judged by perplexity, not token "
        f"exactness. Speeds are the mean of {esc(d['args']['reps'])} repetitions of "
        f"{esc(d['args']['steps'])} decode steps.</p>"
        + block(p, True)
        + "<p>The fused int8 matmul wins as a matrix-vector product (batch 1) and "
        "loses as a matrix-matrix one (batch 8), so it pays for single-stream "
        "latency only.</p>"
    )
    try:
        d3 = ctx.j(q)
        out += (
            f"<h3>{esc(d3['args']['model'])}</h3>"
            + meta(ctx, q)
            + block(q, False)
            + "<p>Speeds for 3B are not shown: the machine swapped during that "
            "run.</p>"
        )
    except Missing as m:
        out += missing(m.path)
    return out


def sec_metal(ctx: Ctx) -> str:
    p = "results/metal_study.json"
    d = ctx.j(p)
    rows = []
    for i, c in enumerate(d["cells"]):
        C = f"j('{p}')['cells'][{i}]['paths']"
        pm, pg = c["paths"]["fused_metal"], c["paths"]["paged"]
        agree = all(x.get("agree_with_paged") == 1.0 for x in c["paths"].values())
        metal_mean = ctx.n(C + "['fused_metal']['mean']")
        paged_mean = ctx.n(C + "['paged']['mean']")
        rows.append(
            [
                str(c["batch"]),
                f"{metal_mean} ({pm['min']:.1f}–{pm['max']:.1f})",
                f"{paged_mean} ({pg['min']:.1f}–{pg['max']:.1f})",
                ctx.n(f"{C}['fused_metal']['mean']/{C}['paged']['mean']", "{:.2f}")
                + "x"
                + (" (within noise)" if overlap(pm["tok_s"], pg["tok_s"]) else ""),
                "yes" if agree else "no",
            ]
        )
    return (
        meta(ctx, p)
        + "<p>The fused engine reads K and V straight from the paged pool in a Metal "
        "kernel instead of gathering each sequence's cache every step. Timed on the "
        f"engine directly (not over HTTP), {esc(d['args']['runs'])} runs per cell.</p>"
        + table(
            [
                "Batch",
                "Metal kernel tok/s (min–max)",
                "gather engine tok/s (min–max)",
                "speedup",
                "all outputs token-exact",
            ],
            rows,
        )
    )


def sec_lora(ctx: Ctx) -> str:
    p = "results/lora_study.json"
    d = ctx.j(p)
    a = d["args"]
    C = f"j('{p}')['conditions']"
    label = {
        "base": "plain model, no adapters",
        "idle": "adapters installed, every row on the base model",
        "mixed": "every row on a different adapter",
        "hotswap": f"mixed, plus an adapter swapped every {a['swap_every']} steps",
    }
    rows = []
    for k, c in d["conditions"].items():
        cost = (
            "baseline"
            if k == "base"
            else ctx.n(f"100*{C}['{k}']['cost_vs_base']", "{:.1f}") + "%"
        )
        mean = ctx.n(f"{C}['{k}']['mean']")
        lo = ctx.n(f"{C}['{k}']['min']")
        hi = ctx.n(f"{C}['{k}']['max']")
        rows.append(
            [
                esc(label.get(k, k)),
                f"{mean} ({lo}–{hi})",
                cost,
                "" if k == "base" else ("yes" if c["within_noise"] else "no"),
            ]
        )
    gate = ctx.n(f"max(g['max_load'] for g in j('{p}')['env']['row_gates'])")
    arg = {
        k: ctx.n(f"j('{p}')['args']['{k}']", "{:.0f}")
        for k in ("adapters", "rank", "batch", "swap_every")
    }
    return (
        meta(ctx, p, f"Each run started at a 1-minute load under {gate}.")
        + f"<p>Apple M4, <code>{esc(a['model'])}</code>, {arg['adapters']} rank-"
        f"{arg['rank']} adapters, a batch of {arg['batch']}, hot-swap every "
        f"{arg['swap_every']} decode steps, {esc(a['runs'])} runs per condition.</p>"
        + table(
            [
                "Condition",
                "tok/s mean (min–max)",
                "cost vs plain",
                "within noise of plain",
            ],
            rows,
        )
    ) + guarded(_lora_t4, ctx)


def _lora_t4(ctx: Ctx) -> str:
    label = {
        "base": "plain model, no adapters",
        "idle": "adapters installed, every row on the base model",
        "mixed": "every row on a different adapter",
        "hotswap": "mixed, plus an adapter swapped every 8 steps",
    }
    commits = (("b541bef", "before the gather cache"), ("6c406ad", "with the cache"))
    files = {
        c: [f"results/lora_study_t4_{c}_r{r}.json" for r in (0, 1)] for c, _ in commits
    }
    for fs in files.values():
        for f in fs:
            ctx.j(f)
    rows = []
    for k in ("base", "mixed", "hotswap"):
        cells = []
        for c, _ in commits:
            a, b = (f"j('{f}')['conditions']['{k}']" for f in files[c])
            tok = ctx.n(f"({a}['mean']+{b}['mean'])/2")
            cost = (
                "baseline"
                if k == "base"
                else ctx.n(f"100*({a}['cost_vs_base']+{b}['cost_vs_base'])/2") + "%"
            )
            cells += [tok, cost]
        rows.append([esc(label[k]), *cells])
    d = ctx.j(files["6c406ad"][0])
    a = d["args"]
    return (
        "<h3>On a T4: before and after the gather cache</h3>"
        + "".join(meta(ctx, f) for c, _ in commits for f in files[c])
        + f"<p>Kaggle T4, <code>{esc(a['model'])}</code>, {esc(a['adapters'])} rank-"
        f"{esc(a['rank'])} adapters, a batch of {esc(a['batch'])}, {esc(a['runs'])} runs "
        "per condition. Both commits ran in one session, twice, in alternating "
        "order; each cell is the mean of the two rounds. The cache rebuilds a "
        "layer's gathered adapter weights only when the batch's rows or the "
        "adapter bank change. Still a miss against the 5% target.</p>"
        + table(
            [
                "Condition",
                "tok/s, before",
                "cost vs plain, before",
                "tok/s, with cache",
                "cost vs plain, with cache",
            ],
            rows,
        )
    )


def sec_attn(ctx: Ctx) -> str:
    S = "results/stepprof_t4_attn_{}.json"
    off, on = ("f0_r1", "f0_r2"), ("f1_r1", "f1_r2")
    names = {
        0: ("graphed", 8),
        1: ("graphed", 32),
        2: ("compiled", 8),
        3: ("compiled", 32),
    }
    rows = []
    for i in (0, 1, 2, 3):
        eng, b = names[i]

        def ms(f: str, k: str, i: int = i) -> str:
            return ctx.n(f"j('{S.format(f)}')['results'][{i}]['{k}']")

        def rng(fs: tuple[str, str], i: int = i) -> tuple[float, float]:
            rs = [ctx.j(S.format(f))["results"][i] for f in fs]
            return min(r["step_ms_min"] for r in rs), max(r["step_ms_max"] for r in rs)

        (a0, a1), (b0, b1) = rng(off), rng(on)
        verdict = "faster, ranges apart" if b1 < a0 else "ranges overlap"
        rows.append(
            [
                eng,
                str(b),
                f"{ms(off[0], 'step_ms_mean')} and {ms(off[1], 'step_ms_mean')} "
                f"({a0:.1f}–{a1:.1f})",
                f"{ms(on[0], 'step_ms_mean')} and {ms(on[1], 'step_ms_mean')} "
                f"({b0:.1f}–{b1:.1f})",
                verdict,
            ]
        )
    sv = "results/fused_attn_serve_t4.json"
    sv1 = "results/fused_attn_serve_t4_v1.json"
    E = f"j('{sv}')['engines']"
    serve_rows = []
    for eng, label in (
        ("paged_fused_graph", "graphed"),
        ("paged_fused_graph_compiled", "compiled"),
    ):
        e = ctx.j(sv)["engines"][eng]
        o, n = e["tok_s_off"], e["tok_s_on"]
        off_mean = ctx.n(f"{E}['{eng}']['tok_s_off']['mean']", "{:,.1f}")
        on_mean = ctx.n(f"{E}['{eng}']['tok_s_on']['mean']", "{:,.1f}")
        serve_rows.append(
            [
                label,
                f"{off_mean} ({o['min']:,.1f}–{o['max']:,.1f})",
                f"{on_mean} ({n['min']:,.1f}–{n['max']:,.1f})",
                f"{e['rows_token_exact']} of {e['rows']}",
                "ranges apart" if o["max"] < n["min"] else "ranges overlap",
            ]
        )
    v1 = ctx.j(sv1)["engines"]["paged_fused_graph"]
    ctx.j("results/fused_attn_correct.json")  # linked below, so copied with the page
    return (
        "<p>With <code>NANOSERVE_FUSED_ATTN=1</code>, the paged fused engines' "
        "default on CUDA: one Triton "
        "launch per layer applies rotary to q and k, writes k and v into the paged "
        "pool and runs paged decode attention, in place of about thirteen small "
        "kernels per layer on the graphed engine and fifteen on the compiled one. "
        "Output and both KV pools are bit-identical to the unfused path "
        f"({link('results/fused_attn_correct.json', 'kernel checks')}).</p>"
        + meta(ctx, S.format("f0_r1"))
        + "<h3>Decode step, ms per step</h3>"
        "<p>Two profiles each with the flag off and on, interleaved "
        "(off, on, off, on); the range is over every step of both profiles.</p>"
        + table(["Engine", "Batch", "off", "on", "verdict"], rows)
        + "<h3>Generation through the engine loop</h3>"
        + meta(ctx, sv)
        + "<p>32 rows of 128 tokens, prefill included, three runs per setting, every "
        "flag-off run before the flag-on ones. The runs were neither interleaved "
        "nor order-swapped, so this gain is not claimed here. The fused launch "
        "became the default on CUDA after later sessions that were interleaved "
        f"and order-swapped ({gh('docs/fused_default.md')}).</p>"
        + table(
            [
                "Engine",
                "off tok/s (min–max)",
                "on tok/s (min–max)",
                "rows token-exact",
                "ranges (not claimed)",
            ],
            serve_rows,
        )
        + f"<p>The first version lost exactness: Triton fused the rotary into an fp16 "
        f"multiply-add one ulp off, and on the graphed engine {v1['rows_token_exact']} "
        f"of {v1['rows']} rows matched ({link(sv1, 'v1 serving check')}).</p>"
    )


def sec_gemv(ctx: Ctx) -> str:
    big, small = "results/gemv_check_t4.json", "results/gemv_check_t4_gemv_small.json"
    sp = "results/stepprof_t4_gemv.json"
    gb = "results/gemv_bench_t4.json"
    dispatch = ctx.j("results/gemv_dispatch_t4.json")["entries"]
    rows = []
    for path in (small, big):
        R = f"j('{path}')['results']"
        for i, r in enumerate(ctx.j(path)["results"]):
            if r["engine"] != "paged_fused_graph":
                continue
            v = r["variants"]
            cells = []
            for k in ("off", "merge", "merge_gemv"):
                t = v[k]["tok_s"]
                mean = ctx.n(f"{R}[{i}]['variants']['{k}']['tok_s']['mean']", "{:,.1f}")
                cells.append(f"{mean} ({t['min']:,.1f}–{t['max']:,.1f})")
            exact = all(
                x["vs_off"]["rows_token_exact"] == x["vs_off"]["rows"]
                for x in v.values()
            )
            m, g, o = v["merge"]["tok_s"], v["merge_gemv"]["tok_s"], v["off"]["tok_s"]
            notes = []
            notes.append(
                "merge: ranges apart" if o["max"] < m["min"] else "merge: within noise"
            )
            ents = [e for e in dispatch if e["M"] == r["batch"]]
            used = sum(e["use"] for e in ents)
            if not ents:
                notes.append("no dispatch-table entry at this batch")
            elif not used:
                notes.append("table selects the skinny GEMM for no shape")
            elif g["min"] > m["max"]:
                notes.append(
                    f"skinny GEMM on {used} of {len(ents)} shapes: ranges apart over merge"
                )
            else:
                notes.append(
                    f"skinny GEMM on {used} of {len(ents)} shapes: no gain over merge"
                )
            rows.append(
                [str(r["batch"]), *cells, "yes" if exact else "no", "; ".join(notes)]
            )
    rows.sort(key=lambda x: int(x[0]))
    S = f"j('{sp}')['results']"
    calls_off = ctx.n(f"{S}[0]['gemm_calls_per_step']", "{:.0f}")
    calls_merged = ctx.n(f"{S}[1]['gemm_calls_per_step']", "{:.0f}")
    return (
        "<p>Two flags. The merge is off by default; the skinny-GEMM table has been "
        f"the default on a Tesla T4 since 2026-12-19 ({gh('docs/gemv_default.md')}). "
        "The first merges each layer's q, k and v "
        "projections into one GEMM and its gate and up projections into another, "
        f"cutting GEMM launches per decode step from {calls_off} to {calls_merged}. "
        "The second "
        "routes a projection to a Triton skinny GEMM wherever a T4 dispatch table "
        f"({link('results/gemv_dispatch_t4.json', 'per-shape benchmark')}) says it "
        "beats cuBLAS. Generation of 128 tokens per row on the graphed engine, "
        "variants interleaved, three runs each (n=3), so where two ranges are "
        "apart by a hair (batch 1, off against merged) it is weak evidence.</p>"
        + meta(ctx, small)
        + meta(ctx, big)
        + table(
            [
                "Batch",
                "off tok/s (min–max)",
                "merged",
                "merged + skinny GEMM",
                "every row token-exact",
                "",
            ],
            rows,
        )
        + "<p>At batch 8 the merged GEMMs take "
        + ctx.n(
            f"sum(r['gemm_ms_per_step'] for r in {S} if r['B']==8 and r['variant']=='merge')/3",
            "{:.2f}",
        )
        + " ms per step, against "
        + ctx.n(f"j('{gb}')['floor_ms_at_copy_bandwidth']", "{:.2f}")
        + " ms to read the "
        + ctx.n(f"j('{gb}')['weight_bytes_per_step']/1e9", "{:.3f}")
        + " GB of fp16 weights once at the best copy bandwidth of 10 runs in the "
        "same session, so little is left there for a GEMM kernel to win.</p>"
    )


def sec_tp(ctx: Ctx) -> str:
    out = []
    for f, label in (
        ("compare_t4_tp", "First session"),
        ("compare_t4_tp_rerun", "Rerun"),
    ):
        p = f"results/{f}.json"
        try:
            d = ctx.j(p)
        except Missing as m:
            out.append(f"<h3>{label}</h3>" + missing(m.path))
            continue
        one, two = "nanoserve/paged_fused", "nanoserve/paged_fused+tp2"
        rows = []
        for conc in sorted({c["concurrency"] for c in d["cells"]}):
            r1, r2 = ctx.runs(f, one, conc), ctx.runs(f, two, conc)
            rows.append(
                [
                    str(conc),
                    f"{ctx.n(ctx.mean(f, one, conc))} ({min(r1):.1f}–{max(r1):.1f})",
                    f"{ctx.n(ctx.mean(f, two, conc))} ({min(r2):.1f}–{max(r2):.1f})",
                    ctx.n(ctx.ratio(f, two, one, conc), "{:.2f}") + "x",
                    ctx.n(ctx.mean(f, one, conc, "ttft_p50_ms"), "{:,.0f}")
                    + " / "
                    + ctx.n(ctx.mean(f, two, conc, "ttft_p50_ms"), "{:,.0f}"),
                ]
            )
        out.append(
            f"<h3>{label}</h3>"
            + meta(ctx, p)
            + table(
                [
                    "Concurrency",
                    "one T4 tok/s (min–max)",
                    "two T4s tok/s (min–max)",
                    "two / one",
                    "TTFT p50 ms (one / two)",
                ],
                rows,
            )
        )

    def check(ctx: Ctx) -> str:
        p = "results/tp_check.json"
        d = ctx.j(p)

        J = f"j('{p}')"
        batch = ctx.n(J + "['args']['batch']", "{:.0f}")
        tp_s = ctx.n(J + "['tp_tok_s']['mean']", "{:.0f}")
        one_s = ctx.n(J + "['single_tok_s']['mean']", "{:.0f}")
        speed = ctx.n(J + "['speedup']", "{:.2f}")
        exact = ctx.n(J + "['rows_token_exact']", "{:.0f}")
        nrows = ctx.n(J + "['rows']", "{:.0f}")
        div = ctx.n(J + "['first_divergence']", "{:.0f}")
        apart = "overlap" if d["ranges_overlap"] else "apart"
        return (
            "<h3>Direct-engine check</h3>"
            + meta(ctx, p)
            + f"<p>Batch {batch}, {d['args']['runs']} runs each: two T4s decode "
            f"{tp_s} tok/s against {one_s} on one ({speed}x, ranges {apart}). "
            f"{exact} of {nrows} rows match the single-GPU output token for token; "
            f"the first divergence is at token {div} (probably the fp16 all-reduce "
            "summing in a different order; not measured). Control-channel "
            f"mismatches: {d['control_mismatches']}.</p>"
        )

    intro = ""
    if (ctx.root / "results/compare_t4_tp.json").exists():
        e = ctx.j("results/compare_t4_tp.json")["environment"]
        intro = (
            f"<p><code>{esc(e['model'])}</code> served with <code>--tp 2</code> on "
            "two T4s joined over PCIe, against the same engine on one T4. The host "
            f"has {esc(e.get('cores'))} cores and also runs both ranks, the HTTP "
            "server and the load generator.</p>"
        )
    return intro + "".join(out) + guarded(check, ctx)


def sec_constrained(ctx: Ctx) -> str:
    p, b = (
        "results/constrained_suite.json",
        "results/constrained_suite_before_budget.json",
    )
    d = ctx.j(p)
    s = d["summary"]
    S = f"j('{p}')['summary']"
    before = ""
    if (ctx.root / b).exists():
        bs = ctx.j(b)["summary"]
        before = (
            f"<p>The first run ({link(b)}) had {bs['violations']} {'violation' if bs['violations'] == 1 else 'violations'}: a "
            "document cut mid-number by <code>max_tokens</code>. The constraint now "
            "knows the token budget and only allows tokens after which the document "
            "can still be closed in the tokens left.</p>"
        )
    cases = ctx.n(S + "['cases']", "{:,.0f}")
    return (
        meta(ctx, p) + f"<p>{cases} random nested JSON schemas through "
        f"<code>response_format</code>, every output validated with jsonschema, "
        f"<code>{esc(d['args']['model'])}</code> on {esc(d['args']['device'])}.</p>"
        + table(
            [
                "Cases",
                "schema violations",
                "errors",
                "stopped at max_tokens",
                "constrained tok/s",
                "unconstrained tok/s",
            ],
            [
                [
                    ctx.n(S + "['cases']", "{:,.0f}"),
                    ctx.n(S + "['violations']", "{:.0f}"),
                    str(s["errors"]),
                    str(s["length_stops"]),
                    ctx.n(S + "['constrained_tok_s']"),
                    ctx.n(S + "['unconstrained_tok_s']"),
                ]
            ],
        )
        + before
    )


def sec_uptime(ctx: Ctx) -> str:
    U = "j('results/uptime/split_20261213T0353Z.json')"
    AW = U + "['by_host_state']"
    return (
        "<p>An outside probe (<code>.github/workflows/uptime.yml</code>) checks the "
        "public endpoint on a schedule and renders a status page on the "
        f'<code>uptime</code> branch: <a href="{UPTIME_STATUS}">STATUS.md</a>. It is '
        "reported, not a target: the roadmap's uptime goal was replaced by a soak "
        "test (72 h of scripted load from GitHub runners, <code>bench/soak.py</code>; "
        'its result is in the <a href="#targets">targets</a>). The probe chains '
        "itself every fifteen minutes. Over the record to 2026-12-13 03:53Z, "
        f"{ctx.n(U + "['up']", '{}')} of "
        f"{ctx.n(U + "['probes']", '{}')} probes "
        f"({ctx.n(U + "['uptime_pct']", '{:.2f}', 'down')}%) were up, and "
        f"{ctx.n(AW + "['awake_uptime_pct']", '{:.2f}', 'down')}% of "
        f"the {ctx.n(AW + "['awake']", '{}')} with the host awake "
        f"({_copied(ctx, 'results/uptime/split_20261213T0353Z.json', 'split')}).</p>"
    )


# ---------------------------------------------------------------------------
# Targets and misses
# ---------------------------------------------------------------------------


def verdict(ok: bool | None, text: str | None = None) -> str:
    if ok is None:
        return f'<span class="other">{esc(text or "not settled")}</span>'
    cls = "met" if ok else "missed"
    return f'<span class="{cls}">{esc(text or cls)}</span>'


def recorded(ctx: Ctx, path: str) -> datetime.datetime:
    """The time a results file records for its run: the first ISO ``date``
    found in it (depth first), else the soak's ``last`` record. A file that
    records neither cannot be ordered and fails the build."""

    def find(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("date", "last") and isinstance(v, str) and DATE_RE.match(v):
                    return v
            for v in o.values():
                if (r := find(v)) is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                if (r := find(v)) is not None:
                    return r
        return None

    s = find(ctx.j(path))
    if s is None:
        raise ValueError(f"{path} records no date; a target row cannot order it")
    t = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=datetime.UTC)


ORDERS = ("vllm_first", "nanoserve_first")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")

# the outcome files behind each roadmap target, oldest kind first: each entry
# is (target key, file whose recorded date orders it, renderer name). The row
# shows the newest by that date, never by name or by its place here
CANDIDATES: list[tuple[str, str, str]] = [
    ("bench", "results/compare.json", "bench_table"),
    ("c8", "results/compare_t4_nanoserve_first_compiled.json", "c8_compiled"),
    ("c8", "results/fused_default/summary.json", "c8_defaults"),
    ("c1", "results/compare_t4_nanoserve_first_compiled.json", "c1_compiled"),
    ("c1", "results/gemv_c1/summary.json", "c1_gemv"),
    ("ttft_mac", "results/compare.json", "ttft_mac"),
    ("ttft_t4", "results/compare_t4_nanoserve_first_compiled.json", "ttft_compiled"),
    (
        "ttft_t4",
        "results/ttft_repeat/session/short_gp_nanoserve_first.json",
        "ttft_repeat",
    ),
    ("c32_7b", "results/compare_t4_vllm_first_compiled.json", "c32_compiled"),
    ("c32_7b", "results/l4_pack_attn/short_pp_vllm_first.json", "c32_l4"),
    (
        "vllm_115",
        "results/repro_t4_fused/headline_fused_nanoserve_first.json",
        "v115_fused",
    ),
    (
        "vllm_115",
        "results/cascade_kernel_t4/session/cascade_confirm.json",
        "v115_cascade",
    ),
    ("spec", "results/spec_draft_hybrid.json", "spec_m4"),
    ("spec", "results/spec_compile_t4/session/cc/summary.json", "spec_t4"),
    ("spec", "results/spec_eagle_check_t4/session/check/result.json", "spec_eagle"),
    ("constrained", "results/constrained_suite.json", "constrained"),
    ("tp", "results/tp_check.json", "tp_3b"),
    ("tp", "results/tp_graph_l4/session/tpg_tp_first.json", "tp_l4"),
    ("lora", "results/lora_study.json", "lora_m4"),
    ("lora", "results/lora_qkv_t4/session/lora_study_t4_qkv.json", "lora_t4"),
    ("soak", "results/soak_causes_20261204T1834Z.json", "soak"),
]

TARGETS: list[tuple[str, str]] = [
    ("bench", "Benchmark table in the README by 12-04"),
    ("c8", "90% of vLLM tokens/s at concurrency 8 (1B to 3B model)"),
    ("c1", "100% of vLLM tokens/s at concurrency 1 (1B to 3B model)"),
    ("ttft_mac", "TTFT p50 within 10% of the reference: Mac, against llama.cpp"),
    ("ttft_t4", "TTFT p50 within 10% of the reference: T4, against vLLM"),
    ("c32_7b", "90% of vLLM throughput at concurrency 32 (7B to 8B model, one GPU)"),
    ("vllm_115", "1.15x vLLM's throughput on one workload"),
    ("spec", "Speculative decoding 1.8x or better on greedy generation"),
    ("constrained", "Constrained decoding: 0 schema violations on a 1,000-case suite"),
    ("tp", "2-GPU serving at 1.7x single-GPU throughput (8B model)"),
    ("lora", "50 LoRA adapters hot-swapped with under 5% throughput cost"),
    (
        "soak",
        "72 h soak of the public endpoint under scripted load, with rate limits "
        "and a status page (replaced 99.9% over 90 days)",
    ),
]


def _copied(ctx: Ctx, path: str, label: str | None = None) -> str:
    """Link a committed file that no expression reads, and copy it to the site
    (build copies what ctx.read lists)."""
    if not (ctx.root / path).exists():
        return f"<code>{esc(path)}</code> (not committed)"
    ctx.read.add(path)
    return link(path, label)


def rel(path: str) -> str:
    """A results path without its leading results/ (summary.json alone is
    ambiguous: most outcomes have one)."""
    return path.removeprefix("results/")


def rlink(path: str) -> str:
    return link(path, rel(path))


def newest(ctx: Ctx, key: str) -> tuple[str, str, list[str]]:
    """(date file, renderer, the older date files) of target ``key``'s newest
    committed outcome; a file that is missing is skipped."""
    present = []
    for k, path, fn in CANDIDATES:
        if k != key:
            continue
        try:
            ctx.j(path)
        except Missing:
            continue
        present.append((path, fn))
    if not present:
        raise Missing(next(p for k, p, _ in CANDIDATES if k == key))
    if len(present) == 1:  # nothing to order
        return present[0][0], present[0][1], []
    have = sorted((recorded(ctx, path), path, fn) for path, fn in present)
    _, path, fn = have[-1]
    return path, fn, [p for _, p, _ in have[:-1]]


def target_rows(ctx: Ctx) -> list[list[str]]:
    rows: list[list[str]] = []
    # the compiled graph step's sessions (2026-12-04), the oldest T4 kind
    vf, nf = "compare_t4_vllm_first_compiled", "compare_t4_nanoserve_first_compiled"
    gs, vr = "nanoserve/paged_fused_graph_compiled", "vllm/cuda"
    both = rlink(f"results/{vf}.json") + ", " + rlink(f"results/{nf}.json")
    FD = "j('results/fused_default/summary.json')['session']['cells']"
    GC = "j('results/gemv_c1/summary.json')['session']['cells']['1']"
    TR = "j('results/ttft_repeat/summary.json')['session']['cells']['1']"
    L4 = "j('results/l4_pack_attn/summary.json')"
    RF = "j('results/repro_t4_fused/summary.json')['headline_fused']['32']"
    CK = "j('results/cascade_kernel_t4/summary.json')"
    TG = "j('results/tp_graph_l4/summary.json')['session']['orders']"
    LQ = "j('results/lora_qkv_t4/summary.json')['session']['conditions']"
    SO = "j('results/soak_causes_20261204T1834Z.json')"

    def bench_table():
        e = ctx.j("results/compare.json")["environment"]
        when = e.get("date", "")[:10]
        return (
            f"committed, runs dated {esc(when)}",
            verdict(bool(when) and when <= "2026-12-04"),
            rlink("results/compare.json"),
        )

    def pct_at(conc: int, model_note: str):
        a = float(ctx.evaluate(ctx.pct(vf, gs, vr, conc)))
        b = float(ctx.evaluate(ctx.pct(nf, gs, vr, conc)))
        s = (
            f"{ctx.n(ctx.pct(vf, gs, vr, conc), '{:.0f}', 'down')}% and "
            f"{ctx.n(ctx.pct(nf, gs, vr, conc), '{:.0f}', 'down')}% "
            f"({model_note}, T4, both orders)"
        )
        return a, b, s

    def c8_compiled():
        a, b, s = pct_at(8, "1.5B, compiled engine")
        return s, verdict(min(a, b) >= 90), both

    def c8_defaults():
        o = [f"100*{FD}['8']['{x}']['default_over_vllm']" for x in ORDERS]
        got = [float(ctx.evaluate(x)) for x in o]
        return (
            f"{ctx.n(o[0], '{:.0f}', 'down')}% and {ctx.n(o[1], '{:.0f}', 'down')}% "
            "of vLLM's tok/s, one per order (1.5B, the engine's defaults, T4)",
            verdict(min(got) >= 90),
            rlink("results/fused_default/summary.json"),
        )

    def c1_compiled():
        a, b, s = pct_at(1, "1.5B, compiled engine")
        apart = [not overlap(ctx.runs(f, gs, 1), ctx.runs(f, vr, 1)) for f in (vf, nf)]
        ok = (min(a, b) >= 100 and all(apart)) or (
            False if max(a, b) < 100 and all(apart) else None
        )
        return s, verdict(ok, None if ok is not None else "not settled"), both

    def c1_gemv():
        o = [f"{GC}['{x}']['gemv_over_vllm']" for x in ORDERS]
        got = [float(ctx.evaluate(x)) for x in o]
        row = ctx.j("results/gemv_c1/summary.json")["row"]["row"]
        return (
            f"{ctx.n(o[0], '{:.3f}', 'down')}x and {ctx.n(o[1], '{:.3f}', 'down')}x "
            "vLLM's tok/s in the two orders, ranges apart (1.5B, the engine's "
            "defaults with the T4 skinny-GEMM table, T4)",
            verdict(row == "met" and min(got) >= 1.0),
            rlink("results/gemv_c1/summary.json"),
        )

    def ttft_mac():
        cells = _mac_ttft(ctx, ctx.j("results/compare.json"))
        text = "; ".join(
            f"concurrency {c}: {o} vs {r} ms (+{a}%)" for c, o, r, a, _ in cells
        )
        met = [str(c) for c, *_, ok in cells if ok]
        missed = [str(c) for c, *_, ok in cells if not ok]
        if not missed:
            v = verdict(True)
        elif met:
            v = verdict(
                False,
                f"missed at concurrency {' and '.join(missed)}; met at {' and '.join(met)}",
            )
        else:
            v = verdict(False)
        return text + " (1.5B, Apple M4)", v, rlink("results/compare.json")

    def ttft_compiled():
        missed = []
        for conc in (1, 8, 32):
            for f in (vf, nf):
                o = ctx.mean(f, gs, conc, "ttft_p50_ms")
                v = ctx.mean(f, vr, conc, "ttft_p50_ms")
                if float(ctx.evaluate(f"{o}/{v}")) > 1.10:
                    missed.append(conc)
        return "compiled engine, eager prefill (1.5B, T4)", verdict(not missed), both

    def ttft_repeat():
        o = [
            f"{TR}['{x}']['default']['ttft_p50_ms']/{TR}['{x}']['vllm']['ttft_p50_ms']"
            for x in ORDERS
        ]
        got = [float(ctx.evaluate(x)) for x in o]
        row = ctx.j("results/ttft_repeat/summary.json")["row"]["row"]
        return (
            f"{ctx.n(o[0], '{:.2f}', 'up')} and {ctx.n(o[1], '{:.2f}', 'up')} times "
            "vLLM's at concurrency 1, the row's concurrency (1.5B, captured "
            "prefill, the engine's default, T4)",
            verdict(row == "met" and max(got) <= 1.10),
            rlink("results/ttft_repeat/summary.json"),
        )

    def c32_compiled():
        a, b, s = pct_at(32, "1.5B, compiled engine")
        return s + "; no 7B to 8B run in this file", verdict(None, "not measured"), both

    def c32_l4():
        e = [
            f"{L4}['short_pp']['32']['pooled']['d_vs_vllm']['ratio']",
            f"{L4}['headline_pp']['32']['pooled']['d_vs_vllm']['ratio']",
        ]
        got = [float(ctx.evaluate(x)) for x in e]
        return (
            f"{ctx.n(e[0], '{:.2f}', 'down')}x vLLM's tok/s on short prompts and "
            f"{ctx.n(e[1], '{:.2f}', 'down')}x on shared prefix, ranges apart in "
            "each order (Qwen2.5-7B-Instruct, fp16, one L4)",
            verdict(min(got) >= 0.90),
            rlink("results/l4_pack_attn/summary.json"),
        )

    def v115_fused():
        o = [f"{RF}['{x}']['ratio']" for x in ORDERS]
        got = [float(ctx.evaluate(x)) for x in o]
        shown = [ctx.n(x, "{:.2f}", "down") for x in o]
        ratio = (
            f"{shown[0]}x in both orders"
            if shown[0] == shown[1]
            else f"{shown[0]}x and {shown[1]}x in the two orders"
        )
        return (
            f"{ratio} vLLM's tok/s on shared prefix at concurrency 32 (1.5B, "
            "fused attention, T4)",
            verdict(min(got) >= 1.15),
            rlink("results/repro_t4_fused/summary.json"),
        )

    def v115_cascade():
        best, _, _ = v115_fused()
        saves = f"{CK}['saving']['saves_ms']"
        need = f"{CK}['needed_ms']"
        ok = float(ctx.evaluate(saves)) >= float(ctx.evaluate(need))
        return (
            f"best served: {best}; a cascade attention kernel, reattempted on "
            f"2026-12-25, saves {ctx.n(saves, '{:.2f}', 'down')} ms a step against "
            f"the {ctx.n(need, '{:.2f}')} ms the target needs and was not served",
            verdict(ok),
            rlink("results/repro_t4_fused/summary.json")
            + ", "
            + rlink("results/cascade_kernel_t4/summary.json"),
        )

    def spec_m4():
        p = "results/spec_draft_hybrid.json"
        d = ctx.j(p)
        best = max(
            float(ctx.evaluate(f"j('{p}')['results']['{g}']['speedup']['mean']"))
            for g in d["results"]
        )
        return "draft model on an Apple M4", verdict(best >= 1.8), rlink(p)

    def spec_t4():
        S = "j('results/spec_compile_t4/summary.json')['items']"
        code, rewrite = f"{S}['3']['code']", f"{S}['4']['rewrite']"
        return (
            f"{ctx.n(code, '{:.2f}', 'down')}x on code against a compiled graphed "
            f"plain decode ({ctx.n(rewrite, '{:.2f}', 'down')}x on rewrites; "
            "Qwen2.5-0.5B drafting for 1.5B, T4)",
            verdict(float(ctx.evaluate(code)) >= 1.8),
            rlink("results/spec_compile_t4/summary.json"),
        )

    def spec_eagle():
        best, _, src = spec_t4()
        E = "j('results/spec_eagle_check_t4/summary.json')"
        sp, go = f"{E}['model']['speedup']", f"{E}['go']"
        return (
            f"best served: {best}; an EAGLE-style draft head, reattempted on "
            f"2026-12-25, models to {ctx.n(sp, '{:.2f}', 'down')}x on code, under "
            f"its {ctx.n(go, '{:.2f}')}x go line, and was not served",
            verdict(False),
            src + ", " + rlink("results/spec_eagle_check_t4/summary.json"),
        )

    def constrained():
        S = "j('results/constrained_suite.json')['summary']"
        v = int(ctx.evaluate(S + "['violations']"))
        n = int(ctx.evaluate(S + "['cases']"))
        vs = ctx.n(S + "['violations']", "{:.0f}")
        ns = ctx.n(S + "['cases']", "{:,.0f}")
        return (
            f"{vs} violations on {ns} cases",
            verdict(v == 0 and n >= 1000),
            rlink("results/constrained_suite.json"),
        )

    def tp_3b():
        sp = "j('results/tp_check.json')['speedup']"
        return (
            f"direct engine {ctx.n(sp, '{:.2f}', 'down')}x (Qwen2.5-3B on two T4s)",
            verdict(float(ctx.evaluate(sp)) >= 1.7),
            rlink("results/tp_check.json"),
        )

    def tp_l4():
        o = [f"{TG}['{x}']['tp_over_one']" for x in ("one_first", "tp_first")]
        got = [float(ctx.evaluate(x)) for x in o]
        return (
            f"{ctx.n(o[0], '{:.3f}', 'down')}x and {ctx.n(o[1], '{:.3f}', 'down')}x "
            "one L4's tok/s in the two orders, ranges apart (Qwen2.5-7B-Instruct, "
            "fp16, two L4s, concurrency 32; Qwen2.5 has no 8B)",
            verdict(min(got) >= 1.7),
            rlink("results/tp_graph_l4/summary.json"),
        )

    def lora_m4():
        C = "j('results/lora_study.json')['conditions']"
        worst = max(
            float(ctx.evaluate(f"{C}['{k}']['cost_vs_base']"))
            for k in ("mixed", "hotswap")
        )
        return "Apple M4", verdict(worst < 0.05), rlink("results/lora_study.json")

    def lora_t4():
        e = [f"100*{LQ}['{k}']['cost']" for k in ("mixed_kq", "hotswap_katq")]
        worst = max(float(ctx.evaluate(x)) for x in e)
        return (
            f"{ctx.n(e[0], '{:.1f}', 'up')}% with every row on a different adapter, "
            f"{ctx.n(e[1], '{:.1f}', 'up')}% while hot-swapping (50 rank-16 adapters "
            "on q/k/v/o, Qwen2.5-1.5B, T4)",
            verdict(worst < 5.0),
            rlink("results/lora_qkv_t4/summary.json"),
        )

    def soak():
        span_e = f"{SO}['span_h']"
        chat, asleep = f"{SO}['chat']['availability_pct']", f"{SO}['mac_asleep_h']"
        span = float(ctx.evaluate(span_e))
        return (
            f"ran {ctx.n(span_e, '{:.2f}')} h; chat requests succeeded "
            f"{ctx.n(chat, '{:.1f}', 'down')}% of the time, while the hosting laptop "
            f"slept {ctx.n(asleep, '{:.2f}')} h of it; "
            f'the uptime probe is reported on the <a href="{UPTIME_STATUS}">uptime branch</a>',
            verdict(None, "ran to completion; no availability target")
            if span >= 72
            else verdict(False),
            rlink("results/soak_causes_20261204T1834Z.json"),
        )

    render = locals()
    for key, target in TARGETS:
        try:
            path, fn, older = newest(ctx, key)
            measured, v, src = render[fn]()
            if older:
                src += (
                    " (newest by recorded date; earlier: "
                    + ", ".join(esc(Path(p).name) for p in older)
                    + ")"
                )
        except Missing as m:
            measured, v, src = (
                "not recorded yet",
                verdict(None, "not recorded yet"),
                f"<code>{esc(m.path)}</code>",
            )
        rows.append([target, measured, v, src])
    return rows


def sec_targets(ctx: Ctx) -> str:
    return (
        "<p>Each row is a roadmap target, the measured value from the committed "
        "files, and whether it was met. The verdicts are computed from the files. "
        "A ratio whose min–max range overlaps the reference's is not counted as a "
        "win or a loss.</p>"
        + table(["Roadmap target", "Measured", "Verdict", "Source"], target_rows(ctx))
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

SECTIONS = [
    ("targets", "Targets and misses", sec_targets),
    ("mac", "nanoserve against llama.cpp on an Apple M4", sec_mac),
    ("t4", "nanoserve against vLLM on a T4", sec_t4),
    (
        "stepprof",
        "Where the concurrency-8 gap is: one decode step against vLLM",
        sec_stepprof,
    ),
    ("loop", "Serving loop", sec_loop),
    ("compiled", "Compiled graph step", sec_compiled),
    ("attn", "Fused rotary, KV write and attention", sec_attn),
    ("gemv", "Merged decode projections and a skinny GEMM", sec_gemv),
    ("prefix", "Shared-prefix serving", sec_prefix),
    ("spec", "Speculative decoding with a draft model", sec_spec),
    ("quant", "Weight-only int8 and int4", sec_quant),
    ("metal", "Paged decode attention as a Metal kernel", sec_metal),
    ("lora", "Many LoRA adapters in one batch", sec_lora),
    ("tp", "Tensor parallel on two T4s", sec_tp),
    ("constrained", "JSON-schema constrained decoding", sec_constrained),
    ("uptime", "Uptime probe", sec_uptime),
]


# sections that show a target's early runs: the row's newest outcome is in
# the targets table, which reads it by recorded date
EARLIER = {
    anchor: (
        "These are the target's first runs, from early December. Its newest "
        'outcome, and the verdict, are in the <a href="#targets">targets</a> table.'
    )
    for anchor in ("prefix", "spec", "lora", "tp")
}


def render(root: Path, commit: str | None = None) -> tuple[str, Ctx]:
    ctx = Ctx(root)
    body = []
    for anchor, title, fn in SECTIONS:
        note = f'<p class="meta">{EARLIER[anchor]}</p>' if anchor in EARLIER else ""
        body.append(f'<h2 id="{anchor}">{esc(title)}</h2>{note}{guarded(fn, ctx)}')
    toc = " · ".join(
        f'<a href="#{a}">{esc(t.split(":")[0])}</a>' for a, t, _ in SECTIONS
    )
    built = f" Built from commit <code>{esc(commit[:7])}</code>." if commit else ""
    page = (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        "<title>nanoserve: measured results</title>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<style>{STYLE}</style></head><body>"
        "<h1>nanoserve: measured results</h1>"
        "<p>nanoserve is a from-scratch LLM inference server in Python and PyTorch: a "
        "continuous batcher, a paged KV cache, decode-attention kernels (Triton on "
        "CUDA, Metal on Apple Silicon), CUDA graphs and an OpenAI-compatible HTTP "
        "API. It is built to answer one question: which published serving "
        "optimizations pay off on realistic workloads, and by how much, measured one "
        "at a time against a reference server on the same hardware.</p>"
        "<p>Every measured number below is computed from a committed JSON file in "
        "<code>results/</code>, copied next to this page and linked from each "
        "section with the commit, machine and load it records. Misses are listed "
        "as plainly as wins. Lossless changes (batching, paging, prefix caching, "
        "the attention kernels, speculative decoding) are checked token-exact "
        "against single-sequence greedy decoding before any speed is taken. "
        "Quantization is lossy by design and is judged by perplexity instead. In "
        "fp16 on a GPU, speculative decoding and tensor parallel can leave plain "
        "greedy output after many tokens; the sections below say where. "
        f'Source: <a href="{REPO}">github.com/Savi-Swar/nanoserve</a>; '
        f'method and narrative: the <a href="{REPO}#readme">README</a> and '
        f'<a href="{REPO}/blob/main/DESIGN.md">DESIGN.md</a>.{built}</p>'
        f'<p class="meta">{toc}</p>' + "".join(body) + "</body></html>"
    )
    return page, ctx


def build(out: Path, root: Path = ROOT, commit: str | None = None) -> Path:
    page, ctx = render(root, commit)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(exist_ok=True)
    for rel in sorted(ctx.read):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, out / rel)
    (out / "index.html").write_text(page)
    (out / ".nojekyll").write_text("")
    return out / "index.html"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "_site")
    ap.add_argument("--root", type=Path, default=ROOT, help="repo root to read")
    ap.add_argument("--commit", default=None)
    a = ap.parse_args(argv)
    p = build(a.out, a.root, a.commit)
    n = sum(1 for f in (a.out / "results").rglob("*") if f.is_file())
    print(f"wrote {p} and {n} results files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
