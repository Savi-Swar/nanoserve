"""The results page shows the README's numbers verbatim and fails soft.

bench/site.py takes every number through an expression in the README
manifest's language (tests/readme_numbers.json). When the page shows a
quantity the README also states, it builds the identical expression, so this
test can find the README's text for it and require the page's string to be
the same. The Mac table is checked cell by cell against the README's
generated block. Missing files must render "not recorded yet", and every value
read from a file must be HTML-escaped.
"""

from __future__ import annotations

import json
import re
import shutil
from html.parser import HTMLParser

import pytest

from bench import site
from tests.test_readme_numbers import README, ROOT, evaluate, readme_numbers
from tests.test_readme_numbers import shown as shown_as

MANIFEST = json.loads((ROOT / "tests" / "readme_numbers.json").read_text())["numbers"]


def way_of(expr: str) -> str | None:
    """The README's rounding direction for ``expr`` (its first entry)."""
    for e in MANIFEST:
        exprs = e.get("expr", [])
        exprs = exprs if isinstance(exprs, list) else [exprs]
        if expr in exprs:
            ways = e.get("round")
            ways = ways if isinstance(ways, list) else [ways] * len(exprs)
            return ways[exprs.index(expr)]
    return None


# README quantities the page must carry; if a section stops tying one of these
# to the README's expression, the consistency check would silently shrink
MUST_TIE = {
    "73",  # % of vLLM at concurrency 8 and 32, v6 sessions
    "948.9",
    "1,300.3",
    "84",
    "95",
    "108",
    "109",
    "52",
    "13.86",
    "19.1",
    "22.4",
    "3.3",
    "7.1",
    "496",
    "1,629",
    "404.7",
    "1.40",
    "1.27",
    "1.34",
    "1.03",
    "2944",
    "13.365",
    "35.9",
    "44.1",
    "15.8",
    "168.3",
    "1.19",
    "284.0",
    "15.2",
    "18.2",
    "0.74",
    "0.79",
    "0.79",
    "0.75",
    "88",
    "24.8",
    "543.8",
    "631.1",
    "29.5",
    "91.7",
    "0.86",
    "0.71",
    "1.06",
    "754.2",
    "282",
    "270",
    "99",
    "771",
    "169",
    # latest T4 session against vLLM (v8)
    "80",
    "79",
    "83",
    "121",
    "1,023.6",
    "1,302.3",
    "1,239.3",
    # serving loop
    "1.88",
    "0.95",
    "26.0",
    "28.8",
    "28.8",
    "963.1",
    "1,032.0",
    "354.4",
    "358.1",
    "19.4",
    # compiled graph step
    "433.4",
    "407.7",
    "1,114.8",
    "1.06",
    "1.03",
    "64",
    "384.5",
    "363.3",
    "1,101.9",
    "1,053.5",
    "26.9",
    "3.32",
    "2.35",
    "169",
    "112",
    "232.0",
    "386.2",
}


def by_expr() -> dict[str, tuple[str, str]]:
    out = {}
    for e in MANIFEST:
        exprs = e.get("expr", [])
        for x in exprs if isinstance(exprs, list) else [exprs]:
            out.setdefault(x, (e["text"], e["fmt"]))  # the first, as Ctx does
    return out


@pytest.fixture(scope="module")
def rendered():
    return site.render(ROOT, "0123456789abcdef")


def test_page_numbers_equal_the_readme_text(rendered):
    page, ctx = rendered
    index = by_expr()
    readme = readme_numbers(README.read_text())
    tied = {}
    for expr, fmt, shown in ctx.used:
        if expr not in index:
            continue
        text, mfmt = index[expr]
        assert fmt == mfmt, f"{expr}: page fmt {fmt}, README fmt {mfmt}"
        # evaluated independently, by the README test's own evaluator, with
        # the README's rounding direction for this expression
        assert shown_as(evaluate(expr), mfmt, way_of(expr)) == text, expr
        assert shown == text, f"page shows {shown}, README says {text} for {expr}"
        assert text in readme
        assert shown in page
        tied[text] = expr
    missing = MUST_TIE - set(tied)
    assert not missing, f"page no longer ties these README numbers: {sorted(missing)}"


def test_scoped_claims_are_not_on_the_page(rendered):
    page, ctx = rendered
    # the 0.5B "34% of vLLM" (summary.txt) mixes the ladder's workload with
    # vLLM's own; the page uses the matched runs in results/match.json instead
    assert "results/summary.txt" not in ctx.read
    assert not any("best is" in expr for expr, _, _ in ctx.used)
    assert "every optimization is token-exact" not in page.lower()
    # intervals come from the committed file, not recomputed on the page
    assert any("['ratio_interval'][0]" in expr for expr, _, _ in ctx.used)


def readme_mac_rows() -> list[list[str]]:
    md = README.read_text()
    block = md[md.index("<!-- compare:start -->") : md.index("<!-- compare:end -->")]
    rows = []
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("| ") and cells[0].isdigit():
            rows.append(cells)
    return rows


def test_mac_table_matches_the_readme_block(rendered):
    page, ctx = rendered
    want = readme_mac_rows()
    got = site.mac_rows(ctx.j("results/compare.json"))
    assert want and got == want
    for row in got:
        for cell in row:
            assert site.esc(cell) in page
    headline = re.search(r"\*\*Headline.*", README.read_text()).group(0)
    for pct in re.findall(r"(\d+%) at concurrency", headline):
        assert any(row[-1].startswith(pct) for row in got)


def sections(page: str) -> dict[str, str]:
    parts = re.split(r'<h2 id="([a-z0-9]+)">', page)[1:]
    return dict(zip(parts[::2], parts[1::2], strict=True))


def test_missing_files_render_not_recorded_yet(tmp_path):
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    out = tmp_path / "_site"
    site.build(out, root=root)
    page = (out / "index.html").read_text()
    secs = sections(page)
    assert set(secs) == {a for a, _, _ in site.SECTIONS}
    for name, body in secs.items():
        if name != "uptime":
            assert "not recorded yet" in body, name
    assert list((out / "results").iterdir()) == []


def test_one_file_present_renders_only_its_section(tmp_path):
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    shutil.copy(ROOT / "results" / "compare.json", root / "results")
    page, _ = site.render(root)
    secs = sections(page)
    assert "not recorded yet" not in secs["mac"]
    assert "llama.cpp/metal" in secs["mac"]
    assert "not recorded yet" in secs["t4"]


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: set[str] = set()

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)


def test_values_from_files_are_escaped(tmp_path):
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    d = json.loads((ROOT / "results" / "compare.json").read_text())
    d["environment"]["model"] = "<script>alert(1)</script>"
    d["environment"]["date"] = "<img src=x>"
    for c in d["cells"]:
        if c["server"] != d["reference"]:
            c["server"] = "nano<b>serve</b>"
    (root / "results" / "compare.json").write_text(json.dumps(d))
    page, _ = site.render(root)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "nano&lt;b&gt;serve&lt;/b&gt;" in page
    p = _Tags()
    p.feed(page)
    assert not {"script", "img", "b"} & p.tags


def test_build_copies_every_file_it_reads(tmp_path):
    out = tmp_path / "_site"
    site.build(out, commit="0123456789abcdef")
    page = (out / "index.html").read_text()
    assert "Built from commit <code>0123456</code>" in page
    res = out / "results"
    copied = {str(p.relative_to(res)) for p in res.rglob("*") if p.is_file()}
    assert {"compare.json", "lora_study.json", "loopprof_t4/a42ca28/c32.json"} <= copied
    for name in copied:
        assert (out / "results" / name).read_bytes() == (
            ROOT / "results" / name
        ).read_bytes()
    for href in re.findall(r'href="(results/[^"]+)"', page):
        if href.endswith(".json"):
            assert (out / href).exists(), href


def test_targets_table_judges_every_row(rendered):
    _, ctx = rendered
    rows = site.target_rows(site.Ctx(ROOT))
    assert len(rows) == len(site.TARGETS) == 12
    for target, measured, verdict, _ in rows:
        assert re.search(r'class="(met|missed|other)"', verdict), target
        assert "not recorded yet" not in measured, target


# -- the targets table shows each target's newest committed outcome -------------


def test_every_target_row_shows_the_newest_outcome_by_recorded_date():
    ctx = site.Ctx(ROOT)
    for key, _ in site.TARGETS:
        cands = [(p, fn) for k, p, fn in site.CANDIDATES if k == key]
        assert cands, key
        path, fn, older = site.newest(ctx, key)
        if len(cands) > 1:
            dates = {p: site.recorded(ctx, p) for p, _ in cands}
            assert dates[path] == max(dates.values()), key
            assert all(dates[p] < dates[path] for p in older), key
            assert sorted([path, *older]) == sorted(p for p, _ in cands)


def test_every_candidate_records_a_date_and_has_a_renderer():
    ctx = site.Ctx(ROOT)
    keys = {k for k, _ in site.TARGETS}
    for key, path, fn in site.CANDIDATES:
        assert key in keys, key
        assert (ROOT / path).exists(), path
        assert site.recorded(ctx, path).year == 2026, path
        assert f"    def {fn}(" in (ROOT / "bench/site.py").read_text(), fn


def _copy_root(tmp_path, paths):
    root = tmp_path / "repo"
    for p in [*paths, "tests/readme_numbers.json"]:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / p, root / p)
    return root


def test_an_older_file_dated_later_would_be_shown(tmp_path):
    # the pick follows the recorded date, not the file name or list order:
    # re-date the 12-04 compiled session after the 12-14 defaults session
    # and the c8 row must switch to it
    old = "results/compare_t4_nanoserve_first_compiled.json"
    new = "results/fused_default/summary.json"
    root = _copy_root(
        tmp_path, [old, new, "results/compare_t4_vllm_first_compiled.json"]
    )
    assert site.newest(site.Ctx(root), "c8")[0] == new
    d = json.loads((root / old).read_text())
    d["environment"]["date"] = "2026-12-31T00:00+00:00"
    (root / old).write_text(json.dumps(d))
    path, fn, older = site.newest(site.Ctx(root), "c8")
    assert (path, fn, older) == (old, "c8_compiled", [new])


def test_a_file_that_records_no_date_fails_when_it_must_be_ordered(tmp_path):
    old = "results/compare_t4_nanoserve_first_compiled.json"
    new = "results/fused_default/summary.json"
    root = _copy_root(tmp_path, [old, new])
    d = json.loads((root / old).read_text())
    del d["environment"]["date"]
    (root / old).write_text(json.dumps(d))
    with pytest.raises(ValueError, match="records no date"):
        site.newest(site.Ctx(root), "c8")


# the README's word for each row's verdict, where the README states one
README_VERDICT = {
    "c8": ("met", "which meets the roadmap's 90%"),
    "c1": ("met", "which meets the roadmap's 100%"),
    "ttft_t4": ("met", "which meets the roadmap's 1.10"),
    "c32_7b": ("met", "the roadmap's one-GPU form is met on an L4"),
    "vllm_115": ("missed", "**Against vLLM, the target is not met.**"),
    "spec": ("missed", "Speculative decoding's 1.8x is closed as missed"),
    "tp": ("missed", "the roadmap's 1.7x is missed"),
    "lora": ("missed", "50 LoRA adapters under 5% is closed as missed"),
    "soak": ("other", "The soak ran to completion"),
    "constrained": ("met", None),
}


def test_each_target_verdict_is_the_readmes():
    readme = " ".join(README.read_text().split())
    rows = dict(zip([k for k, _ in site.TARGETS], site.target_rows(site.Ctx(ROOT))))
    for key, (cls, words) in README_VERDICT.items():
        assert f'class="{cls}"' in rows[key][2], (key, rows[key][2])
        if words:
            assert words in readme, (key, words)


def test_no_stale_status_text_on_the_page(rendered):
    page, _ = rendered
    text = " ".join(re.sub(r"<[^>]+>", " ", page).split())
    for stale in (
        "no 7B to 8B model has been run",
        "not yet run",
        "not measured at 8B",
        "the flag stays off",
        "Two flags, both off by default",
        "The prefix cache needs the gather engine",
        "not yet been shown to fire",
        "Latest session",
        "greedy completions",
    ):
        assert stale not in text, stale
    assert "repetition penalty of 1.1" in text


# Every figure the targets table prints, in order per target, with the
# direction the round-against-us rule gives it: our speeds, ratios and
# availability down; our latencies, costs and gaps up; a reference's figure in
# its own favour; None where no side is favoured (counts, run lengths, a bar).
TARGET_WAYS = {
    "c8": ["down", "down"],  # share of vLLM's tok/s, each order
    "c1": ["down", "down"],  # ratio to vLLM, each order
    # per concurrency: our TTFT, the reference's, our percent above it
    "ttft_mac": ["up", "down", "up"] * 3,
    "ttft_t4": ["up", "up"],  # our TTFT over vLLM's, each order
    "c32_7b": ["down", "down"],  # ratio to vLLM, short and shared prefix
    # best served ratio each order; the cascade kernel's ms; the bar it missed
    "vllm_115": ["down", "down", "down", None],
    # code and rewrite speedups; the EAGLE model's speedup; its 1.65x bar
    "spec": ["down", "down", "down", None],
    "constrained": [None, None],  # violations, cases
    "tp": ["down", "down"],  # two GPUs over one, each order
    "lora": ["up", "up"],  # cost of adapters: mixed, hot-swapping
    "soak": [None, "down", None],  # hours run, chat availability, hours asleep
}


def _target_figures(monkeypatch):
    """(target key, expr, fmt, way passed, way applied, text) for each figure."""
    rec, key = [], [None]
    newest, n = site.newest, site.Ctx.n

    def spy_newest(ctx, k):
        key[0] = k
        return newest(ctx, k)

    def spy_n(self, expr, fmt="{:.1f}", way=None):
        s = n(self, expr, fmt, way)
        e, f, _ = self.used[-1]
        applied = self.way.get(e) if e in self.manifest else way
        rec.append((key[0], e, f, way, applied, s))
        return s

    monkeypatch.setattr(site, "newest", spy_newest)
    monkeypatch.setattr(site.Ctx, "n", spy_n)
    site.target_rows(site.Ctx(ROOT))
    return rec


def test_each_target_figure_rounds_against_nanoserve(monkeypatch):
    from tests.test_readme_numbers import directed

    rec = _target_figures(monkeypatch)
    got: dict[str, list] = {}
    for key, expr, fmt, passed, applied, text in rec:
        got.setdefault(key, []).append(applied)
        # the renderer states the direction itself, so a figure that stops
        # being tied to the README keeps it; a tied one agrees with the README
        assert passed == applied, (key, expr, passed, applied)
        v = evaluate(expr)
        want = directed(v, fmt, applied) if applied else fmt.format(v)
        assert text == want, (key, expr, text, want)
    assert got == TARGET_WAYS


def test_the_page_builds_as_the_pages_workflow_runs_it(tmp_path):
    """.github/workflows/pages.yml runs `python3 bench/site.py` as a script:
    bench/ is on the path, the repository root is not. Main ddb93ee's Pages
    build failed on `from bench import fill_readme`, which the in-process
    tests above import without trouble."""
    import os
    import subprocess
    import sys

    wf = (ROOT / ".github/workflows/pages.yml").read_text()
    assert 'run: python3 bench/site.py --out _site --commit "$GITHUB_SHA"' in wf
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run(
        [sys.executable, "bench/site.py", "--out", str(tmp_path / "_site"),
         "--commit", "0" * 40],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-2000:]
    page = (tmp_path / "_site/index.html").read_text()
    assert "Roadmap target" in page and "llama.cpp/metal" in page
