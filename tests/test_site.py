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

MANIFEST = json.loads((ROOT / "tests" / "readme_numbers.json").read_text())["numbers"]

# README quantities the page must carry; if a section stops tying one of these
# to the README's expression, the consistency check would silently shrink
MUST_TIE = {
    "73",  # % of vLLM at concurrency 8 and 32, v6 sessions
    "948.9",
    "1,300.3",
    "85",
    "95",
    "108",
    "110",
    "52",
    "13.86",
    "19.1",
    "22.3",
    "3.3",
    "7.1",
    "496",
    "1,629",
    "404.8",
    "1.40",
    "1.27",
    "1.34",
    "1.03",
    "2944",
    "13.365",
    "36.0",
    "44.2",
    "15.8",
    "168.3",
    "1.20",
    "284.0",
    "15.1",
    "18.1",
    "0.74",
    "0.79",
    "0.80",
    "0.76",
    "88",
    "24.8",
    "543.8",
    "631.1",
    "29.5",
    "91.7",
    "0.86",
    "0.71",
    "1.06",
    "754.1",
    "282",
    "271",
    "99",
    "771",
    "170",
    # latest T4 session against vLLM (v8)
    "80",
    "79",
    "83",
    "122",
    "1,023.6",
    "1,302.3",
    "1,239.3",
    # serving loop
    "1.88",
    "0.95",
    "26.0",
    "28.7",
    "28.8",
    "963.0",
    "1,032.0",
    "354.4",
    "358.1",
    "19.3",
    # compiled graph step
    "433.5",
    "407.7",
    "1,114.8",
    "1.06",
    "1.04",
    "64",
    "384.5",
    "363.3",
    "1,101.9",
    "1,053.5",
    "26.9",
    "3.33",
    "2.34",
    "169",
    "112",
    "232.0",
    "386.1",
}


def by_expr() -> dict[str, tuple[str, str]]:
    out = {}
    for e in MANIFEST:
        exprs = e.get("expr", [])
        for x in exprs if isinstance(exprs, list) else [exprs]:
            out[x] = (e["text"], e["fmt"])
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
        # evaluated independently, by the README test's own evaluator
        assert mfmt.format(evaluate(expr)) == text, expr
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
    assert len(rows) == 11
    for target, measured, verdict, _ in rows:
        assert re.search(r'class="(met|missed|other)"', verdict), target
        assert "not recorded yet" not in measured, target
