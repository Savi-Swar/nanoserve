"""README.md refers only to things the committed repo contains.

Every relative link and every `results/...` path it mentions is tracked by
git, the generated benchmark block's markers are present, and no sentence
points at a table "above" or "at the top" (the Mac table lives only between
the markers, and is a pending notice until a clean run is committed). Every
`#section` part of a link names a heading the target file has, by GitHub's
anchor rule.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()


def tracked() -> set[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return set(out.stdout.split())


def local_links(md: str) -> set[str]:
    targets = re.findall(r"\]\(([^)\s]+)\)", md)
    return {
        t.split("#")[0]
        for t in targets
        if not re.match(r"[a-z]+:", t) and not t.startswith("#")
    }


def anchor_links(md: str) -> set[tuple[str, str]]:
    """(file, anchor) for every relative link with a #section; file is "" for
    a link within the same document."""
    out = set()
    for t in re.findall(r"\]\(([^)\s]+)\)", md):
        if re.match(r"[a-z]+:", t) or "#" not in t:
            continue
        path, anchor = t.split("#", 1)
        out.add((path, anchor))
    return out


def slug(heading: str) -> str:
    """GitHub's heading anchor: lowercase, drop every character that is not a
    letter, digit, space, hyphen or underscore, spaces to hyphens."""
    text = re.sub(r"<[^>]+>", "", heading)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(md: str) -> set[str]:
    """Every anchor a Markdown file defines: one per ATX heading outside fenced
    code, with GitHub's -1, -2 suffixes for repeats."""
    seen: dict[str, int] = {}
    out = set()
    fence = None
    for line in md.splitlines():
        m = re.match(r"\s{0,3}(`{3,}|~{3,})", line)
        if m:
            mark = m.group(1)[0]
            if fence is None:
                fence = mark
            elif fence == mark:
                fence = None
            continue
        if fence is not None:
            continue
        h = re.match(r"\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not h:
            continue
        base = slug(h.group(1))
        n = seen.get(base, 0)
        seen[base] = n + 1
        out.add(base if n == 0 else f"{base}-{n}")
    return out


def broken_anchors(md: str, read) -> list[str]:
    """Links whose #section is not a heading of their target; read(path) gives
    a target file's text."""
    bad = []
    for path, anchor in sorted(anchor_links(md)):
        target = md if path == "" else read(path)
        if anchor not in anchors(target):
            bad.append(f"{path}#{anchor}")
    return bad


def results_paths(md: str) -> set[str]:
    return set(re.findall(r"results/[\w.\-/]+\.(?:json|txt|md|png)", md))


def test_markers_present_once_and_ordered():
    assert README.count("<!-- compare:start -->") == 1
    assert README.count("<!-- compare:end -->") == 1
    assert README.index("<!-- compare:start -->") < README.index("<!-- compare:end -->")


def test_no_reference_to_a_table_outside_the_block():
    for phrase in (
        "top of this README",
        "harness above",
        "table above",
        "Mac table above",
    ):
        assert phrase not in README, phrase


def test_relative_links_are_tracked_files():
    files = tracked()
    dirs = {str(Path(f).parent) for f in files}
    missing = sorted(t for t in local_links(README) if t not in files and t not in dirs)
    assert not missing, f"README links to untracked paths: {missing}"


# the generated block's inputs: named whether or not they are committed yet,
# and bench/fill_readme.py --check holds the block to them either way
GENERATOR_INPUTS = {"results/compare.json", "results/compare.md"}


def test_results_paths_are_tracked():
    files = tracked()
    missing = sorted(
        p for p in results_paths(README) - GENERATOR_INPUTS if p not in files
    )
    assert not missing, f"README cites results files not in git: {missing}"


def test_link_checker_catches_a_missing_file():
    md = "see [x](results/nope.json) and [y](README.md) and [z](https://a.b)"
    assert local_links(md) == {"results/nope.json", "README.md"}
    assert results_paths(md) == {"results/nope.json"}


def test_section_anchors_name_a_heading_of_their_target():
    def read(path: str) -> str:
        assert path.endswith(".md"), f"anchor into a non-Markdown file: {path}"
        return (ROOT / path).read_text()

    bad = broken_anchors(README, read)
    assert not bad, f"README links to sections that do not exist: {bad}"


def test_slug_follows_githubs_rule():
    assert slug("Limits and negative results") == "limits-and-negative-results"
    assert slug("Verify attention: a negative result") == (
        "verify-attention-a-negative-result"
    )
    assert slug("2026-12-20: the outcome") == "2026-12-20-the-outcome"
    assert slug("Since the Mac table: kernel, speculation") == (
        "since-the-mac-table-kernel-speculation"
    )
    assert slug("`bench.py` and *tp*") == "benchpy-and-tp"


def test_anchor_checker_catches_a_missing_section():
    doc = "# Top\n\n## Result\n\n```\n# not a heading\n```\n\n## Result\n"
    assert anchors(doc) == {"top", "result", "result-1"}
    md = (
        "[a](#top) [b](doc.md#result-1) [c](doc.md#not-a-heading) "
        "[d](#nope) [e](https://x.y/#z) [f](doc.md)"
    )
    assert broken_anchors(md + "\n# Top\n", lambda _: doc) == [
        "#nope",
        "doc.md#not-a-heading",
    ]
