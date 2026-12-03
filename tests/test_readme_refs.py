"""README.md refers only to things the committed repo contains.

Every relative link and every `results/...` path it mentions is tracked by
git, the generated benchmark block's markers are present, and no sentence
points at a table "above" or "at the top" (the Mac table lives only between
the markers, and is a pending notice until a clean run is committed).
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
