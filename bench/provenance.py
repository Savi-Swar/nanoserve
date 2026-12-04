"""Which code a result was measured on.

A bare HEAD sha is not enough: a study run on an uncommitted working tree
would name the parent commit, not the code it measured. `git_state` records
HEAD, whether the tree was dirty, which paths differed, and a sha256 over
`git diff HEAD` plus every untracked file's path and bytes, so a later
commit can be checked against it (equal hash on that commit's parent with
the same changes applied) and a reader can tell a clean run from a dirty one.
Files under results/ are outputs, not code: a study that runs after another
in the same checkout finds the first one's result file there. They are
listed as `git_result_paths` and do not make the tree dirty.
"""

from __future__ import annotations

import hashlib
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = "results/"


def _git(*args: str, root: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True)


def git_state(root: str = ROOT) -> dict:
    try:
        head = _git("rev-parse", "--short", "HEAD", root=root).strip()
        status = _git("status", "--porcelain", "--untracked-files=all", root=root)
        untracked = sorted(
            line[3:] for line in status.splitlines() if line.startswith("?? ")
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git": None, "git_dirty": None}
    every = sorted(line[3:] for line in status.splitlines())
    outputs = [p for p in every if p.startswith(OUTPUTS)]
    paths = [p for p in every if not p.startswith(OUTPUTS)]
    untracked = [p for p in untracked if not p.startswith(OUTPUTS)]
    base = {"git": head}
    if outputs:
        base["git_result_paths"] = outputs[:200]
    if not paths:
        return {**base, "git_dirty": False}
    diff = _git(
        "diff", "HEAD", "--binary", "--", ".", f":(exclude){OUTPUTS}", root=root
    )
    h = hashlib.sha256(diff.encode())
    for p in untracked:
        h.update(p.encode() + b"\0")
        try:
            with open(os.path.join(root, p), "rb") as f:
                h.update(f.read())
        except OSError:
            pass
    return {
        **base,
        "git_dirty": True,
        "git_dirty_paths": paths[:200],
        "git_worktree_sha256": h.hexdigest(),
    }
