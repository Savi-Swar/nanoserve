"""Which code a result was measured on.

A bare HEAD sha is not enough: a study run on an uncommitted working tree
would name the parent commit, not the code it measured. `git_state` records
HEAD, whether the tree was dirty, which paths differed, and a sha256 over
`git diff HEAD` plus every untracked file's path and bytes, so a later
commit can be checked against it (equal hash on that commit's parent with
the same changes applied) and a reader can tell a clean run from a dirty one.
"""

from __future__ import annotations

import hashlib
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args: str, root: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True)


def git_state(root: str = ROOT) -> dict:
    try:
        head = _git("rev-parse", "--short", "HEAD", root=root).strip()
        status = _git("status", "--porcelain", "--untracked-files=all", root=root)
        diff = _git("diff", "HEAD", "--binary", root=root)
        untracked = sorted(
            line[3:] for line in status.splitlines() if line.startswith("?? ")
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git": None, "git_dirty": None}
    paths = sorted(line[3:] for line in status.splitlines())
    if not paths:
        return {"git": head, "git_dirty": False}
    h = hashlib.sha256(diff.encode())
    for p in untracked:
        h.update(p.encode() + b"\0")
        try:
            with open(os.path.join(root, p), "rb") as f:
                h.update(f.read())
        except OSError:
            pass
    return {
        "git": head,
        "git_dirty": True,
        "git_dirty_paths": paths[:200],
        "git_worktree_sha256": h.hexdigest(),
    }
