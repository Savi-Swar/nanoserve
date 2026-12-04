"""bench.provenance: a dirty working tree is recorded as dirty, with a hash
that changes when the uncommitted code changes."""

import subprocess

from bench.provenance import git_state


def _repo(tmp_path):
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-q", "-m", "init")
    return tmp_path


def test_clean_tree_is_not_dirty(tmp_path):
    s = git_state(str(_repo(tmp_path)))
    assert s["git"] and s["git_dirty"] is False


def test_modified_and_untracked_files_are_recorded_and_hashed(tmp_path):
    root = _repo(tmp_path)
    (root / "a.py").write_text("x = 2\n")
    s1 = git_state(str(root))
    assert s1["git_dirty"] is True and "a.py" in s1["git_dirty_paths"]
    (root / "kernel.py").write_text("y = 1\n")
    s2 = git_state(str(root))
    assert "kernel.py" in s2["git_dirty_paths"]
    assert s2["git_worktree_sha256"] != s1["git_worktree_sha256"]
    (root / "kernel.py").write_text("y = 2\n")  # untracked content counts too
    assert git_state(str(root))["git_worktree_sha256"] != s2["git_worktree_sha256"]


def test_outside_a_repo_is_unknown(tmp_path):
    assert git_state(str(tmp_path))["git_dirty"] is None


def test_result_files_are_listed_but_do_not_make_the_tree_dirty(tmp_path):
    root = _repo(tmp_path)
    (root / "results").mkdir()
    (root / "results" / "tp_check.json").write_text("{}")
    s = git_state(str(root))
    assert s["git_dirty"] is False
    assert s["git_result_paths"] == ["results/tp_check.json"]
    (root / "a.py").write_text("x = 3\n")
    s2 = git_state(str(root))
    assert s2["git_dirty"] is True and s2["git_dirty_paths"] == ["a.py"]


def test_lock_state_reads_the_mode(tmp_path):
    from bench.provenance import lock_state

    f = tmp_path / "lock"
    f.write_text("nanoserve 2026-12-04T04:25:00Z HARD timing: x\n")
    assert lock_state(str(f))["bg_work"] is False
    f.write_text("nanoserve 2026-12-04T04:25:00Z SOFT setup\n")
    assert lock_state(str(f))["bg_work"] is True
    assert lock_state(str(tmp_path / "none")) == {"bench_lock": None, "bg_work": None}
