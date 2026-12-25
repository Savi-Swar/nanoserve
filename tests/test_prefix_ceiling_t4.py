"""The T4 prefix-attention profile (docs/prefix_ceiling_t4.md): its scorer
on synthetic outputs, the Kaggle wrapper, the doc's bands against the
scorer's, and the committed figures the doc quotes."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

import pytest

from bench import prefix_ceiling_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/prefix_ceiling_t4.md"
SHA = "d" * 40


def _m(x, spread=0.02):
    return {"mean": x, "min": x - spread, "max": x + spread}


def _session(k80=1.8, ku=6.0, ks=4.8, s80=21.0, s396=25.0, spread=0.02):
    def row(ctx, shared, x):
        return {
            "ctx": ctx,
            "B": 32,
            "shared": shared,
            "ms_per_step": {s.SERVED: _m(x, spread), "unfused_s1": _m(x + 9)},
        }

    def prof(ctx, x):
        return {
            "B": 32,
            "ctx_tokens": ctx,
            "step_ms_mean": x,
            "step_ms_min": x - spread,
            "step_ms_max": x + spread,
        }

    decoy = {"ctx": 396, "B": 8, "shared": 320, "ms_per_step": {s.SERVED: _m(0.1)}}
    return {
        "setup.result": {
            "sha": SHA,
            "dirty": "",
            "rc_checkout": 0,
            "rc_sync": 0,
            "rc_vllm": 0,
            "nvidia_smi": "Tesla T4, 15360 MiB, 580.1, 1590 MHz, 70.00 W",
        },
        "cuda.result": {"rc": 0},
        "attn_sweep.result": {"rc": 0},
        "stepprof_f1.result": {"rc": 0},
        "attn_sweep": {
            "rows": [decoy, row(80, 0, k80), row(396, 0, ku), row(396, 320, ks)]
        },
        "stepprof_f1": {
            "results": [
                {**prof(396, 9.0), "B": 8},
                prof(80, s80),
                prof(396, s396),
            ]
        },
    }


def test_a_clean_session_in_every_band_is_a_go():
    out = s.score(_session(), SHA)
    assert out["items"] == {"1": True, "2": True, "3": True, "4": True}
    assert out["verdict"] == "go" and out["items_held"] == 4
    assert out["kernel_ceiling"]["ms"] == pytest.approx(3.0)
    assert out["kernel_ceiling"]["ctx396_shared_ms"] == 4.8
    assert out["step_delta"]["ms"] == pytest.approx(4.0)
    assert out["sharing"]["saves_share"] == pytest.approx(0.2)
    assert out["needed_ms"] == 0.94 and out["go_ms"] == 1.20


@pytest.mark.parametrize(
    "ks, held",
    [(5.99, True), (6.01, False), (3.31, True), (3.29, False)],
)
def test_item_2_sharing_band_edges(ks, held):
    # unshared 6.0: sharing saves (6.0 - ks) / 6.0, band 0 to 0.45
    assert s.score(_session(ks=ks), SHA)["items"]["2"] is held


@pytest.mark.parametrize(
    "ks, held",
    [(3.01, True), (2.99, False), (6.39, True), (6.41, False)],
)
def test_item_3_ceiling_band_edges(ks, held):
    # ctx 80 at 1.8: the ceiling is ks - 1.8, band 1.2 to 4.6
    out = s.score(_session(ks=ks, ku=8.0), SHA)
    assert out["items"]["3"] is held


@pytest.mark.parametrize(
    "s396, held",
    [(23.51, True), (23.49, False), (27.49, True), (27.51, False)],
)
def test_item_4_step_band_edges(s396, held):
    assert s.score(_session(s396=s396), SHA)["items"]["4"] is held


def test_items_3_and_4_need_ranges_apart():
    d = _session(spread=0.02)
    d["attn_sweep"]["rows"][1]["ms_per_step"][s.SERVED]["max"] = 4.78  # = ks min
    out = s.score(d, SHA)
    assert out["items"]["3"] is False and out["verdict"] == "no_go"
    d = _session()
    d["stepprof_f1"]["results"][1]["step_ms_max"] = 24.98  # = step 396 min
    out = s.score(d, SHA)
    assert out["items"]["4"] is False and out["verdict"] == "no_go"


@pytest.mark.parametrize(
    "ks, s396, verdict",
    [
        (3.01, 22.21, "go"),  # ceiling 1.21, step 1.21: both just over the line
        (2.99, 25.0, "no_go"),
        (4.8, 22.19, "no_go"),
        (2.2, 21.5, "no_go"),
    ],
)
def test_the_go_rule_needs_both_differences_at_1_20(ks, s396, verdict):
    assert s.score(_session(ks=ks, s396=s396), SHA)["verdict"] == verdict


def test_the_go_rule_reads_the_shared_cell_at_batch_32():
    d = _session()
    # the unshared 396 cell and the batch-8 cell would both read as a no-go
    d["attn_sweep"]["rows"][2]["ms_per_step"][s.SERVED] = _m(2.0)
    assert s.score(d, SHA)["verdict"] == "go"
    d["attn_sweep"]["rows"][3]["ms_per_step"][s.SERVED] = _m(2.0)
    assert s.score(d, SHA)["verdict"] == "no_go"


CHANGES = {
    "another commit": lambda d: d["setup.result"].update(sha="e" * 40),
    "a short sha": lambda d: d["setup.result"].update(sha="d" * 12),
    "a dirty tree": lambda d: d["setup.result"].update(dirty=" M bench/x.py"),
    "checkout failed": lambda d: d["setup.result"].update(rc_checkout=1),
    "sync failed": lambda d: d["setup.result"].update(rc_sync=1),
    "not a T4": lambda d: d["setup.result"].update(nvidia_smi="NVIDIA L4, 23034 MiB"),
    "cuda tests failed": lambda d: d["cuda.result"].update(rc=1),
    "sweep failed": lambda d: d["attn_sweep.result"].update(rc=124),
    "profile failed": lambda d: d["stepprof_f1.result"].update(rc=1),
    "no profile result": lambda d: d.update({"stepprof_f1.result": None}),
    "no sweep": lambda d: d.update(attn_sweep=None),
    "no shared cell": lambda d: d["attn_sweep"]["rows"].pop(3),
    "no ctx-80 cell": lambda d: d["attn_sweep"]["rows"].pop(1),
    "no unshared cell": lambda d: d["attn_sweep"]["rows"].pop(2),
    "no served kernel": lambda d: d["attn_sweep"]["rows"][3]["ms_per_step"].pop(
        s.SERVED
    ),
    "no ctx-396 step": lambda d: d["stepprof_f1"]["results"].pop(2),
    "no ctx-80 step": lambda d: d["stepprof_f1"]["results"].pop(1),
}


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_an_incomplete_session_is_void(change):
    d = copy.deepcopy(_session())
    CHANGES[change](d)
    out = s.score(d, SHA)
    assert out["items"]["1"] is False and out["verdict"] == "void"
    assert out["items_held"] <= 3


def test_without_the_pinned_commit_the_session_is_void():
    assert s.score(_session())["verdict"] == "void"
    assert s.score(_session(), "e" * 40)["verdict"] == "void"


def test_load_dir_and_main_read_the_part_files(tmp_path, capsys):
    d = _session()
    for name, obj in d.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    assert s.load_dir(str(tmp_path)) == d
    out = tmp_path / "summary.json"
    assert s.main([str(tmp_path), "--pinned", SHA, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "go"
    assert json.loads(capsys.readouterr().out)["pinned"] == SHA
    (tmp_path / "attn_sweep.json").write_text("{not json")
    assert s.load_dir(str(tmp_path))["attn_sweep"] is None
    with pytest.raises(SystemExit):
        s.main([str(tmp_path)])


def _wrapper():
    spec = importlib.util.spec_from_file_location(
        "kaggle_prefix_ceiling_t4", ROOT / "scripts/kaggle_prefix_ceiling_t4.py"
    )
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    return w


def test_the_wrapper_runs_the_predicted_parts(monkeypatch):
    monkeypatch.setenv("NANOSERVE_FUSED_ATTN", "3")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/x")
    monkeypatch.setenv("VIRTUAL_ENV", "/y")
    w = _wrapper()
    assert w.PARTS == "setup,cuda,attn_served,stepprof"
    assert w.ENV == {
        "NANOSERVE_PARTS": w.PARTS,
        "NANOSERVE_OUT": "/kaggle/working/out",
        "NANOSERVE_REPO": "/tmp/nanoserve-repro",
        "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
        "NANOSERVE_STEPPROF_FLAGS": "1",
    }
    assert w.SESSION_S == 5400
    env = w.run_env(SHA)
    assert env["NANOSERVE_SHA"] == SHA and env["NANOSERVE_PARTS"] == w.PARTS
    assert "NANOSERVE_FUSED_ATTN" not in env and "VIRTUAL_ENV" not in env
    assert not [k for k in env if k.startswith("UV_")]
    assert "PATH" in env
    for bad in ("__SHA__", "d" * 7, "d" * 39, "d" * 41, "g" * 40, "D" * 40):
        monkeypatch.setattr(w, "SHA", bad)
        with pytest.raises(SystemExit, match="40-hex"):
            w.main()


class _Proc:
    pid = 4242

    def __init__(self, log, rc, during=None):
        self.log, self.rc, self.during = log, rc, during

    def wait(self):
        self.log.append("wait")
        if self.during:
            self.during()
        return self.rc


class _Timer:
    def __init__(self, log, seconds, fn):
        self.log, self.seconds, self.fn = log, seconds, fn
        self.daemon = False

    def start(self):
        self.log.append(("timer", self.daemon))

    def cancel(self):
        self.log.append("cancel")

    def join(self):
        self.log.append("join")


def _fake_session(monkeypatch, tmp_path, rc=0, rc_clone=0, during=None):
    """The wrapper with its processes, timer and paths replaced; returns
    (wrapper, log, calls)."""
    w = _wrapper()
    log, calls = [], {}
    venv = tmp_path / "venv-vllm"
    (venv / "bin").mkdir(parents=True)
    monkeypatch.setattr(w, "SHA", SHA)
    monkeypatch.setattr(w, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(w, "VLLM_VENV", str(venv))

    def run_capped(cmd, cap_s):
        calls["clone"] = (cmd, cap_s)
        log.append("clone")
        return rc_clone

    def popen(cmd, **kw):
        calls["repro"] = (cmd, kw)
        log.append("popen")
        return _Proc(log, rc, during and (lambda: during(w)))

    def timer(seconds, fn):
        calls["timer"] = _Timer(log, seconds, fn)
        return calls["timer"]

    monkeypatch.setattr(w, "run_capped", run_capped)
    monkeypatch.setattr(w.subprocess, "Popen", popen)
    monkeypatch.setattr(w.threading, "Timer", timer)
    return w, log, calls


@pytest.mark.parametrize("rc", [0, 1, 124])
def test_the_wrappers_main_runs_repro_at_the_sha_under_the_stop(
    monkeypatch, tmp_path, rc
):
    w, log, calls = _fake_session(monkeypatch, tmp_path, rc=rc)
    assert w.main() == rc
    # the stop is started first, as a daemon, for what is left of SESSION_S:
    # the clone and repro_t4 both run under it
    t = calls["timer"]
    assert log == [("timer", True), "clone", "popen", "wait", "cancel"]
    assert t.fn is w.hard_stop
    assert w.SESSION_S - 60 < t.seconds <= w.SESSION_S
    # a fresh clone, then the checkout at the pinned commit, capped
    cmd, cap = calls["clone"]
    assert cmd.startswith(f"rm -rf {w.SRC} && git clone -q ")
    assert f"git clone -q https://github.com/Savi-Swar/nanoserve.git {w.SRC}" in cmd
    assert cmd.endswith(f"&& git -C {w.SRC} checkout -q {SHA}")
    assert cap == w.CLONE_S == 300 and w.CLONE_S < w.SESSION_S
    # repro_t4 from that checkout, with the predicted parts and the SHA
    cmd, kw = calls["repro"]
    assert cmd[1:] == [f"{w.SRC}/scripts/repro_t4.py"]
    assert kw["env"] == w.run_env(SHA) and kw["env"]["NANOSERVE_PARTS"] == w.PARTS
    assert kw["cwd"] == "/tmp"
    # the venv is gone, the session's output folder is there
    assert not (tmp_path / "venv-vllm").exists() and (tmp_path / "out").is_dir()


def test_the_wrapper_stops_when_the_clone_fails(monkeypatch, tmp_path):
    w, log, calls = _fake_session(monkeypatch, tmp_path, rc_clone=124)
    with pytest.raises(SystemExit, match="rc 124"):
        w.main()
    assert log == [("timer", True), "clone", "cancel"] and "repro" not in calls


def test_the_wrapper_drops_the_venv_even_if_the_wait_raises(monkeypatch, tmp_path):
    def during(w):
        raise OSError("x")

    w, log, calls = _fake_session(monkeypatch, tmp_path, during=during)
    with pytest.raises(OSError):
        w.main()
    assert log[-1] == "cancel" and not (tmp_path / "venv-vllm").exists()


def test_after_the_stop_main_leaves_the_exit_to_it(monkeypatch, tmp_path):
    """The stop fires while repro_t4 runs: the wait returns -9, and main
    neither cancels the timer nor returns -9. It joins the stop's thread
    (which exits the process with 124) and its own code is 124."""
    w, log, calls = _fake_session(
        monkeypatch, tmp_path, rc=-9, during=lambda w: w.STOPPED.set()
    )
    assert not w.STOPPED.is_set()
    assert w.main() == 124
    assert log == [("timer", True), "clone", "popen", "wait", "join"]
    # the venv is the stop's to remove, not main's, once it has fired
    assert (tmp_path / "venv-vllm").exists()


def test_hard_stop_kills_the_tree_drops_the_venv_and_exits_124(monkeypatch, tmp_path):
    w, log, _ = _fake_session(monkeypatch, tmp_path)
    monkeypatch.setattr(
        w, "kill_tree", lambda root: log.append(("kill_tree", root, w.STOPPED.is_set()))
    )

    def leave(code):
        log.append(("exit", code, (tmp_path / "venv-vllm").exists()))
        raise SystemExit(code)

    monkeypatch.setattr(w.os, "_exit", leave)
    with pytest.raises(SystemExit):
        w.hard_stop()
    # this process's own tree, with STOPPED already set; then the venv; 124
    assert log == [("kill_tree", os.getpid(), True), ("exit", 124, False)]


def test_remove_venv_without_a_venv(monkeypatch, tmp_path):
    w = _wrapper()
    monkeypatch.setattr(w, "VLLM_VENV", str(tmp_path / "absent"))
    w.remove_venv()  # a session stopped before setup built it


def _stat(pid, name, ppid):
    return f"{pid} ({name}) S {ppid} {pid} {pid} 0 -1 4194304 100 0 0 0\n"


def test_descendants_reads_the_parent_chain_from_proc(tmp_path):
    w = _wrapper()
    tree = {10: 1, 11: 10, 12: 11, 13: 10, 20: 1, 21: 20, 30: 12}
    names = {11: "a b) c", 12: "(sd-pam)", 30: "tmux: server"}
    for pid, ppid in tree.items():
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(
            _stat(pid, names.get(pid, "python"), ppid)
        )
    # not a pid, and it has a stat file, as /proc/self does
    (tmp_path / "self").mkdir()
    (tmp_path / "self" / "stat").write_text(_stat(10, "python", 1))
    (tmp_path / "99").mkdir()  # gone since the listing: no stat file
    got = w.descendants(10, proc=str(tmp_path))
    assert sorted(got) == [11, 12, 13, 30]
    # parents before their children
    assert got.index(11) < got.index(12) < got.index(30)
    assert sorted(w.descendants(1, proc=str(tmp_path))) == sorted(tree)
    assert w.descendants(30, proc=str(tmp_path)) == []
    assert w.descendants(21, proc=str(tmp_path)) == []


def test_descendants_ends_on_a_cycle_and_lists_a_pid_once(tmp_path):
    """No real process table has one; a walk that met one would never end."""
    w = _wrapper()
    for pid, ppid in {40: 41, 41: 40, 42: 41}.items():
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(_stat(pid, "python", ppid))
    assert w.descendants(40, proc=str(tmp_path)) == [41, 42]
    assert sorted(w.descendants(41, proc=str(tmp_path))) == [40, 42]
    # a table that lists one process twice (two reads of ps can overlap)
    table = "  60  1\n  61 60\n  62 61\n  61 60\n  62 61\n"
    ran = []

    def ps(cmd, **kw):
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=table)

    real = w.subprocess.run
    w.subprocess.run = ps
    try:
        assert w.descendants(60, proc="/no-such-proc") == [61, 62]
    finally:
        w.subprocess.run = real
    assert ran == [["ps", "-A", "-o", "pid=,ppid="]]


CHILD = (
    "import subprocess, sys\n"
    "p = subprocess.Popen(['sleep', '60'], start_new_session=True)\n"
    "print(p.pid, flush=True)\n"
    "print(p.wait(), flush=True)\n"
    "sys.stdin.read()\n"
)


def _child():
    """A process that starts `sleep 60` in its own session, as repro_t4's
    sh() starts each command, prints its pid, then its exit code."""
    return subprocess.Popen(
        [sys.executable, "-c", CHILD],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


@pytest.mark.parametrize("proc", ["/proc", "/no-such-proc"])
def test_kill_tree_reaches_a_command_in_its_own_session(monkeypatch, proc):
    """With /proc where there is one, and through ps."""
    w = _wrapper()
    if proc == "/proc" and not os.path.isdir(proc):
        pytest.skip("no /proc on this platform; ps is the path here")
    real = w.descendants
    monkeypatch.setattr(w, "descendants", lambda root: real(root, proc=proc))
    child = _child()
    try:
        sleeper = int(child.stdout.readline())
        # a group kill of the child, what the wrapper did before, misses it:
        # the sleeper is in another group
        assert os.getpgid(sleeper) != os.getpgid(child.pid)
        assert w.descendants(child.pid) == [sleeper]
        assert w.kill_tree(child.pid) == [sleeper]
        # the child reaps it and reports the signal; the child itself lives
        assert child.stdout.readline().strip() == str(-signal.SIGKILL)
        assert child.poll() is None
        assert w.kill_tree(child.pid) == []
    finally:
        child.kill()
        child.wait()
    # this test's own process is no one's descendant here
    assert os.getpid() not in w.descendants(os.getpid())


CHILD2 = (
    "import subprocess, sys\n"
    "p = subprocess.Popen(['sh', '-c', 'sleep 60 & echo $!; wait'],\n"
    "                     start_new_session=True, stdout=subprocess.PIPE, text=True)\n"
    "print(p.pid, p.stdout.readline().strip(), flush=True)\n"
    "print(p.wait(), flush=True)\n"
    "sys.stdin.read()\n"
)


def _gone(pid: int, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_kill_tree_kills_every_level_under_the_child():
    """repro_t4's command is a shell with children of its own: the shell
    and what it started both go, the shell listed first."""
    w = _wrapper()
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD2],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    shell = sleeper = None
    try:
        shell, sleeper = map(int, child.stdout.readline().split())
        assert os.getpgid(shell) != os.getpgid(child.pid)
        assert w.descendants(child.pid) == [shell, sleeper]
        assert w.kill_tree(child.pid) == [shell, sleeper]
        assert child.stdout.readline().strip() == str(-signal.SIGKILL)
        assert _gone(sleeper), "the shell's own child outlived the kill"
        assert child.poll() is None and w.descendants(child.pid) == []
    finally:
        child.kill()
        child.wait()
        for pid in (shell, sleeper):
            if pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass


def test_run_capped_kills_the_group_at_the_cap(tmp_path):
    w = _wrapper()
    assert w.run_capped("exit 3", 30) == 3
    assert w.run_capped("true", 30) == 0
    mark = tmp_path / "pid"
    t0 = time.time()
    # the shell and the sleep it starts are one group: both go at the cap
    rc = w.run_capped(f"sleep 60 & echo $! > {mark}; wait", 1.0)
    assert rc == 124 and time.time() - t0 < 20
    sleeper = int(mark.read_text())
    for _ in range(100):
        try:
            os.kill(sleeper, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(sleeper, signal.SIGKILL)
        raise AssertionError("the capped command's child outlived the cap")


def test_the_stop_reaches_what_repro_starts():
    """Why the stop walks the parent chain: repro_t4 starts every command in
    its own session, so a group kill of repro_t4 would miss the command."""
    src = (ROOT / "scripts/repro_t4.py").read_text()
    body = src.split("def sh(cmd: str, cap_s")[1].split("\ndef ")[0]
    assert "start_new_session=True" in body
    w = (ROOT / "scripts/kaggle_prefix_ceiling_t4.py").read_text()
    assert "kill_tree(os.getpid())" in w and "os.killpg(proc.pid" not in w


def test_the_venv_the_wrapper_removes_is_where_repro_builds_it():
    src = (ROOT / "scripts/repro_t4.py").read_text()
    assert 'for root in ("/kaggle/working", "/content"):' in src
    assert 'VLLM = os.path.join(BASE, "venv-vllm")' in src
    assert _wrapper().VLLM_VENV == "/kaggle/working/venv-vllm"


def test_repro_runs_those_parts_as_the_scorer_reads_them():
    src = (ROOT / "scripts/repro_t4.py").read_text()
    # the cells the scorer reads: the 1.5B shape, contexts 80 and 396,
    # batch 32, the 320-token shared prefix, and the flag in the file name
    assert 'PROFILE_CTX = "80 396"' in src
    assert 'PROFILE = f"--batches 8 32 --ctx {PROFILE_CTX}"' in src
    assert '"NANOSERVE_ATTN_SHAPE", "1.5b"' in src
    assert "--shared 0 320 --batches 8 32 --splits 1 2 4" in src
    assert 'name = f"stepprof_f{flag}"' in src
    assert (s.B, s.CTX_SHORT, s.CTX_LONG, s.SHARED) == (32, 80, 396, 320)
    from bench import fused_attn_bench as fab

    assert "fused" in fab.micro_kinds([4]) and s.SERVED == "fused_s1"


def test_the_doc_states_the_scorers_bands_and_rule():
    doc = " ".join(DOC.read_text().split())
    assert "takes 0% to 45% off" in doc and s.SHARING_BAND == (0.0, 0.45)
    assert "is 1.2 to 4.6 ms a step, ranges apart" in doc
    assert s.CEILING_BAND == (1.2, 4.6)
    assert "is 2.5 to 6.5 ms, ranges apart" in doc and s.STEP_BAND == (2.5, 6.5)
    assert "each at least 1.20 ms with ranges apart" in doc and s.GO_MS == 1.20
    assert "0.94 ms the target needs, plus 0.26 ms" in doc
    assert s.GO_MS - s.NEEDED_MS == pytest.approx(0.26)
    assert "`setup,cuda,attn_sweep,stepprof`" in doc
    # session 1's parts; from session 2 attn_served runs in attn_sweep's place
    assert _wrapper().PARTS == "setup,cuda,attn_served,stepprof"


def _cell(doc, name, c=32):
    (cell,) = [
        x
        for x in doc["cells"]
        if x["concurrency"] == c and x["server"].startswith(name)
    ]
    return cell["runs"]


def test_the_committed_figures_the_doc_quotes():
    doc = " ".join(DOC.read_text().split())
    need, tpot = [], []
    for order, ns, v in (
        ("vllm_first", "1221.4", "1100.7"),
        ("nanoserve_first", "1217.9", "1098.4"),
    ):
        d = json.loads(
            (ROOT / f"results/repro_t4_fused/headline_fused_{order}.json").read_text()
        )
        a, b = _cell(d, "nanoserve"), _cell(d, "vllm")
        assert {r["completion_tokens"] for r in a + b} == {8192}
        ma = sum(r["tokens_per_s"] for r in a) / 3
        mb = sum(r["tokens_per_s"] for r in b) / 3
        assert f"{ma:.1f}" == ns and f"{mb:.1f}" == v and ns in doc and v in doc
        # 64 requests a run, 127 steps each after the first token
        need.append((8192 / ma - 8192 / (1.15 * mb)) / (64 * 127) * 1e3 * 32)
        tpot += [r["tpot_p50_ms"] for r in a]
    assert [f"{x:.2f}" for x in need] == ["0.93", "0.95"]
    assert f"{sum(need) / 2:.2f}" == "0.94" == f"{s.NEEDED_MS:.2f}"
    assert "about 0.94 ms (0.93 and 0.95 by order)" in doc
    assert "8,192 tokens: 64 requests in two waves of 32" in doc
    assert (f"{min(tpot):.1f}", f"{max(tpot):.1f}") == ("24.3", "24.4")
    assert "24.3 to 24.4 ms" in doc
    short = []
    for order in ("vllm_first", "nanoserve_first"):
        d = json.loads(
            (ROOT / f"results/fused_default/session/short_fd_{order}.json").read_text()
        )
        (cell,) = [
            x
            for x in d["cells"]
            if x["concurrency"] == 32 and x["server"].endswith("+skip_idle")
        ]
        short += [r["tpot_p50_ms"] for r in cell["runs"]]
    assert (f"{min(short):.1f}", f"{max(short):.1f}") == ("21.7", "21.8")
    assert "21.7 to 21.8 ms" in doc

    def micro(name, ctx, B):
        d = json.loads((ROOT / f"results/{name}.json").read_text())
        (row,) = [r for r in d["rows"] if (r["ctx"], r["B"]) == (ctx, B)]
        return f"{row['ms_per_step']['fused_s1']['mean']:.2f}"

    assert micro("fused_attn_micro_t4_short", 128, 8) == "1.07"
    assert micro("fused_attn_micro_t4_longctx", 512, 8) == "2.51"
    assert micro("fused_attn_micro_t4_short", 128, 32) == "2.43"
    assert "1.07 ms a step at batch 8 and 128 tokens, 2.51 ms at batch 8" in doc
    assert "2.43 ms at batch 32 and 128" in doc
    gap = " ".join((ROOT / "docs/l4_7b_gap.md").read_text().split())
    assert "| 23.9% | hit |" in gap and "saw 23.9%" in doc


# ------------------------------------------------------------ after the scorer pass


def test_band_edges_are_inside_the_band():
    for band in (s.SHARING_BAND, s.CEILING_BAND, s.STEP_BAND):
        lo, hi = band
        assert s._within(lo, band) and s._within(hi, band)
        assert not s._within(lo - 1e-9, band) and not s._within(hi + 1e-9, band)
    assert not s._within(None, s.STEP_BAND)


@pytest.mark.parametrize("sha", ["d" * 12, "d" * 39, "d" * 41, "g" * 40, ""])
def test_a_session_is_clean_only_at_a_full_40_hex_commit(sha):
    d = _session()
    d["setup.result"]["sha"] = sha
    # even when the pin given is the same short or malformed string
    out = s.score(d, sha)
    assert out["verdict"] == "void" and out["items"]["1"] is False


def test_the_score_reports_the_sessions_commit_beside_the_pin():
    out = s.score(_session(), "e" * 40)
    assert out["sha"] == SHA and out["pinned"] == "e" * 40
    assert s.score(_session(), SHA)["sha"] == SHA


def test_the_doc_lines_that_name_the_sessions_constants():
    from bench import fused_attn_bench as fab

    doc = " ".join(DOC.read_text().split())
    assert "28 layers a step" in doc and fab.LAYERS == 28
    assert "figure is at batch 32" in doc and s.B == 32
    assert "stops itself at 1.5 h" in doc and _wrapper().SESSION_S == 1.5 * 3600
    src = (ROOT / "scripts/repro_t4.py").read_text()
    assert "vLLM 0.34.0 has no such kernel" in doc
    assert 'VLLM_VERSION = "0.34.0"' in src
    assert '"profile": 1200,' in src and "20-minute cap" in doc


def test_the_readers_on_a_committed_repro_session():
    """kernel() and step() over what repro_t4 wrote on an L4: the reader
    side of every name the T4 session will write."""
    sweep = json.loads((ROOT / "results/l4_attn_sweep/attn_sweep.json").read_text())
    gap = ROOT / "results/l4_7b_gap"
    prof = json.loads((gap / "stepprof_f1.json").read_text())
    k80, ku, ks = (s.kernel(sweep, c, sh) for c, sh in ((80, 0), (396, 0), (396, 320)))
    assert (round(k80["mean"], 3), round(ku["mean"], 3), round(ks["mean"], 3)) == (
        2.452,
        7.968,
        6.204,
    )
    assert k80["min"] < k80["mean"] < k80["max"] and ks["min"] > k80["max"]
    s80, s396 = s.step(prof, 80), s.step(prof, 396)
    assert round(s80["step_ms_mean"], 2) == 66.55
    assert round(s396["step_ms_mean"], 2) == 72.01
    assert s80["step_ms_min"] < s80["step_ms_mean"] < s80["step_ms_max"]
    # the whole session through load_dir and score: an L4, so void; with a
    # T4's nvidia-smi line every cell is read
    d = {
        "setup.result": json.loads((gap / "setup.result.json").read_text()),
        "cuda.result": {"rc": 0},
        "attn_sweep.result": json.loads(
            (ROOT / "results/l4_attn_sweep/attn_sweep.result.json").read_text()
        ),
        "stepprof_f1.result": json.loads((gap / "stepprof_f1.result.json").read_text()),
        "attn_sweep": sweep,
        "stepprof_f1": prof,
    }
    sha = d["setup.result"]["sha"]
    assert s.score(d, sha)["verdict"] == "void"
    d["setup.result"]["nvidia_smi"] = "Tesla T4, 15360 MiB, 580.1, 1590 MHz, 70.00 W"
    out = s.score(d, sha)
    assert out["verdict"] == "go" and out["sha"] == sha
    assert round(out["kernel_ceiling"]["ms"], 3) == 3.752
    assert round(out["step_delta"]["ms"], 3) == 5.454
    assert round(out["sharing"]["saves_share"], 3) == 0.221
    # and through the files themselves
    got = s.load_dir(str(gap))
    assert got["setup.result"]["dirty"] == "" and got["stepprof_f1.result"]["rc"] == 0
    assert got["stepprof_f1"] == prof and got["attn_sweep"] is None


# the prediction as pushed (320dc6d7): a byte prefix of the doc from then on
PUSHED_BYTES = 4562
PUSHED_SHA256 = "3c25f573fced57897e0c1c8f8a302be4b8c68a4356211077d3660cb97ecb3ffb"


def test_the_pushed_prediction_is_a_byte_prefix_of_the_doc():
    import hashlib

    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PUSHED_BYTES]).hexdigest() == PUSHED_SHA256
    rest = raw[PUSHED_BYTES:].decode()
    assert rest.startswith("\n## Addendum (2026-12-24, before the pin)\n")


# the doc with its first addendum, as pushed (23a8f9e3): a byte prefix too
PUSHED2_BYTES = 6436
PUSHED2_SHA256 = "aa4e5b1016d0720cb5ae936a43d817673df0aabf8697e169ede9bc6df6d83ac0"


def test_the_pushed_addendum_is_a_byte_prefix_of_the_doc():
    import hashlib

    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PUSHED2_BYTES]).hexdigest() == PUSHED2_SHA256
    rest = raw[PUSHED2_BYTES:].decode()
    assert rest.startswith("\n## Addendum 2 (")


def test_the_addendums_arithmetic():
    doc = " ".join(DOC.read_text().split())
    macs = 32 * 12 * 320 * 128 * 2 * 28
    assert macs == 880_803_840 and "880.8 million multiply-adds" in doc
    peak = 2560 * 1590e6  # one multiply-add a core a cycle
    full_ms = macs / peak * 1e3
    assert f"{full_ms:.3f}" == "0.216" and "does that in 0.216 ms" in doc
    assert round(full_ms / (s.GO_MS - s.NEEDED_MS), 2) == 0.83 and "about 83%" in doc
    # the narrow-go line: the need plus the products at a fifth of the peak
    fifth_ms = full_ms / 0.2
    assert f"{fifth_ms:.2f}" == "1.08" and "(1.08 ms)" in doc
    assert round(s.NEEDED_MS + fifth_ms, 1) == 2.0
    assert "either difference under 2.0 ms is a narrow go" in doc
    assert "both differences at 2.0 ms or more" in doc
    assert "at least 0.94 ms a step off the per-head kernel" in doc

    # the present kernel: batch 8, 128 to 512 tokens
    def micro(name, ctx):
        d = json.loads((ROOT / f"results/{name}.json").read_text())
        (row,) = [r for r in d["rows"] if (r["ctx"], r["B"]) == (ctx, 8)]
        return row["ms_per_step"]["fused_s1"]["mean"]

    more = micro("fused_attn_micro_t4_longctx", 512) - micro(
        "fused_attn_micro_t4_short", 128
    )
    assert f"{more:.2f}" == "1.44" and "1.44 ms more for 384 more tokens" in doc
    rate = 8 * 12 * 384 * 128 * 2 * 28 / (more * 1e-3)
    assert round(rate / peak, 2) == 0.05 and "about 5% of it" in doc
    assert "at least 1.20 ms and the verdict is no-go only because" in doc
    src = (ROOT / "scripts/repro_t4.py").read_text()
    (line,) = [x for x in src.split("ATTN_SWEEP = (")[1].split(")")[:1]]
    names = line.replace('"', " ").split()
    assert len(names) == 10 and sum(n.startswith("tc_") for n in names) == 5
    assert "ten tile and warp variants, five of them on the tensor-core path" in doc
    # the lines that name a cell or a count
    assert "(2,560 cores at 1,590 MHz)" in doc and peak == 2560 * 1590e6
    assert "at batch 8 it takes 1.44 ms more" in doc
    assert (
        "at a fifth of the card's peak (1.08 ms)" in doc and fifth_ms == full_ms / 0.2
    )
    assert "at batch 32 and 396 tokens with 320 shared" in doc
    assert (s.B, s.CTX_LONG, s.SHARED) == (32, 396, 320)
    assert "A narrow go does not start a served session." in doc
    assert "the session is void and is run again" in doc


# ------------------------------------------------------------ session 1 (void)

PIN1 = "262265eda14c04c80d5c4b327c1733b9d21e8ef1"
S1 = ROOT / "results/prefix_ceiling_t4/s1"

# the doc through the first addendum plus the second, as pushed
PUSHED3_BYTES = 8447
PUSHED3_SHA256 = "592cd82ae278518fca69d991b21dc1493b77b48492ad5d878272d53b8aadf849"


def test_the_second_addendum_is_a_byte_prefix_of_the_doc():
    import hashlib

    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PUSHED3_BYTES]).hexdigest() == PUSHED3_SHA256
    rest = raw[PUSHED2_BYTES:].decode()
    assert rest.startswith(
        "\n## Addendum 2 (2026-12-24, after session 1, before the second pin)\n"
    )


# with the bullet added on 2026-12-25 (what had been seen), as pushed
PUSHED4_BYTES = 9036
PUSHED4_SHA256 = "4db164cf03c974d1f2cb2a8eba91caf7a878258d8f0ffe43d5f5dc8fb901ca21"


def test_what_had_been_seen_is_stated_and_is_session_1s():
    import hashlib

    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PUSHED4_BYTES]).hexdigest() == PUSHED4_SHA256
    rest = raw[PUSHED3_BYTES:].decode()
    assert rest.startswith(
        "- **What I had seen when I wrote this addendum (added 2026-12-25).**"
    )
    seen = " ".join(rest.split())
    d = s.load_dir(str(S1 / "session"))
    rows = {(r["B"], r["ctx_tokens"]): r for r in d["stepprof_f1"]["results"]}
    assert sorted(rows) == [(8, 80), (8, 396), (32, 80), (32, 396)]
    assert (
        f"(batch 8: {rows[8, 80]['step_ms_mean']:.2f} ms at 80 tokens and "
        f"{rows[8, 396]['step_ms_mean']:.2f} at 396; batch 32: the two above)" in seen
    )
    assert "the four step times in its step profile" in seen
    assert "Session 1 wrote no kernel time." in seen and d["attn_sweep"] is None
    # the T4 kernel times main held before: the two files the first addendum reads
    for name, ctx in (
        ("fused_attn_micro_t4_short", 128),
        ("fused_attn_micro_t4_longctx", 512),
    ):
        old = json.loads((ROOT / f"results/{name}.json").read_text())
        assert ctx in {r["ctx"] for r in old["rows"]}
        assert not {80, 396} & {r["ctx"] for r in old["rows"]}
    assert "the committed ones at 128 and 512 tokens" in seen
    # the lines named were in the text pushed before session 1
    before = raw[:PUSHED2_BYTES].decode()
    assert "each at least 1.20 ms" in " ".join(before.split()) and s.GO_MS == 1.20
    assert "under 2.0 ms is a narrow go" in " ".join(before.split())
    assert "none of them is changed by these figures" in seen


def test_session_1_is_void_as_committed():
    d = s.load_dir(str(S1 / "session"))
    got = s.score(d, PIN1)
    assert got == json.loads((S1 / "summary.json").read_text())
    assert got["verdict"] == "void" and got["items_held"] == 0
    assert got["sha"] == PIN1 and got["kernel_ceiling"] is None
    # the pin is the commit, the tree clean, the card a T4: the sweep is why
    setup = d["setup.result"]
    assert setup["sha"] == PIN1 and setup["dirty"] == ""
    assert setup["rc_checkout"] == setup["rc_sync"] == 0 and "T4" in setup["nvidia_smi"]
    done = json.loads((S1 / "session/done.result.json").read_text())
    assert done["rc"] == {"cuda": 0, "attn_sweep": 1, "stepprof_f1": 0}
    assert d["attn_sweep"] is None and not (S1 / "session/attn_sweep.json").exists()
    # a session with the sweep's rc forced to 0 is void all the same: no cells
    forced = copy.deepcopy(d)
    forced["attn_sweep.result"]["rc"] = 0
    assert s.score(forced, PIN1)["verdict"] == "void"


def test_the_second_addendums_figures_are_session_1s():
    doc = " ".join(DOC.read_text().split())
    add = doc.split("## Addendum 2 (2026-12-24, after session 1")[1]
    assert f"at commit {PIN1[:8]} and is void: 0 of 4 items" in doc
    log = (S1 / "session/attn_sweep.log").read_text()
    assert (
        "OutOfResources: out of resource: shared memory, Required: 73728, "
        "Hardware limit: 65536" in log
    )
    assert "needs 73,728 bytes of shared memory and a T4 allows 65,536" in add
    # the traceback ends in the sweep variants' branch and names none of them
    assert "fused(c, S, **parse_variant(kind))" in log
    assert not re.search(r"(ph|gq|tc)_L\d+_w\d+", log)
    assert "The log does not name the variant." in add
    res = {
        n: json.loads((S1 / f"session/{n}.result.json").read_text())
        for n in ("setup", "cuda", "attn_sweep", "stepprof_f1", "done")
    }
    # the sweep's share of the session clock: under half a minute
    assert 0 < res["attn_sweep"]["minutes"] - res["cuda"]["minutes"] < 0.5
    assert "exited 1 within half a minute" in add
    cuda = res["cuda"]
    assert (cuda["tests"], cuda["failures"], cuda["errors"], cuda["skipped"]) == (
        43, 0, 0, 0,
    )  # fmt: skip
    assert "(43 passed, none skipped)" in add
    assert res["done"]["minutes"] == 5.7
    kernel = (S1 / "session/kernel.log").read_text()
    assert "repro_t4 rc=0 in 5.8 min" in kernel and "took 5.8 minutes" in add
    last = max(float(t) for t in re.findall(r'"time":([0-9.]+)', kernel))
    assert f"{last / 3600:.2f}" == "0.10" and "about 0.10 GPU hours" in add
    d = s.load_dir(str(S1 / "session"))
    s80, s396 = (
        s.step(d["stepprof_f1"], s.CTX_SHORT),
        s.step(d["stepprof_f1"], s.CTX_LONG),
    )
    assert (
        f"read {s80['step_ms_mean']:.2f} ms at 80 tokens "
        f"({s80['step_ms_min']:.2f} to {s80['step_ms_max']:.2f}) and "
        f"{s396['step_ms_mean']:.2f} ms at 396 "
        f"({s396['step_ms_min']:.2f} to {s396['step_ms_max']:.2f}): "
        f"{s396['step_ms_mean'] - s80['step_ms_mean']:.2f} ms more, ranges apart" in add
    )
    more = s396["step_ms_mean"] - s80["step_ms_mean"]
    assert s396["step_ms_min"] > s80["step_ms_max"]
    assert s.STEP_BAND[0] <= more <= s.STEP_BAND[1] and more >= 2.0
    assert "inside item 4's band and above the 2.0 ms narrow-go line" in add
    assert "It scores nothing" in add and "is still unmeasured" in add


def _repro_shells(tmp_path, parts):
    """The commands repro_t4 runs for `parts`, with sh() replaced."""
    code = f"""
import importlib.util, json, sys
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
shells, emitted = [], []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: shells.append([cmd, a[0] if a else None]) or 0
m.emit = lambda name, obj: emitted.append([name, obj])
m.compare = lambda *a: 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps({{"shells": shells, "emitted": emitted, "sweep": m.ATTN_SWEEP}}))
"""
    env = {
        "NANOSERVE_PARTS": parts,
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    return json.loads(got.stdout.strip().splitlines()[-1])


def test_session_2_sweeps_the_served_kernels_alone(tmp_path):
    w = _wrapper()
    assert w.PARTS == "setup,cuda,attn_served,stepprof"
    out = str(tmp_path / "out")
    old = _repro_shells(tmp_path, "attn_sweep")
    new = _repro_shells(tmp_path, "attn_served")
    ten = old["sweep"]
    assert len(ten.split()) == 10
    ((old_cmd, old_cap),) = [c for c in old["shells"] if "fused_attn_bench" in c[0]]
    ((new_cmd, new_cap),) = [c for c in new["shells"] if "fused_attn_bench" in c[0]]
    # the same command and cap without the variants, the same files
    assert f"--splits 1 2 4 --variants {ten} --out {out}/attn_sweep.json" in old_cmd
    assert new_cmd == old_cmd.replace(f"--variants {ten} ", "")
    assert "--variants" not in new_cmd and new_cap == old_cap
    assert f"| tee {out}/attn_sweep.log" in new_cmd
    # recorded under the name the scorer reads, with rc
    for res in (old, new):
        ((name, rec),) = [e for e in res["emitted"] if "cmd" in e[1]]
        assert name == "attn_sweep" and rec["rc"] == 0
        assert rec["env"] == {}  # neither part sets a variable for the bench
    done = [e[1] for e in new["emitted"] if e[0] == "done"]
    assert done and done[0]["rc"] == {"attn_sweep": 0}
    assert "attn_sweep.result" in s.load_dir(str(tmp_path))
    # session 1's recorded command is the old part's, at the session's paths
    s1 = json.loads((S1 / "session/attn_sweep.result.json").read_text())["cmd"]
    assert old_cmd.split(" 2>&1")[0].replace(out, "/kaggle/working/out") == s1
    # attn_sweep is as it was at session 1's pin: the part is lines added
    num = subprocess.run(
        ["git", "diff", "--numstat", PIN1, "HEAD", "--", "scripts/repro_t4.py"],
        cwd=ROOT, capture_output=True, text=True,
    )  # fmt: skip
    if num.returncode == 0 and num.stdout.strip():
        assert num.stdout.split()[1] == "0", num.stdout
    # without variants the benchmark times the four kernels the addendum
    # names, and a T4 has timed all four in it before
    from bench import fused_attn_bench as fab

    kinds = fab.micro_kinds([4], ())
    assert kinds == ("unfused", "fused", "fused_gqa", "attn_only")
    doc = " ".join(DOC.read_text().split())
    assert "(`unfused`, `fused`, `fused_gqa`, `attn_only`)" in doc
    before = json.loads((ROOT / "results/fused_attn_micro_t4_short.json").read_text())
    for row in before["rows"]:
        assert sorted(row["ms_per_step"]) == sorted(f"{k}_s1" for k in kinds)
    assert "(results/fused_attn_micro_t4_short.json)" in doc
    assert s.SERVED == "fused_s1" and "reads `fused_s1` and nothing else" in doc
    assert "a new part, `attn_served`, runs in `attn_sweep`'s place" in doc
    assert "`attn_sweep` itself is unchanged in repro_t4." in doc


# ------------------------------------------------------------ the outcome

PIN2 = "ef9b553b75998bf0b22c8c3821ea847a8f971a80"  # tag prefix-ceiling-pin-2
S2 = ROOT / "results/prefix_ceiling_t4/s2"
OUTCOME = "## Outcome (2026-12-25)"


def _outcome():
    raw = DOC.read_bytes()
    return " ".join(raw[PUSHED4_BYTES:].decode().split())


def test_the_text_pushed_before_session_2_is_a_byte_prefix_of_the_doc():
    import hashlib

    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PUSHED4_BYTES]).hexdigest() == PUSHED4_SHA256
    assert raw[PUSHED4_BYTES:].decode().startswith(f"\n{OUTCOME}\n")
    assert raw.decode().count(OUTCOME) == 1


def test_session_2_is_a_go_as_committed():
    d = s.load_dir(str(S2 / "session"))
    got = s.score(d, PIN2)
    assert (S2 / "summary.json").read_text() == json.dumps(got, indent=1) + "\n"
    assert got["verdict"] == "go" and got["items_held"] == 4
    assert got["items"] == {str(i): True for i in range(1, 5)}
    assert got["sha"] == got["pinned"] == PIN2
    assert got["kernel_ceiling"]["apart"] and got["step_delta"]["apart"]
    # scored at the first pin, or at any other commit, the same files are void
    assert s.score(d, PIN1)["verdict"] == "void"
    setup = d["setup.result"]
    assert setup["sha"] == PIN2 and setup["dirty"] == "" and "T4" in setup["nvidia_smi"]
    done = json.loads((S2 / "session/done.result.json").read_text())
    assert done["parts"] == ["setup", "cuda", "attn_served", "stepprof"]
    assert done["rc"] == {"cuda": 0, "attn_sweep": 0, "stepprof_f1": 0}
    # the sweep ran the new part's command, with no variants and no variable
    rec = d["attn_sweep.result"]
    assert "--variants" not in rec["cmd"] and rec["env"] == {}
    s1 = json.loads((S1 / "session/attn_sweep.result.json").read_text())
    ten = " ".join(_wrapper_sweep())
    assert rec["cmd"] == s1["cmd"].replace(f"--variants {ten} ", "") and s1["env"] == {}
    sweep = json.loads((S2 / "session/attn_sweep.json").read_text())
    assert sweep["args"]["variants"] == [] and sweep["env"]["git"] == PIN2[:8]
    # the four served kinds at splits 1, 2 and 4, and nothing else
    kinds = ("unfused", "fused", "fused_gqa", "attn_only")
    want = sorted(f"{k}_s{n}" for k in kinds for n in (1, 2, 4))
    assert len(sweep["rows"]) == 6
    for row in sweep["rows"]:
        assert sorted(row["ms_per_step"]) == want


def _wrapper_sweep():
    spec = importlib.util.spec_from_file_location("r", ROOT / "scripts/repro_t4.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.ATTN_SWEEP.split()


def _k(sweep, ctx, shared):
    (row,) = [
        r
        for r in sweep["rows"]
        if r["B"] == 32 and r["ctx"] == ctx and r["shared"] == shared
    ]
    return row["ms_per_step"][s.SERVED]


def test_the_outcomes_figures_are_session_2s():
    out, got = _outcome(), json.loads((S2 / "summary.json").read_text())
    assert out.startswith(f"{OUTCOME} **Go.** Session 2 is valid, all four items held")
    sweep = json.loads((S2 / "session/attn_sweep.json").read_text())
    k80, ku, ks = _k(sweep, 80, 0), _k(sweep, 396, 0), _k(sweep, 396, 320)
    ceil, step = got["kernel_ceiling"]["ms"], got["step_delta"]["ms"]
    # not a narrow go: both differences at the first addendum's 2.0 ms or more
    assert min(ceil, step) >= 2.0 and "so this is not a narrow go" in out
    cuda = json.loads((S2 / "session/cuda.result.json").read_text())
    assert (cuda["tests"], cuda["failures"], cuda["errors"], cuda["skipped"]) == (
        43,
        0,
        0,
        0,
    )
    assert (
        "| 1. Complete | | every part rc 0, 43 GPU tests passed, none skipped |" in out
    )
    lo, hi = s.SHARING_BAND
    assert (
        f"| 2. Sharing takes off the 396-token kernel | {lo:.0%} to {hi:.0%} |"
        f" {got['sharing']['saves_share']:.1%} | yes |" in out
    )
    lo, hi = s.CEILING_BAND
    assert (
        f"| 3. Kernel ceiling | {lo} to {hi} ms | {ceil:.2f} ms, ranges apart | yes |"
        in out
    )
    lo, hi = s.STEP_BAND
    assert (
        f"| 4. Step difference | {lo} to {hi} ms | {step:.2f} ms, ranges apart | yes |"
        in out
    )

    def cell(c):
        return f"({c['min']:.2f} to {c['max']:.2f})"

    assert f"{k80['mean']:.2f} ms a step at 80 tokens {cell(k80)}" in out
    assert f"{ku['mean']:.2f} ms with nothing shared {cell(ku)}" in out
    assert f"{ks['mean']:.2f} ms with the 320-token prefix shared {cell(ks)}" in out
    assert f"The ceiling is {ks['mean']:.2f} minus {k80['mean']:.2f}." in out
    assert f"it is still {ks['min'] - k80['max']:.2f} ms" in out
    prof = json.loads((S2 / "session/stepprof_f1.json").read_text())
    st = {(r["B"], r["ctx_tokens"]): r for r in prof["results"]}
    a, b = st[32, 80], st[32, 396]
    assert (
        f"{a['step_ms_mean']:.2f} ms at 80 tokens ({a['step_ms_min']:.2f} to"
        f" {a['step_ms_max']:.2f}) and {b['step_ms_mean']:.2f} ms at 396"
        f" ({b['step_ms_min']:.2f} to {b['step_ms_max']:.2f})" in out
    )
    # session 1's steps, from its own files
    p1 = json.loads((S1 / "session/stepprof_f1.json").read_text())
    s1 = {(r["B"], r["ctx_tokens"]): r["step_ms_mean"] for r in p1["results"]}
    assert (
        f"Session 1 read {s1[32, 396] - s1[32, 80]:.2f} ms for the same difference"
        in out
    )
    assert (
        f"steps {a['step_ms_mean'] - s1[32, 80]:.2f} ms faster at 80 tokens and"
        f" {b['step_ms_mean'] - s1[32, 396]:.2f} ms faster at 396" in out
    )
    assert f"The rule asks for {s.GO_MS:.2f} ms from each." in out
    assert (
        f"ceiling is {ceil / s.GO_MS:.1f} times that and the step difference"
        f" {step / s.GO_MS:.1f} times" in out
    )


def test_what_the_go_means_and_does_not():
    out, got = _outcome(), json.loads((S2 / "summary.json").read_text())
    ceil, step = got["kernel_ceiling"]["ms"], got["step_delta"]["ms"]
    need = got["needed_ms"]
    assert need == s.NEEDED_MS == 0.94
    assert f"spends {ceil:.2f} ms a step on the prefix at batch 32" in out
    assert f"the target needs {need:.2f} ms of it back" in out
    assert f"can spend up to {ceil - need:.2f} ms a step on that prefix" in out
    assert "A go is not a result: the 1.15x target is still unmet." in out
    assert "against vLLM with its prefix cache on, in both orders" in out
    assert f"The kernel ceiling is {ceil / step:.0%} of the step difference." in out
    assert f"The other {step - ceil:.2f} ms a step" in out
    sh = got["sharing"]
    assert (
        f"Sharing the prefix already takes {sh['unshared_ms'] - sh['shared_ms']:.2f} ms"
        " off the kernel here" in out
    )
    # the hours, by each kernel's own log
    for name, hours in (("s2", "0.11"), ("s1", "0.10")):
        log = json.loads(
            (ROOT / f"results/prefix_ceiling_t4/{name}/session/kernel.log").read_text()
        )
        assert f"{log[-1]['time'] / 3600:.2f}" == hours
    assert "Session 2 ran 0.11 h and the void session 1 ran 0.10 h." in out
    done = json.loads((S2 / "session/done.result.json").read_text())
    assert f"The parts took {done['minutes']} minutes and the kernel 0.11 h" in out


def test_kill_tree_passes_over_a_pid_that_is_already_gone(monkeypatch):
    w = _wrapper()
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()  # reaped: its pid is no longer a process of ours
    monkeypatch.setattr(w, "descendants", lambda root: [child.pid])
    killed = []
    real = os.kill

    def kill(pid, sig):
        killed.append((pid, sig))
        real(pid, 0)  # raises for the reaped pid, as SIGKILL would
        raise AssertionError("the pid was reused")

    monkeypatch.setattr(w.os, "kill", kill)
    assert w.kill_tree(1) == [child.pid]
    assert killed == [(child.pid, signal.SIGKILL)]


def test_hard_stop_kills_before_it_drops_the_venv(monkeypatch, tmp_path):
    w, log, _ = _fake_session(monkeypatch, tmp_path)
    (tmp_path / "venv-vllm").mkdir(exist_ok=True)
    monkeypatch.setattr(
        w, "kill_tree", lambda root: log.append((tmp_path / "venv-vllm").exists())
    )

    def leave(code):
        raise SystemExit(code)

    monkeypatch.setattr(w.os, "_exit", leave)
    with pytest.raises(SystemExit):
        w.hard_stop()
    # the venv is still there while its users are killed, and gone after
    assert log == [True] and not (tmp_path / "venv-vllm").exists()
