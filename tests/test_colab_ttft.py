"""The Colab TTFT notebook (notebooks/colab_ttft_t4.ipynb) and its bundle:
the notebook is a rebuild of scripts/colab_ttft.py, checks for a T4 first and
carries no secret; the watchdog kills the whole run at its deadline; a bundle
unpacks into platform-labelled results and nothing else."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "colab_ttft", os.path.join(ROOT, "scripts", "colab_ttft.py")
)
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


_DEFS = (ast.Import, ast.ImportFrom, ast.FunctionDef)


def _nb() -> dict:
    with open(ct.NOTEBOOK, encoding="utf-8") as f:
        return json.load(f)


def test_committed_notebook_is_a_rebuild():
    with open(ct.NOTEBOOK, encoding="utf-8") as f:
        assert f.read() == ct.notebook_text()


def test_notebook_checks_for_a_t4_first_and_compiles():
    nb = _nb()
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    # the first cell only defines functions, then runs the GPU check
    top = [n for n in ast.parse(code[0]).body if not isinstance(n, _DEFS)]
    calls = {
        ast.unparse(c.func) for n in top for c in ast.walk(n) if isinstance(c, ast.Call)
    }
    assert calls == {"time.time", "gpu_check", "print"}
    assert "GPU = gpu_check()" in code[0]
    assert "run_ttft(T0)" in code[1]
    assert "files.download(BUNDLE)" in code[-1]
    for src in code:
        compile(src, "<cell>", "exec")


def test_notebook_carries_no_secret():
    text = json.dumps(_nb())
    for pat in (
        r"hf_[A-Za-z0-9]{20,}",  # a Hugging Face token
        r"gh[pousr]_[A-Za-z0-9]{20,}",  # a GitHub token
        r"KGAT_|kaggle\.json|access_token|KAGGLE_KEY",
        r"HF_TOKEN|userdata|api_key|password",
    ):
        assert not re.search(pat, text, re.I), pat


def test_notebook_runs_the_kernels_protocol():
    text = "".join(_nb()["cells"][1]["source"])
    assert ct.FIX_SHA in text and ct.BASE_SHA in text and ct.PREDICTION_SHA in text
    assert ct.FIX_SHA.startswith("fad1652") and ct.BASE_SHA.startswith("09cb0bb")
    assert ct.KERNEL_ENV["NANOSERVE_PHASES"] == "ttftmin"
    assert ct.KERNEL_ENV["NANOSERVE_SHA"] == ct.FIX_SHA
    assert ct.SCRIPT_SHA in ct.SCRIPT_URL and ct.SCRIPT_SHA in text
    assert ct.KERNEL_ENV["NANOSERVE_SPEC_ENGINE"] == "spec_graph"
    assert ct.KERNEL_ENV["NANOSERVE_ENGINE"] == "paged_fused_graph_compiled"
    assert ct.BUDGET_S < 60 * 60


def _fake_smi(monkeypatch, names):
    real = subprocess.run

    def run(cmd, *a, **k):
        if cmd[0] != "nvidia-smi":
            return real(cmd, *a, **k)
        if len(cmd) == 1:
            out = "| NVIDIA-SMI 550.54  Driver Version: 550.54  CUDA Version: 12.4 |"
        else:
            out = "".join(f"{n}, 550.54, 15360 MiB\n" for n in names)
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(ct.subprocess, "run", run)


def test_gpu_check_passes_a_t4_and_records_driver_and_cuda(monkeypatch):
    _fake_smi(monkeypatch, ["Tesla T4"])
    g = ct.gpu_check()
    assert g["gpus"] == ["Tesla T4"]
    assert g["driver"] == "550.54" and g["driver_cuda"] == "12.4"


@pytest.mark.parametrize(
    "names", [[], ["NVIDIA L4"], ["Tesla T4", "NVIDIA A100-SXM4-40GB"]]
)
def test_gpu_check_stops_on_anything_but_t4s(monkeypatch, names):
    _fake_smi(monkeypatch, names)
    with pytest.raises(RuntimeError, match="not a Tesla T4"):
        ct.gpu_check()


def _gone(pid: int, wait: float = 5.0) -> bool:
    end = time.time() + wait
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        r = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        )
        if r.stdout.strip().startswith("Z"):
            return True  # killed, not yet reaped by its new parent
        time.sleep(0.1)
    return False


def test_watchdog_kills_the_run_and_its_children_at_the_deadline(tmp_path):
    pidfile = tmp_path / "child.pid"
    prog = (
        "import subprocess, sys, time\n"
        "c = subprocess.Popen(['sleep', '60'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(c.pid))\n"
        "print('started', flush=True)\n"
        "time.sleep(60)\n"
    )
    log = tmp_path / "run.log"
    t = time.time()
    res = ct.run_watchdog(
        [sys.executable, "-c", prog], dict(os.environ), t + 2.0, str(log)
    )
    assert res["timed_out"] and time.time() - t < 15
    assert res["returncode"] != 0
    assert _gone(int(pidfile.read_text()))
    assert "started" in log.read_text()


def test_watchdog_reports_a_normal_exit(tmp_path):
    log = tmp_path / "run.log"
    res = ct.run_watchdog(
        [sys.executable, "-c", "print('hi'); raise SystemExit(3)"],
        dict(os.environ),
        time.time() + 60,
        str(log),
    )
    assert res["returncode"] == 3 and not res["timed_out"]
    assert log.read_text().strip() == "hi"


def _bundle(tmp_path, files: dict, gpus=("Tesla T4",)) -> str:
    out = tmp_path / "out"
    out.mkdir()
    for n, t in files.items():
        (out / n).write_text(t)
    (out / "server.log").write_text("not packed")
    log = tmp_path / "run.log"
    log.write_text("line 1\nline 2\n")
    gpu = {
        "gpus": list(gpus),
        "driver": "550.54",
        "driver_cuda": "12.4",
        "nvidia_smi": "x",
    }
    run = {"returncode": 0, "timed_out": False, "elapsed_s": 1.0}
    return ct.pack_bundle(
        gpu,
        run,
        str(out),
        str(tmp_path),
        str(log),
        vers={"vllm_venv": {"vllm": "0.34.0"}},
    )


FILES = {
    "ttft_split_t4_fix.json": '{"a": 1}\n',
    "ttft_split_t4_base.json": '{"a": 2}\n',
    "ttft_t4_vllm_first.json": '{"cells": []}',
    "ttft_t4_vllm_first.md": "| table |\n",
    "ttft_t4_base_1.json": "{}",
    "ttft_t4_nopc_nanoserve_first.json": "{}",
}


def test_a_bundle_unpacks_into_platform_labelled_results(tmp_path):
    path = _bundle(tmp_path, FILES)
    b = json.load(open(path))
    assert b["platform"] == "colab" and set(b["files"]) == set(FILES)
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    r = ct.unpack(path, str(res_dir))
    assert r["skipped"] == []
    assert sorted(os.listdir(res_dir)) == sorted(
        [
            "ttft_split_t4_colab_fix.json",
            "ttft_split_t4_colab_base.json",
            "ttft_t4_colab_vllm_first.json",
            "ttft_t4_colab_vllm_first.md",
            "ttft_t4_colab_base_1.json",
            "ttft_t4_colab_nopc_nanoserve_first.json",
            "ttft_t4_colab_env.json",
            "ttft_t4_colab_log.txt",
        ]
    )
    assert (res_dir / "ttft_t4_colab_vllm_first.json").read_text() == '{"cells": []}'
    env = json.loads((res_dir / "ttft_t4_colab_env.json").read_text())
    assert env["platform"] == "colab" and env["gpu"]["gpus"] == ["Tesla T4"]
    assert env["versions"]["vllm_venv"]["vllm"] == "0.34.0"
    assert env["protocol"]["NANOSERVE_BASE_SHA"] == ct.BASE_SHA
    assert (res_dir / "ttft_t4_colab_log.txt").read_text() == "line 1\nline 2\n"
    with pytest.raises(FileExistsError):
        ct.unpack(path, str(res_dir))
    ct.unpack(path, str(res_dir), force=True)


def test_unpack_refuses_other_gpus_and_skips_unknown_names(tmp_path):
    path = _bundle(tmp_path, FILES, gpus=("NVIDIA L4",))
    with pytest.raises(ValueError, match="not a Tesla T4"):
        ct.unpack(path, str(tmp_path))
    b = json.load(open(path))
    b["gpu"]["gpus"] = ["Tesla T4"]
    b["files"]["../../evil.json"] = "{}"
    b["files"]["ttft_split_t4_vllm_first.json"] = "{}"
    with open(path, "w") as f:
        json.dump(b, f)
    res_dir = tmp_path / "r"
    res_dir.mkdir()
    r = ct.unpack(path, str(res_dir))
    assert r["skipped"] == ["../../evil.json", "ttft_split_t4_vllm_first.json"]
    assert not (tmp_path / "evil.json").exists()
