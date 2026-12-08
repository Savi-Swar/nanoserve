"""scripts/vllm_genconfig_check.py: the log scan on files, and the resolve
step's wiring against a stand-in for vLLM (the real one lives in its own
venv; the result file comes from running the script there)."""

import importlib.util
import json
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "vllm_genconfig_check", os.path.join(ROOT, "scripts", "vllm_genconfig_check.py")
)
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)

LINE = (
    "(APIServer pid=1) WARNING 12-04 17:12:09 [model.py:1931] Default vLLM "
    "sampling parameters have been overridden by the model's "
    "`generation_config.json`: `{'repetition_penalty': 1.1, 'top_k': 20}`. If "
    "this is not intended, please relaunch vLLM instance with "
    "`--generation-config vllm`."
)


def test_scan_records_the_warning_line_of_each_vllm_log(tmp_path):
    a = tmp_path / "s1" / "compare_logs"
    b = tmp_path / "s2" / "out" / "compare_logs"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    (a / "vllm_c1.log").write_text("INFO start\n" + LINE + "\nINFO ready\n")
    (a / "vllm_ngram_c4.log").write_text(LINE + "\n" + LINE + "\n")
    (a / "nanoserve_c1.log").write_text(LINE + "\n")  # not a vLLM log
    (b / "vllm_c8.log").write_text("INFO start\nINFO ready\n")  # no warning
    res = chk.scan([str(tmp_path / "s1"), str(tmp_path / "s2")])
    assert [x["log"] for x in res["logs"]] == [
        os.path.join("s1", "compare_logs", "vllm_c1.log"),
        os.path.join("s1", "compare_logs", "vllm_ngram_c4.log"),
        os.path.join("s2", "out", "compare_logs", "vllm_c8.log"),
    ]
    assert [x["warning"] for x in res["logs"]] == [LINE, LINE, None]
    assert res["logs"][0]["params"] == "{'repetition_penalty': 1.1, 'top_k': 20}"
    assert (res["n_logs"], res["n_with_warning"], res["n_sessions"]) == (3, 2, 2)
    assert res["params_seen"] == ["{'repetition_penalty': 1.1, 'top_k': 20}"]


def _fake_vllm(monkeypatch, file_defaults):
    """Modules shaped like the two vLLM classes resolve() uses: the model's
    file is read under "auto" and ignored under "vllm", and a request keeps
    what it sets and takes the rest from the server defaults."""

    class ModelConfig:
        def __init__(self, model, generation_config):
            self.mode = generation_config

        def get_diff_sampling_param(self):
            return dict(file_defaults) if self.mode == "auto" else {}

    class CompletionRequest:
        def __init__(self, **kw):
            self.kw = kw

        def to_sampling_params(self, max_tokens, defaults):
            base = {"repetition_penalty": 1.0, "top_p": 1.0, "top_k": 0}
            own = {k: v for k, v in self.kw.items() if k in base}
            return types.SimpleNamespace(
                **{**base, **defaults, **own, "temperature": self.kw["temperature"]}
            )

    mods = {
        "vllm": types.ModuleType("vllm"),
        "vllm.config": types.ModuleType("vllm.config"),
        "vllm.entrypoints": types.ModuleType("vllm.entrypoints"),
        "vllm.entrypoints.openai": types.ModuleType("vllm.entrypoints.openai"),
        "vllm.entrypoints.openai.completion": types.ModuleType("c"),
        "vllm.entrypoints.openai.completion.protocol": types.ModuleType("p"),
    }
    mods["vllm"].__version__ = "0.0.test"
    mods["vllm.config"].ModelConfig = ModelConfig
    mods[
        "vllm.entrypoints.openai.completion.protocol"
    ].CompletionRequest = CompletionRequest
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_resolve_reports_both_modes_for_a_temperature_0_request(monkeypatch, tmp_path):
    _fake_vllm(monkeypatch, {"repetition_penalty": 1.1, "temperature": 0.7})
    out = tmp_path / "r.json"
    assert chk.main(["resolve", "--model", "m", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["vllm"] == "0.0.test" and res["model"] == "m"
    auto, plain = res["modes"]["auto"], res["modes"]["vllm"]
    assert auto["server_defaults"] == {"repetition_penalty": 1.1, "temperature": 0.7}
    assert plain["server_defaults"] == {}
    # the request's own temperature wins; the penalty comes from the server
    assert auto["request"] == {
        "repetition_penalty": 1.1,
        "temperature": 0,
        "top_p": 1.0,
        "top_k": 0,
    }
    assert plain["request"]["repetition_penalty"] == 1.0
    # a request that names the penalty keeps its own value under both modes
    assert auto["request_pinned"]["repetition_penalty"] == 1.0
    assert plain["request_pinned"]["repetition_penalty"] == 1.0
