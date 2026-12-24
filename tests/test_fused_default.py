"""The fused rotary + KV write + attention launch as the paged fused engines'
default on CUDA (docs/fused_default.md).

With NANOSERVE_FUSED_ATTN unset, paged_fused, paged_fused_graph and
paged_fused_graph_compiled install the per-head kernel's forward when the
model is on CUDA and Triton is there; set, the variable decides as before.
No other caller of use_triton_attention takes the default. CI has no GPU, so
these tests stand a CUDA device in for the tiny model's and run the forward's
torch path, which pins the choice, the swap and the exactness gate's logic;
the kernel itself is checked on a GPU by bench.fused_attn_bench gate.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import types

import pytest

from server.kernels import fused_rope_attention as fra
from tests.tiny import tiny_runner

ENGINES = ("paged_fused", "paged_fused_graph", "paged_fused_graph_compiled")


@pytest.fixture
def m():
    return tiny_runner()


@pytest.fixture
def unset(monkeypatch):
    """The module as it imports with the variable unset."""
    monkeypatch.setattr(fra, "FUSED_UNSET", True)
    monkeypatch.setattr(fra, "FUSED_ATTN", False)
    monkeypatch.setattr(fra, "FUSED_GROUPED", False)
    monkeypatch.setattr(fra, "FUSED_TC", False)


@pytest.fixture
def on_gpu(monkeypatch, unset):
    """A CUDA model with Triton, as far as engine_default can tell."""
    monkeypatch.setattr(fra, "HAS_TRITON", True)
    monkeypatch.setattr(fra, "_device_type", lambda model: "cuda")


def _engine(m, name, **kw):
    from server.engine import ENGINES as table

    return table[name](m, max_batch=4, num_blocks=64, **kw)


@pytest.mark.parametrize(
    "value, want",
    [
        (None, ["False", "True"]),
        ("0", ["False", "False"]),
        ("1", ["True", "False"]),
        ("3", ["True", "False"]),
        # set to nothing is still set: off, and no engine default
        ("", ["False", "False"]),
        ("on", ["False", "False"]),
    ],
)
def test_the_variable_reads_as_set_or_unset(value, want):
    setup = (
        "os.environ.pop('NANOSERVE_FUSED_ATTN', None)"
        if value is None
        else f"os.environ['NANOSERVE_FUSED_ATTN'] = {value!r}"
    )
    code = (
        f"import os; {setup}\n"
        "from server.kernels import fused_rope_attention as f\n"
        "print(f.FUSED_ATTN, f.FUSED_UNSET)"
    )
    got = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert got.stdout.split() == want


@pytest.mark.parametrize(
    "is_unset, triton, device, tp, want",
    [
        (True, True, "cuda", None, True),
        (False, True, "cuda", None, False),
        (True, False, "cuda", None, False),
        (True, True, "cpu", None, False),
        (True, True, "mps", None, False),
        (True, True, None, None, False),
        (True, True, "cuda", object(), False),
    ],
)
def test_engine_default_needs_unset_one_cuda_device_and_triton(
    monkeypatch, is_unset, triton, device, tp, want
):

    monkeypatch.setattr(fra, "FUSED_UNSET", is_unset)
    monkeypatch.setattr(fra, "HAS_TRITON", triton)
    monkeypatch.setattr(fra, "_device_type", lambda model: device)
    runner = types.SimpleNamespace(model=object(), tp=tp)
    assert fra.engine_default(runner) is want
    assert fra.engine_flag(runner) == ("1" if want else "0" if is_unset else fra._FLAG)


@pytest.mark.parametrize(
    "extra, want",
    [
        ({}, True),
        ({"pipeline": False, "lora": None}, True),
        # sharded over several cards behind accelerate's hooks
        ({"pipeline": True}, False),
        # adapters wrap the projections
        ({"lora": object()}, False),
        ({"pipeline": True, "lora": object()}, False),
    ],
)
def test_engine_default_refuses_what_no_gpu_run_has_served(on_gpu, extra, want):
    runner = types.SimpleNamespace(model=object(), tp=None, **extra)
    assert fra.engine_default(runner) is want
    assert fra.engine_flag(runner) == ("1" if want else "0")


@pytest.mark.parametrize("name", ENGINES)
def test_a_pipeline_runner_builds_without_the_launch(m, on_gpu, name):
    """ModelRunner(device="pipeline") shards the model over every card and
    the paged fused engines accept that runner."""
    m.pipeline = True
    eng = _engine(m, name)
    try:
        assert not fra.engine_default(m)
        assert not fra.installed(m.model) and fra.served_flag(m.model) == "0"
    finally:
        eng.stop()
    m.pipeline = False
    eng = _engine(m, name)
    try:
        assert fra.installed(m.model)
    finally:
        eng.stop()


def test_a_runner_with_adapters_builds_without_the_launch(m, on_gpu):
    from server.lora import LoRABank

    m.lora = LoRABank(m.model, 2, 4)
    eng = _engine(m, "paged_fused")
    try:
        assert not fra.engine_default(m) and not fra.installed(m.model)
    finally:
        eng.stop()


def test_the_variable_still_turns_it_on_for_those_runners(m, on_gpu, monkeypatch):
    monkeypatch.setattr(fra, "FUSED_UNSET", False)
    monkeypatch.setattr(fra, "FUSED_ATTN", True)
    m.pipeline = True
    eng = _engine(m, "paged_fused")
    try:
        assert fra.installed(m.model)
    finally:
        eng.stop()


def test_merging_says_when_the_launch_keeps_the_attention_half(m, on_gpu, capsys):
    """decode_gemm leaves a module whose forward something else owns, and
    the engine installs the launch's forward first: with the default on,
    merge_proj merges gate/up only. It has to say so."""
    eng = _engine(m, "paged_fused", merge_proj=True)
    try:
        layers = m.model.config.num_hidden_layers
        assert fra.installed(m.model)
        assert eng.decode_gemm.merged == layers
        assert all(
            "qkv_proj" not in dict(layer.self_attn.named_children())
            and "gate_up_proj" in dict(layer.mlp.named_children())
            for layer in m.model.model.layers
        )
        notes = eng.decode_gemm.notes
        assert len(notes) == 1 and notes[0].startswith("merge: gate/up only")
        assert "NANOSERVE_FUSED_ATTN=0" in notes[0]
        assert "[decode_gemm] merge: gate/up only" in capsys.readouterr().out
    finally:
        eng.stop()


def test_merging_is_whole_and_silent_without_the_launch(m, unset):
    eng = _engine(m, "paged_fused", merge_proj=True)
    try:
        layers = m.model.config.num_hidden_layers
        assert not fra.installed(m.model)
        assert eng.decode_gemm.merged == 2 * layers and eng.decode_gemm.notes == []
    finally:
        eng.stop()


def test_a_swap_without_it_leaves_another_owner_of_forward_alone(m, unset):
    """use_triton_attention takes the fused forward off on every swap that
    does not ask for it. It must take off nothing else: an accelerate hook
    on a sharded model is an instance-level forward too."""
    from server.kernels import paged_attention_triton as pat

    mods = list(fra._attention_modules(m.model))
    assert mods
    owned = mods[0]
    cls_forward = type(owned).forward

    def hook(self, *a, **kw):
        return cls_forward(self, *a, **kw)

    owned.forward = types.MethodType(hook, owned)
    try:
        prev = pat.use_triton_attention(m.model)
        assert owned.__dict__["forward"].__func__ is hook
        pat.restore_attention(m.model, prev)
        assert owned.__dict__["forward"].__func__ is hook
        fra.uninstall_fused_attention(m.model)
        assert owned.__dict__["forward"].__func__ is hook
        assert not fra.installed(m.model) and not fra._is_fused(owned)
    finally:
        del owned.__dict__["forward"]


def test_a_runner_without_a_tp_attribute_counts_as_one_device(monkeypatch, unset):
    monkeypatch.setattr(fra, "HAS_TRITON", True)
    monkeypatch.setattr(fra, "_device_type", lambda model: "cuda")
    assert fra.engine_default(types.SimpleNamespace(model=object())) is True
    assert fra.engine_default(object()) is True


def test_device_type_reads_the_model(m):
    assert fra._device_type(m.model) == "cpu"
    assert fra._device_type(object()) is None
    assert fra._device_type(None) is None


def test_a_tensor_parallel_runner_stays_unfused(m, on_gpu, monkeypatch):
    """Rank 0 runs the ordinary engine; the other ranks swap attention by
    the variable alone, so rank 0 must not take the default."""
    # world 1: the batch state broadcasts nothing, so the engine runs here
    tp = types.SimpleNamespace(rank=0, world=1)
    monkeypatch.setattr(m, "tp", tp, raising=False)
    eng = _engine(m, "paged_fused")
    try:
        assert not fra.installed(m.model)
        assert fra.engine_flag(m) == "0"
    finally:
        eng.stop()


@pytest.mark.parametrize("name", ENGINES)
def test_off_the_gpu_the_engines_stay_unfused(m, unset, name):
    eng = _engine(m, name)
    try:
        assert not fra.installed(m.model)
        assert fra.served_flag(m.model) == "0"
        assert fra.engine_flag(m) == "0"
    finally:
        eng.stop()


@pytest.mark.parametrize("name", ENGINES)
def test_on_a_gpu_the_engines_turn_it_on(m, on_gpu, name):
    eng = _engine(m, name)
    try:
        assert fra.installed(m.model)
        assert fra.served_flag(m.model) == "1"
        assert fra.engine_flag(m) == "1"
    finally:
        eng.stop()
    assert not fra.installed(m.model)


@pytest.mark.parametrize("name", ENGINES)
def test_the_variable_at_0_keeps_it_off_on_a_gpu(m, on_gpu, monkeypatch, name):
    monkeypatch.setattr(fra, "FUSED_UNSET", False)
    monkeypatch.setattr(fra, "_FLAG", "0")
    eng = _engine(m, name)
    try:
        assert fra.served_flag(m.model) == "0"
        assert fra.engine_flag(m) == "0"
    finally:
        eng.stop()


@pytest.mark.parametrize(
    "grouped, tc, want", [(False, False, "1"), (True, False, "2"), (False, True, "3")]
)
def test_the_variable_set_still_picks_the_kernel(m, monkeypatch, grouped, tc, want):
    monkeypatch.setattr(fra, "FUSED_UNSET", False)
    monkeypatch.setattr(fra, "FUSED_ATTN", True)
    monkeypatch.setattr(fra, "FUSED_GROUPED", grouped)
    monkeypatch.setattr(fra, "FUSED_TC", tc)
    monkeypatch.setattr(fra, "_FLAG", want)
    eng = _engine(m, "paged_fused")
    try:
        assert fra.served_flag(m.model) == want == fra.engine_flag(m)
    finally:
        eng.stop()


def test_the_plain_paged_engine_never_swaps(m, on_gpu):
    eng = _engine(m, "paged")
    try:
        assert fra.served_flag(m.model) == "0"
    finally:
        eng.stop()


@pytest.mark.parametrize("name", ["paged_fused_pp2", "continuous_fused"])
def test_other_engines_do_not_take_the_default(m, on_gpu, name):
    from server.engine import ENGINES as table

    eng = table[name](m, max_batch=4)
    try:
        assert not fra.installed(m.model)
    finally:
        eng.stop()


def test_a_direct_swap_follows_the_variable_only(m, on_gpu, monkeypatch):
    from server.kernels import paged_attention_triton as pat

    prev = pat.use_triton_attention(m.model)
    assert not fra.installed(m.model)
    pat.restore_attention(m.model, prev)
    monkeypatch.setattr(fra, "FUSED_ATTN", True)
    prev = pat.use_triton_attention(m.model)
    assert fra.installed(m.model)
    pat.restore_attention(m.model, prev)


def test_a_swap_without_it_takes_a_leftover_forward_off(m, unset):
    from server.kernels import paged_attention_triton as pat

    prev = pat.use_triton_attention(m.model, fused_rope=True)
    assert fra.installed(m.model)
    pat.use_triton_attention(m.model)
    assert not fra.installed(m.model)
    pat.use_triton_attention(m.model, fused_rope=True)
    pat.use_triton_attention(m.model, fused_rope=False)
    assert not fra.installed(m.model)
    pat.restore_attention(m.model, prev)


@pytest.mark.parametrize("name", ENGINES)
def test_the_engines_warm_the_launch_they_installed(m, on_gpu, monkeypatch, name):
    """The default leaves FUSED_ATTN off, so the warm-up goes by what is on
    the model, not by the variable."""
    seen = []
    monkeypatch.setattr(
        fra, "warm_fused_kernels", lambda model, block_size=16: seen.append(block_size)
    )
    eng = _engine(m, name)
    try:
        assert not fra.FUSED_ATTN and seen == [16]
    finally:
        eng.stop()


def test_nothing_warms_the_launch_when_it_is_off(m, unset, monkeypatch):
    seen = []
    monkeypatch.setattr(
        fra, "warm_fused_kernels", lambda model, block_size=16: seen.append(block_size)
    )
    eng = _engine(m, "paged_fused")
    try:
        assert seen == []
    finally:
        eng.stop()


def test_spec_graph_runs_unfused_under_the_default(m, on_gpu):
    """Unset, spec_graph builds, serves without the fused forward even on a
    model an engine left it on, and commits the plain greedy tokens."""
    from server.engine import ENGINES as table
    from server.kernels import paged_attention_triton as pat
    from server.model import sample
    from server.request import Request, SamplingParams

    sp = SamplingParams(max_tokens=12, temperature=0.0, ignore_eos=True)
    prompts = ["hello world", "abc"]
    ref = []
    for p in prompts:
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, sp)]
        while len(toks) < 12:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, sp))
        ref.append(toks)

    pat.use_triton_attention(m.model, fused_rope=True)
    assert fra.installed(m.model)
    eng = table["spec_graph"](m, max_batch=2, num_blocks=64)
    try:
        assert not fra.installed(m.model)
        assert fra.served_flag(m.model) == "0"
        calls = fra.FALLBACK_CALLS + fra.FUSED_CALLS
        reqs = [Request(i, p, sp) for i, p in enumerate(prompts)]
        import threading

        done = threading.Semaphore(0)
        eng.on_finish = lambda r: done.release()
        for r in reqs:
            eng.submit(r)
        eng.start()
        for _ in reqs:
            assert done.acquire(timeout=60)
        assert [list(r.output_tokens) for r in reqs] == ref
        assert fra.FALLBACK_CALLS + fra.FUSED_CALLS == calls
    finally:
        eng.stop()


def test_spec_graph_still_refuses_the_variable(m, on_gpu, monkeypatch):
    from server.spec_graph import SpecGraphState

    monkeypatch.setattr(fra, "FUSED_UNSET", False)
    monkeypatch.setattr(fra, "FUSED_ATTN", True)
    with pytest.raises(ValueError, match="NANOSERVE_FUSED_ATTN"):
        SpecGraphState(m, num_blocks=64, block_size=8, max_batch=2)


@pytest.mark.parametrize("gpu, want", [(False, "0"), (True, "1")])
def test_info_reports_what_is_serving(m, unset, monkeypatch, gpu, want):
    from server.service import InferenceService

    if gpu:
        monkeypatch.setattr(fra, "HAS_TRITON", True)
        monkeypatch.setattr(fra, "_device_type", lambda model: "cuda")
    s = InferenceService(m, engine="paged_fused", max_batch=2, num_blocks=32)
    try:
        assert s.info()["fused_attn"] == want
    finally:
        s.stop()


def test_info_is_none_without_a_torch_model():
    from server.service import _fused_flag

    assert _fused_flag(object()) is None


# --- the exactness gate (bench.fused_attn_bench gate) -----------------------


def test_gate_lengths_stagger_the_rows():
    from bench.fused_attn_bench import gate_lengths

    assert gate_lengths(6, 64) == [64, 56, 48, 40, 64, 56]
    assert gate_lengths(2, 4) == [4, 3]


def _prompts(m, n):
    words = ["hello world", "abc", "The quick brown fox jumps", "x", "paged kv"]
    return [m.encode(words[i % len(words)] + str(i)) for i in range(n)]


@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("batch", [1, 3, 8])
def test_the_gate_passes_on_the_engines(m, on_gpu, name, batch):
    from bench.fused_attn_bench import gate_cell
    from server.engine import ENGINES as table

    cell = gate_cell(m, table[name], _prompts(m, 2 * batch), batch, 16)
    assert cell["pass"], cell
    assert cell["requests"] == 2 * batch == cell["rows_token_exact"]
    assert cell["rows_full_length"] == 2 * batch
    assert (cell["flag_off"], cell["flag_default"]) == ("0", "1")
    assert cell["launches_off"] == 0 and cell["first_divergence"] is None
    # off the GPU the forward's torch path stands in for the kernel
    assert cell["fallback_launches_default"] > 0
    assert cell["kernel_launches_default"] == 0
    # the module is left as the test set it
    assert fra.FUSED_UNSET and not fra.FUSED_ATTN and not fra.installed(m.model)


def test_the_gate_fails_when_the_default_is_not_on(m, unset):
    from bench.fused_attn_bench import gate_cell
    from server.engine import ENGINES as table

    cell = gate_cell(m, table["paged_fused"], _prompts(m, 4), 2, 8)
    assert cell["rows_token_exact"] == 4 and cell["flag_default"] == "0"
    assert not cell["pass"]


def test_the_gate_fails_on_one_wrong_token(m, on_gpu, monkeypatch):
    from bench.fused_attn_bench import gate_cell
    from server.engine import ENGINES as table

    real = fra._paged_block
    n = {"calls": 0}

    def off_by_a_little(mod, q, k, v, cos, sin, cache):
        out = real(mod, q, k, v, cos, sin, cache)
        n["calls"] += 1
        return out + 0.5 if n["calls"] > 20 else out

    monkeypatch.setattr(fra, "_paged_block", off_by_a_little)
    cell = gate_cell(m, table["paged_fused"], _prompts(m, 4), 2, 16)
    assert cell["rows_token_exact"] < 4 and cell["first_divergence"] is not None
    assert not cell["pass"]


def test_the_gate_fails_when_the_off_arm_launches(m, on_gpu, monkeypatch):
    """An off arm that ran the fused forward would compare the launch with
    itself."""
    from bench import fused_attn_bench as fab
    from server.engine import ENGINES as table

    real = fab.gate_once

    def always_default(runner, cls, prompts, max_batch, max_tokens):
        fra.FUSED_UNSET = True
        return real(runner, cls, prompts, max_batch, max_tokens)

    monkeypatch.setattr(fab, "gate_once", always_default)
    cell = fab.gate_cell(m, table["paged_fused"], _prompts(m, 4), 2, 8)
    assert cell["rows_token_exact"] == 4 and cell["flag_off"] == "1"
    assert not cell["pass"]


def _arm(tokens, flag, kernel, fallback=0, warm=0):
    return {
        "tokens": tokens,
        "flag": flag,
        "kernel_launches": kernel,
        "kernel_launches_build": 0,
        "warm_launches": warm,
        "fallback_launches": fallback,
    }


def _scripted(monkeypatch, off=None, on=None, tokens=None):
    """gate_cell over made-up arms: a clean off arm and a clean default arm
    on a GPU, each with the given fields changed."""
    from bench import fused_attn_bench as fab

    toks = tokens or [[1] * n for n in fab.gate_lengths(4, 8)]
    arms = [_arm(toks, "0", 0) | (off or {}), _arm(toks, "1", 56) | (on or {})]
    monkeypatch.setattr(fab, "gate_once", lambda *a: arms.pop(0))
    runner = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))
    return fab.gate_cell(runner, None, [[0]] * 4, 2, 8)


def test_the_scripted_gate_passes_when_nothing_is_off(monkeypatch):
    cell = _scripted(monkeypatch)
    assert cell["pass"] and cell["rows_token_exact"] == 4 == cell["rows_full_length"]


@pytest.mark.parametrize(
    "off, on, tokens",
    [
        # the default arm's server did not report the launch
        (None, {"flag": "0"}, None),
        # a grouped kernel is not the bit-exact default
        (None, {"flag": "2"}, None),
        # on a GPU the torch path does not count as the kernel
        (None, {"kernel_launches": 0, "fallback_launches": 56}, None),
        (None, {"kernel_launches": 0}, None),
        # the off arm reported the launch, or ran it
        ({"flag": "1"}, None, None),
        ({"kernel_launches": 3}, None, None),
        ({"fallback_launches": 3}, None, None),
        # the off arm compiled the launch's kernels: something installed it
        ({"warm_launches": 4}, None, None),
        # a default arm that only compiled them never ran one in a forward
        (None, {"kernel_launches": 0, "warm_launches": 4}, None),
        # both arms cut one request short the same way
        (None, None, [[1] * 8, [1] * 7, [1] * 5, [1] * 5]),
    ],
)
def test_the_scripted_gate_fails_on_each_condition_alone(monkeypatch, off, on, tokens):
    cell = _scripted(monkeypatch, off, on, tokens)
    assert cell["rows_token_exact"] == 4
    assert not cell["pass"], cell


def test_off_the_gpu_the_gate_counts_the_torch_path(monkeypatch):
    from bench import fused_attn_bench as fab

    toks = [[1] * n for n in fab.gate_lengths(4, 8)]
    arms = [_arm(toks, "0", 0), _arm(toks, "1", 0, fallback=9)]
    monkeypatch.setattr(fab, "gate_once", lambda *a: arms.pop(0))
    runner = types.SimpleNamespace(device="cpu")
    assert fab.gate_cell(runner, None, [[0]] * 4, 2, 8)["pass"]


class _Graphed:
    """An engine shaped like the graphed ones: the decode step is recorded
    while the engine is built (launches then), and serving replays it
    (none then)."""

    warm, recorded, eager = 4, 84, 0

    def __init__(self, runner, max_batch, num_blocks):
        fra.FUSED_CALLS += self.warm
        fra.WARM_CALLS += self.warm
        fra.FUSED_CALLS += self.recorded
        self.queue = []

    def submit(self, req):
        self.queue.append(req)

    def start(self):
        fra.FUSED_CALLS += self.eager
        for req in self.queue:
            req.output_tokens = [7] * req.sampling.max_tokens
            self.on_finish(req)

    def stop(self):
        pass


@pytest.mark.parametrize(
    "warm, recorded, eager, want, built",
    [(4, 84, 0, 84, 84), (4, 0, 0, 0, 0), (0, 28, 56, 84, 28), (8, 0, 28, 28, 0)],
)
def test_the_gate_counts_from_the_build_and_leaves_the_warm_up_out(
    m, monkeypatch, warm, recorded, eager, want, built
):
    """The first gate run on a T4 counted from after the build and read 0
    launches on both graphed engines."""
    from bench import fused_attn_bench as fab

    monkeypatch.setattr(fra, "FUSED_CALLS", 100)
    monkeypatch.setattr(fra, "WARM_CALLS", 10)
    eng = type("E", (_Graphed,), {"warm": warm, "recorded": recorded, "eager": eager})
    out = fab.gate_once(m, eng, [[1, 2]] * 4, 2, 8)
    assert out["kernel_launches"] == want
    assert out["kernel_launches_build"] == built
    assert out["warm_launches"] == warm and out["fallback_launches"] == 0
    assert [len(t) for t in out["tokens"]] == fab.gate_lengths(4, 8)


# --- older session scripts ---------------------------------------------------

# the scripts with no pinned commit that build a paged fused engine on CUDA
# without setting the variable; docs/fused_default.md lists their results
UNPINNED = ("kaggle_vllm_compare", "kaggle_gemv", "gpu_run")


@pytest.mark.parametrize("name", UNPINNED)
def test_an_unpinned_session_script_keeps_the_launch_off(name):
    import ast

    path = pathlib.Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    tree = ast.parse(path.read_text())
    want = "os.environ.setdefault('NANOSERVE_FUSED_ATTN', '0')"
    top = [ast.unparse(n) for n in tree.body if isinstance(n, ast.Expr)]
    assert want in top, name
    # before anything the script defines or runs
    first_def = min(
        n.lineno for n in tree.body if isinstance(n, (ast.FunctionDef, ast.If))
    )
    line = next(n.lineno for n in tree.body if ast.unparse(n) == want)
    assert line < first_def
    # and nothing else in it touches the variable
    assert path.read_text().count("NANOSERVE_FUSED_ATTN") == 1


def test_setdefault_leaves_a_callers_choice_alone():
    code = (
        "import os, runpy, sys\n"
        "os.environ['NANOSERVE_FUSED_ATTN'] = '1'\n"
        "src = open(sys.argv[1]).read().split('\\ndef ', 1)[0]\n"
        "exec(compile(src, sys.argv[1], 'exec'))\n"
        "print(os.environ['NANOSERVE_FUSED_ATTN'])"
    )
    root = pathlib.Path(__file__).resolve().parent.parent
    got = subprocess.run(
        [sys.executable, "-c", code, str(root / "scripts" / "kaggle_gemv.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert got.stdout.split()[-1] == "1"


# --- bench.compare -----------------------------------------------------------


def _args(engine="paged_fused_graph_compiled"):
    from bench import compare

    return compare.parse_args(
        ["--servers", "nanoserve", "--engine", engine, "--workload", "short"]
    )


def test_the_unfused_server_is_the_default_with_the_variable_at_0():
    from bench import compare

    a = _args()
    d = compare.server_spec("nanoserve_default", a, 8)
    u = compare.server_spec("nanoserve_default_unfused", a, 8)
    assert u.cmd == d.cmd
    assert u.env == d.env | {"NANOSERVE_FUSED_ATTN": "0"}
    assert "NANOSERVE_FUSED_ATTN" not in d.env
    assert u.name == d.name + "+unfused"
    assert "nanoserve_default_unfused" in compare.SERVERS


def test_no_other_server_sets_the_variable():
    from bench import compare

    a = _args()
    for s in compare.SERVERS:
        if s.startswith("nanoserve") and s not in (
            "nanoserve_default_unfused",
            "nanoserve_tp",
            "nanoserve_prefix_tc",  # sets 3 on purpose (docs/tc_t4.md)
        ):
            assert "NANOSERVE_FUSED_ATTN" not in compare.server_spec(s, a, 8).env, s


# --- scripts/repro_t4.py -----------------------------------------------------


def _repro(parts, tmp_path):
    import json

    root = pathlib.Path(__file__).resolve().parents[1]
    code = f"""
import importlib.util, json
s = importlib.util.spec_from_file_location('r', {str(root / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
compares, profiles = [], []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: 0
m.compare = lambda *a: compares.append(list(a)) or 0
m.profile = lambda *a: profiles.append(list(a)) or 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps({{"compares": compares, "profiles": profiles}}))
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


def test_repro_runs_the_gate_and_the_three_servers_in_two_orders(tmp_path):
    res = _repro("fused_gate,short_fd", tmp_path)
    ((name, cmd, env),) = res["profiles"]
    assert name == "fused_gate"
    # the captured prefill off, as when the session ran (before
    # docs/gprefill_default.md made it the graphed engines' default)
    assert env == {"NANOSERVE_GRAPH_PREFILL": "0"}
    assert "-m bench.fused_attn_bench gate " in cmd and "--max-tokens 64" in cmd
    assert cmd.endswith("/fused_gate.json")
    short = "--workload short --concurrency 1 8 32 --runs 3"
    engine = "paged_fused_graph_compiled"
    # no NANOSERVE_FUSED_ATTN: the engine's default is what the part
    # measures; the captured prefill off, as when it ran
    eager = {"NANOSERVE_GRAPH_PREFILL": "0"}
    assert res["compares"] == [
        [
            "short_fd_vllm_first",
            "vllm nanoserve_default nanoserve_default_unfused",
            engine,
            short,
            eager,
        ],
        [
            "short_fd_nanoserve_first",
            "nanoserve_default_unfused nanoserve_default vllm",
            engine,
            short,
            eager,
        ],
    ]


def test_reprod_parts_measured_without_the_launch_still_run_without_it(tmp_path):
    res = _repro("headline,short,ablate", tmp_path)
    off = {"NANOSERVE_FUSED_ATTN": "0"}
    plain = off | {"NANOSERVE_GRAPH_PREFILL": "1"}
    by_name = {c[0]: c[-1] for c in res["compares"]}
    assert by_name["headline_vllm_first"] == plain
    assert by_name["headline_nanoserve_first"] == plain
    short = off | {"NANOSERVE_GRAPH_PREFILL": "0"}
    assert by_name["short_vllm_first"] == short == by_name["short_nanoserve_first"]
    for block in "ab":
        assert by_name[f"ablate_full_{block}"] == plain
        assert by_name[f"ablate_no_prefix_{block}"] == plain
        assert by_name[f"ablate_no_compile_{block}"] == plain
        assert by_name[f"ablate_no_gprefill_{block}"] == off | {
            "NANOSERVE_GRAPH_PREFILL": "0"
        }
        assert by_name[f"ablate_fused_attn_{block}"] == {
            "NANOSERVE_GRAPH_PREFILL": "1",
            "NANOSERVE_FUSED_ATTN": "1",
        }
