"""RL session 4's analyses (rl/interp.py) on hand examples and the tiny model,
and the trainer's checkpoint options (rl/run.py --save-dtype, --save-dir)."""

from __future__ import annotations

import copy
import json
import math
import pathlib
import random
import tempfile

import pytest
import torch

from rl import interp, rollout, tasks
from rl.sync import WeightSync
from tests.tiny import ByteTokenizer, tiny_runner

# ---------------------------------------------------------------- part 1


def test_block_of_sorts_a_layers_tensors():
    assert interp.block_of("self_attn.q_proj.weight") == "attn"
    assert interp.block_of("self_attn.k_proj.bias") == "attn"
    assert interp.block_of("mlp.down_proj.weight") == "mlp"
    assert interp.block_of("input_layernorm.weight") == "norm"
    assert interp.block_of("post_attention_layernorm.weight") == "norm"


def test_top_quarter_share():
    assert interp.top_quarter_share([1.0] * 24) == pytest.approx(0.25)
    assert interp.top_quarter_share([1, 1, 1, 5, 1, 1, 1, 1]) == pytest.approx(6 / 12)
    with pytest.raises(ValueError):
        interp.top_quarter_share([1.0, 2.0, 3.0])


def test_weight_change_by_hand():
    base = {
        "model.layers.0.self_attn.q_proj.weight": torch.tensor([3.0, 4.0]),  # |5|
        "model.layers.0.mlp.up_proj.weight": torch.tensor([0.0, 5.0]),
        "model.layers.0.input_layernorm.weight": torch.tensor([1.0, 1.0]),
        "model.layers.1.self_attn.q_proj.weight": torch.tensor([1.0, 0.0]),
        "model.layers.1.mlp.up_proj.weight": torch.tensor([0.0, 1.0]),
        "model.layers.1.input_layernorm.weight": torch.tensor([1.0, 1.0]),
        "model.embed_tokens.weight": torch.tensor([2.0]),
        "lm_head.weight": torch.tensor([2.0]),  # tied: the saver drops it
    }
    trained = {k: v.clone() for k, v in base.items() if k != "lm_head.weight"}
    trained["model.layers.0.self_attn.q_proj.weight"] += torch.tensor([0.3, 0.4])
    trained["model.layers.1.mlp.up_proj.weight"] += torch.tensor([0.0, 0.1])
    trained["model.embed_tokens.weight"] += 1.0
    res = interp.weight_change(base, trained, 2)
    l0, l1 = res["layers"]
    assert l0["attn"] == pytest.approx(0.1)
    assert l0["mlp"] == 0.0 and l0["norm"] == 0.0
    assert l0["attn_mlp"] == pytest.approx(0.5 / math.sqrt(50))
    assert l1["mlp"] == pytest.approx(0.1)
    assert l1["attn_mlp"] == pytest.approx(0.1 / math.sqrt(2))
    assert res["other"]["model.embed_tokens.weight"]["rel"] == pytest.approx(0.5)
    assert "lm_head.weight" not in res["other"]


def test_weight_change_refuses_a_mismatched_state():
    base = {"model.layers.0.mlp.up_proj.weight": torch.ones(2), "x": torch.ones(1)}
    with pytest.raises(KeyError):
        interp.weight_change(
            base, {"model.layers.0.mlp.up_proj.weight": torch.ones(2)}, 1
        )
    with pytest.raises(KeyError):
        interp.weight_change(base, {**base, "y": torch.ones(1)}, 1)


# ---------------------------------------------------------------- part 2


def test_last_token_states_batched_equal_one_at_a_time():
    r = tiny_runner()
    prompts = ["abc", "a longer prompt here", "xy", "Question: 2+2?\nAnswer:"]
    batched = interp.last_token_states(r.model, r.tokenizer, prompts, "cpu", batch=4)
    assert batched.shape == (4, 3, 64)  # embedding + 2 layers
    for i, p in enumerate(prompts):
        one = interp.last_token_states(r.model, r.tokenizer, [p], "cpu", batch=1)
        # fp32 rounding only: the activations reach ~200 at this init
        assert torch.allclose(batched[i], one[0], rtol=1e-5, atol=1e-3)
    # index 0 is the embedding of the last token; the last index is the last
    # layer's output before the final norm
    ids = r.tokenizer(prompts[2])["input_ids"]
    emb = r.model.model.embed_tokens.weight[ids[-1]]
    assert torch.allclose(batched[2, 0], emb, atol=1e-6)
    out = r.model(torch.tensor([ids]), output_hidden_states=True)
    assert torch.allclose(
        batched[2, 1], out.hidden_states[1][0, -1], rtol=1e-5, atol=1e-3
    )
    assert not torch.allclose(batched[2, 2], out.hidden_states[2][0, -1], atol=1e-3)


def test_auc_by_hand():
    assert interp.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert interp.auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert interp.auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    # one positive ranked above one of two negatives
    assert interp.auc([0.3, 0.1, 0.5], [1, 0, 0]) == 0.5
    assert math.isnan(interp.auc([0.1, 0.2], [1, 1]))


def test_fold_ids_balanced_and_seeded():
    f = interp.fold_ids(23, 5, seed=7)
    counts = [f.count(k) for k in range(5)]
    assert max(counts) - min(counts) <= 1 and sum(counts) == 23
    assert f == interp.fold_ids(23, 5, seed=7)
    assert f != interp.fold_ids(23, 5, seed=8)


def test_fit_logistic_reaches_the_penalized_optimum():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2, 200, 5, generator=g, dtype=torch.float64)
    y = X[0, :, 0] + 0.5 * torch.randn(200, generator=g, dtype=torch.float64) > 0
    y = y.double()
    w = interp.fit_logistic(X, y, [0.01, 1.0])
    assert w.shape == (2, 2, 6)
    for layer in range(2):
        for k, lam in enumerate([0.01, 1.0]):
            v = w[layer, k].clone().requires_grad_(True)
            z = X[layer] @ v[:-1] + v[-1]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
            loss = loss + lam / 2 * (v[:-1] ** 2).sum()  # the bias is not penalized
            (grad,) = torch.autograd.grad(loss, v)
            assert grad.abs().max() < 1e-8
    # the informative feature dominates at the weak penalty, and the strong
    # penalty shrinks it
    assert w[0, 0, 0] > 1.0 and abs(w[0, 1, 0]) < abs(w[0, 0, 0])


def test_cv_probe_finds_the_informative_layer_and_not_the_noise():
    rng = random.Random(0)
    n, d = 300, 8
    labels = [rng.random() < 0.4 for _ in range(n)]
    labels = [int(v) for v in labels]
    g = torch.Generator().manual_seed(1)
    states = torch.randn(n, 2, d, generator=g)
    states[:, 1, 0] += 2.0 * torch.tensor(labels, dtype=torch.float32)
    scores, chosen = interp.cv_probe(states, labels, seed=0)
    assert len(scores) == 2 and all(len(s) == n for s in scores)
    assert len(chosen) == interp.OUTER and all(len(c) == 2 for c in chosen)
    assert all(lam in interp.LAMS for c in chosen for lam in c)
    assert interp.auc(scores[1], labels) > 0.8
    assert abs(interp.auc(scores[0], labels) - 0.5) < 0.1
    again, _ = interp.cv_probe(states, labels, seed=0)
    assert again == scores
    # shuffled labels erase the signal
    sh = interp.shuffled(labels, 1000)
    assert sorted(sh) == sorted(labels) and sh != labels
    s_sh, _ = interp.cv_probe(states, sh, seed=0)
    assert abs(interp.auc(s_sh[1], sh) - 0.5) < 0.1


def test_cv_probe_survives_an_inner_fold_with_one_class():
    labels = [1] + [0] * 29
    states = torch.randn(30, 1, 3, generator=torch.Generator().manual_seed(2))
    scores, chosen = interp.cv_probe(states, labels, seed=0)
    assert len(scores[0]) == 30 and all(lam in interp.LAMS for c in chosen for lam in c)


# ---------------------------------------------------------------- part 3


def test_newly_solved(tmp_path):
    p = tmp_path / "evals.jsonl"
    rows = [
        {"step": 0, "set": "gsm8k", "correct": [0, 1, 0, 1]},
        {"step": 0, "set": "math500", "correct": [0, 0]},
        {"step": 100, "set": "gsm8k", "correct": [1, 0, 0, 1]},
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    idx, rec = interp.newly_solved(p)
    assert idx == [0] and rec[0] == [0, 1, 0, 1] and rec[100] == [1, 0, 0, 1]
    with pytest.raises(ValueError):
        interp.newly_solved(p, step=50)


def test_windows_cover_each_width_with_the_last_start():
    ws = interp.windows(24)
    widths = [len(g[0]) for g in ws]
    assert widths == list(interp.WIDTHS)
    by = {len(g[0]): g for g in ws}
    assert len(by[1]) == 24 and by[1][0] == (0,) and by[1][-1] == (23,)
    assert [w[0] for w in by[6]] == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]
    assert [w[0] for w in by[12]] == [0, 3, 6, 9, 12]
    assert [w[0] for w in by[16]] == [0, 4, 8]
    assert by[24] == [tuple(range(24))]
    assert sum(len(g) for g in ws) == 24 + 23 + 22 + 21 + 10 + 9 + 5 + 3 + 1
    # a smaller model drops the widths it cannot hold, and always ends on
    # its last layer
    small = interp.windows(5)
    assert [len(g[0]) for g in small] == [1, 2, 3, 4]
    assert all(g[-1][-1] == 4 for g in small)


def test_random_sets_are_distinct_sorted_and_seeded():
    s = interp.random_sets(24, 6, 8, seed=3)
    assert len(s) == 8 and len(set(s)) == 8
    assert all(len(x) == 6 and list(x) == sorted(x) for x in s)
    assert s == interp.random_sets(24, 6, 8, seed=3)
    assert len(interp.random_sets(4, 3, 8, seed=0)) == 4  # only 4 exist


def test_hybrid_state_swaps_layers_and_keeps_a_tied_head_on_the_embedding():
    base = {
        "model.embed_tokens.weight": torch.zeros(2),
        "lm_head.weight": torch.zeros(2),
        "model.norm.weight": torch.zeros(1),
        "model.layers.0.mlp.up_proj.weight": torch.zeros(1),
        "model.layers.1.mlp.up_proj.weight": torch.zeros(1),
        "model.layers.1.input_layernorm.weight": torch.zeros(1),
    }
    trained = {k: v + 1 for k, v in base.items() if k != "lm_head.weight"}
    h = interp.hybrid_state(base, trained, [1])
    assert float(h["model.layers.0.mlp.up_proj.weight"]) == 0
    assert float(h["model.layers.1.mlp.up_proj.weight"]) == 1
    assert float(h["model.layers.1.input_layernorm.weight"]) == 1
    assert float(h["model.norm.weight"]) == 0
    assert h["lm_head.weight"] is h["model.embed_tokens.weight"]
    assert float(h["lm_head.weight"][0]) == 0
    full = interp.hybrid_state(base, trained, [0, 1], nonlayer=True)
    assert float(full["model.norm.weight"]) == 1
    assert float(full["lm_head.weight"][0]) == 1  # follows the trained embedding


def test_recovery():
    assert interp.recovery(60, 10, 110) == 0.5
    assert interp.recovery(10, 10, 110) == 0.0
    assert math.isnan(interp.recovery(5, 10, 10))


class FakePatcher:
    """Solves problem i of 10 when layer set covers i's 'home' layers."""

    def __init__(self, need: dict[int, set[int]]):
        self.need, self.calls = need, []

    def run(self, layers, nonlayer=False):
        self.calls.append((tuple(layers), nonlayer))
        have = set(layers)
        return [int(bool(nonlayer) or need <= have) for need in self.need.values()]


def test_search_stops_at_the_first_width_with_half_and_draws_controls(tmp_path):
    # 10 problems, n = 8 layers: four need {2}, two need {3}, four need {6, 7}
    need = {i: {2} for i in range(4)}
    need.update({4: {3}, 5: {3}})
    need.update({i: {6, 7} for i in range(6, 10)})
    fp = FakePatcher(need)
    out = tmp_path / "patch.jsonl"
    res = interp.search(fp, 8, out, seed=0, deadline=float("inf"))
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = [r["kind"] for r in recs]
    assert kinds[:3] == ["base", "trained", "all_layers"]
    assert recs[0]["solved"] == 0 and recs[1]["solved"] == 10
    # width 1 best is 4/10 (layer 2); width 2 has (2, 3) at 6/10 -> stop there
    assert res == {"stopped": "done", "width": 2}
    win = [r for r in recs if r["kind"] == "window"]
    assert {r["width"] for r in win} == {1, 2}
    assert len([r for r in win if r["width"] == 1]) == 8
    assert len([r for r in win if r["width"] == 2]) == 7  # every start, stride 1
    rnd = [r for r in recs if r["kind"] == "random"]
    assert len(rnd) == interp.RANDOM_SETS and all(len(r["layers"]) == 2 for r in rnd)
    assert all(len(r["correct"]) == 10 and "seconds" in r for r in recs)


def test_search_reports_no_width_and_the_deadline(tmp_path):
    fp = FakePatcher({0: {0, 1, 2, 3, 4}, 1: {0, 1, 2, 3, 4}})
    res = interp.search(fp, 5, tmp_path / "a.jsonl", 0, float("inf"))
    assert res == {"stopped": "no width reached half", "width": None}
    res = interp.search(fp, 5, tmp_path / "b.jsonl", 0, deadline=0.0)
    assert res["stopped"] == "deadline"
    kinds = [
        json.loads(x)["kind"] for x in (tmp_path / "b.jsonl").read_text().splitlines()
    ]
    assert kinds == ["base", "trained", "all_layers"]


def _perturbed(model, scale=0.3, seed=5):
    g = torch.Generator().manual_seed(seed)
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for k in sd:
        if k != "lm_head.weight":
            sd[k] = sd[k] + scale * torch.randn(sd[k].shape, generator=g)
    sd.pop("lm_head.weight", None)
    return sd


def test_patcher_loads_layer_sets_into_the_engine():
    """Through the real WeightSync into a real nanoserve backend: the full
    hybrid decodes as the trained model, the empty one as the base, and a
    one-layer hybrid as neither."""
    engine = tiny_runner()
    base_sd = {k: v.detach().clone() for k, v in engine.model.state_dict().items()}
    trained_sd = _perturbed(engine.model)
    policy = copy.deepcopy(engine.model)
    be = rollout.NanoserveRollout(engine, num_blocks=256, block_size=4, stops=())
    sync = WeightSync(policy, engine, be.state)
    params = rollout.SamplingParams(max_tokens=12, temperature=0.0)
    prompts = [list(b"hello"), list(b"abc def"), list(b"Question:")]

    def gen():
        comps, _ = be.generate(prompts, 1, params)
        return [list(c) for c in comps]

    p = interp.Patcher(policy, base_sd, trained_sd, sync, gen)
    base_out = p.run(())
    full = p.run((0, 1), nonlayer=True)
    one = p.run((1,))
    ref = tiny_runner()
    ref.model.load_state_dict(interp.hybrid_state(base_sd, trained_sd, (0, 1), True))
    ref_be = rollout.NanoserveRollout(ref, num_blocks=256, block_size=4, stops=())
    want_full = [list(c) for c in ref_be.generate(prompts, 1, params)[0]]
    assert full == want_full
    assert base_out == p.run(())  # the base comes back exactly
    assert base_out != full and one not in (base_out, full)


# ---------------------------------------------------------------- the CLIs


PROBLEMS = [tasks.Problem(f"What is {i} plus {i}?", str(2 * i)) for i in range(20)]


@pytest.fixture
def tiny_hub(monkeypatch):
    """rl.run and rl.interp load the tiny model, its tokenizer and 20
    synthetic problems where they would download Qwen and GSM8K."""
    from transformers import AutoModelForCausalLM

    from rl import data, run

    proto = tiny_runner()
    monkeypatch.setattr(run, "_engine", lambda *a, **k: tiny_runner())
    monkeypatch.setattr(
        AutoModelForCausalLM,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: copy.deepcopy(proto.model)),
    )
    monkeypatch.setattr(interp, "_tokenizer", lambda name: ByteTokenizer())
    monkeypatch.setattr(data, "gsm8k", lambda split: list(PROBLEMS))
    monkeypatch.setattr(data, "math500", lambda: list(PROBLEMS[:4]))
    return proto


def test_train_saves_fp32_checkpoints_outside_out(tiny_hub, tmp_path):
    from rl import run

    out, ck = tmp_path / "out", tmp_path / "ckpt"
    rc = run.main(
        [
            "train", "--out", str(out), "--model", "tiny", "--steps", "2",
            "--prompts", "2", "--group", "2", "--max-tokens", "6",
            "--train-device", "cpu", "--roll-device", "cpu", "--num-blocks", "256",
            "--eval-at", "0,2", "--eval-limit", "4", "--eval-tokens", "6",
            "--save-at", "2", "--save-dtype", "fp32", "--save-dir", str(ck),
        ]
    )  # fmt: skip
    assert rc == 0
    assert not list(out.glob("*.pt"))
    sd = torch.load(ck / "policy_step2.pt")
    assert all(v.dtype == torch.float32 for v in sd.values())
    assert "lm_head.weight" not in sd  # tied
    steps = [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]
    assert len(steps) == 2


def test_train_saves_fp16_into_out_by_default(tiny_hub, tmp_path):
    from rl import run

    out = tmp_path / "out"
    rc = run.main(
        [
            "train", "--out", str(out), "--model", "tiny", "--steps", "1",
            "--prompts", "2", "--group", "2", "--max-tokens", "4",
            "--train-device", "cpu", "--roll-device", "cpu", "--num-blocks", "256",
            "--save-at", "1",
        ]
    )  # fmt: skip
    assert rc == 0
    sd = torch.load(out / "policy_step1.pt")
    assert all(v.dtype == torch.float16 for v in sd.values())


def _evals(tmp_path, base, trained):
    p = tmp_path / "evals.jsonl"
    rows = [
        {"step": 0, "set": "gsm8k", "correct": base},
        {"step": 100, "set": "gsm8k", "correct": trained},
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_the_three_parts_run_end_to_end_on_the_tiny_model(tiny_hub, tmp_path):
    from rl import run

    ck = tmp_path / "trained.pt"
    torch.save(_perturbed(tiny_hub.model, scale=0.05), ck)
    rng = random.Random(0)
    base = [int(rng.random() < 0.4) for _ in PROBLEMS]
    trained = [int(b or rng.random() < 0.5) for b in base]
    ev = _evals(tmp_path, base, trained)
    out = tmp_path / "out"
    common = ["--trained", str(ck), "--model", "tiny", "--out", str(out)]

    assert interp.main(["weights", *common]) == 0
    w = json.loads((out / "weights.json").read_text())
    assert w["n_layers"] == 2 and len(w["layers"]) == 2
    assert all(0 < r["attn_mlp"] < 1 for r in w["layers"])
    assert set(w["other"]) == {"model.embed_tokens.weight", "model.norm.weight"}

    assert interp.main(["probe", *common, "--evals", str(ev)]) == 0
    recs = [json.loads(x) for x in (out / "probe.jsonl").read_text().splitlines()]
    assert len(recs) == 2 * (1 + interp.SHUFFLES) * 3  # models x label sets x (emb + 2)
    real = [r for r in recs if r["labels"] == "real"]
    assert {r["model"] for r in real} == {"base", "trained"}
    assert all(len(r["scores"]) == len(PROBLEMS) == len(r["y"]) for r in recs)
    assert [r["y"] for r in real if r["model"] == "base"][0] == base
    assert [r["y"] for r in real if r["model"] == "trained"][0] == trained

    assert interp.main(["patch", *common, "--evals", str(ev), "--eval-tokens", "6",
                        "--num-blocks", "256"]) == 0  # fmt: skip
    ps = json.loads((out / "patch_set.json").read_text())
    assert ps["indices"] == [i for i in range(20) if trained[i] and not base[i]]
    recs = [json.loads(x) for x in (out / "patch.jsonl").read_text().splitlines()]
    assert [r["kind"] for r in recs[:3]] == ["base", "trained", "all_layers"]
    assert all(len(r["correct"]) == ps["n"] for r in recs)
    done = json.loads((out / "patch_done.json").read_text())
    assert done["stopped"] in ("done", "no width reached half")
    del run


def test_patch_refuses_an_empty_newly_solved_set(tiny_hub, tmp_path):
    ck = tmp_path / "t.pt"
    torch.save(_perturbed(tiny_hub.model), ck)
    ev = _evals(tmp_path, [1] * 20, [1] * 20)
    with pytest.raises(SystemExit, match="no newly solved"):
        interp.main(["patch", "--trained", str(ck), "--model", "tiny",
                     "--out", str(tmp_path / "o"), "--evals", str(ev)])  # fmt: skip


def test_fit_logistic_converges_with_more_features_than_rows():
    """The float32 step at the session's shape (more features than rows,
    correlated, the weakest penalty): the float64 gradient still vanishes."""
    g = torch.Generator().manual_seed(0)
    m, d = 180, 200
    base = torch.randn(m, 16, generator=g, dtype=torch.float64)
    X = base @ torch.randn(16, d, generator=g, dtype=torch.float64)
    X = X + 0.3 * torch.randn(m, d, generator=g, dtype=torch.float64)
    X = (X - X.mean(0)) / X.std(0)
    y = X[:, :5].sum(1) + torch.randn(m, generator=g, dtype=torch.float64) > 0
    y = y.double()
    w = interp.fit_logistic(X[None], y, [min(interp.LAMS)])
    v = w[0, 0].clone().requires_grad_(True)
    z = X @ v[:-1] + v[-1]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
    loss = loss + min(interp.LAMS) / 2 * (v[:-1] ** 2).sum()
    (grad,) = torch.autograd.grad(loss, v)
    assert grad.abs().max() < 1e-10


# ------------------------------------------- Verifier 2's producer pins (PR 135)


def test_attn_mlp_leaves_the_norms_out():
    base = {
        "model.layers.0.self_attn.q_proj.weight": torch.tensor([3.0, 4.0]),
        "model.layers.0.mlp.up_proj.weight": torch.tensor([0.0, 5.0]),
        "model.layers.0.input_layernorm.weight": torch.tensor([10.0, 0.0]),
    }
    trained = {k: v.clone() for k, v in base.items()}
    trained["model.layers.0.self_attn.q_proj.weight"] += torch.tensor([0.3, 0.4])
    trained["model.layers.0.input_layernorm.weight"] += torch.tensor([5.0, 0.0])
    (l0,) = interp.weight_change(base, trained, 1)["layers"]
    assert l0["norm"] == pytest.approx(0.5)
    assert l0["attn_mlp"] == pytest.approx(0.5 / math.sqrt(50))  # I11


def test_standardize_uses_the_training_fold_only():
    tr = torch.tensor([[[1.0], [3.0]]])  # [L=1, m=2, p=1]: mean 2, std sqrt(2)
    te = torch.tensor([[[5.0]]])
    a, b = interp._standardize(tr, te)
    sd = math.sqrt(2.0)
    assert a.flatten().tolist() == pytest.approx([-1 / sd, 1 / sd])
    assert b.item() == pytest.approx(3 / sd)  # I7: (5 - 2) / sqrt(2)


def test_cv_probe_draws_its_folds_from_the_seed(monkeypatch):
    calls = []
    real = interp.fold_ids

    def spy(n, k, seed):
        calls.append((n, k, seed))
        return real(n, k, seed)

    monkeypatch.setattr(interp, "fold_ids", spy)
    states = torch.randn(40, 1, 3, generator=torch.Generator().manual_seed(0))
    labels = [i % 2 for i in range(40)]
    interp.cv_probe(states, labels, seed=7)
    assert calls[0] == (40, interp.OUTER, 7)
    inner = [c for c in calls[1:]]
    assert [c[1] for c in inner] == [interp.INNER] * interp.OUTER
    assert [c[2] for c in inner] == [8 + f for f in range(interp.OUTER)]  # I15


def test_a_penalty_tie_goes_to_the_largest():
    states = torch.zeros(30, 2, 3)  # no signal: every penalty scores 0.5
    labels = [i % 3 == 0 for i in range(30)]
    _, chosen = interp.cv_probe(states, [int(v) for v in labels], seed=0)
    assert chosen == [[max(interp.LAMS)] * 2] * interp.OUTER  # I16


def test_scores_keep_six_decimals():
    rng = random.Random(0)
    labels = [int(rng.random() < 0.4) for _ in range(60)]
    states = torch.randn(60, 1, 4, generator=torch.Generator().manual_seed(3))
    scores, _ = interp.cv_probe(states, labels, seed=0)
    flat = scores[0]
    assert all(round(v, 6) == v for v in flat)
    assert any(round(v, 2) != v for v in flat)  # I17


def test_search_patches_the_trained_anchor_whole():
    fp = FakePatcher({0: {0}, 1: {1}})
    interp.search(fp, 2, pathlib.Path(tempfile.mkdtemp()) / "p.jsonl", 0, float("inf"))
    assert fp.calls[:3] == [((), False), ((0, 1), True), ((0, 1), False)]  # I13


def test_search_stops_at_exactly_half():
    # base solves 0, trained 4; layer 1 alone solves 2 of 4: recovery 0.5
    fp = FakePatcher({0: {1}, 1: {1}, 2: {0, 9}, 3: {0, 9}})
    out = pathlib.Path(tempfile.mkdtemp()) / "p.jsonl"
    res = interp.search(fp, 10, out, 0, float("inf"))
    assert res == {"stopped": "done", "width": 1}  # I2


def test_the_probe_cli_uses_one_fold_seed_and_three_distinct_shuffles(
    tiny_hub, tmp_path, monkeypatch
):
    seeds, ys = [], []
    real = interp.cv_probe

    def spy(states, labels, seed, device="cpu"):
        seeds.append(seed)
        ys.append(list(labels))
        return real(states, labels, seed, device)

    monkeypatch.setattr(interp, "cv_probe", spy)
    ck = tmp_path / "t.pt"
    torch.save(_perturbed(tiny_hub.model, scale=0.05), ck)
    rng = random.Random(1)
    base = [int(rng.random() < 0.4) for _ in PROBLEMS]
    trained = [int(b or rng.random() < 0.5) for b in base]
    ev = _evals(tmp_path, base, trained)
    assert interp.main(["probe", "--trained", str(ck), "--model", "tiny",
                        "--out", str(tmp_path / "o"), "--evals", str(ev),
                        "--seed", "3"]) == 0  # fmt: skip
    assert seeds == [3] * (2 * (1 + interp.SHUFFLES))  # I12: the same folds
    for real_y, block in ((base, ys[:4]), (trained, ys[4:])):
        assert block[0] == real_y
        sh = block[1:]
        assert len({tuple(x) for x in sh}) == interp.SHUFFLES  # I9
        assert all(sorted(x) == sorted(real_y) and x != real_y for x in sh)


def test_dry_inputs_feed_all_three_parts(tiny_hub, tmp_path):
    d = tmp_path / "dry"
    assert interp.main(["dry-inputs", "--out", str(d), "--model", "tiny"]) == 0
    sd = torch.load(d / "trained.pt")
    assert "lm_head.weight" not in sd and all(
        v.dtype == torch.float32 for v in sd.values()
    )
    rows = [json.loads(x) for x in (d / "evals.jsonl").read_text().splitlines()]
    assert [(r["step"], r["set"], r["n"]) for r in rows] == [
        (0, "gsm8k", 20),
        (100, "gsm8k", 20),
    ]
    idx, _ = interp.newly_solved(d / "evals.jsonl")
    assert idx == [i for i in range(20) if i % 50 == 1 and i % 3 != 0]
    common = ["--trained", str(d / "trained.pt"), "--model", "tiny", "--layers", "2",
              "--out", str(tmp_path / "o")]  # fmt: skip
    ev = ["--evals", str(d / "evals.jsonl")]
    assert interp.main(["weights", *common]) == 0
    assert interp.main(["probe", *common, *ev, "--limit", "20"]) == 0
    assert (
        interp.main(
            ["patch", *common, *ev, "--eval-tokens", "4", "--num-blocks", "256"]
        )
        == 0
    )
