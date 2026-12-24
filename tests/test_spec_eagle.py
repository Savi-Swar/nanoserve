"""The EAGLE-style draft head (server/spec_eagle.py) and the check that
measures it (scripts/spec_eagle_check.py), on the tiny model: what a feature
is, the head's alignment and loss, the replay's accounting against heads
whose acceptance is known, the one-layer cut through the graphed drafter,
and the data the check trains on."""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import random

import pytest
import torch

from server import spec_eagle as se
from server.engine import NaiveEngine
from server.request import Request, SamplingParams
from server.spec_draft import GraphedDrafter, GreedyDrafter
from tests.test_spec_draft_graph import ROUNDS, _script
from tests.tiny import tiny_runner

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sc = _load("spec_eagle_check")


@pytest.fixture(scope="module")
def runner():
    return tiny_runner()


@pytest.fixture(scope="module")
def seq(runner):
    """One prompt's greedy continuation with its features."""
    ids = list(b"def f(x):\n    return")
    return sc.collect(runner, [ids], 24, 4)[0]


def _lm(runner):
    return runner.model.lm_head


def _embed(runner):
    return runner.model.get_input_embeddings()


# ------------------------------------------------------------ the feature


def test_a_feature_is_what_the_lm_head_reads(runner):
    toks = torch.randint(0, 256, (2, 9))
    with torch.no_grad():
        feats = runner.model.model(input_ids=toks).last_hidden_state
        logits = runner.model(input_ids=toks).logits
    assert torch.allclose(runner.model.lm_head(feats), logits, atol=1e-5)


def test_collect_writes_what_the_naive_engine_writes(runner):
    prompts = [list(b"The quick brown fox"), list(b"aaaa bbbb aaaa"), list(b"x")]
    data = sc.collect(runner, prompts, 20, 2)
    eng = NaiveEngine(tiny_runner())
    for ids, d in zip(prompts, data):
        r = Request(
            0,
            "",
            SamplingParams(max_tokens=20, temperature=0.0, ignore_eos=True),
            prompt_ids=list(ids),
        )
        r.status = "queued"
        eng._process(r)
        assert d["start"] == len(ids)
        assert d["tokens"].tolist() == list(ids) + list(r.output_tokens)
        assert d["feats"].shape == (len(ids) + 20, 64)
        # a label is the LM head's argmax on the feature of its position
        want = runner.model.lm_head(d["feats"]).argmax(-1)
        assert d["labels"].tolist() == want.tolist()
    assert sc.tf_agreement(data) == 1.0


def test_tf_agreement_counts_generated_positions_only():
    d = {
        "tokens": torch.tensor([1, 2, 3, 4, 5]),
        "labels": torch.tensor([9, 3, 4, 0, 9]),
        "start": 2,
    }
    # generated tokens 3, 4, 5 against labels at positions 1, 2, 3
    assert sc.tf_agreement([d]) == pytest.approx(2 / 3)


# ------------------------------------------------------------ the head


def test_the_head_is_one_layer_of_the_targets_shape(runner):
    cfg = runner.model.config
    head = se.EagleHead(cfg)
    assert len(head.body.layers) == 1
    assert head.body.embed_tokens is None
    assert head.fuse.in_features == 2 * cfg.hidden_size
    layer = sum(p.numel() for p in runner.model.model.layers[0].parameters())
    norm = sum(p.numel() for p in runner.model.model.norm.parameters())
    fuse = 2 * cfg.hidden_size * cfg.hidden_size + cfg.hidden_size
    assert sum(p.numel() for p in head.parameters()) == layer + norm + fuse
    assert cfg.num_hidden_layers == 2  # the target's config is not changed


def test_init_from_copies_the_norm_and_on_request_the_last_layer(runner):
    hf = runner.model
    with torch.no_grad():
        hf.model.norm.weight.mul_(1.5)
    head = se.EagleHead(hf.config).init_from(hf)
    assert torch.equal(head.body.norm.weight, hf.model.norm.weight)
    a = head.body.layers[0].mlp.gate_proj.weight
    assert not torch.equal(a, hf.model.layers[-1].mlp.gate_proj.weight)
    head.init_from(hf, last_layer=True)
    assert torch.equal(a, hf.model.layers[-1].mlp.gate_proj.weight)
    with torch.no_grad():
        hf.model.norm.weight.div_(1.5)


def test_the_head_is_causal(runner):
    torch.manual_seed(0)
    head = se.EagleHead(runner.model.config).eval()
    f, e = torch.randn(1, 7, 64), torch.randn(1, 7, 64)
    with torch.no_grad():
        full = head(f, e)
        short = head(f[:, :4], e[:, :4])
    assert torch.allclose(full[:, :4], short, atol=1e-5)


def test_head_inputs_pair_a_feature_with_the_token_after_it(runner, seq):
    f, t = seq["feats"][None], seq["tokens"][None]
    fi, ei, fo = se.head_inputs(f, t, _embed(runner))
    assert torch.equal(fi, f[:, :-1]) and torch.equal(fo, f[:, 1:])
    assert torch.equal(ei, _embed(runner)(t[:, 1:]))


def test_the_loss_of_a_perfect_prediction(runner, seq):
    f = seq["feats"][None]
    mask = torch.ones(f.shape[:2], dtype=torch.bool)
    loss, st = se.eagle_loss(f, f, _lm(runner), mask)
    assert st["reg"] == 0.0 and st["top1"] == 1.0
    assert st["positions"] == f.shape[1]
    assert float(loss) == pytest.approx(0.1 * st["ce"])


def test_the_loss_reads_given_labels_and_skips_masked_positions(runner, seq):
    f = seq["feats"][None]
    pred = f + 0.3 * torch.randn_like(f)
    mask = torch.ones(f.shape[:2], dtype=torch.bool)
    a, sa = se.eagle_loss(pred, f, _lm(runner), mask)
    b, sb = se.eagle_loss(pred, f, _lm(runner), mask, labels=seq["labels"][None])
    assert float(a) == pytest.approx(float(b)) and sa == sb
    # chunked the same, with the labels given or not
    g, sg = se.eagle_loss(
        pred, f, _lm(runner), mask, labels=seq["labels"][None], chunk=5
    )
    assert float(g) == pytest.approx(float(a), rel=1e-5) and sg["top1"] == sa["top1"]
    c, _ = se.eagle_loss(pred, f, _lm(runner), mask, chunk=5)
    assert float(c) == pytest.approx(float(a), rel=1e-5)
    # a masked position changes nothing, whatever it holds
    mask[0, -3:] = False
    d, sd = se.eagle_loss(pred, f, _lm(runner), mask)
    pred2 = pred.clone()
    pred2[0, -3:] = 1e3
    e, se_ = se.eagle_loss(pred2, f, _lm(runner), mask)
    assert float(d) == pytest.approx(float(e)) and sd["positions"] == f.shape[1] - 3
    assert sd == se_
    # wrong labels cost more
    wrong = (seq["labels"][None] + 1) % 256
    w, sw = se.eagle_loss(f, f, _lm(runner), mask, labels=wrong)
    assert sw["top1"] == 0.0 and float(w) > 0


# ------------------------------------------------------------ the replay


def _oracle(seq, good: int | None = None):
    """A head whose output is the true next feature scaled by 1.001: the
    same argmax (the LM head has no bias), and a feature it wrote can be
    told from a true one. With `good`, a round's drafts after the first
    `good` are wrong: an output that would read `good` or more of the
    head's own features is negated."""
    true = seq["feats"]

    def head(fs, es):
        n = fs.shape[1]
        out = 1.001 * true[None, 1 : n + 1]
        if good is not None:
            drafted = int((fs[0] != true[:n]).any(-1).sum())
            if drafted >= good:
                out[0, -1] = -true[n]
        return out

    return head


def _token_checking_oracle(runner, seq):
    """The oracle, but right at a position only if it and every position
    before it (the head is causal) were fed the embedding of the token that
    follows them: anything else gets the negated feature."""
    true, toks = seq["feats"], seq["tokens"]
    emb = runner.model.get_input_embeddings()

    def head(fs, es):
        n = fs.shape[1]
        out = 1.001 * true[None, 1 : n + 1]
        right = (es[0] == emb(toks[1 : n + 1])).all(-1).long().cumprod(0).bool()
        return torch.where(right[None, :, None], out, -out)

    return head


def _greedy_seq(runner, seq):
    """The continuation is the LM head's argmax on each feature here (the
    tiny model runs float32), which the oracle needs."""
    s = seq["start"]
    assert seq["labels"][s - 1 : -1].tolist() == seq["tokens"][s:].tolist()


def test_replay_with_a_perfect_head_commits_k_plus_one_a_round(runner, seq):
    _greedy_seq(runner, seq)
    ks = (1, 2, 4, 6)
    got = se.replay(
        _oracle(seq),
        _lm(runner),
        _embed(runner),
        seq["feats"],
        seq["tokens"],
        seq["start"],
        ks,
    )
    n = seq["tokens"].shape[0] - 1 - seq["start"]  # tokens after the first
    assert n == 23
    for k in ks:
        r = got[k]
        assert r["tokens"] == n
        assert r["rounds"] == math.ceil(n / (k + 1))
        # every position tried was accepted
        assert all(h == t for h, t in r["accept_at"])
        assert r["accept_at"][0][1] == r["rounds"]


def test_replay_feeds_each_position_the_token_after_it(runner, seq):
    """Teacher-forced and drafted positions alike: a head that checks its
    token inputs is still perfect."""
    _greedy_seq(runner, seq)
    lm, s0 = _lm(runner), seq["start"]
    # a wrong token input must cost a round its draft, or this proves nothing
    assert (lm(-seq["feats"][s0:]).argmax(-1) != seq["labels"][s0:]).all()
    got = se.replay(
        _token_checking_oracle(runner, seq),
        lm,
        _embed(runner),
        seq["feats"],
        seq["tokens"],
        s0,
        (1, 3, 6),
    )
    for k in (1, 3, 6):
        assert got[k]["tokens"] == 23 and got[k]["rounds"] == math.ceil(23 / (k + 1))


def test_replay_with_a_head_that_is_never_right(runner, seq):
    def head(fs, es):
        return -seq["feats"][None, 1 : fs.shape[1] + 1]

    # the negated feature's argmax is not the token (checked, not assumed)
    lm = _lm(runner)
    s = seq["start"]
    assert (lm(-seq["feats"][s:-1]).argmax(-1) != seq["tokens"][s + 1 :]).all()
    got = se.replay(head, lm, _embed(runner), seq["feats"], seq["tokens"], s, (3,))[3]
    assert got["rounds"] == got["tokens"] == 23
    assert got["accept_at"] == [[0, 23], [0, 0], [0, 0]]


def test_replay_counts_a_head_right_for_its_first_two_drafts(runner, seq):
    _greedy_seq(runner, seq)
    lm = _lm(runner)
    s = seq["start"]
    # the wrong feature must give a wrong token wherever a third draft lands
    assert (lm(-seq["feats"][s:]).argmax(-1) != seq["labels"][s:]).all()
    got = se.replay(
        _oracle(seq, good=2),
        lm,
        _embed(runner),
        seq["feats"],
        seq["tokens"],
        s,
        (1, 2, 4),
    )
    n = 23
    assert got[1]["rounds"] == math.ceil(n / 2) and got[1]["tokens"] == n
    for k in (2, 4):
        r = got[k]
        # two accepted and the target's own: three a round
        assert r["tokens"] == n and r["rounds"] == math.ceil(n / 3)
    # at k = 4 the third draft is tried and refused in every full round
    a = got[4]["accept_at"]
    assert a[2][0] == 0 and a[2][1] >= got[4]["rounds"] - 1 and a[3] == [0, 0]
    assert a[0][0] == a[0][1] == got[4]["rounds"]


def test_replay_stops_at_the_end_of_the_sequence(runner, seq):
    _greedy_seq(runner, seq)
    T = seq["tokens"].shape[0]
    tf = 1.001 * seq["feats"][1:]  # the oracle's teacher-forced prediction
    args = (_oracle(seq), _lm(runner), _embed(runner), seq["feats"], seq["tokens"], tf)
    assert se.leading_matches(*args, T - 2, 6) == 1  # one position left
    assert se.leading_matches(*args, T - 4, 6) == 3
    assert se.leading_matches(*args, T - 4, 2) == 2


def test_replay_of_a_trained_head_matches_a_slow_replay(runner, seq):
    """The memoised replay against a direct one, on a real (random) head."""
    torch.manual_seed(3)
    head = se.EagleHead(runner.model.config).init_from(runner.model).eval()
    lm, emb = _lm(runner), _embed(runner)
    f, t, s = seq["feats"], seq["tokens"], seq["start"]

    # make the head right now and then: nudge its output towards the truth
    def mixed(fs, es):
        n = fs.shape[1]
        out = head(fs, es)
        keep = (torch.arange(n) % 3 != 0)[None, :, None]
        return torch.where(keep, f[None, 1 : n + 1], out)

    got = se.replay(mixed, lm, emb, f, t, s, (2, 5))
    for k in (2, 5):
        p, rounds, total = s, 0, 0
        T = t.shape[0]
        while p < T - 1:
            # draft k tokens with no memo and no teacher-forced shortcut
            fs, xs, acc = f[:p], t[1 : p + 1], 0
            for j in range(k):
                if p + 1 + j >= T:
                    break
                pred = mixed(fs[None], emb(xs[None]))[0, -1:]
                g = lm(pred).argmax(-1)
                if int(g) != int(t[p + 1 + j]):
                    break
                acc += 1
                fs, xs = torch.cat([fs, pred]), torch.cat([xs, g])
            rounds += 1
            total += min(acc + 1, T - 1 - p)
            p += acc + 1
        assert (got[k]["rounds"], got[k]["tokens"]) == (rounds, total)
        assert 23 / (k + 1) <= rounds < 23


# ------------------------------------------------------------ the one-layer cut


def test_the_one_layer_cut_runs_through_the_graphed_drafter():
    ids = list(b"hello, world")
    cut = se.one_layer(tiny_runner(seed=1))
    assert len(cut.model.model.layers) == 1
    assert cut.model.config.num_hidden_layers == 1
    want = _script(GreedyDrafter(se.one_layer(tiny_runner(seed=1))), ids, ROUNDS)
    assert _script(GraphedDrafter(cut, max_ctx=256), ids, ROUNDS) == want
    # and it is not the two-layer model's output
    assert want != _script(GreedyDrafter(tiny_runner(seed=1)), ids, ROUNDS)


# ------------------------------------------------------------ the check's data


def test_source_prompts_by_dataset():
    code = [
        {"instruction": " Sort a list. ", "input": "", "output": "x"},
        {"instruction": "Fix it.", "input": "a = 1", "output": "x"},
        {"instruction": "Say hi.", "input": "< noinput >", "output": "x"},
        {"instruction": "  ", "input": "", "output": "x"},
    ]
    assert sc.source_prompts("code", code) == [
        "Sort a list.",
        "Fix it.\n\na = 1",
        "Say hi.",
    ]
    sql = [
        {"question": "How many? ", "context": "CREATE TABLE t (a INT)", "answer": "x"}
    ]
    assert sc.source_prompts("sql", sql) == [
        "Write a SQL query that answers this question: How many?"
        "\nTables: CREATE TABLE t (a INT)"
    ]
    prose = [
        {"instruction": "Why is the sea salty?", "context": "", "response": "x"},
        {"instruction": "When?", "context": "A passage.", "response": "x"},
    ]
    assert sc.source_prompts("prose", prose) == ["Why is the sea salty?"]


def test_read_rows_reads_json_and_jsonl(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([{"x": 1}, {"x": 2}]))
    (tmp_path / "b.jsonl").write_text('{"x": 1}\n\n{"x": 3}\n')
    assert sc.read_rows(tmp_path / "a.json") == [{"x": 1}, {"x": 2}]
    assert sc.read_rows(tmp_path / "b.jsonl") == [{"x": 1}, {"x": 3}]


def test_the_sources_are_pinned_to_full_revisions():
    assert [g for g, *_ in sc.SOURCES] == ["code", "sql", "prose"]
    for _, repo, rev, name in sc.SOURCES:
        assert len(rev) == 40 and set(rev) <= set("0123456789abcdef")
        assert "/" in repo and name.endswith((".json", ".jsonl"))


def test_near_is_half_of_a_scored_prompts_long_words():
    scored = [sc.words("Write a Python function that returns the Fibonacci number")]
    assert scored[0] == {
        "write",
        "python",
        "function",
        "returns",
        "fibonacci",
        "number",
    }
    assert sc.near("write a function returning a fibonacci NUMBER", scored)  # 4 of 6
    assert sc.near("Python function: number", scored)  # 3 of 6, half
    assert not sc.near("write a python script", scored)  # 2 of 6
    assert not sc.near("anything", [frozenset()])


def test_pick_is_seeded_disjoint_and_filtered():
    from bench.spec_draft_study import PROMPTS

    scored = [p for ps in PROMPTS.values() for p in ps]
    rng = random.Random(0)
    pool = [f"task {i} " + "z" * rng.randint(1, 30) for i in range(200)]
    pool += pool[:20]  # repeats
    pool += scored  # the scored prompts themselves
    pool += ["Write a Python class for a stack with push and pop methods."]
    tr, he = sc.pick(pool, 50, 10, 0, scored, len, 28)
    assert len(tr) == 50 and len(he) == 10
    assert len(set(tr) | set(he)) == 60
    assert all(len(p) <= 28 for p in tr + he)
    assert not any(sc.near(p, [sc.words(s) for s in scored]) for p in tr + he)
    assert (tr, he) == sc.pick(pool, 50, 10, 0, scored, len, 28)
    assert tr != sc.pick(pool, 50, 10, 1, scored, len, 28)[0]
    # with room for every prompt, only the near ones and the repeats go
    tr, he = sc.pick(pool, 500, 0, 0, scored, len, 10_000)
    assert len(tr) == 200 and set(tr) == set(pool[:200]) and he == []
    # a prompt of exactly max_len tokens is kept, one over is not
    edge = ["a" * 28, "b" * 29]
    assert sc.pick(edge, 2, 0, 0, scored, len, 28) == (["a" * 28], [])
    # a pool that runs out gives what there is, training first
    tr, he = sc.pick(pool[:30], 50, 10, 0, scored, len, 1000)
    assert len(tr) == 30 and he == []


def test_no_scored_prompt_survives_its_own_filter():
    from bench.spec_draft_study import PROMPTS

    scored = [p for ps in PROMPTS.values() for p in ps]
    sw = [sc.words(s) for s in scored]
    assert all(sc.near(p, sw) for p in scored)
    assert all(sw)  # each has a word of five letters or more to match on


def test_batches_cover_every_sequence_once(runner):
    data = sc.collect(runner, [list(b"ab" * n) for n in range(1, 12)], 6, 4)
    seen = 0
    for feats, tokens, labels, mask in sc.batches(data, 60, random.Random(0)):
        assert feats.shape[:2] == tokens.shape == labels.shape == mask.shape
        for r in range(tokens.shape[0]):
            n = int(mask[r].sum())
            assert mask[r, :n].all() and not mask[r, n:].any()
            match = [d for d in data if d["tokens"].tolist() == tokens[r, :n].tolist()]
            assert len(match) == 1
            assert torch.equal(feats[r, :n], match[0]["feats"])
            seen += 1
        # a batch closes at the first sequence that reaches the size
        assert int(mask.sum()) - int(mask[-1].sum()) < 60
    assert seen == len(data)


# ------------------------------------------------------------ the check, end to end


def _args(out, *extra):
    return sc.parse_args(
        [
            "--out", str(out), "--train-code", "24", "--train-sql", "12",
            "--train-prose", "12", "--held", "3", "--max-tokens", "12",
            "--gen-batch", "8", "--batch-tokens", "400", "--lr", "3e-3",
            "--warmup", "5", "--log-every", "20", *extra,
        ]
    )  # fmt: skip


def _sources():
    rng = random.Random(1)
    w = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"]

    def mk(n):
        return [" ".join(rng.choice(w) for _ in range(5)) + f" {i}" for i in range(n)]

    return {"code": mk(40), "sql": mk(40), "prose": mk(40)}


SCORED = {"code": ["Write something small", "second prompt"], "prose": ["a story"]}


def test_the_check_runs_end_to_end_and_the_loss_falls(tmp_path):
    a = _args(tmp_path, "--max-steps", "80", "--save-head", str(tmp_path / "h.pt"))
    res = sc.run(tiny_runner(), _sources(), SCORED, a)
    on_disk = json.loads((tmp_path / "result.json").read_text())
    assert on_disk["replay"] == json.loads(json.dumps(res["replay"]))
    d = res["data"]
    assert d["picked"]["code"] == {"available": 40, "train": 24, "held": 3}
    assert d["train_sequences"] == 48 and d["train_generated"] == 48 * 12
    assert d["held_sequences"] == {
        "held_code": 3, "held_sql": 3, "held_prose": 3,
        "scored_code": 2, "scored_prose": 1,
    }  # fmt: skip
    assert d["teacher_forced_agreement"] == 1.0
    assert json.loads((tmp_path / "data.json").read_text()) == d
    t = res["train"]
    assert t["steps"] == 80 and t["log"][0]["step"] == 1
    assert t["log"][-1]["loss"] < 0.8 * t["log"][0]["loss"]
    assert t["log"][-1]["top1"] > t["log"][0]["top1"]
    assert res["ks"] == [2, 3, 4, 5, 6]
    for g in d["held_sequences"]:
        for k in ("2", "3", "4", "5", "6"):
            r = res["replay"][g][k]
            n = d["held_sequences"][g] * 11  # tokens after each first
            assert r["tokens"] == n and n / (int(k) + 1) <= r["rounds"] <= n
            assert r["tokens_per_round"] == r["tokens"] / r["rounds"]
            assert len(r["accept_at"]) == int(k)
            assert r["accept_at"][0][1] == r["rounds"]
    saved = torch.load(tmp_path / "h.pt")
    assert saved["fuse.weight"].dtype == torch.float16
    assert res["head_params"] == sum(v.numel() for v in saved.values())


def test_training_by_the_clock_writes_the_curve(tmp_path):
    a = _args(tmp_path, "--train-seconds", "1.5", "--eval-every", "0.4")
    res = sc.run(tiny_runner(), _sources(), SCORED, a)
    curve = res["train"]["curve"]
    assert len(curve) >= 2 and res["train"]["k"] == 4
    assert [c["step"] for c in curve] == sorted(c["step"] for c in curve)
    assert set(curve[0]["tokens_per_round"]) == set(res["replay"])
    on_disk = json.loads((tmp_path / "curve.json").read_text())
    assert on_disk["curve"] == curve
    assert res["train"]["seconds"] < 10


def test_the_same_seed_gives_the_same_replay(tmp_path):
    a = _args(tmp_path / "a", "--max-steps", "30")
    b = _args(tmp_path / "b", "--max-steps", "30")
    ra = sc.run(tiny_runner(), _sources(), SCORED, a)["replay"]
    rb = sc.run(tiny_runner(), _sources(), SCORED, b)["replay"]
    assert ra == rb


def test_costs_need_cuda(tmp_path, monkeypatch):
    from server import model

    tiny = tiny_runner()
    monkeypatch.setattr(model, "ModelRunner", lambda *a, **k: tiny)
    with pytest.raises(SystemExit, match="needs CUDA"):
        sc.main(["--out", str(tmp_path), "--part", "costs"])
