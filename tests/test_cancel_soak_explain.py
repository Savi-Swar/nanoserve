"""bench/cancel_soak_explain.py: a completion is explained only when every
token is within the threshold of the eager top logit at its step."""

from __future__ import annotations

import json

import pytest
import torch

from bench import cancel_soak as cs
from bench import cancel_soak_explain as ce
from tests.tiny import tiny_runner

N = 8


@pytest.fixture(scope="module")
def runner():
    return tiny_runner()


def greedy(runner, prompt: str, n: int = N, pick=None) -> tuple[list[int], str]:
    """Eager greedy; `pick(step, logits)` may choose another token."""
    lg, cache, cur = runner.prefill(runner.encode(prompt))
    out = []
    for step in range(n):
        tok = int(lg[0].argmax()) if pick is None else pick(step, lg[0])
        out.append(tok)
        lg, cache, cur = runner.decode(tok, cache, cur)
    return out, runner.decode_text(out)


class Tied(ce.Explainer):
    """The runner-up of step `at` is moved to `gap` ulps below the top."""

    def __init__(self, runner, at: int, gap: float, ulps: float = ce.ULPS):
        super().__init__(runner, ulps)
        self.at, self.gap = at, gap

    def adjust(self, step: int, lg: torch.Tensor) -> torch.Tensor:
        if step != self.at:
            return lg
        lg = lg.clone().float()
        top, second = (int(t) for t in lg.topk(2).indices)
        lg[second] = lg[top] - self.gap * ce.ulp(float(lg[top]), torch.float32)
        return lg

    def logits(self, ids, out):
        return self.adjust(len(out), super().logits(ids, out))


def second(ex: Tied):
    def pick(step, lg):
        lg = ex.adjust(step, lg.float())
        return int(lg.topk(2).indices[1 if step == ex.at else 0])

    return pick


def test_ulp_is_the_spacing_of_the_dtype():
    assert ce.ulp(1.0, torch.float16) == 2.0**-10
    assert ce.ulp(12.5, torch.float16) == 2.0**-7  # [8, 16): 2**3 * 2**-10
    assert ce.ulp(-12.5, torch.float32) == 2.0**-20
    for dt in (torch.float16, torch.float32):
        x = torch.tensor(12.5, dtype=dt)
        nxt = torch.nextafter(x, torch.tensor(100.0, dtype=dt))
        assert float(nxt - x) == ce.ulp(12.5, dt)
    from bench.gprefill_diag import SMALL_MARGIN_ULPS, ulp16

    assert ce.ULPS == SMALL_MARGIN_ULPS
    assert all(ce.ulp(v) == ulp16(v) for v in (0.3, 1.0, 7.9, 8.0, 31.0))


def test_the_greedy_completion_is_explained_with_no_tie(runner):
    for prompt in cs.prompts(4, 0):
        toks, text = greedy(runner, prompt)
        e = ce.Explainer(runner).explain(prompt, text, N)
        assert e["explained"] and e["tokens"] == toks
        assert e["ties"] == [] and e["took_other"] == 0


def test_a_completion_off_the_greedy_path_is_not_explained(runner):
    prompt = cs.prompts(1, 0)[0]
    toks, text = greedy(runner, prompt)
    for at in (0, 3, N - 1):
        # the runner-up at one step, greedy after it: what a wrong KV read looks like
        other, wrong = greedy(
            runner,
            prompt,
            pick=lambda s, lg, at=at: int(lg.topk(2).indices[int(s == at)]),
        )
        assert other[:at] == toks[:at] and other[at] != toks[at]
        e = ce.Explainer(runner).explain(prompt, wrong, N)
        assert not e["explained"]
        # the walk follows the text, so it cannot stop before the step; the byte
        # tokenizer decodes every invalid byte to one character, so it can pass it
        assert e["stuck_step"] >= at
    assert not ce.Explainer(runner).explain(prompt, text + "x", N)["explained"]
    assert not ce.Explainer(runner).explain(prompt, text[:-1], N)["explained"]


@pytest.mark.parametrize("at", [0, 4, N - 1])
def test_the_other_token_of_a_near_tie_is_explained_and_named(runner, at):
    prompt = cs.prompts(3, 1)[2]
    ex = Tied(runner, at, gap=2.0)
    toks, text = greedy(runner, prompt, pick=second(ex))
    assert text != greedy(runner, prompt)[1]
    e = ex.explain(prompt, text, N)
    assert e["explained"] and e["tokens"] == toks and e["took_other"] == 1
    (tie,) = e["ties"]
    assert tie["step"] == at and tie["rank"] == 1 and tie["near"] == 2
    assert tie["gap_ulps"] == pytest.approx(2.0, abs=0.51)  # fp32 rounding of the move
    # the top token of the same tie is explained too, and recorded as a tie taken at rank 0
    top = ex.explain(
        prompt,
        greedy(
            runner, prompt, pick=lambda s, lg: int(ex.adjust(s, lg.float()).argmax())
        )[1],
        N,
    )
    assert top["explained"] and top["took_other"] == 0 and top["ties"][0]["rank"] == 0


def test_the_threshold_is_eight_ulps_inclusive(runner):
    prompt = cs.prompts(3, 1)[1]
    for gap, ok in ((7.0, True), (8.0, True), (9.0, False), (40.0, False)):
        ex = Tied(runner, 2, gap)
        _, text = greedy(runner, prompt, pick=second(ex))
        assert ex.explain(prompt, text, N)["explained"] is ok, gap
    ex = Tied(runner, 2, 2.0, ulps=1.0)
    _, text = greedy(runner, prompt, pick=second(ex))
    assert not ex.explain(prompt, text, N)["explained"]


def test_the_cached_walk_gives_the_logits_of_a_fresh_one(runner):
    ids = runner.encode(cs.prompts(1, 2)[0])
    toks, _ = greedy(runner, cs.prompts(1, 2)[0])
    ex = ce.Explainer(runner)
    walked = [ex.logits(ids, tuple(toks[:k])) for k in range(N)]
    for k in (5, 0, 3):
        fresh = ce.Explainer(runner).logits(ids, tuple(toks[:k]))
        assert torch.equal(fresh, walked[k])
        assert torch.equal(
            ex.logits(ids, tuple(toks[:k])), walked[k]
        )  # after a jump back


def test_run_counts_requests_by_verdict(runner, tmp_path, monkeypatch):
    cfg = {"prompts": 3, "seed": 0, "full_tokens": N}
    ps = cs.prompts(3, 0)
    ref = [greedy(runner, p)[1] for p in ps]
    _, wrong = greedy(
        runner, ps[1], pick=lambda s, lg: int(lg.topk(2).indices[int(s == 2)])
    )
    soak = {
        "config": cfg,
        "reference": ref,
        "mismatches": [{"prompt": 1, "got": wrong, "want": ref[1], "count": 7}],
    }
    doc = ce.run(soak, runner)
    assert doc["summary"] == {
        "references": 3,
        "references_unexplained": [],
        "references_off_greedy": 0,
        "mismatched_texts": 1,
        "mismatched_requests": 7,
        "near_tie_requests": 0,
        "unexplained_requests": 7,
        "unexplained_texts": 1,
    }
    assert doc["threshold_ulps"] == 8 and doc["dtype"] == "float32"
    # a reference that is itself off the greedy path fails the run
    soak2 = {"config": cfg, "reference": [ref[0], wrong, ref[2]], "mismatches": []}
    assert ce.run(soak2, runner)["summary"]["references_unexplained"] == [1]

    import server.model

    monkeypatch.setattr(server.model, "ModelRunner", lambda name, device=None: runner)
    f = tmp_path / "soak.json"
    for body, rc in ((soak, 1), (soak2, 1), ({**soak, "mismatches": []}, 0)):
        f.write_text(json.dumps(body))
        out = tmp_path / "explain.json"
        assert ce.main(["--soak", str(f), "--model", "tiny", "--out", str(out)]) == rc
        assert json.loads(out.read_text())["summary"]["references"] == 3


def test_the_first_difference_names_the_step_and_both_gaps(runner):
    prompt = cs.prompts(3, 1)[2]
    ex = Tied(runner, 4, gap=2.0)
    got = ex.explain(prompt, greedy(runner, prompt, pick=second(ex))[1], N)
    ref = ex.explain(prompt, greedy(runner, prompt)[1], N)
    d = ce.first_difference(got, ref)
    assert d["step"] == 4 and d["reference_ulps"] == 0
    assert d["got_ulps"] == pytest.approx(2.0, abs=0.51)
    assert ce.first_difference(ref, ref) is None
    assert ce.first_difference({"explained": False}, ref) is None
