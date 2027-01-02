"""The RL loop's pure parts against hand-computed values: the GSM8K answer
checker and rewards (rl/tasks.py), and GRPO's advantages, log-probs and
loss (rl/grpo.py)."""

from __future__ import annotations

import math

import pytest
import torch

from rl import grpo, tasks

# --- the answer checker ---------------------------------------------------


@pytest.mark.parametrize(
    "solution,ref",
    [
        ("She has 3 + 4 = <<3+4=7>>7 apples.\n#### 7", "7"),
        ("... #### 1,250", "1250"),
        ("#### -3", "-3"),
        ("#### 5.50", "5.50"),
        ("#### 12.0", "12"),
    ],
)
def test_gsm8k_reference(solution, ref):
    assert tasks.gsm8k_reference(solution) == ref


def test_a_solution_without_the_marker_is_refused():
    with pytest.raises(ValueError):
        tasks.gsm8k_reference("the answer is 7")


@pytest.mark.parametrize(
    "completion,answer,boxed",
    [
        ("so the total is \\boxed{42}.", "42", True),
        ("first \\boxed{3} then \\boxed{1,000}", "1000", True),
        ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}", True),
        ("\\boxed{$18.00}", "18", True),
        ("He pays 5 then 7, total 12.", "12", False),
        ("total: -4.5 dollars", "-4.5", False),
        ("no number here", None, False),
        ("unclosed \\boxed{12 and 9", "9", False),
    ],
)
def test_extract(completion, answer, boxed):
    assert tasks.extract(completion) == (answer, boxed)


def test_the_template_ends_where_the_model_starts():
    p = tasks.Problem("What is 2+2?", "4")
    assert p.prompt == (
        "Question: What is 2+2?\n"
        "Answer: Let's think step by step and put the final answer in \\boxed{}.\n"
    )


# --- rewards ----------------------------------------------------------------

P = tasks.Problem("q", "12")


@pytest.mark.parametrize(
    "completion,exact,fmt",
    [
        ("\\boxed{12}", 1.0, 1.0),
        ("\\boxed{13}", 0.0, 0.1),
        ("12", 1.0, 1.0),  # the last number counts without a box
        ("13", 0.0, 0.0),
        ("", 0.0, 0.0),
    ],
)
def test_exact_and_format_rewards(completion, exact, fmt):
    assert tasks.exact_reward(completion, P) == exact
    assert tasks.format_reward(completion, P) == fmt


@pytest.mark.parametrize(
    "n,expected",
    [(100, 1.0), (400, 1.0), (456, 0.75), (512, 0.5), (900, 0.5)],
)
def test_the_length_penalty_is_linear_past_free_and_capped(n, expected):
    assert tasks.length_reward("\\boxed{12}", P, n) == pytest.approx(expected)


# --- advantages -------------------------------------------------------------


def test_dr_grpo_advantage_is_reward_minus_the_group_mean():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    adv = grpo.group_advantages(r, 4)
    assert adv.tolist() == pytest.approx([0.75, -0.25, -0.25, -0.25, 0, 0, 0, 0])


def test_grpo_divides_by_the_group_std():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])
    # torch's std is the sample std (n - 1)
    sd = math.sqrt((0.75**2 + 3 * 0.25**2) / 3)
    adv = grpo.group_advantages(r, 4, std_norm=True)
    assert adv.tolist() == pytest.approx(
        [0.75 / sd, -0.25 / sd, -0.25 / sd, -0.25 / sd], rel=1e-4
    )
    # an all-equal group has zero advantage either way, not a division by 0
    assert grpo.group_advantages(torch.ones(4), 4, std_norm=True).tolist() == [
        0,
        0,
        0,
        0,
    ]


def test_rewards_that_do_not_split_into_groups_are_refused():
    with pytest.raises(ValueError):
        grpo.group_advantages(torch.ones(6), 4)


# --- log-probs ----------------------------------------------------------------


def test_token_logprobs_match_log_softmax_in_any_chunking():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 11)
    tgt = torch.randint(0, 11, (3, 5))
    want = torch.log_softmax(logits, -1).gather(-1, tgt[..., None])[..., 0]
    for chunk in (1, 4, 15, 1000):
        assert torch.allclose(
            grpo.token_logprobs(logits, tgt, chunk=chunk), want, atol=1e-6
        )
    # fp16 logits are upcast before the softmax
    half = grpo.token_logprobs(logits.half(), tgt)
    assert half.dtype == torch.float32 and torch.allclose(half, want, atol=2e-3)


def test_the_completion_mask_covers_completion_tokens_only():
    # row 0: prompt of 2, completion of 3; row 1: prompt of 3, completion of 1, padded
    am = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    m = grpo.completion_mask(am, torch.tensor([2, 3]))
    # position t predicts token t+1
    assert m.tolist() == [[0, 1, 1, 1], [0, 0, 1, 0]]


def test_sequence_logprobs_score_each_token_given_its_prefix():
    from tests.tiny import tiny_runner

    model = tiny_runner().model
    ids = torch.tensor([[5, 6, 7, 8]])
    am = torch.ones_like(ids)
    got = grpo.sequence_logprobs(model, ids, am)
    with torch.no_grad():
        for t in range(3):
            logits = model(input_ids=ids[:, : t + 1]).logits[0, -1]
            want = torch.log_softmax(logits.float(), -1)[ids[0, t + 1]]
            assert float(got[0, t]) == pytest.approx(float(want), abs=1e-5)


@pytest.mark.parametrize("chunk", [1, 4, 256])
@pytest.mark.parametrize("n_prompt", [[2, 9], [6, 7], [10, 10]])
def test_completion_logprobs_equal_sequence_logprobs_under_the_mask(chunk, n_prompt):
    """Values and every parameter's gradient, for completions of different
    lengths and for two empty ones ([10, 10]), whose gradients are zero."""
    from tests.tiny import tiny_runner

    # fp64: in fp32 the chunks' sums round differently, by 1e-6 of a gradient
    model = tiny_runner().model.double()
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (2, 10))
    am = torch.ones_like(ids)
    mask = grpo.completion_mask(am, torch.tensor(n_prompt))
    w = torch.randn(mask.shape)
    want = grpo.sequence_logprobs(model, ids, am) * mask
    got = grpo.completion_logprobs(model, ids, am, mask, chunk=chunk)
    assert got.dtype == torch.float32 and torch.allclose(got, want, atol=1e-5)
    assert (got[mask == 0] == 0).all()
    params = list(model.parameters())
    a = torch.autograd.grad((want * w).sum(), params)
    b = torch.autograd.grad((got * w).sum(), params)
    assert all(torch.allclose(x, y, atol=1e-9, rtol=1e-9) for x, y in zip(a, b))
    assert any(x.abs().max() > 0 for x in b) is (n_prompt != [10, 10])


# --- the loss -----------------------------------------------------------------


def test_at_ratio_one_the_loss_is_minus_advantage_times_tokens_over_norm():
    logp = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[1.0, 1, 0], [1, 1, 1]])
    adv = torch.tensor([1.0, -0.5])
    loss, st = grpo.policy_loss(logp, logp.detach(), adv, mask, norm=10.0)
    # -(1*2 + (-0.5)*3) / 10
    assert float(loss) == pytest.approx(-0.05)
    assert st.tokens == 5 and st.clip_frac == 0 and st.ratio_mean == pytest.approx(1)
    # the gradient of each token is -A / norm: pushes up positive advantages
    loss.backward()
    want = torch.tensor([[-0.1, -0.1, 0], [0.05, 0.05, 0.05]])
    assert torch.allclose(logp.grad, want)


def test_without_a_norm_each_row_is_averaged_over_its_own_tokens():
    logp = torch.zeros(2, 3)
    mask = torch.tensor([[1.0, 1, 0], [1, 1, 1]])
    adv = torch.tensor([1.0, -0.5])
    loss, _ = grpo.policy_loss(logp, logp, adv, mask, norm=None)
    assert float(loss) == pytest.approx((-1 + 0.5) / 2)


def test_the_ratio_is_clipped_on_the_side_the_advantage_pushes():
    old = torch.zeros(1, 2)
    mask = torch.ones(1, 2)
    # ratio e^0.5 = 1.65 on token 0, e^-0.5 = 0.61 on token 1
    logp = torch.tensor([[0.5, -0.5]], requires_grad=True)
    loss, st = grpo.policy_loss(
        logp, old, torch.tensor([1.0]), mask, clip=0.2, norm=2.0
    )
    # A > 0: min(1.65, 1.2) = 1.2 (clipped, no gradient); min(0.61, 0.8) = 0.61
    assert float(loss) == pytest.approx(-(1.2 + math.exp(-0.5)) / 2)
    assert st.clip_frac == 1.0
    loss.backward()
    assert logp.grad[0, 0] == 0 and logp.grad[0, 1] == pytest.approx(
        -math.exp(-0.5) / 2
    )


def test_k3_kl_is_zero_at_the_reference_and_positive_elsewhere():
    a = torch.tensor([0.0, -1.0, -2.0])
    assert grpo.kl_k3(a, a).tolist() == [0, 0, 0]
    d = torch.tensor([0.3])
    assert float(grpo.kl_k3(torch.zeros(1), d)) == pytest.approx(
        math.exp(0.3) - 0.3 - 1
    )


def test_beta_adds_the_kl_and_needs_the_reference():
    logp = torch.zeros(1, 2)
    mask = torch.ones(1, 2)
    ref = torch.full((1, 2), 0.3)
    base, _ = grpo.policy_loss(logp, logp, torch.zeros(1), mask, norm=2.0)
    with_kl, st = grpo.policy_loss(
        logp, logp, torch.zeros(1), mask, norm=2.0, ref_logp=ref, beta=0.1
    )
    k = math.exp(0.3) - 0.3 - 1
    assert float(with_kl - base) == pytest.approx(0.1 * 2 * k / 2)
    assert st.kl == pytest.approx(k)
    with pytest.raises(ValueError):
        grpo.policy_loss(logp, logp, torch.zeros(1), mask, beta=0.1)


# --- MATH answers --------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,canon",
    [
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"),
        ("\\dfrac{1}{2}", "\\frac{1}{2}"),
        ("\\frac12", "\\frac{1}{2}"),
        ("90^\\circ", "90"),
        ("$1,000$", "1000"),
        ("10\\text{ cm}", "10"),
        ("p - q", "p-q"),
        ("\\text{(C)}", "(C)"),
        ("\\text{east}", "east"),
        ("5.4 \\text{ cents}", "5.4"),
        ("\\frac{270}7\\text{ degrees}", "\\frac{270}{7}"),
    ],
)
def test_math_normalize(raw, canon):
    assert tasks.math_normalize(raw) == canon


def test_math_reward_compares_normalized_boxed_answers():
    p = tasks.Problem("q", tasks.math_normalize("\\left( 3, \\frac{\\pi}{2} \\right)"))
    assert tasks.math_reward("so \\boxed{(3, \\dfrac{\\pi}{2})}", p) == 1.0
    assert tasks.math_reward("so \\boxed{(3, \\pi)}", p) == 0.0
    # string equality, not symbolic: 0.5 is not \frac{1}{2}
    half = tasks.Problem("q", tasks.math_normalize("\\frac{1}{2}"))
    assert tasks.math_reward("\\boxed{0.5}", half) == 0.0


def test_the_simple_template_is_simplerl_zoos():
    from rl import tasks as t

    # byte for byte the prompt in SimpleRL-Zoo's simplelr_abel_level1to4 rows
    assert t.SIMPLE_TEMPLATE.format(question="Q?") == (
        "Question:\nQ?\nAnswer:\nLet's think step by step.\n"
    )
    p = t.Problem("Q?", "1")
    assert p.prompt == t.TEMPLATE.format(question="Q?")  # the default is unchanged
    (q,) = t.with_template([p], "simple")
    assert q.prompt.startswith("Question:\nQ?") and q.answer == "1"
    (b,) = t.with_template([q], "boxed")
    assert b == p
