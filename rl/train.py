"""The GRPO loop: roll out, reward, compute advantages, update, sync.

One process, two devices (DECISIONS.md, D-E-2):
- **Trainer** (`train_device`): the policy in fp32 with AdamW. On CUDA it
  computes forward and backward under fp16 autocast with a gradient scaler
  (T4s have no bf16), with gradient checkpointing.
- **Engine** (`roll_device`): an fp16 copy of the policy inside a
  ModelRunner, driven by the chosen rollout backend. It's refreshed in place
  after every optimizer step by WeightSync.

Each step:
1. Sample `prompts` problems and roll out `group` completions each.
2. Reward each completion with the task's checker.
3. Take group-relative advantages.
4. Run one optimizer step. A group whose rewards are all equal has zero
   advantage everywhere, and with no KL term (beta 0) it contributes no
   gradient, so its rows skip the forward and backward. Skipping changes no
   update: the loss normalizer still counts every row (Dr. GRPO's constant,
   or the row count for per-row means), and the optimizer steps every time,
   with zero gradients where nothing trained, so AdamW's moments and step
   count advance as if every row had trained. With beta > 0 every row trains
   (its KL term has a gradient).
5. Sync the new weights into every engine (AdamW can move the weights on a
   step with zero gradients, through its moments).

Every step's record is appended to a JSONL file as it completes, so a run
killed mid-way keeps every finished step.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field

import torch

from rl import grpo
from rl.sync import WeightSync
from server.request import SamplingParams


@dataclass
class Config:
    prompts: int = 64  # problems per step
    group: int = 8  # completions per problem
    max_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    lr: float = 1e-6
    weight_decay: float = 0.0
    clip: float = 0.2
    beta: float = 0.0  # KL to the reference; 0 keeps no reference (D-A-3)
    std_norm: bool = False  # True: the original GRPO advantage
    dr_norm: bool = True  # constant loss normalizer (Dr. GRPO)
    micro: int = 8  # rows per forward/backward
    max_grad_norm: float = 1.0
    seed: int = 0
    steps: int = 100
    grad_checkpointing: bool = True


@dataclass
class StepRecord:
    step: int
    reward_mean: float
    accuracy: float  # fraction of completions with reward >= 1
    groups_learning: int  # groups with nonzero advantage
    rows_trained: int
    completion_len_mean: float
    rollout_s: float
    train_s: float
    sync_s: float
    step_s: float
    rollout_tokens: int
    generated_tokens: int
    loss: float
    clip_frac: float
    kl: float
    grad_norm: float
    loss_scale: float
    extra: dict = field(default_factory=dict)


def pad_batch(prompts: list[list[int]], completions: list[list[int]], pad: int):
    """Right-padded [B, L] ids and attention mask, prompt then completion, and
    the prompt lengths."""
    seqs = [p + c for p, c in zip(prompts, completions)]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    am = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[i, : len(s)] = 1
    return ids, am, torch.tensor([len(p) for p in prompts])


def _sampler_logp(
    rows: list[list[float]], n_prompt: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """The engine's per-token log-probs laid out like sequence_logprobs:
    [B, L - 1], row i's completion token k at position n_prompt[i] - 1 + k,
    zero elsewhere (completion_mask selects the filled positions)."""
    out = torch.zeros(like.shape, dtype=torch.float32)
    for i, (row, n) in enumerate(zip(rows, n_prompt.tolist())):
        if row:
            out[i, n - 1 : n - 1 + len(row)] = torch.tensor(row, dtype=torch.float32)
    return out.to(like.device)


@dataclass
class _GapSums:
    """Sampler-trainer gap over the completion tokens the update trains:
    d = trainer log-prob - engine log-prob per token, the importance ratio
    exp(d) a step would apply against the engine's own log-probs, and KL(engine
    || trainer) by DeepSeekMath's k3 estimator (grpo.kl_k3, unbiased under the
    engine's samples). Measured, not corrected (DECISIONS.md, D-A-2)."""

    tokens: float = 0.0
    d: float = 0.0
    abs_d: float = 0.0
    max_abs_d: float = 0.0
    k3: float = 0.0
    outside: float = 0.0
    ratio_max: float = 0.0

    def add(self, logp, slogp, mask, clip: float) -> None:
        d = (logp.float() - slogp) * mask
        r = torch.exp(d)
        m = mask.bool()
        self.tokens += float(mask.sum())
        self.d += float(d.sum())
        self.abs_d += float(d.abs().sum())
        if bool(m.any()):
            self.max_abs_d = max(self.max_abs_d, float(d.abs()[m].max()))
            self.ratio_max = max(self.ratio_max, float(r[m].max()))
        self.k3 += float((grpo.kl_k3(slogp, logp.float()) * mask).sum())
        self.outside += float((((r > 1 + clip) | (r < 1 - clip)) & m).sum())

    def summary(self) -> dict | None:
        if not self.tokens:
            return None
        n = self.tokens
        return {
            "tokens": int(n),
            "mean": self.d / n,
            "abs_mean": self.abs_d / n,
            "max_abs": self.max_abs_d,
            "kl_k3": self.k3 / n,
            "ratio_max": self.ratio_max,
            "outside_clip_frac": self.outside / n,
        }


def grad_scaler(device: torch.device, enabled: bool) -> torch.amp.GradScaler:
    """A gradient scaler whose scale already exists. torch creates it at the
    first scale() call, and unscale_, step and update raise until then: a
    first step where every group ties never calls scale(), since no row
    trains."""
    scaler = torch.amp.GradScaler(device.type, enabled=enabled)
    scaler.scale(torch.zeros((), device=device))
    return scaler


class GRPOTrainer:
    def __init__(
        self,
        policy,
        tokenizer,
        backend,
        engine_runner,
        reward_fn,
        cfg: Config,
        ref=None,
    ):
        self.policy = policy
        self.tok = tokenizer
        self.backend = backend
        self.runner = engine_runner
        self.reward_fn = reward_fn  # (completion text, problem, n_tokens) -> float
        self.cfg = cfg
        self.ref = ref
        if cfg.beta and ref is None:
            raise ValueError("beta > 0 needs a reference model")
        self.dev = next(policy.parameters()).device
        self.cuda = self.dev.type == "cuda"
        self.opt = torch.optim.AdamW(
            policy.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.99),
        )
        self.scaler = grad_scaler(self.dev, enabled=self.cuda)
        if cfg.grad_checkpointing and hasattr(policy, "gradient_checkpointing_enable"):
            policy.gradient_checkpointing_enable()
            if hasattr(policy, "config"):
                policy.config.use_cache = False
        self.sync = WeightSync(policy, engine_runner, getattr(backend, "state", None))
        self.sync.sync()  # the engine starts from the policy's exact weights
        # more engines (the in-loop backend comparison): name -> (backend,
        # sync); every engine is synced after every update, the one that
        # served the step inside its time, the others after it
        self.backends = {"main": (backend, self.sync)}
        self.active = "main"
        pad = tokenizer.pad_token_id
        self.pad = pad if pad is not None else tokenizer.eos_token_id
        self.rng = random.Random(cfg.seed)

    def add_backend(self, name: str, backend, runner) -> None:
        ws = WeightSync(self.policy, runner, getattr(backend, "state", None))
        ws.sync()
        self.backends[name] = (backend, ws)

    def use(self, name: str) -> None:
        self.backend, self.sync = self.backends[name]
        self.active = name

    def _params(self) -> SamplingParams:
        c = self.cfg
        # the engine's own log-probs measure the sampler-trainer gap
        # (_gap_terms; HF's rollout ignores the flag)
        return SamplingParams(
            max_tokens=c.max_tokens,
            temperature=c.temperature,
            top_p=c.top_p,
            logprobs=True,
        )

    def _logp(self, model, ids, am, mask):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.cuda):
            return grpo.completion_logprobs(model, ids, am, mask)

    def step(self, step: int, problems) -> StepRecord:
        c = self.cfg
        t0 = time.perf_counter()
        batch = (
            self.rng.sample(problems, c.prompts)
            if len(problems) > c.prompts
            else problems
        )
        prompt_ids = [self.tok(p.prompt)["input_ids"] for p in batch]
        comps, rst = self.backend.generate(prompt_ids, c.group, self._params())
        t1 = time.perf_counter()
        rewards, correct = [], []
        for i, comp in enumerate(comps):
            prob = batch[i // c.group]
            text = self.tok.decode(comp, skip_special_tokens=True)
            r = float(self.reward_fn(text, prob, len(comp)))
            rewards.append(r)
            correct.append(r >= 1.0)
        rew = torch.tensor(rewards)
        adv = grpo.group_advantages(rew, c.group, std_norm=c.std_norm)
        keep = [i for i in range(len(comps)) if c.beta or adv[i] != 0]
        n_rows = len(comps)
        norm = float(c.max_tokens * n_rows) if c.dr_norm else None
        self.policy.train()
        self.opt.zero_grad(set_to_none=True)
        tot = {"loss": 0.0, "clip": 0.0, "kl": 0.0, "tok": 0}
        rows_p = [prompt_ids[i // c.group] for i in range(n_rows)]
        # the trainer's log-probs are of softmax(logits): comparable to the
        # sampler's only at temperature 1 with no nucleus
        slps = rst.logprobs if c.temperature == 1.0 and c.top_p == 1.0 else None
        gap = _GapSums() if slps is not None else None
        for j in range(0, len(keep), c.micro):
            idx = keep[j : j + c.micro]
            ids, am, npr = pad_batch(
                [rows_p[i] for i in idx], [comps[i] for i in idx], self.pad
            )
            ids, am, npr = ids.to(self.dev), am.to(self.dev), npr.to(self.dev)
            mask = grpo.completion_mask(am, npr)
            logp = self._logp(self.policy, ids, am, mask)
            if gap is not None:
                gap.add(
                    logp.detach(),
                    _sampler_logp([slps[i] for i in idx], npr, logp),
                    mask,
                    c.clip,
                )
            ref_logp = None
            if c.beta:
                with torch.no_grad():
                    ref_logp = self._logp(self.ref, ids, am, mask)
            a = adv[idx].to(self.dev)
            if norm is None:
                # per-row means, averaged over every kept row of the step
                loss, st = grpo.policy_loss(
                    logp,
                    logp.detach(),
                    a,
                    mask,
                    clip=c.clip,
                    ref_logp=ref_logp,
                    beta=c.beta,
                )
                loss = loss * len(idx) / n_rows
            else:
                loss, st = grpo.policy_loss(
                    logp,
                    logp.detach(),
                    a,
                    mask,
                    clip=c.clip,
                    norm=norm,
                    ref_logp=ref_logp,
                    beta=c.beta,
                )
            self.scaler.scale(loss).backward()
            tot["loss"] += float(loss)
            tot["clip"] += st.clip_frac * st.tokens
            tot["kl"] += st.kl * st.tokens
            tot["tok"] += st.tokens
        for p in self.policy.parameters():  # nothing trained: zero, not None,
            if p.requires_grad and p.grad is None:  # so AdamW still steps
                p.grad = torch.zeros_like(p)
        self.scaler.unscale_(self.opt)
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
        )
        self.scaler.step(self.opt)
        self.scaler.update()
        t2 = time.perf_counter()
        self.sync.sync()
        t3 = time.perf_counter()
        other_s = 0.0
        for name, (_, ws) in self.backends.items():
            if name != self.active:
                t = time.perf_counter()
                ws.sync()
                other_s += time.perf_counter() - t
        n_tok = max(1, tot["tok"])
        return StepRecord(
            step=step,
            reward_mean=float(rew.mean()),
            accuracy=sum(correct) / len(correct),
            groups_learning=len({i // c.group for i in range(n_rows) if adv[i] != 0}),
            rows_trained=len(keep),
            completion_len_mean=sum(len(x) for x in comps) / len(comps),
            rollout_s=t1 - t0,
            train_s=t2 - t1,
            sync_s=t3 - t2,
            step_s=t3 - t0,
            rollout_tokens=rst.completion_tokens,
            generated_tokens=rst.generated_tokens,
            loss=tot["loss"],
            clip_frac=tot["clip"] / n_tok,
            kl=tot["kl"] / n_tok,
            grad_norm=grad_norm,
            loss_scale=float(self.scaler.get_scale()) if self.cuda else 1.0,
            extra={
                "backend": self.active,
                "sync_other_s": other_s,
                "sampler_gap": gap.summary() if gap is not None else None,
            },
        )

    def run(self, problems, log_path=None, on_step=None):
        records = []
        for s in range(self.cfg.steps):
            rec = self.step(s, problems)
            records.append(rec)
            if log_path:
                with open(log_path, "a") as f:
                    f.write(json.dumps(asdict(rec)) + "\n")
            if on_step:
                on_step(rec)
        return records
