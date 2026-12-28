"""RL session 4's three analyses (DECISIONS.md, D-P-2; docs/rl_s4_t4.md).

One question, on seed 0's base and step-100 weights: does RL teach the model
to know the answer earlier, or only to write it out better?

    python -m rl.interp weights --trained T.pt --out D
    python -m rl.interp probe --trained T.pt --evals E.jsonl --out D
    python -m rl.interp patch --trained T.pt --evals E.jsonl --out D

**weights** (part 1): per decoder layer, the relative change
||W100 - W0|| / ||W0|| (Frobenius, over all of a block's tensors) of the
attention block, the MLP block, the two together, and the layer's two norms;
the non-layer tensors (embedding, final norm) one by one. Writes
weights.json.

**probe** (part 2): the residual stream at the last prompt token of every
GSM8K test prompt, after the embedding and after each decoder layer, for the
base and the trained model. Per model and layer, an L2 logistic probe for
"this model's greedy answer is correct" (labels from the run's own step-0 and
step-100 evaluations), scored out of fold: 5 outer folds, the penalty picked
per fold by a 3-fold inner search, the same folds for both models. The
control refits the same pipeline on shuffled labels (3 shuffles). Writes one
record per model, label set and layer to probe.jsonl, with every problem's
out-of-fold score.

**patch** (part 3): the problems the trained model solves and the base does
not (the newly solved set). The base model with the trained weights of a
set of decoder layers, synced into nanoserve, decodes them greedily. First
the anchors (base, trained, all decoder layers), then windows of adjacent
layers, narrowest first, until a width has a window that recovers half the
set; then random layer sets of that size as the control. Writes one record
per layer set to patch.jsonl as each finishes.

The scorer (bench/rl_s4_summary.py) computes every share, interval and
verdict from these raw files.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch

LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
BLOCKS = ("attn", "mlp", "norm")
# part 2: the probe's penalty grid (mean log loss + lam/2 * |w|^2 on
# standardized features), outer and inner folds, shuffled-label controls
LAMS = (0.01, 0.1, 1.0, 10.0)
OUTER, INNER, SHUFFLES = 5, 3, 3
NEWTON_ITERS = 12
# part 3: window widths and the stride between window starts at each width;
# the last start (n - width) is always included
WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24)
STRIDES = (1, 1, 1, 1, 2, 2, 3, 4, 1)
RANDOM_SETS = 8
HALF = 0.5


def _write(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- part 1


def block_of(rest: str) -> str:
    """'self_attn.q_proj.weight' -> attn; 'mlp.up_proj.weight' -> mlp; the
    two RMSNorm weights -> norm."""
    if rest.startswith("self_attn."):
        return "attn"
    if rest.startswith("mlp."):
        return "mlp"
    return "norm"


def top_quarter_share(values: list[float]) -> float:
    """Share of the sum held by the largest quarter of the values (an even
    spread gives 0.25)."""
    k = len(values) // 4
    if k == 0 or sum(values) <= 0:
        raise ValueError("need at least four positive values")
    return sum(sorted(values, reverse=True)[:k]) / sum(values)


def weight_change(base: dict, trained: dict, n_layers: int) -> dict:
    """Relative Frobenius change per layer and block, base -> trained.

    Every tensor in `trained` must be in `base`; a base tensor missing from
    `trained` is allowed only as the tied lm_head (the saver drops it)."""
    missing = [k for k in base if k not in trained and k != "lm_head.weight"]
    extra = [k for k in trained if k not in base]
    if missing or extra:
        raise KeyError(f"state mismatch: missing {missing[:3]}, extra {extra[:3]}")
    sums = {(i, b): [0.0, 0.0] for i in range(n_layers) for b in BLOCKS}
    other = {}
    for name, w1 in trained.items():
        w0 = base[name].double()
        d = w1.double() - w0
        dd, ww = float((d * d).sum()), float((w0 * w0).sum())
        m = LAYER.match(name)
        if m:
            s = sums[(int(m.group(1)), block_of(m.group(2)))]
            s[0] += dd
            s[1] += ww
        else:
            other[name] = {"delta_sq": dd, "base_sq": ww, "rel": math.sqrt(dd / ww)}
    layers = []
    for i in range(n_layers):
        rec = {"layer": i}
        for b in BLOCKS:
            dd, ww = sums[(i, b)]
            rec[b] = math.sqrt(dd / ww) if ww else 0.0
            rec[f"{b}_delta_sq"], rec[f"{b}_base_sq"] = dd, ww
        dd = rec["attn_delta_sq"] + rec["mlp_delta_sq"]
        ww = rec["attn_base_sq"] + rec["mlp_base_sq"]
        rec["attn_mlp"] = math.sqrt(dd / ww)
        layers.append(rec)
    return {"layers": layers, "other": other}


# ---------------------------------------------------------------- part 2


@torch.no_grad()
def last_token_states(model, tokenizer, prompts: list[str], device, batch: int = 16):
    """[n, L + 1, d] float32 on the CPU: the embedding output and each
    decoder layer's output (the residual stream) at each prompt's last
    token. Prompts are right-padded, so the last real token never attends to
    padding."""
    layers = model.model.layers
    caught: dict[int, torch.Tensor] = {}

    def keep(j):
        def hook(_m, _i, o):
            caught[j] = o[0] if isinstance(o, tuple) else o

        return hook

    hooks = [model.model.embed_tokens.register_forward_hook(keep(0))]
    hooks += [
        layer.register_forward_hook(keep(j + 1)) for j, layer in enumerate(layers)
    ]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out = []
    try:
        for k in range(0, len(prompts), batch):
            ids = [tokenizer(p)["input_ids"] for p in prompts[k : k + batch]]
            width = max(len(s) for s in ids)
            x = torch.full((len(ids), width), pad, dtype=torch.long)
            mask = torch.zeros((len(ids), width), dtype=torch.long)
            for r, s in enumerate(ids):
                x[r, : len(s)] = torch.tensor(s)
                mask[r, : len(s)] = 1
            last = torch.tensor([len(s) - 1 for s in ids])
            model(
                input_ids=x.to(device), attention_mask=mask.to(device), use_cache=False
            )
            rows = torch.arange(len(ids))
            per = [
                caught[j][rows, last.to(caught[j].device)]
                for j in range(len(layers) + 1)
            ]
            out.append(torch.stack(per, 1).float().cpu())
            caught.clear()
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out)


def auc(scores, labels) -> float:
    """Area under the ROC curve (the Mann-Whitney statistic, ties counted
    half); nan when only one class is present."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = sum(r for r, y in zip(ranks, labels) if y)
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def fold_ids(n: int, k: int, seed: int) -> list[int]:
    """Each item's fold, 0..k-1, from a seeded shuffle (sizes differ by at
    most one)."""
    perm = list(range(n))
    random.Random(seed).shuffle(perm)
    f = [0] * n
    for pos, i in enumerate(perm):
        f[i] = pos % k
    return f


def fit_logistic(X: torch.Tensor, y: torch.Tensor, lams) -> torch.Tensor:
    """Newton's method for L2 logistic regression, batched over layers and
    penalties. X [L, m, p] (already standardized; a bias column is added
    here and not penalized), y [m] in {0, 1}, lams [K] or [L, K]. Returns
    weights [L, K, p + 1], the bias last.

    The gradient and the weights are float64; the Hessian and the solve
    for the step are float32 (float64 runs at 1/32 of the float32 rate on a
    T4). An inexact step changes only how fast the iteration converges, not
    where: its fixed point is where the float64 gradient is zero."""
    X = X.double()
    L, m, p = X.shape
    Xb = torch.cat([X, torch.ones(L, m, 1, dtype=X.dtype, device=X.device)], 2)
    lam = torch.as_tensor(lams, dtype=X.dtype, device=X.device)
    if lam.dim() == 1:
        lam = lam.expand(L, -1)
    K = lam.shape[1]
    y = y.to(X.device, X.dtype)
    pen = torch.ones(p + 1, dtype=X.dtype, device=X.device)
    pen[-1] = 0.0
    w = torch.zeros(L, K, p + 1, dtype=X.dtype, device=X.device)
    eye = torch.diag(pen).float()
    X32 = Xb.float()
    for _ in range(NEWTON_ITERS):
        z = torch.einsum("lmp,lkp->lkm", Xb, w)
        q = torch.sigmoid(z)
        g = torch.einsum("lmp,lkm->lkp", Xb, q - y) / m + lam[..., None] * pen * w
        s = q * (1 - q) / m
        H = torch.einsum("lmp,lkm,lmq->lkpq", X32, s.float(), X32)
        H = H + lam.float()[..., None, None] * eye
        H = H + 1e-6 * torch.eye(p + 1, device=X.device)
        step = torch.linalg.solve(H, g.float().unsqueeze(-1)).squeeze(-1)
        w = w - step.double()
    return w


def _standardize(Xtr: torch.Tensor, Xte: torch.Tensor):
    mu = Xtr.mean(1, keepdim=True)
    sd = Xtr.std(1, keepdim=True).clamp_min(1e-6)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _scores(X: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """X [L, m, p], w [L, p + 1] -> logits [L, m]."""
    return torch.einsum("lmp,lp->lm", X.double(), w[:, :-1]) + w[:, -1:]


def cv_probe(states: torch.Tensor, labels: list[int], seed: int, device="cpu"):
    """Out-of-fold probe logits for every layer at once.

    states [n, L, d]; labels [n]. Returns (scores [L][n] as lists, the
    chosen penalty per outer fold and layer [OUTER][L]). The outer folds
    come from `seed`, the inner folds from seed + 1 + fold."""
    n, L, _ = states.shape
    X = states.permute(1, 0, 2).to(device)  # [L, n, d]
    y = torch.tensor(labels, dtype=torch.float64)
    outer = fold_ids(n, OUTER, seed)
    oof = torch.zeros(L, n, dtype=torch.float64)
    chosen = []
    for f in range(OUTER):
        tr = [i for i in range(n) if outer[i] != f]
        te = [i for i in range(n) if outer[i] == f]
        inner = fold_ids(len(tr), INNER, seed + 1 + f)
        aucs = torch.zeros(L, len(LAMS), dtype=torch.float64)
        for g in range(INNER):
            itr = [tr[j] for j in range(len(tr)) if inner[j] != g]
            ite = [tr[j] for j in range(len(tr)) if inner[j] == g]
            a, b = _standardize(X[:, itr], X[:, ite])
            w = fit_logistic(a, y[itr], LAMS)  # [L, K, p + 1]
            for k in range(len(LAMS)):
                s = _scores(b, w[:, k]).cpu()
                for layer in range(L):
                    aucs[layer, k] += auc(s[layer].tolist(), [labels[i] for i in ite])
        # the best summed inner AUC; a tie goes to the larger penalty, and an
        # inner fold with one class (a nan AUC) ranks a penalty last
        best = [
            max(range(len(LAMS)), key=lambda k, r=aucs[layer]: (_rank(r[k]), k))
            for layer in range(L)
        ]
        lam = torch.tensor([[LAMS[k]] for k in best], dtype=torch.float64)
        a, b = _standardize(X[:, tr], X[:, te])
        w = fit_logistic(a, y[tr], lam)[:, 0]
        oof[:, te] = _scores(b, w).cpu()
        chosen.append([LAMS[k] for k in best])
    return [[round(v, 6) for v in row] for row in oof.tolist()], chosen


def _rank(v) -> float:
    v = float(v)
    return round(v, 12) if v == v else float("-inf")


def shuffled(labels: list[int], seed: int) -> list[int]:
    out = list(labels)
    random.Random(seed).shuffle(out)
    return out


# ---------------------------------------------------------------- part 3


def newly_solved(
    evals_path: Path, step: int = 100, set_name: str = "gsm8k"
) -> tuple[list[int], dict]:
    """Indices the evaluation at `step` solves and step 0 does not, and the
    two per-problem result lists, keyed 0 and 100 (`step` is read as the
    trained model)."""
    rec = {}
    for line in Path(evals_path).read_text().splitlines():
        r = json.loads(line)
        if r["set"] == set_name and r["step"] in (0, step):
            rec[0 if r["step"] == 0 else 100] = r["correct"]
    if set(rec) != {0, 100} or step == 0:
        raise ValueError(f"{evals_path}: needs {set_name} at steps 0 and {step}")
    b, t = rec[0], rec[100]
    return [i for i, (x, z) in enumerate(zip(b, t)) if z and not x], rec


def windows(
    n_layers: int, widths=WIDTHS, strides=STRIDES
) -> list[list[tuple[int, ...]]]:
    """Per width (those <= n_layers), the windows of adjacent layers: starts
    0, stride, 2*stride, ... and always the last start, n_layers - width."""
    out = []
    for w, s in zip(widths, strides):
        if w > n_layers:
            continue
        starts = list(range(0, n_layers - w + 1, s))
        if starts[-1] != n_layers - w:
            starts.append(n_layers - w)
        out.append([tuple(range(a, a + w)) for a in starts])
    return out


def random_sets(
    n_layers: int, size: int, count: int, seed: int
) -> list[tuple[int, ...]]:
    """`count` distinct sets of `size` layers drawn uniformly (a draw may
    happen to be adjacent)."""
    rng = random.Random(seed)
    seen: list[tuple[int, ...]] = []
    total = math.comb(n_layers, size)
    while len(seen) < min(count, total):
        s = tuple(sorted(rng.sample(range(n_layers), size)))
        if s not in seen:
            seen.append(s)
    return seen


def hybrid_state(base: dict, trained: dict, layers, nonlayer: bool = False) -> dict:
    """The base state with the trained tensors of `layers` (every tensor of
    those decoder layers, norms included) and, with nonlayer, the trained
    embedding and final norm too. A tied lm_head follows the embedding."""
    want = set(layers)
    out = dict(base)
    for name, t in trained.items():
        m = LAYER.match(name)
        if (m and int(m.group(1)) in want) or (not m and nonlayer):
            out[name] = t
    if "lm_head.weight" in base and "lm_head.weight" not in trained:
        out["lm_head.weight"] = out["model.embed_tokens.weight"]
    return out


def recovery(solved: int, base_solved: int, trained_solved: int) -> float:
    """The share of the anchors' gap a layer set closes."""
    gap = trained_solved - base_solved
    return (solved - base_solved) / gap if gap > 0 else float("nan")


class Patcher:
    """Loads layer sets into one HF model and syncs it into the engine."""

    def __init__(self, policy, base: dict, trained: dict, sync, evaluate_fn):
        self.policy, self.base, self.trained = policy, base, trained
        self.sync, self.evaluate_fn = sync, evaluate_fn

    @torch.no_grad()
    def run(self, layers, nonlayer: bool = False) -> list[int]:
        self.policy.load_state_dict(
            hybrid_state(self.base, self.trained, layers, nonlayer)
        )
        self.sync.sync()
        return self.evaluate_fn()


def search(
    patcher: Patcher, n_layers: int, out: Path, seed: int, deadline: float
) -> dict:
    """Part 3's order: anchors, then windows narrowest first until a width
    has one at HALF recovery, then RANDOM_SETS random sets of that width.
    Writes each layer set as it finishes; stops at `deadline` (time.time)."""
    t0 = time.time()

    def one(kind: str, layers, nonlayer=False, width=None):
        t = time.perf_counter()
        correct = patcher.run(layers, nonlayer)
        rec = {
            "kind": kind,
            "layers": list(layers),
            "nonlayer": nonlayer,
            "width": width,
            "solved": sum(correct),
            "correct": correct,
            "seconds": round(time.perf_counter() - t, 2),
            "t": round(time.time() - t0, 1),
        }
        _write(out, rec)
        return rec

    base = one("base", ())
    trained = one("trained", tuple(range(n_layers)), nonlayer=True)
    one("all_layers", tuple(range(n_layers)))
    found = None
    for group in windows(n_layers):
        width = len(group[0])
        best = 0.0
        for win in group:
            if time.time() > deadline:
                return {"stopped": "deadline", "width": found}
            r = one("window", win, width=width)
            best = max(best, recovery(r["solved"], base["solved"], trained["solved"]))
        if best >= HALF:
            found = width
            break
    if found is None:
        return {"stopped": "no width reached half", "width": None}
    for s in random_sets(n_layers, found, RANDOM_SETS, seed):
        if time.time() > deadline:
            return {"stopped": "deadline", "width": found}
        one("random", s, width=found)
    return {"stopped": "done", "width": found}


# ---------------------------------------------------------------- CLI


def _load_models(args):
    from transformers import AutoModelForCausalLM

    from rl.run import _truncate

    base = _truncate(
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32),
        args.layers,
    )
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    trained_sd = torch.load(args.trained, map_location="cpu")
    trained_sd = {k: v.float() for k, v in trained_sd.items()}
    return base, base_sd, trained_sd


def cmd_weights(args) -> int:
    base, base_sd, trained_sd = _load_models(args)
    n = base.config.num_hidden_layers
    if getattr(base.config, "tie_word_embeddings", False):
        base_sd.pop("lm_head.weight", None)
    res = weight_change(base_sd, trained_sd, n)
    res["n_layers"] = n
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "weights.json").write_text(json.dumps(res, indent=1))
    rel = [r["attn_mlp"] for r in res["layers"]]
    share = top_quarter_share(rel) if n >= 4 else None  # the scorer's figure
    print(json.dumps({"top_quarter_share": share}), flush=True)
    return 0


def cmd_probe(args) -> int:
    from rl import data

    base, base_sd, trained_sd = _load_models(args)
    _, rec = newly_solved(Path(args.evals), args.step)
    probs = data.gsm8k("test")
    if args.limit:
        probs = probs[: args.limit]
    prompts = [p.prompt for p in probs]
    labels = {"base": rec[0][: len(prompts)], "trained": rec[100][: len(prompts)]}
    tok = _tokenizer(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = base.to(args.device).eval()
    for name in ("base", "trained"):
        if name == "trained":
            model.load_state_dict(
                hybrid_state(
                    base_sd, trained_sd, range(model.config.num_hidden_layers), True
                )
            )
        t = time.perf_counter()
        states = last_token_states(model, tok, prompts, args.device)
        t_states = time.perf_counter() - t
        sets = [("real", labels[name])] + [
            (f"shuffle{k}", shuffled(labels[name], 1000 + k)) for k in range(SHUFFLES)
        ]
        for lname, y in sets:
            t = time.perf_counter()
            scores, chosen = cv_probe(states, y, args.seed, args.device)
            secs = time.perf_counter() - t
            for layer, s in enumerate(scores):
                _write(
                    out / "probe.jsonl",
                    {
                        "model": name,
                        "labels": lname,
                        "layer": layer,
                        "auc": auc(s, y),
                        "lam": [c[layer] for c in chosen],
                        "y": y,
                        "scores": s,
                    },
                )
            print(
                f"probe {name} {lname}: {secs:.1f}s (states {t_states:.1f}s)",
                flush=True,
            )
    return 0


def _tokenizer(model_name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def cmd_patch(args) -> int:
    from rl import data, evaluate, tasks
    from rl.run import _backend, _engine
    from rl.sync import WeightSync

    base, base_sd, trained_sd = _load_models(args)
    idx, _ = newly_solved(Path(args.evals), args.step)
    if not idx:
        raise SystemExit(f"{args.evals}: no newly solved problems to patch")
    probs = data.gsm8k("test")
    subset = [probs[i] for i in idx]
    half = (
        torch.float16 if args.roll_device.startswith(("cuda", "mps")) else torch.float32
    )
    engine = _engine(args.model, args.roll_device, half, args.layers)
    backend = _backend("nanoserve", engine, args)
    policy = base.to(args.device).eval()
    sync = WeightSync(policy, engine, backend.state)

    def ev():
        res = evaluate.evaluate(
            backend,
            engine.tokenizer,
            subset,
            lambda t, p: tasks.exact_reward(t, p),
            "gsm8k",
            args.eval_tokens,
        )
        return res.correct

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "patch_set.json").write_text(json.dumps({"indices": idx, "n": len(idx)}))
    deadline = time.time() + args.deadline_s if args.deadline_s else float("inf")
    res = search(
        Patcher(policy, base_sd, trained_sd, sync, ev),
        base.config.num_hidden_layers,
        out / "patch.jsonl",
        args.seed,
        deadline,
    )
    (out / "patch_done.json").write_text(json.dumps(res))
    print(json.dumps(res), flush=True)
    return 0


def cmd_dry_inputs(args) -> int:
    """Inputs for the kernel's dry part (not scored as a result): the first
    --layers layers of the model, perturbed, saved as a "trained" policy,
    and an evals.jsonl over GSM8K test in which every third problem is
    solved at step 0 and every 50th more at step 100. The three parts then
    run on the real tokenizer, model code and GPUs in minutes."""
    from transformers import AutoModelForCausalLM

    from rl import data
    from rl.run import _truncate

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = _truncate(
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32),
        args.layers,
    )
    g = torch.Generator().manual_seed(args.seed)
    tied = getattr(model.config, "tie_word_embeddings", False)
    sd = {}
    for k, v in model.state_dict().items():
        if tied and k == "lm_head.weight":
            continue
        noise = torch.randn(v.shape, generator=g) * (
            1e-3 * v.float().std().clamp_min(1e-6)
        )
        sd[k] = v.detach().float() + noise
    torch.save(sd, out / "trained.pt")
    n = len(data.gsm8k("test"))
    base = [int(i % 3 == 0) for i in range(n)]
    trained = [int(b or i % 50 == 1) for i, b in enumerate(base)]
    with open(out / "evals.jsonl", "w") as f:
        for step, c in ((0, base), (100, trained)):
            f.write(
                json.dumps({"step": step, "set": "gsm8k", "n": n, "correct": c}) + "\n"
            )
    print(json.dumps({"tensors": len(sd), "n": n, "newly": sum(trained) - sum(base)}))
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rl.interp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dry-inputs")
    d.add_argument("--out", required=True)
    d.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    d.add_argument("--layers", type=int, default=2)
    d.add_argument("--seed", type=int, default=0)
    for name in ("weights", "probe", "patch"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--trained", required=True)
        p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
        p.add_argument("--layers", type=int, default=0, help="smoke: keep N layers")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cpu")
        if name in ("probe", "patch"):
            p.add_argument("--evals", required=True)
            p.add_argument("--step", type=int, default=100, help="the trained step")
        if name == "probe":
            p.add_argument("--limit", type=int, default=0)
        if name == "patch":
            p.add_argument("--roll-device", default="cpu")
            p.add_argument("--num-blocks", type=int, default=24000)
            p.add_argument("--stop-every", type=int, default=8)
            p.add_argument("--eval-tokens", type=int, default=512)
            p.add_argument("--deadline-s", type=float, default=0)
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    cmds = {
        "weights": cmd_weights,
        "probe": cmd_probe,
        "patch": cmd_patch,
        "dry-inputs": cmd_dry_inputs,
    }
    return cmds[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
