"""The grounded-edit workload: copy-heavy generation, built in code.

Each prompt shows a passage (a synthetic Python function or a synthetic
status note) and asks for it back with one rename. Most of the answer is
already in the prompt, which is the traffic prompt-lookup speculation is for
(the model copies, an n-gram match predicts the copy). Every passage is
generated here from a fixed seed: no download, no third-party text, the same
32 prompts on every machine.

The prompts are completion-style (the answer's opening fence is the end of
the prompt) so the raw /v1/completions endpoint of every server sees the
same text and the model starts copying at once, with no chat template.
Passages run 282 to 319 tokens (Qwen2.5 tokenizer), longer than the default
256-token budget of this workload, so with EOS ignored every output token is
part of the copy rather than whatever the model writes after it.
"""

from __future__ import annotations

import random

SEED = 20261204
N_PROMPTS = 32

# --------------------------------------------------------------------------
# code passages
# --------------------------------------------------------------------------
_FUNC_NAMES = [
    "summarize_orders",
    "rebalance_buckets",
    "score_sessions",
    "merge_readings",
    "plan_shipments",
    "audit_ledger",
    "collect_metrics",
    "trim_inventory",
    "rank_candidates",
    "settle_invoices",
    "update_routes",
    "compact_events",
    "tally_votes",
    "fold_samples",
    "price_baskets",
    "grade_attempts",
]
_SOURCES = ["records", "rows", "entries", "items", "batch", "readings"]
_FIELDS = [
    "amount",
    "weight",
    "price",
    "region",
    "owner",
    "status",
    "latency",
    "quantity",
    "label",
    "score",
]
# (old name, new name): the rename the prompt asks for
_RENAMES = [
    ("total", "running_total"),
    ("acc", "accumulator"),
    ("level", "current_level"),
    ("score", "weighted_score"),
    ("budget", "remaining_budget"),
    ("tally", "vote_count"),
    ("offset", "base_offset"),
    ("value", "computed_value"),
]

_HEAD = '''def {fname}({src}, limit={limit}):
    """{doc}"""
    {v} = 0
    seen = set()
    history = []
'''

_DOCS = [
    "Fold the {src} into one running figure and keep a log of each adjustment.",
    "Walk the {src} once, accumulate a bounded total, and record what changed.",
    "Combine the {src} into a single number, clamped to the limit, with a history.",
    "Reduce the {src} to a capped value and explain each step in the history list.",
]

_BLOCKS = [
    """    for row in {src}:
        if row.get("{f1}") is None:
            continue
        {v} += row["{f1}"] * {k1}
        seen.add(row.get("{f2}", "unknown"))
    history.append(("scan", len(seen), {v}))
""",
    """    if {v} > limit:
        history.append(("clamp", {v}, limit))
        {v} = limit
    elif {v} < -limit:
        history.append(("floor", {v}, -limit))
        {v} = -limit
""",
    """    steps = 0
    while {v} % {k2} != 0 and steps < {k3}:
        {v} += 1
        steps += 1
    history.append(("align", steps, {v}))
""",
    """    try:
        ratio = {v} / len(seen)
    except ZeroDivisionError:
        ratio = 0.0
    history.append(("ratio", round(ratio, 3)))
""",
    """    scaled = [x * {k1} for x in range({v} % {k3})]
    if scaled:
        {v} += sum(scaled) // len(scaled)
    history.append(("scale", len(scaled), {v}))
""",
    """    buckets = {{}}
    for key in sorted(seen):
        buckets[key] = buckets.get(key, 0) + {v} % {k2}
    history.append(("buckets", len(buckets)))
""",
    """    label = f"{fname}:{{{v}}}:{{len(history)}}"
    if len(label) > {k4}:
        label = label[:{k4}]
    history.append(("label", label))
""",
    """    for i, row in enumerate({src}[:{k3}]):
        if row.get("{f2}") == "{tag}":
            {v} -= i
            history.append(("skip", i, {v}))
""",
    """    if {v} and not seen:
        history.append(("orphan", {v}))
        {v} = 0
    {v} = int({v})
""",
]

_TAIL = "    return {v}, sorted(seen), history\n"

_TAGS = ["archived", "pending", "void", "hold", "draft"]


def _code_passage(rng: random.Random, i: int) -> tuple[str, str, str]:
    old, new = _RENAMES[i % len(_RENAMES)]
    fname = _FUNC_NAMES[i % len(_FUNC_NAMES)]
    src = rng.choice(_SOURCES)
    f1, f2 = rng.sample(_FIELDS, 2)
    fmt = dict(
        fname=fname,
        src=src,
        v=old,
        f1=f1,
        f2=f2,
        limit=rng.choice([100, 250, 500, 1000, 4096]),
        k1=rng.randint(2, 9),
        k2=rng.randint(3, 11),
        k3=rng.randint(4, 16),
        k4=rng.randint(24, 64),
        tag=rng.choice(_TAGS),
    )
    fmt["doc"] = rng.choice(_DOCS).format(src=src)
    blocks = rng.sample(_BLOCKS, 6)
    code = _HEAD.format(**fmt) + "".join(b.format(**fmt) for b in blocks)
    code += _TAIL.format(v=old)
    return code, old, new


# --------------------------------------------------------------------------
# prose passages
# --------------------------------------------------------------------------
_PEOPLE = [
    "Alder Voss",
    "Brina Kell",
    "Corin Habe",
    "Dagny Rusk",
    "Elio Marchetti",
    "Fenna Oduya",
    "Garrick Thole",
    "Hessa Lindqvist",
    "Ivo Penhale",
    "Juno Arkwright",
    "Kesia Mbatha",
    "Lorcan Fry",
]
_NEW_PEOPLE = [
    "Mira Castell",
    "Nils Okafor",
    "Orla Brennan",
    "Piet Sandoval",
    "Quinn Harlow",
    "Rosa Ilves",
    "Soren Achterberg",
    "Tamsin Reyes",
]
_PROJECTS = [
    "warehouse scanner",
    "billing export",
    "field survey app",
    "route planner",
    "sensor dashboard",
    "archive migration",
]
_TEAMS = ["platform", "logistics", "data", "mobile", "operations", "support"]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

_SENTENCES = [
    "The {team} team met on {day} to review progress on the {project}.",
    "{who} opened the meeting with a summary of the last two weeks of work.",
    "According to {who}, the {project} now handles {n1} requests per minute without errors.",
    "Two open issues remain: slow start-up on older tablets and a confusing settings page.",
    "{who} proposed moving the settings page behind a single advanced toggle.",
    "The group agreed to test that change with {n2} volunteers before the next release.",
    "{other} raised a concern about the export format, which still drops empty columns.",
    "{who} will write a short fix for the export and ask {other} to review it by {day}.",
    "Nobody objected to delaying the dark theme until the core flows are stable.",
    "The budget for the quarter is unchanged, and no new hardware will be ordered.",
    "{who} reminded everyone that the on-call rotation changes at the end of the month.",
    "The team will measure start-up time on the three oldest devices in the lab.",
    "If the numbers do not improve, {who} will profile the first screen in detail.",
    "{other} asked for the test plan to be written down before any code is merged.",
    "The next review is set for {day}, and {who} will send the agenda a day ahead.",
    "Action items were recorded in the tracker, each with one named owner and a date.",
]


def _prose_passage(rng: random.Random, i: int) -> tuple[str, str, str]:
    who, other = rng.sample(_PEOPLE, 2)
    new = _NEW_PEOPLE[i % len(_NEW_PEOPLE)]
    fmt = dict(
        who=who,
        other=other,
        team=rng.choice(_TEAMS),
        day=rng.choice(_DAYS),
        project=rng.choice(_PROJECTS),
        n1=rng.randint(40, 900),
        n2=rng.randint(5, 40),
    )
    # the first sentence stays first; the rest in a seeded order, so passages
    # differ in sequence and the lookup cannot lean on one fixed layout
    rest = _SENTENCES[1:]
    rng.shuffle(rest)
    sents = [_SENTENCES[0]] + rest
    text = " ".join(s.format(**fmt) for s in sents)
    # two paragraphs, as a note would have
    cut = len(sents) // 2
    paras = [
        " ".join(s.format(**fmt) for s in sents[:cut]),
        " ".join(s.format(**fmt) for s in sents[cut:]),
    ]
    assert " ".join(paras) == text
    return "\n\n".join(paras), who, new


# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------
def code_prompt(code: str, old: str, new: str) -> str:
    return (
        f"Below is a Python function. Rename the variable `{old}` to `{new}` and "
        "return the full function unchanged otherwise.\n\n"
        f"```python\n{code}```\n\n"
        f"Here is the full function with `{old}` renamed to `{new}`:\n\n"
        "```python\n"
    )


def prose_prompt(text: str, old: str, new: str) -> str:
    return (
        f"Below are meeting notes. Replace every mention of {old} with {new} and "
        "return the full notes unchanged otherwise.\n\n"
        f'"""\n{text}\n"""\n\n'
        f"Here are the full notes with {old} replaced by {new}:\n\n"
        '"""\n'
    )


def build(n: int = N_PROMPTS, seed: int = SEED) -> list[dict]:
    """n passages, code and prose alternating (so a short run of requests
    still sees both kinds), each with its prompt and the rename it asks for."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        if i % 2 == 0:
            body, old, new = _code_passage(rng, i // 2)
            prompt = code_prompt(body, old, new)
            kind = "code"
        else:
            body, old, new = _prose_passage(rng, i // 2)
            prompt = prose_prompt(body, old, new)
            kind = "prose"
        out.append(
            {"kind": kind, "passage": body, "old": old, "new": new, "prompt": prompt}
        )
    return out


def prompts(n: int = N_PROMPTS, seed: int = SEED) -> list[str]:
    return [p["prompt"] for p in build(n, seed)]
