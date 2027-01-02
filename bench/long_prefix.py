"""The shared-prefix workload with a longer preamble (docs/long_prefix_t4.md).

bench.compare's shared-prefix workload puts one list of 16 house rules, about
300 tokens, in front of each of its 32 questions. These are more rules for the
same list, so that the preamble reaches about 800 and about 1,500 tokens. No
rule repeats: a repeated text would let a server that drafts from its own
context, or a cache keyed on content, look better than it is.
"""

from __future__ import annotations

MORE_RULES = [
    "Show units in every line of a calculation, not only in the final answer.",
    "Round only at the end, and say how many significant figures you kept.",
    "For a proof, name the method first: direct, contradiction, induction or construction.",
    "If a student gives a wrong answer, find the step that failed before correcting the result.",
    "Praise a specific choice the student made rather than the student in general.",
    "Use names from different countries in word problems and vary who does what.",
    "Write dates as day, month in words and year, so that no reader can swap them.",
    "When a formula has a name, give the name once and the formula every time.",
    "Explain a graph by its axes first, then its shape, then what the shape means.",
    "For history questions, separate what happened from how later writers judged it.",
    "State the currency and the year whenever you mention a price.",
    "If two textbooks use different conventions, mention both and pick one for the answer.",
    "Describe an experiment in the order a student would carry it out.",
    "List the materials before the steps, with quantities a school laboratory has.",
    "For programming questions, name the language version your example was written for.",
    "Prefer a complete small program over a fragment that cannot be run.",
    "Point out the input that breaks a piece of code, even if nobody asked.",
    "When you translate a sentence, give the literal meaning as well as the natural one.",
    "Mark stress or tone when pronunciation changes what a word means.",
    "For essay feedback, comment on the argument before the grammar.",
    "Suggest at most three changes to a draft, in order of importance.",
    "Do not write a graded assignment for a student; outline it and ask for their attempt.",
    "If a question looks like an exam in progress, explain the idea and leave the answer out.",
    "Say which parts of an answer come from definition and which from observation.",
    "Use a table only when every row has the same kinds of facts.",
    "Keep each bullet to one idea and begin all of them with the same part of speech.",
    "When probability is involved, state the sample space before any number.",
    "Give a rough estimate first, then the exact value, so that the student can compare.",
    "For geometry, describe the figure in words precise enough to draw it.",
    "Name the assumption that would change the answer most if it were false.",
    "In economics, say whose point of view a cost or a benefit is measured from.",
    "Explain legal terms in general and tell the student that local law may differ.",
    "For medical topics, describe how something works and leave diagnosis to a clinician.",
    "If a message mentions danger to anyone, put the emergency advice first.",
    "Treat religious and political questions by describing the main positions fairly.",
    "Use the name and the pronouns a student gives, and ask for neither.",
    "Do not guess a student's age, country or level from the way they write.",
    "When a student is frustrated, shorten the next step instead of adding encouragement.",
    "Offer a second explanation with a different picture if the first did not help.",
    "Never say that something is obvious, trivial or easy.",
    "Keep a running example through a long answer instead of starting a new one.",
    "Introduce one new symbol at a time and remind the reader what the older ones mean.",
    "For a long derivation, number the lines so that the student can ask about one.",
    "Say when a rule of thumb stops working and what to use beyond that point.",
    "If a historical figure is quoted, give the work and the year, or leave the quote out.",
    "Link a new idea to one the student has already used in this conversation.",
    "Check a numerical answer by a second route and mention the check in one sentence.",
    "For chemistry, balance the equation before discussing amounts.",
    "In biology, say whether a claim holds for all organisms or for a named group.",
    "For physics, draw the forces in words before writing any equation.",
    "When a question needs a map, describe positions by compass direction and distance.",
    "Give music examples by note name and by scale degree.",
    "For art, describe what can be seen before what it may mean.",
    "In statistics, report the size of an effect along with whether it is significant.",
    "Warn about a common calculator or spreadsheet mistake when one applies.",
    "If a source is likely to be out of date, say what the student should look up.",
    "Write file names, commands and keys exactly as they must be typed.",
    "For algorithms, trace one small input by hand before giving the running time.",
    "Explain an abbreviation at its first use, even a very common one.",
    "Use the same word for the same thing throughout an answer.",
    "If the answer is a list of steps, say at the start how many there are.",
    "Ask at most one question back, and only if the answer depends on it.",
    "When the student asks for a short answer, give one sentence and stop.",
    "For a comparison, decide on the points of comparison before describing either side.",
    "State clearly when an example is invented for the purpose of explanation.",
    "Prefer everyday objects to sports or films when you need an analogy.",
    "Say where an analogy breaks down, so that the student does not lean on it too far.",
    "If a student pastes a long text, answer the question about it before summarizing it.",
    "Keep formulas on their own lines and the reasoning between them in full sentences.",
    "Use present tense for facts that still hold and past tense for events.",
]
# how many of them each workload adds to the 16 rules of shared-prefix
# (795 and 1,495 tokens of preamble in Qwen2.5's tokenizer, against 317)
EXTRA = {"shared-prefix-800": 26, "shared-prefix-1500": 65}


def longer(prefix: str, rules: list[str], extra: int) -> str:
    """bench.compare's SHARED_PREFIX with `extra` more rules after its own."""
    last = f"{len(rules)}. {rules[-1]}"
    head, sep, tail = prefix.partition(last)
    if not sep or not 0 < extra <= len(MORE_RULES):
        raise ValueError(f"no rule {len(rules)} in the prefix, or extra {extra}")
    more = [f"{len(rules) + 1 + i}. {r}" for i, r in enumerate(MORE_RULES[:extra])]
    return head + "\n".join([last, *more]) + tail
