"""The cancellation soak's kernel, scorer and document agree
(docs/cancel_soak_t4.md)."""

from __future__ import annotations

import importlib
import math
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from bench import cancel_soak as cs
from bench import cancel_soak_summary as sm
from server.engine import ENGINES

ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "cancel_soak_t4.md").read_text()
FLAT = " ".join(DOC.split())


@pytest.fixture
def kernel(monkeypatch):
    def load(part="scored", sha="a" * 40):
        monkeypatch.setenv("NANOSERVE_SOAK", part)
        monkeypatch.setenv("NANOSERVE_SHA", sha)
        from scripts import kaggle_cancel_soak as k

        return importlib.reload(k)

    return load


def config(k, cap_s=13200.0) -> dict:
    argv = shlex.split(k.soak_args(cap_s, 77))
    assert argv[:2] == ["-m", "bench.cancel_soak"]
    return cs.config(cs.parser().parse_args(argv[2:]))


def test_the_kernel_runs_the_soak_the_scorer_reads(kernel):
    k = kernel()
    c = config(k)
    assert {x: c[x] for x in sm.CONFIG} == sm.CONFIG
    assert c["server_pid"] == 77 and c["time_cap_s"] == 13200 - k.SOAK_MARGIN_S
    assert f"--engine {sm.ENGINE} " in k.SERVE and sm.ENGINE in ENGINES
    assert f"--num-blocks {sm.BLOCKS} " in k.SERVE
    assert sm.MODEL == f"models--{k.MODEL_ID.replace('/', '--')}/snapshots/{k.REVISION}"


def test_the_rehearsal_differs_only_in_size(kernel):
    a, b = config(kernel("rehearsal")), config(kernel("scored"))
    diff = {x for x in a if a[x] != b[x]}
    assert diff == {"requests", "round"}
    assert (a["requests"], a["round"]) == (60_000, 4_000)
    assert a["requests"] // a["round"] > sm.WARM


def test_the_serve_arguments_parse_and_never_shed(kernel):
    k = kernel()
    r = subprocess.run(
        [sys.executable, "serve.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    flags = [x for x in k.SERVE.split() if x.startswith("--")]
    assert r.returncode == 0 and all(f in r.stdout for f in flags)
    args = k.SERVE.split()
    queue = int(args[args.index("--max-queue") + 1])
    # a reset connection is replaced before the server has dropped its row
    assert queue >= 2 * sm.CONFIG["concurrency"]


def test_the_plan_reaches_a_hundred_thousand_cancels():
    c = sm.CONFIG
    kinds = [cs.spec(c["seed"], i, c)["kind"] for i in range(50_000)]
    share = kinds.count("cancel") / len(kinds)
    assert share * c["requests"] > 1.15 * sm.MIN_CANCELLED
    assert kinds.count("oversize") > 0
    # a cancelled request cannot have finished by the time its client leaves
    assert c["cancel_tokens"] > 10 * c["cancel_read"]


def test_the_too_long_prompt_is_longer_than_the_pool():
    """At least one token a word, whatever the tokenizer merges."""
    words = len(cs.WORDS) * sm.CONFIG["oversize_repeat"]
    assert words > sm.BLOCKS * 16


def test_the_parts_fit_the_session(kernel):
    for part in ("rehearsal", "scored"):
        k = kernel(part)
        assert k.SETUP_S + sum(k.CAPS[part].values()) <= k.SESSION_S[part]
    assert kernel().SESSION_S == {"rehearsal": 3600, "scored": 16200}


def test_a_kernel_without_a_commit_or_a_part_stops(kernel):
    with pytest.raises(SystemExit, match="40-hex"):
        kernel(sha="abc").main()
    with pytest.raises(SystemExit, match="PART"):
        kernel(part="__PART__").main()


def test_a_server_that_exits_is_not_waited_for(kernel):
    k = kernel()
    p = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    p.wait()
    assert k.wait_ready(p, 60) is None and k.stop_server(p) == 3


def test_a_server_that_ignores_the_signal_is_killed(kernel):
    k = kernel()
    p = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
            "print('up', flush=True); time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    assert p.stdout.readline() == b"up\n"
    assert k.stop_server(p, wait_s=0.5) == -9


def test_the_document_states_the_scorers_constants():
    c = sm.CONFIG
    for text in (
        f"{c['requests']:,} requests",
        f"{c['concurrency']} connections",
        f"{c['prompts']} short prompts, greedy, {c['full_tokens']} new tokens",
        f"12% ask for {c['cancel_tokens']} tokens",
        f"after 1 to {c['cancel_read']}",
        "0.5% send a prompt longer",
        f"every {c['round']:,} requests",
        f"at least {sm.MIN_CANCELLED:,} of them cancelled",
        f"a pool of {sm.BLOCKS:,} blocks",
        f"which is {sm.BLOCKS - sm.OWN_BLOCKS:,}",
        f"at most {sm.ULPS} units in the last place",
        f"from round {sm.WARM} to the last",
        f"at most {sm.MAX_RSS_GROWTH_MIB:.0f} MiB higher",
        "twice the 99% upper confidence limit",
        "60,000 requests in rounds of 4,000",
        sm.MODEL.rpartition("/")[2],
    ):
        assert text in FLAT, text
    assert c["cancel_frac"] == 0.12 and c["oversize_frac"] == 0.005


def test_the_document_says_how_loose_the_near_tie_bound_is():
    full = 1 - sm.CONFIG["cancel_frac"] - sm.CONFIG["oversize_frac"]
    done, seen = round(full * 1_000_000), round(full * 60_000)
    assert f"over about {done:,} completed" in FLAT and f"in {seen:,}" in FLAT
    most = math.floor(sm.near_tie_bound(0, seen) * done)
    assert f"allows {most} near ties if the rehearsal finds none" in FLAT
    times = sm.near_tie_bound(100, seen) * seen / 100
    assert f"{times:.1f} times the expected number if it finds 100" in FLAT


def test_the_bound_and_the_prediction_come_together():
    """Neither is there before the rehearsal; the document then states both."""
    assert ("## The prediction" in DOC) == (sm.MAX_NEAR_TIE_RATE is not None)
