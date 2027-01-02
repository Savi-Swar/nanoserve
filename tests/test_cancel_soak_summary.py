"""bench/cancel_soak_summary.py: one clean session, then one thing wrong at a
time. Each item must be able to miss, and another session must be void."""

from __future__ import annotations

import copy
import json

import pytest

from bench import cancel_soak as cs
from bench import cancel_soak_summary as sm

ROUNDS = 50


@pytest.fixture(autouse=True)
def bounds(monkeypatch):
    monkeypatch.setattr(sm, "MAX_NEAR_TIE_RATE", 1e-4)


def row(k: int) -> dict:
    full, cancel, big = 17_500, 2_400, 100
    return {
        "round": k,
        "requests": 20_000,
        "seconds": 200.0,
        "client": {
            "full": full,
            "full_ok": full,
            "full_match": full,
            "full_refused": 0,
            "cancel": cancel,
            "cancel_hung_up": cancel,
            "cancel_refused": 0,
            "oversize": big,
            "oversize_refused": big,
            "errors": 0,
        },
        "server": {"accepted": full + cancel, "cancelled": cancel},
        "went_quiet": True,
        "leaked_blocks": 0,
        "unfinished": 0,
        "cancels_pending": 0.0,
        "request_entries": 0.0,
        "cuda_allocated": 5e9,
        "rss_kib": 3_000_000,
        "threads": 12,
        "fds": 40,
        "canary_ok": True,
    }


def session(rounds=None, near=3, beyond=0, edit=None):
    """(soak, explain, info) with the totals the client itself would add up."""
    a = cs.parser().parse_args(["--url", "http://x"])
    cfg = {**cs.config(a), **sm.CONFIG}
    s = cs.Soak("http://127.0.0.1:1", cfg, None, log=lambda *_: None)
    s.ref = [f"ref {i}" for i in range(64)]
    s.base_state = {"kv_blocks_total": 1024.0, "kv_blocks_free": 1023.0}
    s.rounds = rounds or [row(k) for k in range(ROUNDS)]
    rows = []
    for p, n, ok in ((1, near, True), (2, beyond, False)):
        if n:
            s.mismatch[str(p)] = {
                "prompt": p,
                "got": f"got {p}",
                "want": s.ref[p],
                "count": n,
                "first_request": p,
                "first_round": 0,
            }
            rows.append(
                {
                    "prompt": p,
                    "got": f"got {p}",
                    "count": n,
                    "explained": ok,
                    "first_difference": {"step": 3} if ok else None,
                    "ties": [],
                }
            )
    s.write(complete=True)
    explain = {
        "threshold_ulps": 8,
        "dtype": "float16",
        "model": sm.MODEL,
        "references": [{}] * 64,
        "mismatches": rows,
        "summary": {
            "references_unexplained": [],
            "references_off_greedy": 0,
            "near_tie_requests": near,
            "unexplained_requests": beyond,
        },
    }
    info = {"engine": sm.ENGINE, "model": sm.MODEL, "device": "cuda"}
    docs = copy.deepcopy((s.doc, explain, info))
    if edit:
        edit(*docs)
    return docs


def one_round(at=-1, **over):
    rows = [row(k) for k in range(ROUNDS)]
    for k, v in over.items():
        if k in rows[at]["client"]:
            rows[at]["client"][k] = v
        else:
            rows[at][k] = v
    return rows


def test_a_clean_session_reports_both_counts():
    d = sm.score(*session())
    assert d["verdict"] == "clean" and d["hit"] == d["of"] == 7
    assert d["mismatches_strict"] == 3 == d["mismatches_near_tie"]
    assert d["mismatches_beyond_near_ties"] == 0
    assert d["cancelled_by_server"] == 120_000
    assert d["near_tie_rate"] == 3 / 875_000
    assert d["near_ties"] == [
        {"prompt": 1, "count": 3, "first_difference": {"step": 3}, "ties": []}
    ]


@pytest.mark.parametrize(
    "item,primary,kw",
    [
        ("1_size", True, {"edit": lambda s, e, i: s.update(complete=False)}),
        (
            "1_size",
            True,
            {"edit": lambda s, e, i: s["totals"]["server"].update(cancelled=99_999)},
        ),
        ("1_size", True, {"edit": lambda s, e, i: s["totals"].update(requests=999)}),
        ("2_blocks", True, {"rounds": one_round(7, leaked_blocks=1)}),
        ("2_blocks", True, {"rounds": one_round(7, leaked_blocks=-1)}),
        ("2_blocks", True, {"rounds": one_round(7, leaked_blocks=None)}),
        ("3_slots", True, {"rounds": one_round(7, unfinished=1)}),
        ("3_slots", True, {"rounds": one_round(7, cancels_pending=1.0)}),
        ("3_slots", True, {"rounds": one_round(7, cancels_pending=None)}),
        ("3_slots", True, {"rounds": one_round(7, request_entries=1.0)}),
        ("3_slots", True, {"rounds": one_round(7, went_quiet=False)}),
        ("4_tokens", True, {"beyond": 1}),
        (
            "4_tokens",
            True,
            {"edit": lambda s, e, i: e["summary"].update(references_unexplained=[5])},
        ),
        (
            "4_tokens",
            True,
            {"edit": lambda s, e, i: e["summary"].update(near_tie_requests=2)},
        ),
        ("5_near_ties", False, {"near": 88}),  # 1e-4 of 875,000 is 87.5
        ("6_memory", False, {"rounds": one_round(cuda_allocated=5e9 + 512)}),
        ("6_memory", False, {"rounds": one_round(threads=13)}),
        ("6_memory", False, {"rounds": one_round(fds=41)}),
        ("6_memory", False, {"rounds": one_round(rss_kib=3_000_000 + 65 * 1024)}),
        ("6_memory", False, {"rounds": one_round(rss_kib=None)}),
        ("7_answers", False, {"rounds": one_round(canary_ok=False)}),
        ("7_answers", False, {"rounds": one_round(oversize_refused=99)}),
        ("7_answers", False, {"rounds": one_round(full_refused=1)}),
        ("7_answers", False, {"rounds": one_round(cancel_refused=1)}),
        ("7_answers", False, {"edit": lambda s, e, i: s["totals"].update(anomalies=1)}),
    ],
)
def test_each_item_misses_alone(item, primary, kw):
    d = sm.score(*session(**kw))
    assert [k for k, ok in d["items"].items() if not ok] == [item]
    assert d["verdict"] == ("not clean" if primary else "clean")


def test_the_near_tie_bound_is_inclusive_and_memory_may_fall(monkeypatch):
    assert sm.score(*session(near=87))["items"]["5_near_ties"]
    monkeypatch.setattr(sm, "MAX_NEAR_TIE_RATE", 2**-10)
    rows = one_round()  # 1,024 requests completed in each of 50 rounds
    for r in rows:
        r["client"]["full_ok"] = 1024
    assert sm.score(*session(rounds=rows, near=50))["items"]["5_near_ties"]
    assert not sm.score(*session(rounds=rows, near=51))["items"]["5_near_ties"]
    monkeypatch.undo()
    monkeypatch.setattr(sm, "MAX_NEAR_TIE_RATE", 1e-4)
    low = one_round(cuda_allocated=4e9, rss_kib=1, threads=1, fds=1)
    assert sm.score(*session(rounds=low))["items"]["6_memory"]
    at = one_round(rss_kib=3_000_000 + 64 * 1024)
    assert sm.score(*session(rounds=at))["items"]["6_memory"]


def test_the_resident_growth_is_reported_per_request_too():
    d = sm.score(*session(rounds=one_round(rss_kib=3_000_000 + 9 * 1024)))
    assert d["memory"]["rss_mib"] == 9.0
    # 45 rounds of 20,000 requests after the fifth
    assert d["memory"]["rss_bytes_per_request"] == round(9 * 2**20 / 900_000, 2)


def test_memory_is_measured_after_the_warm_rounds():
    """Growth while graphs are captured is not a leak; the same later is."""
    rows = [row(k) for k in range(ROUNDS)]
    for r in rows[: sm.WARM - 1]:
        r["cuda_allocated"] = 1e9
    assert sm.score(*session(rounds=rows))["items"]["6_memory"]
    rows[sm.WARM - 1]["cuda_allocated"] = 1e9
    assert not sm.score(*session(rounds=rows))["items"]["6_memory"]


@pytest.mark.parametrize(
    "word,edit",
    [
        *((k, lambda s, e, i, k=k: s["config"].update({k: -1})) for k in sm.CONFIG),
        ("engine", lambda s, e, i: i.update(engine="paged")),
        ("server model", lambda s, e, i: i.update(model="other")),
        ("explain model", lambda s, e, i: e.update(model="other")),
        ("pool", lambda s, e, i: s["baseline"].update(kv_blocks_free=1022.0)),
        ("pool", lambda s, e, i: s["baseline"].update(kv_blocks_total=2048.0)),
        ("device", lambda s, e, i: i.update(device="cpu")),
        ("ulps", lambda s, e, i: e.update(threshold_ulps=16)),
        ("float32", lambda s, e, i: e.update(dtype="float32")),
        ("mismatches", lambda s, e, i: e.update(mismatches=[])),
        ("mismatches", lambda s, e, i: e["mismatches"][0].update(count=2)),
        ("mismatches", lambda s, e, i: s["totals"].update(mismatched_requests=9)),
        ("references", lambda s, e, i: e["references"].pop()),
    ],
)
def test_another_session_is_void(word, edit):
    d = sm.score(*session(edit=edit))
    assert d["verdict"] == "void" and "items" not in d
    assert len(d["void"]) == 1 and word in d["void"][0]


def test_no_score_before_the_rehearsal_sets_the_bound(monkeypatch):
    monkeypatch.setattr(sm, "MAX_NEAR_TIE_RATE", None)
    d = sm.score(*session())
    assert d["verdict"] == "void" and "rehearsal" in d["void"][0]


def test_the_near_tie_bound_is_twice_the_99_percent_limit():
    # exact: no events, the mean m with exp(-m) = 0.01
    assert sm.poisson_upper(0) == pytest.approx(4.60517, abs=1e-4)
    # chi-square tables: half the 99% quantile at 2(k + 1) degrees of freedom
    assert sm.poisson_upper(4) == pytest.approx(23.2093 / 2, abs=1e-3)
    assert sm.poisson_upper(49) == pytest.approx(135.8067 / 2, abs=1e-3)
    assert sm.near_tie_bound(0, 50_000) == pytest.approx(2 * 4.60517 / 50_000)
    assert sm.near_tie_bound(300, 50_000) > 2 * 300 / 50_000


def test_main_reads_the_three_files_and_exits_by_the_verdict(tmp_path, capsys):
    for beyond, rc in ((0, 0), (1, 1)):
        for name, doc in zip(
            ("soak", "explain", "info"), session(beyond=beyond), strict=True
        ):
            (tmp_path / f"{name}.json").write_text(json.dumps(doc))
        assert sm.main(["--dir", str(tmp_path), "--write"]) == rc
        out = json.loads((tmp_path / "summary.json").read_text())
        assert out == json.loads(capsys.readouterr().out)
        assert out["mismatches_beyond_near_ties"] == beyond
