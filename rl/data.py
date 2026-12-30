"""The datasets, fetched once and checked against pinned hashes.

- **GSM8K:** OpenAI's grade-school-math repository (MIT licence). The JSONL
  is read straight from GitHub at a fixed path, with no datasets or pandas
  dependency. 7,473 train and 1,319 test problems.
- **MATH-500:** HuggingFaceH4/MATH-500 on the Hub, the 500-problem MATH
  subset the zero-RL papers report.
- **MATH levels 1 to 4:** SimpleRL-Zoo's released "Medium" training split
  (hkust-nlp/SimpleRL-Zoo-Data at a pinned revision, the file written with
  the simpler prompt it gives Qwen2.5-0.5B), 8,139 problems. Read with
  pyarrow, which Kaggle's image has; it is not a project dependency.

A file whose sha256 differs from the pin is refused, so every run reads the
bytes the prediction named.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

from rl import tasks

GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"
GSM8K_SHA256 = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
MATH500 = ("HuggingFaceH4/MATH-500", "test.jsonl")
MATH500_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
MATH_L14 = (
    "hkust-nlp/SimpleRL-Zoo-Data",
    "simplelr_abel_level1to4/train.parquet",
    "50ec8f09045e785fd20c13a508820e77cccb4211",
)
MATH_L14_SHA256 = "b1e1bea2fd9ab4e5aef92730f72ebba565813057f7b0792c7ee0f1447da90e6d"
MATH_L14_N = 8139


def cache_dir() -> Path:
    d = Path(
        os.environ.get("NANOSERVE_RL_DATA", Path.home() / ".cache" / "nanoserve-rl")
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def _checked(data: bytes, want: str, what: str) -> bytes:
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ValueError(f"{what}: sha256 {got}, pinned {want}")
    return data


def _jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def gsm8k(split: str) -> list[tasks.Problem]:
    """GSM8K problems; the file is downloaded once into the cache."""
    path = cache_dir() / f"gsm8k_{split}.jsonl"
    if not path.exists():
        with urllib.request.urlopen(GSM8K_URL.format(split=split), timeout=60) as r:
            data = r.read()
        _checked(data, GSM8K_SHA256[split], f"gsm8k {split}")
        path.write_bytes(data)
    data = _checked(path.read_bytes(), GSM8K_SHA256[split], f"gsm8k {split}")
    return tasks.gsm8k_problems(_jsonl(data))


def math500() -> list[tasks.Problem]:
    """MATH-500 problems, answers normalized by tasks.math_normalize."""
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(MATH500[0], MATH500[1], repo_type="dataset")
    data = _checked(Path(p).read_bytes(), MATH500_SHA256, "MATH-500")
    return [
        tasks.Problem(r["problem"], tasks.math_normalize(r["answer"]))
        for r in _jsonl(data)
    ]


def math_l14_problems(rows) -> list[tasks.Problem]:
    """SimpleRL-Zoo's rows as problems: its question and its ground truth,
    normalized by tasks.math_normalize as MATH-500's answers are."""
    return [
        tasks.Problem(r["question"], tasks.math_normalize(str(r["gt_answer"])))
        for r in rows
    ]


def math_l14() -> list[tasks.Problem]:
    """MATH levels 1 to 4, SimpleRL-Zoo's training split for this model."""
    from huggingface_hub import hf_hub_download

    repo, name, rev = MATH_L14
    p = hf_hub_download(repo, name, repo_type="dataset", revision=rev)
    # the bytes are checked before pyarrow is imported, so a wrong file is
    # refused wherever the check runs
    _checked(Path(p).read_bytes(), MATH_L14_SHA256, "MATH levels 1-4")
    import pyarrow.parquet as pq

    rows = pq.read_table(p, columns=["question", "gt_answer"]).to_pylist()
    if len(rows) != MATH_L14_N:
        raise ValueError(f"MATH levels 1-4: {len(rows)} rows, pinned {MATH_L14_N}")
    return math_l14_problems(rows)
