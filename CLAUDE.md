# nanoserve

From-scratch LLM inference server (Python + PyTorch). Read `DESIGN.md` first:
architecture as it is, the quarter plan, and the benchmark methodology.

## Commands

- `make install` or `uv sync`: create `.venv` with torch, transformers, pytest, ruff.
- `uv run python -m pytest -q`: fast tests (no download): every CPU engine and the real `InferenceService` over a random 2-layer model (`tests/tiny.py`, `tests/test_engines_tiny.py`), plus `tests/test_readme_numbers.py` (every README number mapped in `tests/readme_numbers.json` to a committed result) and `tests/test_readme_refs.py`. `RUN_SLOW=1` adds the token-exactness oracles (load the 0.5B on CPU): `tests/test_equivalence.py`, `tests/test_stress_equivalence.py`, `tests/test_prefix_equivalence.py`, `tests/test_constrained_decoding.py` (schema-valid JSON through the service), `tests/test_spec_draft.py` (draft-model speculation exact, service path), `tests/test_weight_quant_model.py` (int8/int4 quality gates; batching exact over a quantized model).
- `uv run ruff check . && uv run ruff format --check .`: whole-tree lint and format, as CI runs them.
- `uv run python -m bench.regression --check`: CI's perf job, a model-free gate (paged-KV fragmentation metrics, allocator ops/s) against its committed baseline.
- `make cpp`: build the pybind11 C++ extension (CI builds it so `tests/test_cpp_*` run).
- `uv run python -m bench.fill_readme --check`: the README benchmark block matches `results/compare.json`, or holds the pending notice while that file is absent.
- `make serve`: OpenAI-compatible server on :8000 (`/v1/completions`, `/v1/chat/completions`, `/v1/models`, plus native `/generate`, `/metrics`, `/healthz`, `/info` (effective device and dtype; `bench.compare` records it per cell)). `--prefix-cache` turns on block-level prefix sharing in the paged engine.
- `make compare` (`R=5` default): the README benchmark table, nanoserve vs llama.cpp on this Mac. Needs `brew install llama.cpp` and `make gguf` (3.6 GB download). Writes `results/compare.json` and `results/compare.md`; `bench.fill_readme` pastes the block. Contended runs are kept out of `results/` (`results/compare_logs/` is ignored).
- `python -m bench.compare --servers nanoserve --concurrency 8 --runs 3 --label <name>`: one cell while iterating on the engine.
- `python -m bench.constrained_suite --cases 1000 --device mps`: the schema-violation suite for constrained decoding (`response_format: json_schema`); exits non-zero on any violation. `--cases 12 --device cpu --model Qwen/Qwen2.5-0.5B --label smoke` is the daytime smoke.
- `python -m bench.spec_draft_study --device mps --runs 5`: draft-model speculative decoding (0.5B-Instruct drafting for 1.5B-Instruct) vs plain greedy, per prompt group; serve it with `serve.py --engine spec_draft --draft-model Qwen/Qwen2.5-0.5B-Instruct`. `--lookup 3 --label hybrid` (serve: `--draft-lookup 3`) tries prompt lookup before the draft model.
- `python -m bench.weight_quant_study --device mps`: weight-only int8/int4 (`serve.py --quant int8|int4`) vs unquantized: bytes, perplexity, top-1 agreement, decode tok/s at B=1 and 8. Quantized rows in `bench.compare` (`--quant`) must be paired with a GGUF of the same precision.
- `python -m bench.tp_check --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --batch 4 --max-tokens 16 --label smoke`: tensor parallel on two gloo ranks, greedy agreement and step time (`--tp 2` on two GPUs); serve it with `serve.py --tp 2`, which also takes the CUDA-graphed engines.
- `python3 scripts/repro_t4.py` (`NANOSERVE_PARTS=...`): the GPU results against vLLM, one part at a time, on an NVIDIA card; no secrets. `scripts/kaggle_*.py` are Kaggle kernels and `scripts/l4_*.py` self-contained wrappers uploaded to a GPU host, each pinned to a commit and scored by a `bench/*_summary.py` where the run has one. A README result from them follows the doc's prediction, pushed before the run.

## Rules that matter here

- Every README number comes from a script and carries its spread. Do not hand-edit a number. A number outside the generated block needs an entry in `tests/readme_numbers.json` pointing at a committed file, or the fast tests fail.
- A change is a speedup only when its min-max range does not overlap the baseline's. Otherwise write "within noise".
- Equivalence first: any engine change must keep the greedy output token-exact against naive (`tests/test_equivalence.py`).
- Apple Silicon runs MPS fp16 (token-exact vs CPU fp32 greedy on torch 2.15); bf16 is not exact and stays off. CUDA runs fp16. CPU fp32.
- T4 and vLLM numbers in the README are prior measurements on other hardware; label them so.
- Benchmarks only on a quiet machine: no sibling builds or benchmarks, no other model server (Ollama loads models onto the same GPU), nothing above 50% CPU or 1 GB resident. `bench/compare.py` waits and flags; a CONTENDED table never goes in the README.

## Layout

`server/` engines, KV substrates, HTTP service. `bench/` load generators, metrics, studies, `compare.py`. `tests/` fast tests and the guarded oracle. `docs/` writeups. `results/` committed JSON and the benchmark table. `models/` (gitignored) GGUF weights for the reference server.
