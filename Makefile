# nanoserve — one-command reproducibility.
# POSIX-make compatible (works with macOS /usr/bin/make and GNU make).
#
#   make            # this help
#   make all        # regenerate every artifact + graph (memory, bench, plot)
#   make bench DEVICE=cuda   # run the sweep on a GPU instead of CPU

DEVICE ?= cpu

.PHONY: help install compare gguf serve test test-all bench plot memory trace roofline crossover scale scale-predict spec spec-batched prefix kvquant goodput noise cancel-chaos kernel-test kernel-bench cpp sched-replay latency storm graph-bench audit all clean

help:
	@echo "nanoserve targets:"
	@echo "  install    uv sync (creates .venv with torch, transformers, pytest, ruff)"
	@echo "  compare    nanoserve vs llama.cpp on this Mac, C in {1,8,32}, R runs -> results/compare.{json,md} and the README block"
	@echo "  gguf       fetch the fp16 GGUF the reference server loads (3.6 GB) -> models/"
	@echo "  serve      run the OpenAI-compatible server on :8000 (paged engine, auto device)"
	@echo "  test       fast test suite (uv run python -m pytest -q)"
	@echo "  test-all   full suite incl. slow equivalence oracle (RUN_SLOW=1)"
	@echo "  bench      engine x rate sweep -> results/sweep.json  (DEVICE=$(DEVICE))"
	@echo "  plot       results/sweep.json -> results/*.png"
	@echo "  memory     KV fragmentation ablation (no model) -> results/memory.json"
	@echo "  trace      replay the real Azure trace, all engines -> results/trace.json"
	@echo "  roofline   analytical throughput ceiling (no model)"
	@echo "  crossover  measured vs predicted decode crossover batch -> results/crossover.json"
	@echo "  scale      rerun the audit across model sizes (0.5B/1.5B/3B) -> results/scale.json"
	@echo "  spec       audit row 1: speculative decoding tokens/forward -> results/spec.json"
	@echo "  spec-batched  spec INSIDE the batch: measured win->loss crossover vs continuous"
	@echo "  prefix     audit row 2: prefix caching prefill savings -> results/prefix.json"
	@echo "  kvquant    audit row 3: KV quantization memory/quality -> results/kv_quant.json"
	@echo "  goodput    req/s meeting a TTFT+TPOT SLO, per engine -> results/goodput.json"
	@echo "  audit      run the whole audit (spec + prefix + kvquant)"
	@echo "  noise      noise-floor compare of two engines (N runs, 95% CI)"
	@echo "  all        memory + bench + plot (every artifact in one command)"
	@echo "  clean      remove generated results + caches"
	@echo ""
	@echo "Override the bench device with:  make bench DEVICE=cuda"

install:
	uv sync

R ?= 5
compare: gguf
	uv run python -m bench.compare --runs $(R)
	uv run python -m bench.fill_readme

gguf:
	@test -f models/qwen2.5-1.5b-instruct-fp16.gguf || { mkdir -p models && \
	  curl -L -o models/qwen2.5-1.5b-instruct-fp16.gguf \
	  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-fp16.gguf; }

serve:
	uv run python serve.py --engine paged --model Qwen/Qwen2.5-1.5B-Instruct --port 8000

test:
	uv run python -m pytest -q

test-all:
	RUN_SLOW=1 uv run python -m pytest -q

bench:
	uv run python -m bench.sweep --engines naive static continuous paged --rates 4 8 16 --n 64 --device $(DEVICE)

plot:
	uv run python -m bench.plot

memory:
	uv run python -m bench.memory_study --n 64 --block-size 16

trace:
	uv run python -m bench.trace_compare --device $(DEVICE) --n 32 --len-scale 16

roofline:
	uv run python -m bench.roofline

crossover:
	uv run python -m bench.crossover_study --device $(DEVICE) --batches 1 4 8 16 32 64 --seq-len 2048 --steps 12

scale:
	uv run python -m bench.scale_study --device $(DEVICE)

spec:
	uv run python -m bench.spec_study

spec-batched:
	uv run python -m bench.spec_cost
	uv run python -m bench.spec_batched_study --device $(DEVICE) --batches 1 2 4 8 16 32

prefix:
	uv run python -m bench.prefix_study

kvquant:
	uv run python -m bench.kv_quant_study

goodput:
	uv run python -m bench.goodput_study --rates 2 4 8 16 --n 48 --device $(DEVICE)

audit: spec prefix kvquant

noise:
	uv run python -m bench.repeat --compare continuous paged --runs 5 --rate 10 --n 24 --device $(DEVICE)

cancel-chaos:
	uv run python -m bench.cancel_chaos --cycles 3000 --engine --engine-cycles 20 --device $(DEVICE)

kernel-test:
	uv run python -m pytest tests/test_kernel_reference.py tests/test_kernel_equivalence.py -v

kernel-bench:
	uv run python -m bench.kernel_bench

scale-predict:
	uv run python -m bench.scale_predict

cpp:
	c++ -O3 -std=c++17 -shared -fPIC $$(uv run python -m pybind11 --includes) \
	  cpp/binding.cpp -o nanoserve_core$$(uv run python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))') \
	  $$(if [ "$$(uname)" = "Darwin" ]; then echo "-undefined dynamic_lookup"; fi)

sched-replay:
	uv run python -m bench.sched_replay

contention:
	c++ -O3 -std=c++17 -pthread cpp/bench_contention.cpp -o bench_contention

storm:
	uv run python -m bench.storm_study --device $(DEVICE)

graph-bench:
	uv run python -m bench.graph_bench --device $(DEVICE)

latency:
	uv run python -m bench.latency_study --engines paged paged_fused --device $(DEVICE)

all: memory bench plot

clean:
	rm -f results/*.png results/*.json
	rm -rf __pycache__ .pytest_cache
