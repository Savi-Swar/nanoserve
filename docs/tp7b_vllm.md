# A 7B model against vLLM on two T4s, at concurrency 32

## Why, and which form of the row

The roadmap's 7B row asks for 90% of vLLM's throughput at concurrency 32 on
one GPU. Its end state asks for parity on a 7B to 8B model "on 1 to 2
GPUs". The one-GPU form cannot run here: Qwen2.5-7B-Instruct is 15.2 GB in
fp16, and a T4 has 16 GB. The cards this project can use without spend
(Kaggle's) are T4s. So this row measures the two-GPU form: both engines
split the model over Kaggle's two T4s with tensor parallelism.

- nanoserve: `serve.py --tp 2` with the engine's defaults for the compiled
  CUDA-graphed engine (`nanoserve_default_tp` in `bench.compare`:
  `paged_fused_graph_compiled`, the captured prefill, the tensor-core
  attention kernel, prefill-first admission and the idle-step skip;
  docs/tp_graph.md).
- vLLM 0.34.0: `--tensor-parallel-size 2` (`vllm_tp_nopc`).

## Like for like

What both arms share:

- **Model and dtype:** the same model at the same pinned revision
  (a09a35458c702b33eeacc393d103063234e8bc28), read by both from one
  downloaded snapshot, in fp16.
- **KV pool:** the same, in 16-token blocks per GPU. nanoserve's pool for
  the cell (`bench.compare.nanoserve_blocks`: room for a 128-token prompt
  plus the 128-token budget for every slot, plus 32 blocks of slack, so 576
  blocks at concurrency 32) is given to vLLM with `--block-size 16
--num-gpu-blocks-override`. That replaces the pool vLLM would size from
  its memory fraction.
- **Prefix cache:** off in both. nanoserve's default arm has none, and vLLM
  is started with `--no-enable-prefix-caching`.
- **Batch:** at most 32 sequences (`--max-batch` and `--max-num-seqs`).
- **Client and prompts:** the same `bench.compare` client, short prompts,
  128 tokens per request with EOS ignored. Greedy at temperature 0, with
  vLLM's own sampling defaults (`--generation-config vllm`,
  `repetition_penalty` 1.0 in every request).
- **Rounds:** both orders.

vLLM keeps its `--max-model-len 2048`. nanoserve has no such flag, and its
limit per request is the block pool. No request here is longer than 256
tokens, so the limit never applies.

## The rehearsal (unscored)

`scripts/kaggle_tp7b_rehearsal.py` runs once before any prediction is
written. It is exploration: it shows whether vLLM's tensor parallel runs on
Kaggle's two T4s, how long each 7B server takes to start, each arm's tok/s,
and how far the two engines' greedy texts agree. Its tests part also runs
the CUDA launch-count test held from the int8 row
(`test_int8linear_launches_the_kernel_once_per_decode_call_on_cuda`).

If vLLM's tensor parallel does not run there, the row is written up as not
measured: vLLM TP=2 on Kaggle 2xT4. There is no hunt for workarounds past
the cap.
