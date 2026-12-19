# The T4 skinny-GEMM table as the default (2026-12-19)

## What changed

With `NANOSERVE_GEMV_TABLE` unset, a paged engine on a Tesla T4 (compute
capability 7.5) now loads the committed T4 dispatch table,
[results/gemv_dispatch_t4.json](../results/gemv_dispatch_t4.json). It routes
each decode projection whose shape is in the table to the Triton skinny
GEMM, and everything else to cuBLAS (`server/decode_gemm.py`,
`server/kernels/skinny_gemm.py`). Before this change the table ran only
when the variable named it.

- `NANOSERVE_GEMV_TABLE=0` turns it off. So do `off`, `false`, `no` and the
  empty string.
- `NANOSERVE_GEMV_TABLE=<path>` names another table, as before.
- No other device gets a table by default. That includes other sm75 cards
  and every other GPU.
- The default also stays off for tensor parallel (the worker ranks would
  not swap), a pipeline-sharded model, LoRA adapters, and any model with
  none of the table's projection shapes. The table was built for
  Qwen2.5-1.5B-Instruct (see "One model's gate" below).
- The server's info shows which way it went: `decode_gemm` reports
  `gemv_table_entries`, `gemv_modules`, `gemv_table_default` and a note
  when the default stayed off.

## The evidence

No new GPU run was made for this change. The default applies the setting
the 2026-12-18 session measured, the same table file (git blob
`22b0fa19`, pinned in `tests/test_gemv_default.py`), on the same engine
([prediction and outcome](gemv_c1.md#2026-12-18-the-outcome)):

- **Token gate.** In process on a T4, the default engine with the table
  against the same engine without it: Qwen2.5-1.5B-Instruct, 128 tokens,
  three runs, batches 1, 2, 4 and 8. Every row was token-exact: 1 of 1,
  2 of 2, 4 of 4 and 8 of 8, with 13 table cells and 197 modules swapped
  ([gate](../results/gemv_c1/session/gemv_gate.json)).
  `tests/test_gemv_default.py` pins the gate file and checks each row.
- **Served.** At concurrency 1 the table served 72.49 and 72.50 tok/s
  against vLLM's 68.70 and 68.70, 1.055 times, ranges apart in both
  orders. Without the table the same engine served 0.979 of vLLM's. At
  concurrency 8 the table changed nothing: 1.000 and 1.001 of the engine
  without it.

## What it does not show

- **Greedy text changes on some prompts.** Served at concurrency 1, one
  of the 8 prompts (prompt 1) decodes to different text with the table,
  the same way in every run of both orders. At concurrency 8, 29 and 31 of
  32 prompts match. The gate's rows were all identical. The skinny kernel
  sums in a different order than cuBLAS, so a near-tie can flip. A T4 user
  who needs the earlier text sets `NANOSERVE_GEMV_TABLE=0`.
- **Part of the gain may come through the clock.** Every arm ran at the
  T4's 70 W cap. At concurrency 1 the table's server held 81 and 93 MHz
  more than the engine without it, and the session cannot separate the
  two.
- **One model's gate.** The table is keyed by projection shape, not by
  model. A model with none of its shapes runs as before. A model with the
  same shapes gets the table without a gate of its own: Qwen2-1.5B and
  the other Qwen2.5 1.5B checkpoints (hidden 1536, intermediate 8960,
  k/v width 256, vocabulary 151936). Only Qwen2.5-1.5B-Instruct was
  gated and measured; `NANOSERVE_GEMV_TABLE=0` gives the others their
  earlier setting.
- **No deploy.** The public endpoint on :8790 runs on a Mac and gets no
  table.
