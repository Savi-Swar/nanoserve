| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 66.1 (65.3–66.8) | 31 (31–33) | 35 (33–38) | 15.0 (14.8–15.2) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 59.3 (57.5–60.5) | 46 (46–46) | 48 (48–49) | 16.6 (16.2–17.1) | 90% |
| 1 | nanoserve/paged_fused_graph_compiled+prefix | 59.6 (58.6–60.6) | 47 (46–47) | 51 (50–53) | 16.5 (16.2–16.8) | 90% |
| 8 | vllm/cuda | 480.9 (478.4–482.8) | 59 (57–61) | 83 (78–90) | 16.3 (16.2–16.3) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 426.2 (423.9–427.8) | 123 (122–125) | 140 (132–145) | 17.9 (17.8–18.0) | 89% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 424.0 (417.7–427.5) | 122 (121–124) | 191 (130–301) | 17.9 (17.8–18.0) | 88% |
| 32 | vllm/cuda | 1306.9 (1305.8–1308.9) | 131 (128–134) | 186 (180–190) | 23.4 (23.4–23.5) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 1190.6 (1185.0–1196.5) | 275 (271–281) | 311 (303–321) | 24.8 (24.7–25.0) | 91% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1034.4 (961.2–1075.3) | 592 (439–668) | 1053 (686–1745) | 24.8 (24.7–25.0) | 79% |

Noise floor: the reference against itself spreads up to 2.4% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.3) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 90% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled / vllm/cuda = 89% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled / vllm/cuda = 91% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/8; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/8; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 8/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/32; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 26/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/32; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 26/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
