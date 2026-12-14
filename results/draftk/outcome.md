| Item | version 3 (scored) | version 2 |
|---|---|---|
| 1 | held | held |
| 2 | missed | missed |
| 3 | held | held |
| 4 | held | held |

| Session | Concurrency | Order | nanoserve tok/s (runs) | mean | vLLM tok/s (runs) | mean | nanoserve / vLLM | verdict |
|---|---|---|---|---|---|---|---|---|
| version 3 (scored) | 1 | vllm first | 240.0, 240.9, 240.0, 240.1, 240.0 | 240.2 | 247.8, 250.0, 244.8, 248.1, 246.0 | 247.3 | 0.971 | level |
| version 3 (scored) | 1 | nanoserve first | 239.3, 241.2, 240.2, 240.2, 240.3 | 240.3 | 238.1, 247.0, 247.3, 246.4, 247.1 | 245.2 | 0.980 | level |
| version 3 (scored) | 4 | vllm first | 535.0, 530.6, 538.2, 537.6, 532.2 | 534.7 | 535.9, 575.3, 573.3, 578.7, 577.1 | 568.0 | 0.941 | level |
| version 3 (scored) | 4 | nanoserve first | 536.0, 529.3, 538.3, 541.0, 530.1 | 534.9 | 531.1, 571.2, 573.6, 579.5, 573.6 | 565.8 | 0.946 | level |
| version 2 | 1 | vllm first | 251.3, 247.6, 246.0, 246.2, 245.4 | 247.3 | 253.2, 259.4, 254.8, 254.2, 253.3 | 255.0 | 0.970 | behind |
| version 2 | 1 | nanoserve first | 247.1, 246.7, 244.6, 245.9, 244.5 | 245.8 | 248.1, 254.1, 253.9, 252.5, 252.4 | 252.2 | 0.974 | behind |
| version 2 | 4 | vllm first | 560.4, 562.0, 557.5, 558.8, 555.6 | 558.8 | 556.8, 603.5, 603.2, 599.4, 599.7 | 592.5 | 0.943 | level |
| version 2 | 4 | nanoserve first | 562.3, 558.5, 553.3, 558.5, 553.1 | 557.1 | 558.0, 602.5, 597.9, 601.0, 595.6 | 591.0 | 0.943 | level |

| Session | Server | tokens/step (all four files) | step ms at c1 (10 runs) |
|---|---|---|---|
| version 3 (scored) | nanoserve | 5.447 | 21.34 |
| version 3 (scored) | vllm | 5.204 | 20.16 |
| version 2 | nanoserve | 5.447 | 20.85 |
| version 2 | vllm | 5.204 | 19.55 |

| Session | Concurrency | Order | Server | TTFT p50 ms by run | TPOT p50 ms by run |
|---|---|---|---|---|---|
| version 3 (scored) | 1 | vllm first | vllm | 85.7, 47.6, 48.0, 48.5, 47.5 | 3.34, 3.43, 3.52, 3.45, 3.50 |
| version 3 (scored) | 1 | vllm first | nanoserve | 66.3, 66.0, 65.3, 65.7, 66.2 | 3.46, 3.43, 3.43, 3.43, 3.44 |
| version 3 (scored) | 1 | nanoserve first | nanoserve | 65.9, 65.6, 66.1, 65.4, 65.4 | 3.45, 3.42, 3.43, 3.43, 3.43 |
| version 3 (scored) | 1 | nanoserve first | vllm | 92.1, 48.6, 48.1, 48.1, 48.6 | 3.46, 3.49, 3.46, 3.49, 3.47 |
| version 3 (scored) | 4 | vllm first | vllm | 148.9, 101.5, 101.3, 101.0, 100.7 | 5.97, 5.75, 5.79, 5.77, 5.76 |
| version 3 (scored) | 4 | vllm first | nanoserve | 93.9, 96.1, 94.6, 94.9, 96.0 | 6.05, 6.05, 5.97, 6.00, 6.04 |
| version 3 (scored) | 4 | nanoserve first | nanoserve | 93.3, 96.1, 92.1, 93.3, 96.7 | 6.01, 6.07, 5.99, 5.94, 6.07 |
| version 3 (scored) | 4 | nanoserve first | vllm | 146.9, 102.5, 102.2, 101.2, 101.5 | 6.04, 5.80, 5.90, 5.74, 5.82 |
| version 2 | 1 | vllm first | vllm | 84.5, 46.1, 47.6, 47.3, 48.1 | 3.28, 3.31, 3.37, 3.38, 3.42 |
| version 2 | 1 | vllm first | nanoserve | 58.7, 60.5, 61.8, 61.7, 62.3 | 3.32, 3.34, 3.37, 3.35, 3.38 |
| version 2 | 1 | nanoserve first | nanoserve | 60.7, 61.0, 61.9, 61.5, 62.2 | 3.37, 3.35, 3.38, 3.36, 3.37 |
| version 2 | 1 | nanoserve first | vllm | 87.1, 47.7, 47.6, 47.3, 47.6 | 3.35, 3.38, 3.39, 3.41, 3.39 |
| version 2 | 4 | vllm first | vllm | 139.1, 96.6, 96.0, 96.9, 97.1 | 5.79, 5.52, 5.53, 5.55, 5.58 |
| version 2 | 4 | vllm first | nanoserve | 88.4, 87.6, 88.7, 87.5, 89.9 | 5.74, 5.73, 5.77, 5.79, 5.77 |
| version 2 | 4 | nanoserve first | nanoserve | 86.5, 87.5, 89.9, 88.4, 88.5 | 5.76, 5.77, 5.81, 5.79, 5.85 |
| version 2 | 4 | nanoserve first | vllm | 136.1, 96.9, 98.2, 96.9, 98.0 | 5.82, 5.54, 5.63, 5.54, 5.59 |

| Session | Concurrency | Server | SM clock MHz during runs, mean (range over 10 runs) | nanoserve / vLLM | power W | throttle (share of samples) |
|---|---|---|---|---|---|---|
| version 3 (scored) | 1 | nanoserve | 1,015 (990 to 1,029) | 0.903 | 65.6 | sw_power_cap (0.98) |
| version 3 (scored) | 1 | vllm | 1,124 (1,090 to 1,231) |  | 66.2 | sw_power_cap (0.98) |
| version 3 (scored) | 4 | nanoserve | 1,079 (1,051 to 1,132) | 0.927 | 65.2 | sw_power_cap (0.96) |
| version 3 (scored) | 4 | vllm | 1,164 (1,145 to 1,186) |  | 65.4 | sw_power_cap (0.96) |
| version 2 | 1 | nanoserve | 1,128 (1,094 to 1,181) | 0.916 | 66.6 | sw_power_cap (0.98) |
| version 2 | 1 | vllm | 1,232 (1,188 to 1,316) |  | 67.3 | sw_power_cap (0.98) |
| version 2 | 4 | nanoserve | 1,204 (1,182 to 1,226) | 0.944 | 66.4 | sw_power_cap (0.96) |
| version 2 | 4 | vllm | 1,275 (1,251 to 1,291) |  | 66.8 | sw_power_cap (0.96) |
