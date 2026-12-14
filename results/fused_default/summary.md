| Concurrency | Order | vLLM tok/s | default tok/s | launch off tok/s | default/off | apart | default/vLLM | off/vLLM | TPOT default − off, ms | TTFT default, off, vLLM, ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | vllm first | 68.2 | 66.2 | 65.4 | 1.013 | yes | 0.971 | 0.959 | -0.19 | 40.2, 39.6, 27.1 |
| 1 | nanoserve first | 68.2 | 66.3 | 65.4 | 1.014 | yes | 0.973 | 0.959 | -0.19 | 39.0, 39.1, 26.1 |
| 8 | vllm first | 506.1 | 490.6 | 452.8 | 1.083 | yes | 0.969 | 0.895 | -1.34 | 80.9, 82.8, 49.9 |
| 8 | nanoserve first | 504.7 | 491.7 | 453.5 | 1.084 | yes | 0.974 | 0.899 | -1.35 | 79.8, 81.1, 54.1 |
| 32 | vllm first | 1442.3 | 1389.0 | 1309.5 | 1.061 | yes | 0.963 | 0.908 | -1.46 | 159.6, 161.7, 112.8 |
| 32 | nanoserve first | 1443.0 | 1374.1 | 1312.2 | 1.047 | yes | 0.952 | 0.909 | -1.38 | 176.2, 159.6, 126.4 |

| Item | Verdict |
|---|---|
| 1 | hit |
| 2 | hit |
| 3 | miss |
| 4 | hit |
| 5 | miss |
| 6 | miss |
| 7 | miss |
| 8 | hit |
| 9 | hit |
| 10 | hit |

decision: {"complete": true, "gate": true, "slower_in_each_order_at": [], "gain_claimed_at": [1, 8, 32], "default": "stays"}
