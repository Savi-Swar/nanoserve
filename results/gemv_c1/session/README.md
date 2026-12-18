# The gemv-c1 session (docs/gemv_c1.md)

- Host: Modal T4C4 (Tesla T4, 4 cores, 16 GB), free credits, spend limit $0.
- Call `fc-01MA55FMTW9R7407V88A55FKCQ`, spawned 2026-12-18 18:09:01Z from
  `scripts/t4_gemv_c1.py` at `0c67b79` unmodified (pin `f8235aa4dc04`);
  the prediction was pushed at 18:08:47Z.
- Fetched 18:44:14Z with `gpu_spawn.py fetch`: bundle `t4_gemv_c1_out.tar.gz`,
  70,423 bytes, sha256
  `32c8ad49c4d63ea979d113264ae5ed0fb05353e97506ea673f9b7194359d1905`.
  This folder is that bundle unpacked, byte for byte (`diff -rq` clean),
  plus this README.
- Setup 1.7 minutes; the parts 28.6 (`done.result.json`), every part rc 0.
- Cost: Modal metered $19.35 before, $19.85 after, all in credits; billed $0.
- Scored by `python -m bench.gemv_c1_summary results/gemv_c1/session --ref
  f8235aa4dc04 --out results/gemv_c1/summary.json`.
