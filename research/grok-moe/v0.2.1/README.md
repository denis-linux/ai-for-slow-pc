# Grok-1 Sparse MoE v0.2.1

Denis Konovalov — CPU synthetic experiment, JAX 0.12.1.

`kernels.py` preserves the grouped FFN and per-row JIT implementations from the experiment. It is an extracted source snapshot, not an upstream patch or the complete benchmark.

30/30 configurations passed the experiment's FP64-reference tolerances. FP32, hidden 1024, FFN 2048, one token: original 152.145 ms, dense JIT 109.946 ms, sparse JIT 5.171 ms (29.423x and 21.262x respectively). BF16 same shape: 77.508 ms original, 5.273 ms sparse JIT (14.698x). Total process peak RSS 2705108 KiB; elapsed 6:04.92.

Limitations: synthetic weights, single CPU device, no full-model or distributed validation. X64 was enabled during timing and may change original intermediate dtypes. BF16 is not bitwise equivalent. The reported FASTEST_PATH excluded sparse_v1, which won some cases. Preserve v0.1. Complete local benchmark and raw logs must still be archived from the test machine before claiming reproducibility.

Upstream: https://github.com/xai-org/grok-1
