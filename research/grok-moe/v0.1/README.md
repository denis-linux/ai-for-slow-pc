# Grok-1 Sparse MoE v0.1

Author: Denis Konovalov

## Objective

Reduce redundant expert computations in the original
Grok-1 reference MoE implementation.

## Hardware

Intel Xeon E5-2697 v4
64 GB RAM
CPU-only, JAX 0.12.1

## Results

Hidden size: 1024
FFN size: 2048

FP32:
- Single token: 3.864x speedup
- 32 tokens: 1.220x speedup
- 128 tokens: 1.590x speedup
- Concentrated routing: 4.913x speedup

BF16:
- Single token: 2.132x speedup
- 32 tokens: 1.003x speedup
- 128 tokens: 1.063x speedup
- Concentrated routing: 3.378x speedup

All 16 numerical correctness tests passed
within the specified tolerances.

## Limitations

- Synthetic MoE block, not full-model inference.
- Small matrices suffer substantial performance regressions.
- BF16 results are not bitwise identical.
- Python dispatch and grouping overhead remain.
- Distributed shard_map compatibility is not validated.
- Algorithmic novelty has not been established.

## Next steps

- Unified JIT execution.
- Adaptive dense/sparse dispatch.
- Larger matrix benchmarks.
- Memory consumption measurements.
- Distributed execution compatibility.

## Upstream

https://github.com/xai-org/grok-1

Original Grok-1 source: Copyright 2024 X.AI Corp.
Apache License 2.0.
