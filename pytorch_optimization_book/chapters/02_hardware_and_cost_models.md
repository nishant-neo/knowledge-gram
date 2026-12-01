---
title: "02 - Hardware and Cost Models"
tags: [hardware, roofline, memory, foundations]
---

# 02. Hardware and cost models

[Contents](../README.md) | [Previous](./01_execution_and_autograd_runtime.md) | [Next](./03_measurement_and_experiments.md)

## Begin with a budget, not an implementation

A cost model estimates what a computation must do before you choose how to implement it. It is intentionally simpler than the hardware. Its value is that it can reject implausible explanations and identify which measurement is worth taking.

The common budgets are arithmetic operations, bytes moved, number of launches, transfer volume, synchronization/dependency delay, and peak live memory. A useful first model states the dominant budget and the assumptions that would make it dominant.

"The GPU is fast" is not a model. "This FP32 vector operation performs one addition while transferring approximately 12 useful bytes per output, so memory movement should dominate at large sizes" is.

## Latency and bandwidth are different

**Latency** is time until an operation or dependency completes. **Bandwidth** is sustained data volume per unit time. A large sequential transfer may approach good bandwidth while a sequence of tiny dependent accesses achieves little useful throughput.

Similarly, high arithmetic throughput requires enough parallel independent work. A GPU with a high peak FLOP/s specification can be a poor match for many tiny operations separated by CPU decisions.

Do not mix units:

- A byte is eight bits.
- GB and TB commonly use decimal powers; GiB and TiB use powers of two.
- Milliseconds and microseconds differ by 1,000.
- FLOP/s measures operations per second, not individual clock cycles.
- A fused multiply-add is conventionally counted as two floating-point operations in matrix multiplication throughput.

Unit mistakes can produce a "performance improvement" larger than any implementation change.

## A simplified memory hierarchy

Data can reside in registers, shared/on-chip memory, caches, accelerator memory, host RAM, or storage. The hierarchy is not one uniform pool. Each level has different capacity, access behavior, and sharing rules.

Registers are close to executing workers, but excessive live values can reduce residency or spill to a slower level. Shared memory can enable cooperation and reuse within a workgroup, but occupies a limited per-compute-unit resource. Caches exploit locality without making arbitrary access patterns free.

A CPU-to-GPU transfer crosses another boundary, often much slower than device-local bandwidth. Repeatedly copying the same embedding table can dominate computation that would be cheap if the table remained resident.

This leads to two separate questions:

1. How many times does the algorithm logically need each value?
2. At which memory level does the implementation satisfy those uses?

Tiling often improves the second answer by reusing values near computation rather than reloading them from device memory.

## Arithmetic intensity and the roofline

Define arithmetic intensity:

$$
I = \frac{\text{useful floating-point operations}}{\text{bytes transferred at the modeled memory level}}.
$$

A simplified upper bound is:

$$
P_{\mathrm{attainable}} \leq
\min(P_{\mathrm{peak}}, B_{\mathrm{memory}} I).
$$

Equivalently, a lower-bound time estimate is the maximum of arithmetic time and memory time, before adding launches, dependencies, and other costs.

The memory level matters: intensity measured against DRAM traffic is not the same as intensity measured against cache traffic. "Useful bytes" estimates are not hardware-counter measurements.

The peak must also match the arithmetic path actually used. Vendor specifications list very different peaks for FP32 vector units, TF32, BF16/FP16 tensor cores, and dense versus structured-sparse modes. Using a reduced-precision tensor-core peak to judge an FP32 vector kernel misplaces the ridge point by a large factor.

### Worked example: vector addition

For `out = a + b` in FP32, each output nominally requires two four-byte reads and one four-byte write. There is one addition, so intensity is approximately `1/12` FLOP/byte.

For `N = 2^20`, useful traffic is 12,582,912 bytes. On a **hypothetical** device sustaining 1 TB/s for this traffic, the bandwidth-only time is about 12.58 microseconds. This ignores launch cost, cache effects, transaction inefficiency, and competing work; it is not a measured runtime or an attainable guarantee.

Making the addition instruction twice as fast will hardly matter if data movement dominates.

### Worked example: matrix multiplication

For dense multiplication `(M, K) @ (K, N)`, the conventional arithmetic count is approximately `2MNK`. An idealized FP32 traffic estimate that reads each input once and writes each output once is `4(MK + KN + MN)` bytes.

For square size 1,024, the arithmetic count is approximately 2.15 billion FLOPs, and ideal intensity is approximately 170.7 FLOP/byte. On a hypothetical device with 100 TFLOP/s compute and 1 TB/s memory bandwidth, the ridge point is `100e12 / 1e12 = 100` FLOP/byte, so that idealization is compute-limited.

Real kernels can reread tiles, encounter cache misses, use different precision paths, and incur workspaces. The estimate explains the value of reuse; it does not prove a specific library reaches the bound.

This standalone standard-library calculation reproduces the arithmetic:

<!-- book-test: stdlib -->
```python
import math

n = 2**20
bandwidth = 1e12
vector_bytes = 12 * n
assert math.isclose(vector_bytes / bandwidth * 1e6, 12.582912)

side = 1024
flops = 2 * side**3
ideal_bytes = 4 * (3 * side**2)
intensity = flops / ideal_bytes
compute_seconds = flops / 100e12
memory_seconds = ideal_bytes / bandwidth
assert compute_seconds > memory_seconds
print("Matmul intensity:", intensity, "FLOP/byte")
print("Idealized time lower bound:", max(compute_seconds, memory_seconds))
```

## Coalescing, parallelism, and occupancy

Nearby workers accessing nearby addresses can allow the hardware to combine memory transactions efficiently. A strided logical view may preserve correctness while using memory bandwidth poorly.

Occupancy describes resident work relative to a hardware limit. It is a means of exposing enough work to hide latency, not a universal objective to maximize. A kernel with more reuse and lower occupancy can outperform one with maximum occupancy and excessive memory traffic.

Likewise, a larger tile can reduce repeated loads but require more registers and shared memory. The optimum is not "largest tile that compiles." It depends on dimensions, dtype, target architecture, and how much parallelism remains.

NVIDIA warps and AMD wavefronts are hardware execution groupings; their details are target-specific. Triton's logical tile dimensions do not directly declare one thread per element; [chapter 15](./15_triton_programming_model.md) develops that mapping.

## Application-level bounds: Amdahl and pipeline stages

If a fraction `p` of total time speeds up by factor `s` and everything else is unchanged:

$$
S = \frac{1}{(1-p)+p/s}.
$$

If 60% of runtime improves by 4x, total speedup is about 1.82x, not 4x. This is why profiling and an end-to-end objective come before custom kernels.

For a serial pipeline with stages taking 8, 4, and 6 ms, per-item latency is 18 ms. With sufficient buffering, independent resources, and correct overlap, steady-state throughput might be bounded by the slowest stage, 8 ms per item. First-item latency remains different, and real dependencies or shared resources may prevent that ideal overlap.

An optimization can therefore:

- Reduce first-item latency without changing steady-state throughput.
- Improve throughput while increasing queueing latency.
- Save memory and enable a larger batch, indirectly improving utilization.
- Move the bottleneck to a previously hidden stage.

Always restate the bound after a major change.

## Exercises

1. Estimate useful FP16 traffic for adding two vectors of 10 million elements. Does halving bytes guarantee a 2x application speedup?
2. A stage is 10% of runtime. What is the greatest possible speedup if it becomes free?
3. Why can increasing tile size hurt a matrix kernel despite increasing reuse?
4. Which pipeline stage should you investigate first if decode takes 15 ms, transfer 2 ms, and compute 4 ms with no overlap?

### Solutions

1. Approximately 60 million bytes: two reads and one write at two bytes each. A 2x speedup is not guaranteed because launches, non-memory work, actual traffic, and other stages remain.
2. `1 / 0.9`, approximately 1.11x. Eliminating a small fraction cannot dramatically change the total.
3. It can exhaust registers/shared memory, lower useful residency, spill, or produce too few parallel programs.
4. Decode, subject to confirming representative measurements. Halving compute saves only 2 ms from the 21 ms serial total; halving decode saves 7.5 ms.

## Summary

Estimate FLOPs, bytes, launches, and dependencies in consistent units. Use bounds to prioritize, not to manufacture benchmark results. Good hardware reasoning tells you what to measure next and why a seemingly clever change might not matter.

## Official reading

- [CUDA C++ best practices: performance metrics](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#performance-metrics)
- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Triton matrix multiplication tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/03-matrix-multiplication.py)
