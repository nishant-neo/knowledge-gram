---
title: "02 - Hardware and Cost Models"
tags: [hardware, roofline, memory, foundations]
---

# 02. Hardware and cost models

[Contents](../README.md) | [Previous](./01_execution_and_autograd_runtime.md) | [Next](./03_measurement_and_experiments.md)

## Begin with a budget, not an implementation

In [chapter 01](./01_execution_and_autograd_runtime.md), the first layer of our classifier took 32 rows of four features and produced 32 rows of eight scores. The row loop and the batched call both need 256 dot products of length four. Using the usual matrix-multiplication convention of two FLOPs per multiply-add, that's about 2,048 FLOPs before counting the bias separately. In FP32, reading the inputs, weights, and bias once and writing the result once would account for $512 + 128 + 32 + 1{,}024 = 1{,}696$ logical bytes. That's an idealized footprint, not a measurement of traffic at any level of memory. It deliberately omits costs such as the row loop's stacking step.

Neither count tells us how long the layer takes. The batched version might save repeated dispatch; it might reuse weights better; and this tiny problem may not have enough work to use a large GPU well. To distinguish these explanations, we'll build a model for how arithmetic, memory movement, and fixed overhead contribute to time.

A cost model estimates what a computation must do before you choose how to implement it. It is intentionally simpler than the hardware. Its value is that it can reject implausible explanations and identify which measurement is worth taking.

The common budgets are arithmetic operations, bytes moved, number of launches, transfer volume, synchronization/dependency delay, and peak live memory. A useful first model states the dominant budget and the assumptions that would make it dominant.

"The GPU is fast" is not a model. "This FP32 vector operation performs one addition while transferring approximately 12 useful bytes per output, so memory movement should dominate at large sizes" is.

On a first read, [start with the difference between latency and bandwidth](#latency-and-bandwidth-are-different), then [count the bytes for one vector addition](#worked-example-vector-addition). Use the [ReLU example](#coalescing-parallelism-and-occupancy) to see why counting useful bytes isn't the same as counting what the GPU fetches. You can return to the roofline formula and the optional sector counts after those examples make sense.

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

Follow one classifier weight. It might start in a file, move into CPU memory when you load the model, and get copied into GPU memory when you move the model to the device. When a GPU thread actually uses it, a load can hit in **cache** (a nearby copy managed by the hardware), and the thread can hold a value it is using in a **register** (small, fast storage for its working values).

```text
model file -> CPU memory -> GPU memory -> a GPU worker's working values
            load model    move model    load a value, possibly through cache
```

These are different places to keep data, not separate steps that every operation repeats. Leaving the model on the GPU between requests avoids moving its weights from the CPU each time. It does not mean every weight stays in a register or cache between requests. A kernel can also deliberately use **shared memory**, a small on-chip workspace available to threads in the same block.

The closer storage is to the arithmetic, the less of it is available. If a kernel keeps too many values at once, extra values may **spill** from registers into slower storage, or fewer groups of threads may fit on the hardware together. We'll unpack that trade-off in the occupancy example below.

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

Think of the GPU as having two speed limits: how fast it can do arithmetic and how fast it can move the data that arithmetic needs.

- $P_{\mathrm{peak}}$ is the **peak compute rate** for the type of arithmetic the operation uses, in **FLOP/s**.
- $B_{\mathrm{memory}}$ is the **bandwidth** at the memory level we're modeling (for example, GPU DRAM), in **bytes/s**. Use the same memory level when counting bytes for $I$.
- $P_{\mathrm{attainable}}$ is the **compute rate the operation can actually reach**, in **FLOP/s**.

Multiplying bandwidth by intensity converts the data-movement limit into a compute limit: `(bytes/s) × (FLOP/byte) = FLOP/s`. Now both limits have the same units, so the smaller one sets the ceiling:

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

**Pause and predict:** On that same hypothetical device, which change lowers this particular 12.58-microsecond estimate: doubling the compute rate or doubling memory bandwidth?

<details markdown="1">
<summary>Check which resource the estimate counts</summary>

Doubling bandwidth halves the estimate to about 6.29 microseconds; doubling compute rate leaves it unchanged. The estimate is `bytes ÷ bytes per second`. This doesn't predict a twofold measured speedup: launch time, computation, and the difference between estimated and actual traffic can still matter.

</details>

Making the addition instruction twice as fast will hardly matter if data movement dominates.

### Worked example: matrix multiplication

> **Dense matrix multiplication `(M, K) @ (K, N)` is conventionally counted as `2 × M × N × K` FLOPs.** Each of the `M × N` output entries is a dot product of length `K`: `K` multiplications and `K − 1` additions. The conventional `2MNK` count approximates `MN(2K − 1)` and treats a fused multiply-add as two floating-point operations. **FLOPs** count the work; **FLOP/s** measure the rate.

An idealized FP32 traffic estimate that reads each input once and writes each output once is `4(MK + KN + MN)` bytes.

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

Go back to the [classifier's ReLU](./01_execution_and_autograd_runtime.md#1-follow-modelfeatures-into-pytorch). It takes a table of 32 rows with 8 values in each row. For each value, the GPU reads it, replaces it with zero if it's negative, and writes the result. No value depends on any other. Say we give each value to a different GPU thread, or worker.

That tells us **what** work to do, but not **how** to organize it. Let's make three decisions in order: which values go to neighboring threads, how we distribute those threads across the GPU, and what the GPU can do when some threads are waiting.

### 1. Put nearby reads together: Coalescing

Assume the table is stored row by row. Number the values by their position in memory. The first row contains positions `0` through `7`; the second contains `8` through `15`; the third starts at `16`.

```text
Across a row:  0, 1, 2, 3, 4, ...
Down a column: 0, 8, 16, 24, 32, ...
```

In either assignment, each thread reads one number. But the GPU can fetch a chunk of nearby values together. If neighboring threads ask for those nearby values in the same load instruction, more of the fetched chunk is useful to the group. When their addresses are spread out, the GPU may need more chunks for the same number of requested values. **Coalescing** is the GPU combining those threads' memory requests this way.

### 2. Give enough parts of the GPU something to do: Parallelism

Now assume we picked the nearby reads. Does that mean the whole GPU will help? Not necessarily. We have 256 threads. If we package them into groups of 128, we get just **two groups**, called **thread blocks**.

An NVIDIA GPU contains many **streaming multiprocessors (SMs)**. An SM is a hardware unit with its own instruction schedulers and arithmetic units, not a single core or a software thread. A whole block is assigned to one SM, and an SM can hold multiple blocks if it has enough resources. So our two blocks can use at most two SMs, even if the GPU has dozens. See the [GPU terminology reference](../appendices/a_glossary_and_math.md#gpu-terminology) for how threads, warps, blocks, and SMs fit together.

That's a different problem from coalescing: the two blocks could read memory efficiently while the rest of the GPU has nothing to do. Our toy ReLU is that small. If we give the *same* operation a much bigger batch, there are more independent values to split into blocks.

### 3. Keep other work available while a group waits: Occupancy

**A block is the group assigned to one SM. A warp is a smaller group of 32 threads within that block that NVIDIA hardware schedules together.** In our example, we chose 128 threads per block when launching the kernel; the hardware groups them into warps:

```text
256 threads -> 2 blocks of 128 threads
               Each block -> 4 warps of 32 threads
```

The two blocks can run on different SMs, but all four warps of a given block run on the same SM.

Now imagine the bigger batch and look at just one SM. One warp might have asked for its ReLU inputs and be waiting for them to arrive. If another warp on that SM is ready, the SM can run instructions from it instead of sitting idle. The waiting warp still has resources reserved so it can resume. We call such a warp **resident**.

**Occupancy** compares how many warps are resident on an SM with how many it could hold at most. More resident warps can give the SM more chances to find one that's ready. But if *all* of them are waiting, high occupancy doesn't mean the SM is doing useful work. This is why occupancy is not a speed score.

> **Keep the three questions separate:** Are neighboring reads fetched together? Do we have enough blocks to spread across the GPU? On each SM, is there other work to run while a warp waits?

<details markdown="1">
<summary>Optional: Put numbers on the memory and occupancy examples</summary>

- **Memory.** Start the ReLU table on a 32-byte boundary and assume FP32 values (4 bytes each). In the 32-byte sector model used for global-memory accesses on NVIDIA GPUs of compute capability 6.0 and later, a *sector* is a 32-byte chunk. A warp reading 32 consecutive values touches **4 sectors**. A warp reading the first value of each of the 32 rows touches **32 sectors**: each row is 8 values, or 32 bytes, apart. Either way it requests 128 useful bytes. The column read touches eight times as many sectors, not necessarily eight times as much DRAM traffic or runtime; the cache can serve later requests.
- **Occupancy.** On a hypothetical SM that can hold 64 warps, keeping 32 resident gives `32 / 64 = 50%` occupancy. A matrix multiplication kernel might keep only 16 warps resident (`25%`) if each block uses more registers or shared memory. It can still win if it reuses enough data to avoid repeated loads. Measure kernel time before judging it by occupancy.

AMD calls its hardware execution groups **wavefronts**. In Triton, a tile of 128 values does not itself request 128 threads; [chapter 15](./15_triton_programming_model.md) explains that mapping.

</details>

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
3. The toy ReLU reads neighboring values but launches only two blocks. Which idea tells you why most SMs can still be idle: coalescing, parallelism, or occupancy?
4. Which pipeline stage should you investigate first if decode takes 15 ms, transfer 2 ms, and compute 4 ms with no overlap?

### Solutions

1. Approximately 60 million bytes: two reads and one write at two bytes each. A 2x speedup is not guaranteed because launches, non-memory work, actual traffic, and other stages remain.
2. `1 / 0.9`, approximately 1.11x. Eliminating a small fraction cannot dramatically change the total.
3. Parallelism across the GPU: there are only two blocks to hand out. Good coalescing helps each group of threads read its inputs; it doesn't create more blocks.
4. Decode, subject to confirming representative measurements. Halving compute saves only 2 ms from the 21 ms serial total; halving decode saves 7.5 ms.

## Summary

Estimate FLOPs, bytes, launches, and dependencies in consistent units. Use bounds to prioritize, not to manufacture benchmark results. Good hardware reasoning tells you what to measure next and why a seemingly clever change might not matter.

## Official reading

- [CUDA C++ best practices: performance metrics](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#performance-metrics)
- [CUDA C++ best practices: coalesced global memory access](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)
- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Triton matrix multiplication tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/03-matrix-multiplication.py)
