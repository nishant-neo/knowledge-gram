---
title: "Appendix A - Glossary and Mathematical Toolkit"
tags: [reference, glossary, mathematics]
---

# Appendix A. Glossary and mathematical toolkit

[Contents](../README.md) | [Correctness recipes](./b_correctness_and_benchmark_recipes.md) | [Workbook](./c_experiment_workbook.md)

Use this as a reference while reading, not as a substitute for deriving the examples. The most useful habit is to attach units and assumptions to every formula.

## Tensor and numerical vocabulary

| Term | Meaning and common confusion |
| --- | --- |
| Shape | Logical extent of each dimension. Equal element counts do not imply equal semantics. |
| Stride | Element displacement when advancing one index along an axis. It is not a byte count. |
| Storage | Underlying allocation containing tensor data. Several views can share it. |
| Storage offset | Where a tensor's first logical element begins within its storage. Framework tensor pointers already refer to the view's starting element. |
| View | A different logical interpretation sharing storage, subject to the operation's requirements. |
| Contiguous | A layout property relative to a memory format; not a synonym for correct or always fastest. |
| Broadcasting | Expansion of compatible logical dimensions. Reads can be represented without materialization, but a subsequent output may still be enormous. |
| Materialization | Creating actual stored values for a logical expression/view. |
| Aliasing | Two objects refer to overlapping storage. It matters for mutation and lifetimes. |
| Dtype | Representation of each value. It constrains precision, range, storage, and available kernels. |
| Accumulation precision | Representation used while combining products/sums; separate from input/output precision. |
| Absolute error | Magnitude of the difference from a reference, especially useful near zero. |
| Relative error | Error scaled by a reference magnitude; unstable as a sole metric near zero. |
| Tolerance | An accepted error rule chosen for the problem, not an arbitrary number enlarged until a test passes. |
| Quantization | Mapping values into a restricted representation with scale/range/granularity choices. |
| Numerical stability | Sensitivity of an algorithm's computed result to finite-precision effects. |
| Determinism | Repeated executions following the same supported configuration produce the specified repeatability, often bitwise. Not the same as cross-platform equality. |

## Execution and systems vocabulary

For the GPU hardware and thread hierarchy, see [GPU terminology](#gpu-terminology).

| Term | Meaning and common confusion |
| --- | --- |
| Dispatcher | Routes an operator call to implementations using information such as the tensor's device and layout. |
| Launch overhead | Cost of arranging/enqueuing work, important for small kernels. |
| Stream | Ordered queue of device work. Separate streams need explicit dependencies where required. |
| Event | A device ordering/timing object; scope and stream placement determine its meaning. |
| Synchronization | Establishing or waiting for completion/order. It can expose previously queued work rather than create all that work itself. |
| Pinned memory | Host memory suitable for particular efficient/asynchronous transfer paths. It is a limited resource, not "GPU memory." |
| Critical path | Longest dependency chain determining completion time. |
| Throughput | Useful completed work per unit wall time. Always name the unit. |
| Latency | Time for one defined request/operation to complete. Include queueing if that is the declared boundary. |
| Tail latency | High-quantile latency, such as p95/p99, under a specified workload and sampling policy. |
| Cold start | Initialization or first-use costs before the warmed path exists. |
| Warm-up | Deliberate preparation before a steady-state measurement; not permission to hide production-relevant cold costs. |
| Spill | Live values placed in a slower memory level because a faster resource is insufficient. |
| Arithmetic intensity | Operations per byte at a specified memory level. |
| Roofline | A bound relating attainable compute rate to compute peak, bandwidth, and intensity. |

## GPU terminology

Start by separating **the work you launch** (threads and blocks) from **the hardware that runs it** (SMs). NVIDIA hardware groups the threads within a block into warps.

| Term | What it means |
| --- | --- |
| CUDA | NVIDIA's software platform for GPU computing. It isn't the GPU itself. |
| GPU kernel | A function launched on the GPU. Its threads run the same code, often on different pieces of data. One PyTorch operator can launch multiple kernels. |
| GPU thread | One logical worker running kernel code. It can use its index to pick a piece of data. It isn't a physical core. |
| Warp | A group of 32 threads from the same block that NVIDIA hardware schedules together. A thread's position in the warp is its **lane**. |
| Thread block | A group of threads that all run on the same SM. You choose the block size when launching a CUDA kernel; the hardware groups the threads into warps. |
| Grid | The full set of blocks in one kernel launch. Blocks can run on different SMs or in successive waves if they don't all fit at once. |
| Streaming multiprocessor (SM) | A hardware unit inside an NVIDIA GPU. It contains warp schedulers, arithmetic units, and resources such as registers and shared memory. It can host multiple blocks when resources permit. |
| Resident warp | A warp that has resources assigned on an SM, even when it is waiting for data. |
| Occupancy | Resident warps divided by the maximum number of resident warps on an SM. It is not the percentage of time the GPU is busy. |
| Coalescing | Combining the memory requests from threads in a warp into fewer transactions when their addresses allow it. |

In the [ReLU example](../chapters/02_hardware_and_cost_models.md#coalescing-parallelism-and-occupancy), the grid has **two blocks of 128 threads**, and each block has **four warps of 32 threads**. The two blocks can run on different SMs, but the four warps of any one block run on the same SM.

## Training, compiler, and kernel vocabulary

| Term | Meaning and common confusion |
| --- | --- |
| Parameter | Trainable model state registered for differentiation/optimization. |
| Buffer | Module state not updated by ordinary optimizer gradients, such as running statistics. |
| Gradient accumulation | Adding gradient contributions before one optimizer update; correct weighting depends on the objective. |
| Checkpointing | Recomputing selected forward work during backward to reduce saved activations. It does not mean saving a training checkpoint to disk. |
| Autocast | Policy choosing eligible operation dtypes; not a conversion of every operation to one low precision. |
| Gradient scaling | Scaling a loss/gradients to manage numerical range, with unscale/update logic. |
| Graph break | Boundary where compiler capture leaves a region; not necessarily an application error. |
| Guard | Condition protecting assumptions made by a compiled specialization. |
| Recompilation | Creation of another compiled variant after assumptions/input signatures change. |
| CUDA graph | Captured GPU execution schedule with constraints such as address stability; distinct from an autograd or compiler graph. |
| Triton program | A logical tile computation mapped by the compiler to a workgroup/block in the configurations used here. |
| Tile | A logical block of values, not necessarily one value per hardware worker. |
| Reduction identity | Value that does not alter a reduction, used for masked padding. |
| DDP | Data parallelism with gradient synchronization; model/optimizer replication still matters. |
| Sharding | Partitioning selected state/work among workers instead of replicating everything. |
| Strong scaling | Reduce time for fixed global work by adding resources. |
| Weak scaling | Increase global work with resources, often keeping local work approximately fixed. |

## Triton kernel and custom-operator vocabulary

| Term | Meaning and common confusion |
| --- | --- |
| Triton interpreter | `TRITON_INTERPRET=1` runs each program instance sequentially on the CPU with NumPy. It checks indexing, masks, and arithmetic, not code generation, resources, concurrency, or speed ([chapter 19](../chapters/19_triton_debugging_and_profiling.md#the-interpreter-sequential-programs-on-the-cpu); limitations in [appendix D](./d_sources_and_compatibility.md#interpreter-limitations-found-during-validation)). |
| TTIR / TTGIR | Triton's intermediate representations: TTIR is target-independent; TTGIR adds GPU layouts such as `#ttg.blocked` and shared-memory staging ([chapter 19](../chapters/19_triton_debugging_and_profiling.md#inspecting-compiled-artifacts)). |
| PTX / AMDGCN | Lowered NVIDIA virtual assembly and AMD GPU assembly. Read them for vectorized accesses, matrix instructions, and spills; neither is a performance measurement ([chapter 19](../chapters/19_triton_debugging_and_profiling.md#what-to-look-for)). |
| Register spill | Live values moved from registers to slower thread-local memory. Usually silent: `n_spills > 0` or `ld.local`/`st.local` in PTX, not an error ([chapter 19](../chapters/19_triton_debugging_and_profiling.md#out-of-resources-errors)). |
| Atomic | An indivisible read-modify-write returning the old value. Integer and min/max atomics are order-independent; floating-point atomic adds are not bitwise reproducible ([chapter 21](../chapters/21_triton_advanced_patterns.md#atomics-shared-ownership-at-a-price)). |
| Split-K | Partitioning a matmul's reduction dimension across programs and summing the partial tiles, atomically or in a fixed-order second pass. Helps when few output tiles meet a long K ([chapter 21](../chapters/21_triton_advanced_patterns.md#split-k-matmul)). |
| Persistent kernel | About one program per SM, each looping over tiles with a stride. It amortizes setup and controls order; it does not remove wave quantization ([chapter 21](../chapters/21_triton_advanced_patterns.md#persistent-kernels)). |
| Tensor descriptor / TMA | A descriptor bundles base, shape, strides, and block shape so whole tiles can be loaded with zero padding; on Hopper and Blackwell it can use the Tensor Memory Accelerator copy engine. Replaces block pointers, removed in Triton 3.9 ([chapter 21](../chapters/21_triton_advanced_patterns.md#block-pointers-and-tensor-descriptors)). |
| Philox | The counter-based generator behind `tl.rand`: output is a pure function of `(seed, offset)`, so unique offsets matter and there is no generator state ([chapter 21](../chapters/21_triton_advanced_patterns.md#randomness-inside-kernels)). |
| FP8 E4M3 / E5M2 | 8-bit floats with 4 or 5 exponent bits: E4M3 (`float8_e4m3fn`, max 448) favors precision, E5M2 (max 57,344) favors range. Always used with scales ([chapter 21](../chapters/21_triton_advanced_patterns.md#low-precision-fp8-and-int8-inside-kernels)). |
| Fake kernel | A metadata-only implementation (shape, dtype, device, strides) that lets the compiler trace a custom operator with FakeTensors without running it ([chapter 20](../chapters/20_triton_backward_and_custom_ops.md#registering-the-operator-with-torchlibrary)). |
| `opcheck` / `gradcheck` | `opcheck` tests a `torch.library` registration (schema, autograd registration, fake kernel, AOT dispatch); `gradcheck` tests the gradient mathematics against finite differences, usually in FP64. Neither substitutes for the other ([appendix B](./b_correctness_and_benchmark_recipes.md#8-custom-operator-registration-and-gradient-checks)). |
| Log-sum-exp (LSE) | `log sum_j exp(s_j)`, computed as `m + log sum_j exp(s_j - m)` for stability. Fused attention saves one LSE per row instead of the probability matrix ([chapter 22](../chapters/22_triton_fused_attention.md#deriving-the-flashattention-2-forward-recurrence)). |
| Online softmax | Streaming softmax that keeps a running maximum and sum and rescales earlier partial results when the maximum grows; exact, not an approximation ([chapter 17](../chapters/17_triton_fusion_and_normalization.md#online-softmax-and-attention-a-route-beyond-whole-row-tiles), [chapter 22](../chapters/22_triton_fused_attention.md#from-online-softmax-to-a-fused-attention-kernel)). |
| FlashAttention | Exact attention that streams K/V tiles past an on-chip query tile with online softmax, avoiding quadratic score storage; backward recomputes probabilities from the LSE ([chapter 22](../chapters/22_triton_fused_attention.md)). |
| GQA / MQA | Grouped-query and multi-query attention: groups of query heads (all heads, for MQA) share one key/value head, shrinking the KV cache. A model architecture choice, not a serving switch ([chapter 22](../chapters/22_triton_fused_attention.md#variants-and-their-index-changes), [chapter 25](../chapters/25_llm_serving_systems.md#kv-cache-memory-is-the-capacity-limit)). |

## Scaling and serving vocabulary

| Term | Meaning and common confusion |
| --- | --- |
| Foreach optimizer | Multi-tensor implementation issuing one launch per operation per batch of tensors ("horizontal fusion"); the default for plain tensors on supported accelerators ([chapter 23](../chapters/23_fused_optimizers.md#three-implementations-in-torchoptim)). |
| Fused optimizer | Whole update for a batch of tensors in one kernel ("vertical fusion"), for example `fused=True` AdamW. Never chosen by default ([chapter 23](../chapters/23_fused_optimizers.md#three-implementations-in-torchoptim)). |
| Master weights | FP32 copy of parameters that receives updates while forward/backward use a low-precision copy. Keeps Adam at 16 persistent bytes per parameter ([chapter 23](../chapters/23_fused_optimizers.md#optimizer-state-memory)). |
| Tensor parallelism (TP) | Splitting each layer's weight matrices across ranks, with collectives inside every layer; belongs on the fastest links ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#tensor-parallelism-splitting-the-matrices-inside-a-layer)). |
| Sequence parallelism (SP) | Sharding TP's replicated token-wise regions (norms, dropout, residuals) along the sequence; replaces each all-reduce with reduce-scatter plus all-gather at equal volume ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#sequence-and-context-parallelism)). |
| Context parallelism (CP) | Sharding the sequence in every layer, attention included, for example with ring attention. Not the same as SP ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#context-parallelism-and-ring-attention)). |
| Pipeline parallelism (PP) | Splitting the layer stack into stages and streaming microbatches through them ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#pipeline-parallelism)). |
| Pipeline bubble | Fraction of stage time spent idle while the pipeline fills and drains; set by stages and microbatches, not by kernel speed ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#stages-microbatches-and-the-bubble)). |
| 1F1B | Schedule alternating one forward and one backward per stage after warm-up. Same bubble as GPipe, but at most `p` microbatches' activations in flight instead of `m` ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#stages-microbatches-and-the-bubble)). |
| DeviceMesh / DTensor | `DeviceMesh` names an n-dimensional array of ranks; a `DTensor` is a tensor with one placement (`Shard`, `Replicate`, `Partial`) per mesh dimension, whose redistribution issues collectives ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#pytorch-native-tensor-parallelism-devicemesh-and-dtensor)). |
| KV cache | Stored keys and values for every processed token, per layer and KV head; usually the limit on serving concurrency ([chapter 25](../chapters/25_llm_serving_systems.md#kv-cache-memory-is-the-capacity-limit)). |
| Paged attention / block table | Cache memory in fixed-size blocks mapped per sequence by a block table, with reference counts and copy-on-write; the attention kernel gathers through the table ([chapter 25](../chapters/25_llm_serving_systems.md#paged-kv-cache)). |
| Continuous batching | Iteration-level scheduling: requests join and leave the running batch between decode iterations instead of waiting for a whole batch to finish ([chapter 25](../chapters/25_llm_serving_systems.md#batching-from-requests-to-iterations)). |
| Chunked prefill | Splitting long prompts across iterations under a token budget so decodes are not stalled; trades TTFT for inter-token latency ([chapter 25](../chapters/25_llm_serving_systems.md#chunked-prefill-and-prefilldecode-interference)). |
| Prefix caching | Reusing KV blocks of an identical, identically positioned prompt prefix produced by identical weights and adapters ([chapter 25](../chapters/25_llm_serving_systems.md#prefix-caching)). |
| Speculative decoding | A cheap draft proposes tokens; the target verifies them in one pass with an acceptance rule that preserves the target distribution ([chapter 25](../chapters/25_llm_serving_systems.md#speculative-decoding)). |
| TTFT / TPOT | Time to first token (arrival to first token, including queueing) and time per output token (one request's mean gap after the first). TPOT hides stalls; also report inter-token latency tails ([chapter 25](../chapters/25_llm_serving_systems.md#the-request-lifecycle-and-its-metrics)). |
| Goodput | Requests completed within latency objectives per unit of hardware, typically the highest rate meeting an SLO-attainment goal; not tokens per second at saturation ([chapter 25](../chapters/25_llm_serving_systems.md#the-request-lifecycle-and-its-metrics)). |

## Mathematical toolkit

### Dense storage

For a dense logical tensor with dimensions `d_1 ... d_n` and `b` bytes per value:

$$
\text{logical bytes}=b\prod_i d_i.
$$

For shared views, summing logical bytes can double-count storage. For model memory, include parameters, gradients, optimizer states, activations, workspaces, and allocator behavior separately.

An idealized FP32 Adam-style accounting with FP32 parameters, gradients, and two moment tensors is roughly `16P` bytes for `P` parameters. This is not a complete training-memory estimate and changes with implementation, sharding, mixed-precision master state, and temporary buffers.

### Weighted means and effective batches

If microbatch `i` has `n_i` valid examples and mean loss `l_i`, the true mean over the group is:

$$
L=\frac{\sum_i n_i l_i}{\sum_i n_i}.
$$

Replace "examples" with the actual reduction unit, such as valid target tokens, when appropriate. Averaging already-averaged losses equally is wrong when their denominators differ.

The shorthand `global batch = ranks * microbatches * local batch` assumes equal full microbatches and a compatible sampling/update policy. Final partial groups and masked tokens require the real counts.

### Dot products and norms

$$
u\cdot v=\sum_i u_i v_i,\qquad
\|u\|_2=\sqrt{\sum_i u_i^2}.
$$

A common epsilon cosine convention is:

$$
\cos_\epsilon(u,v)=
\frac{u\cdot v}{\max(\|u\|_2,\epsilon)\max(\|v\|_2,\epsilon)}.
$$

Clamping the product of the norms gives a different expression. Check the reference API's convention, particularly for zero/tiny vectors.

### Matrix multiplication

For `(M,K) @ (K,N)`:

$$
F\approx2MNK,\qquad
Q_{\mathrm{ideal}}=b(MK+KN+MN).
$$

`Q_ideal` assumes one read per input and one write per output at the modeled level. Repeated tile loads, caches, transposes, workspaces, and output accumulation alter actual traffic.

### Speedup and break-even

$$
S=\frac{T_{\mathrm{baseline}}}{T_{\mathrm{candidate}}},
\qquad
S_{\mathrm{Amdahl}}=\frac{1}{1-p+p/s}.
$$

If startup overhead increases by `C` and each call saves `delta`, a simple break-even count is approximately `C/delta`, when `delta > 0`. This assumes the same requests, no additional memory/queueing effects, and stable per-call savings.

### A ranking-stability bound

Suppose each score changes by at most `delta` in absolute value. Two original scores with gap greater than `2*delta` cannot reverse order under that bound:

$$
s'_a-s'_b \geq (s_a-s_b)-2\delta > 0.
$$

For top-k membership, inspect the gap across the cutoff, not just average score error. Exact ties need an explicit policy. A small average error does not imply a small worst-case error.

### Queueing and concurrency

Little's law for a stable system relates average in-system work `L`, arrival/completion rate `lambda`, and average time in system `W`:

$$
L=\lambda W.
$$

At 100 requests/s and 40 ms average time, average in-system concurrency is 4. Do not substitute p99 for the mean in this identity or use it to predict tails without a queueing model.

### Percentage versus percentage points

Accuracy moving from 91% to 90% is a decrease of one percentage point and approximately 1.10% relative. Write quality budgets unambiguously, particularly when comparing a speed gain against a small allowed quality loss.

### Optimizer-step traffic and state

A one-pass FP32 AdamW update reads the parameter, gradient, and two moments and writes the parameter and both moments ([chapter 23](../chapters/23_fused_optimizers.md#bytes-per-parameter)):

$$
b_{\mathrm{AdamW}}=\underbrace{4\cdot4}_{\text{read}}+\underbrace{3\cdot4}_{\text{write}}=28\ \text{bytes per parameter},
\qquad
t_{\mathrm{step}}\ge\frac{b\,P}{B}.
$$

`B` is sustained bandwidth. Traffic per step is not persistent memory: FP32 AdamW keeps `4 + 4 + 8 = 16` bytes per parameter, and BF16 parameters and gradients with FP32 master weights and moments also keep `2 + 2 + 12 = 16`. Op-by-op implementations move more (about 80 bytes per parameter in chapter 23's count); sharding over `R` ranks divides each rank's update traffic by `R`.

### Collective cost

For a tensor of `n` bytes over `p` ranks, with per-step latency `alpha` and effective per-rank bandwidth `beta`, the ring model of [chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#collectives-and-their-cost-model) gives

$$
T_{\text{all-reduce}}\approx2(p-1)\alpha+\frac{2(p-1)}{p}\frac{n}{\beta},
\qquad
T_{\text{reduce-scatter}}=T_{\text{all-gather}}\approx(p-1)\alpha+\frac{p-1}{p}\frac{n}{\beta}.
$$

The bandwidth term barely grows with `p`; the latency term grows linearly, so small messages are latency-bound. It is a model of one algorithm, not of whatever your backend selects.

### Pipeline bubble

With `p` stages, `m` microbatches, uniform stage times, and free communication, GPipe and 1F1B leave the same idle fraction; interleaving `v` virtual stages per rank shrinks it ([chapter 24](../chapters/24_tensor_and_pipeline_parallelism.md#stages-microbatches-and-the-bubble)):

$$
\text{bubble}=\frac{p-1}{m+p-1},\qquad
\text{bubble}_{\text{interleaved}}=\frac{p-1}{vm+p-1}.
$$

Only the data-parallel degree multiplies the batch: `B_global = d * b * m` for microbatch size `b`, so at fixed global batch, more data parallelism means fewer microbatches and a larger bubble.

### Attention FLOPs

[Chapter 22's](../chapters/22_triton_fused_attention.md#benchmark-methodology) convention for `B` batches, `H` heads, lengths `N_q` and `N_k`, and head dimension `d`:

$$
F_{\mathrm{fwd}}=4BHN_qN_kd,\qquad
F_{\mathrm{causal}}=\tfrac12F_{\mathrm{fwd}},\qquad
F_{\mathrm{bwd}}=2.5F_{\mathrm{fwd}}.
$$

These are model FLOPs: they ignore masked work on diagonal tiles and recomputation beyond the standard five backward products. A rate above the device's peak means the count is wrong.

### KV-cache bytes

Each cached token stores one key and one value vector per layer and KV head ([chapter 25](../chapters/25_llm_serving_systems.md#kv-cache-memory-is-the-capacity-limit)):

$$
\text{bytes per token}=2\,L\,H_{kv}\,d_{\mathrm{head}}\,b .
$$

Add quantization metadata where present. Multiply by resident tokens, allocated in whole blocks, to get cache memory; Little's law then bounds completed requests per second by resident sequences divided by mean residence time.

### Speculative decoding

With draft length `gamma` and an independent per-token acceptance probability `alpha`, the expected tokens emitted per target verification pass, including the always-emitted target token, are ([chapter 25](../chapters/25_llm_serving_systems.md#speculative-decoding))

$$
\mathbb{E}[\text{tokens per pass}]=\sum_{i=0}^{\gamma}\alpha^i=\frac{1-\alpha^{\gamma+1}}{1-\alpha},
\qquad
\text{speedup}\approx\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+v)},
$$

where `c` and `v` are the costs of one draft step and of the verification pass relative to one ordinary target decode step. The i.i.d. assumption is a model; measure `alpha` on real traffic, and expect `v` to grow once the server is compute-bound.

## A standard-library consistency exercise

These are illustrative arithmetic checks, not measurements.

<!-- book-test: stdlib -->
```python
import math

embedding_bytes = 10_000_000 * 256 * 2
assert math.isclose(embedding_bytes / 2**30, 4.76837158203125)
assert math.isclose(1 / (0.4 + 0.6 / 4), 1.8181818181818181)
assert math.isclose(100 * 0.040, 4.0)

counts = [8, 8, 3]
means = [1.0, 2.0, 4.0]
weighted = sum(n * loss for n, loss in zip(counts, means)) / sum(counts)
assert math.isclose(weighted, 36 / 19)
assert not math.isclose(weighted, sum(means) / len(means))

# One-pass FP32 AdamW traffic and its bandwidth floor (7e9 params, 2 TB/s).
adamw_bytes = 4 * 4 + 3 * 4
assert adamw_bytes == 28
assert math.isclose(adamw_bytes * 7e9 / 2e12, 0.098)

# Ring all-reduce: t=8 ranks, 64 MiB, 300 GB/s, 5 us per step.
p, n, beta, alpha = 8, 64 * 2**20, 300e9, 5e-6
latency = 2 * (p - 1) * alpha
bandwidth = 2 * (p - 1) / p * n / beta
assert math.isclose(latency, 70e-6) and 0.39e-3 < bandwidth < 0.40e-3
reduce_scatter = (p - 1) * alpha + (p - 1) / p * n / beta
assert math.isclose(latency + bandwidth, 2 * reduce_scatter)

# Pipeline bubble: p=8 stages, m=32 microbatches, optionally v=2.
assert math.isclose((8 - 1) / (32 + 8 - 1), 7 / 39)
assert math.isclose((8 - 1) / (2 * 32 + 8 - 1), 7 / 71)

# Causal attention forward FLOPs, B=4, H=16, N=4096, d=128.
assert 4 * 4 * 16 * 4096**2 * 128 // 2 == 274_877_906_944

# KV cache: 32 layers, 8 KV heads, d=128, FP8 -> tokens in 10 GiB.
kv_per_token = 2 * 32 * 8 * 128 * 1
assert kv_per_token == 65_536 and 10 * 2**30 // kv_per_token == 163_840

# Speculative decoding: alpha=0.6, gamma=3, draft cost 0.1, verify cost 1.
alpha_acc, gamma = 0.6, 3
tokens = (1 - alpha_acc ** (gamma + 1)) / (1 - alpha_acc)
assert math.isclose(tokens, sum(alpha_acc**i for i in range(gamma + 1)))
assert math.isclose(tokens, 2.176)
assert math.isclose(tokens / (gamma * 0.1 + 1.0), 2.176 / 1.3)
print("Units, weighting, and bound calculations checked.")
```

## Official reading

- [Tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html)
- [Numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
- [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
