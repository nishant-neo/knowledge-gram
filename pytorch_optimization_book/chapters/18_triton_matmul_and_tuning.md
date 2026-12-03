---
title: "18 - Tiled Matrix Multiplication and Tuning"
tags: [triton, matmul, tuning, gpu]
---

# 18. Tiled matrix multiplication and tuning

[Contents](../README.md) | [Previous](./17_triton_fusion_and_normalization.md) | [Next](./19_triton_debugging_and_profiling.md)

In a linear layer, every output feature uses the same input row but different weights. That shared input is one opportunity for **reuse**: load a value once, then use it in several calculations. We'll first work one output tile by hand, then check what happens at each edge of the matrix. Only after the kernel agrees with a reference do we ask which tile size suits a GPU and workload.

## Reuse is the central idea

Matrix multiplication is not simply a large collection of unrelated dot products. A value from `A` participates in multiple output columns, and a value from `B` participates in multiple output rows. Say `A = [[1, 2], [3, 4]]` and `B = [[5, 6], [7, 8]]`. Give one program all four outputs. The first pair of inner positions (index zero in `A`'s columns and `B`'s rows) contributes `[[5, 6], [15, 18]]`. The next contributes `[[14, 16], [28, 32]]`. Adding the two gives `[[19, 22], [43, 50]]`. Notice that the input value `1` was needed for both `5` and `6` in the first contribution. We don't need to load it twice.

For `(M, K) @ (K, N)`, the output has `M` rows and `N` columns, while `K` is the number of terms in each output's dot product. Assign each program an output tile `(BM, BN)`. It iterates over K in chunks of width `BK`, loads `(BM, BK)` and `(BK, BN)` input tiles, and accumulates their product into FP32 values.

For one K chunk, useful arithmetic is approximately `2*BM*BN*BK`. With FP16 inputs, input traffic is ideally `2*(BM*BK + BK*BN)` bytes, ignoring cache sharing between programs and output stores.

**Arithmetic intensity** is the number of arithmetic operations performed per byte moved. For square output tiles, increasing width from 32 to 128 raises this idealized input arithmetic intensity from 16 to 64 FLOP/byte. But the FP32 **accumulator**, which holds running totals for the tile, grows from 1,024 to 16,384 logical values. That resource cost explains why bigger is not automatically better.

## A deliberately simple implementation

This standalone teaching script supports contiguous FP16 matrices with compatible, nonzero dimensions and no gradients. It allocates a distinct FP16 result and uses FP32 accumulation. Run it on a target supporting `tl.dot` for the stated tile shapes, or with `TRITON_INTERPRET=1` for a CPU check of the indexing and masking.

`tl.dot` requires both operands to have the same dtype. With FP16 operands and the FP32 accumulator passed as `acc`, the result is FP32. Target backends also impose minimum tile sizes: in Triton 3.9 the NVIDIA backend requires a K tile of at least 16 for 16-bit operands. The interpreter enforces no such minimum and multiplies with NumPy, so an interpreter pass does not prove a tile shape compiles for your GPU.

The implementation uses a straightforward 2D grid, not a production-quality scheduling strategy. It is intended to teach ownership, masking, and K accumulation, **not to beat cuBLAS/rocBLAS**.

```python
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _matmul_tiles(
    A, B, C, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    local_k = tl.arange(0, BK).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for chunk in range(0, tl.cdiv(K, BK)):
        inner = chunk * BK + local_k
        left = tl.load(
            A + rows[:, None] * K + inner[None, :],
            mask=(rows[:, None] < M) & (inner[None, :] < K),
            other=0.0,
        )
        right = tl.load(
            B + inner[:, None] * N + cols[None, :],
            mask=(inner[:, None] < K) & (cols[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(left, right, acc)
    tl.store(
        C + rows[:, None] * N + cols[None, :],
        acc.to(tl.float16),
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def teaching_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Expected two matrices.")
    if a.device.type != DEVICE.type or a.device != b.device:
        raise ValueError(f"Inputs must share one {DEVICE.type} device.")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise TypeError("This example supports float16 only.")
    if not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("This example requires contiguous row-major inputs.")
    if a.requires_grad or b.requires_grad:
        raise ValueError("This example is forward-only.")
    m, k = a.shape
    k_other, n = b.shape
    if k != k_other or min(m, n, k) < 1:
        raise ValueError("Expected compatible, nonempty dimensions.")
    out = torch.empty((m, n), device=a.device, dtype=torch.float16)
    grid = (triton.cdiv(m, 32), triton.cdiv(n, 32))
    with _device_guard(a):
        _matmul_tiles[grid](
            a, b, out, m, n, k,
            BM=32, BN=32, BK=32, num_warps=4, num_stages=2,
        )
    return out


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
            "for a CPU logic check."
        )
    torch.manual_seed(18)
    for m, n, k in ((1, 1, 1), (17, 19, 23), (33, 65, 41), (64, 64, 64)):
        a = torch.randn((m, k), device=DEVICE, dtype=torch.float16) * 0.1
        b = torch.randn((k, n), device=DEVICE, dtype=torch.float16) * 0.1
        reference = (a.cpu().double() @ b.cpu().double()).to(
            device=a.device, dtype=torch.float16
        )
        torch.testing.assert_close(
            teaching_matmul(a, b), reference, rtol=1e-2, atol=1e-3
        )
    a = torch.ones((17, 23), device=DEVICE, dtype=torch.float16)
    b = torch.ones((23, 19), device=DEVICE, dtype=torch.float16)
    torch.testing.assert_close(
        teaching_matmul(a, b),
        torch.full((17, 19), 23.0, device=DEVICE, dtype=torch.float16),
        rtol=0.0, atol=0.0,
    )
    mode = "Triton interpreter on CPU" if INTERPRET else "GPU"
    print(f"Teaching matmul checks passed ({mode}).")
```

The small CPU FP64 reference is intentionally outside performance timing. It gives a stronger numerical comparison than assuming the library and custom kernel necessarily use identical accumulation policies.

The random-input tolerances are a starting point for the bounded test distribution, not an application-wide error budget. Test larger dimensions, difficult values, overflow, and production quality requirements separately.

## Inspect the three boundaries independently

The final M tile may contain invalid rows. The final N tile may contain invalid columns. The final K chunk may contain invalid reduction positions.

**Predict.** Say `M=3`, `N=5`, `K=3`, with two positions per tile in each direction for this pencil-and-paper example. The last program along both output dimensions describes rows `[2, 3]` and columns `[4, 5]`. Which result does it store, and which inner position of its final K chunk contributes?

<details markdown="1">
<summary>Check the output edges and the sum edge</summary>

Only output `(2, 4)` exists. The last K chunk describes `[2, 3]`, but only index `2` contributes; both input loads fill the invalid K position with zero. The output mask handles rows and columns, not K. The input masks handle the applicable output dimension *and* K.

</details>

All three matter:

- Invalid M/N input accesses must be masked.
- Invalid K contributions must load zero, preserving the dot product.
- Only valid M/N outputs may be stored.

The output grid gives every valid C element one writer. No atomic accumulation is necessary because one program owns the full K reduction for its C tile.

The wrapper's contiguous-layout restriction justifies the simple `row*K + inner` and `inner*N + col` formulas. Removing that restriction requires passing and using the actual strides; changing only the wrapper would create an incorrect API.

## Accumulation and input precision are separate choices

FP32 accumulation reduces one source of error but does not restore precision already lost in FP16 inputs. For FP32-input `tl.dot`, the `input_precision` argument selects how tensor cores are used. In Triton 3.9 the NVIDIA options are `"tf32"` (the default where supported), `"tf32x3"`, `"ieee"`, `"bf16x3"`, and `"bf16x6"`; AMD accepts `"ieee"`, `"bf16x3"`, `"bf16x6"`, and `"tf32"` on CDNA3 only. The `TRITON_F32_DEFAULT` environment variable changes the default. The option is ignored for non-FP32 inputs. The interpreter computes FP32 products in IEEE arithmetic regardless of this setting, so it cannot reveal TF32 rounding effects.

Count the full numerical path:

1. Original source precision.
2. Input conversion/quantization.
3. Multiplication precision.
4. Accumulation order and precision.
5. Output conversion.

Compare against the application's accuracy needs, not only a nominal output dtype.

## Tuning as a controlled experiment

Possible knobs include `BM`, `BN`, `BK`, `num_warps`, `num_stages`, tile ordering, and target-specific features. Change one conceptual mechanism at a time until you understand the trade-off.

Increasing `BK` reduces the number of K-loop iterations and changes scheduling/resource use. If you double `BK` with `BM` and `BN` fixed, each full chunk performs twice the arithmetic but also reads twice the input bytes. So `BK` cancels from the idealized intensity ratio above. If timing improves, look for a different explanation, such as reduced loop overhead or a better schedule.

Increasing `BM` or `BN` increases reuse within a program, but also grows the accumulator or input tiles. Too few output tiles can leave compute units without enough independent work.

**Software pipelining** schedules a load for a future K chunk while computing on the current one. Overlap can hide load time, but additional stages need resources to hold the in-flight data. A configuration that wins on one GPU generation, dtype, or shape family can lose on another.

## A small autotuning integration fragment

After defining `_matmul_tiles` in the script above, the following fragment constructs a tunable version. Inputs and output must already satisfy the same contract; the caller owns allocation and correctness checks.

```python
_matmul_configs = [
    triton.Config({"BM": 32, "BN": 32, "BK": 32}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 32, "BK": 32}, num_warps=4, num_stages=2),
    triton.Config({"BM": 32, "BN": 64, "BK": 32}, num_warps=4, num_stages=2),
]
tuned_matmul = triton.autotune(
    configs=_matmul_configs[:1] if INTERPRET else _matmul_configs,
    key=["M", "N", "K"],
)(_matmul_tiles)


def launch_tuned(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    m, k = a.shape
    n = b.shape[1]
    grid = lambda meta: (
        triton.cdiv(m, meta["BM"]), triton.cdiv(n, meta["BN"])
    )
    with _device_guard(a):
        tuned_matmul[grid](a, b, out, m, n, k)
```

The autotuner executes candidates repeatedly. This kernel overwrites its output completely on each invocation, which is different from repeatedly adding into mutable accumulated state. Other kernels can require reset/restore behavior; `triton.autotune` provides `reset_to_zero` and `restore_value` for named arguments.

With more than one config, the autotuner times candidates with the active GPU driver's benchmarker. Under the interpreter on a machine without a GPU there is no such driver, so the fragment keeps a single config there; a single config is launched without benchmarking. The interpreter can check the grid function and meta-parameter plumbing, not which config is fastest.

In Triton 3.9 the tuning cache key is the values of the `key` arguments plus the dtypes of tensor arguments. Strides, contiguity, and other semantics are not included unless you pass them as keyed arguments. Shape keys alone are therefore not necessarily sufficient for a more general operator with different layouts, semantics, or target families. Keep the tuning domain consistent with the API contract.

Measure tuning/compilation separately from warmed execution. A huge candidate set can make a short-lived workload worse despite finding a slightly faster warmed kernel. `TRITON_PRINT_AUTOTUNING=1` prints the chosen config and tuning time; `cache_results=True` (or `TRITON_CACHE_AUTOTUNING=1`) stores timings on disk so later processes can skip re-tuning.

## What separates this from a production GEMM

The official tutorial explores grouped program ordering for cache locality and a broader tuning strategy. Further optimizations can involve asynchronous pipelines, specialized memory movement, persistent scheduling, explicit layouts, and architecture-specific instructions.

These are not interchangeable flags. They change synchronization, storage, and ownership obligations. Learn to read generated resource usage and hardware profiler evidence before adopting them. [Chapter 19](./19_triton_debugging_and_profiling.md) covers that inspection and profiling workflow, and [chapter 21](./21_triton_advanced_patterns.md) develops split-K, persistent scheduling, and tensor-descriptor memory access (the replacement for block pointers, which Triton 3.9 removed).

Benchmark against the real `torch.matmul` or compiled application, matching precision and allocation policy. Report TFLOP/s using approximately `2MNK / seconds / 1e12`, but also report latency and dimensions. High TFLOP/s on a large square matrix does not establish performance on small, skinny, or irregular matrices. [Lab 03](../labs/03_triton_matmul_and_benchmarking.md) turns this into a guided benchmarking exercise.

## Exercises

1. How many output programs are needed for `M=65`, `N=33`, `BM=BN=32`?
2. Why is zero the correct K-padding value?
3. For FP16 inputs, derive the ideal input arithmetic intensity for fixed output tile sizes and show why BK cancels.
4. What must change to support arbitrary input strides safely?

### Solutions

1. `ceil(65/32) * ceil(33/32) = 3*2 = 6`.
2. Extra products containing zero contribute nothing to the accumulated dot product.
3. `2*BM*BN*BK / [2*(BM*BK + BK*BN)] = BM*BN/(BM+BN)` FLOP/byte under the stated simplified traffic model.
4. Pass both strides for each input and use them in pointer construction; test transposes/slices and reconsider performance/tuning. Output strides are also needed if outputs are no longer guaranteed contiguous.

## Summary

Tiled matrix multiplication trades reuse against resource use and parallelism. A correct simple kernel is a foundation, not evidence that library GEMM is obsolete. Production tuning is an experimental process with numerical, operational, and maintenance costs.

## Official reading

- [Triton matrix multiplication tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/03-matrix-multiplication.py)
- [Triton autotune API](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
- [PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
