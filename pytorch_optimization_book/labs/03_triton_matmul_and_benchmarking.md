---
title: "Lab 3 - Matrix Multiplication and Benchmarking"
tags: [triton, matmul, autotuning, benchmarking, lab]
---

# Lab 3: Matrix multiplication and benchmarking

[Book contents](../README.md) | [Matmul chapter](../chapters/18_triton_matmul_and_tuning.md) | [Advanced patterns](../chapters/21_triton_advanced_patterns.md) | [Lab 2](./02_triton_reductions_and_layernorm.md)

**Prerequisites:** [Chapter 18](../chapters/18_triton_matmul_and_tuning.md) (tiles, masks, K accumulation) and the [roofline from Chapter 2](../chapters/02_hardware_and_cost_models.md#arithmetic-intensity-and-the-roofline).
**Suggested pace:** Six sessions of 60-90 minutes.

Chapter 18 built a contiguous FP16 matmul on a 2D grid. This lab builds what you would defend in review: a stride-general kernel with grouped ordering and 64-bit offsets (Lab A), tolerances derived from dtype and K, a fused bias/activation/cast epilogue (Lab B), explainable autotuning (Lab C), and a benchmark harness with roofline placement. Split-K, persistent kernels, tensor descriptors/TMA, and quantized matmul belong to [Chapter 21](../chapters/21_triton_advanced_patterns.md).

**Execution status:** Every script passed its checks on CPU under `TRITON_INTERPRET=1` (Triton 3.9.0, PyTorch 2.15 CPU build). None has been compiled or timed on a GPU for this book; GPU tolerances and all performance statements are hypotheses for you to test.

## Contents

1. [Learning route](#1-learning-route)
2. [What the interpreter can and cannot tell you](#2-what-the-interpreter-can-and-cannot-tell-you)
3. [Lab A design](#3-lab-a-design)
4. [Deriving tolerances and a test matrix](#4-deriving-tolerances-and-a-test-matrix)
5. [Lab A: the stride-general matmul](#5-lab-a-the-stride-general-matmul)
6. [Lab B: a fused epilogue](#6-lab-b-a-fused-epilogue)
7. [Lab C: autotuning you can explain](#7-lab-c-autotuning-you-can-explain)
8. [The benchmark harness](#8-the-benchmark-harness)
9. [Exercises](#9-exercises)
10. [Review questions](#10-review-questions)
11. [Quick-reference sheet](#11-quick-reference-sheet)
12. [Official references](#12-official-references)

## 1. Learning route

| Session | Study | Finish when you can... |
| --- | --- | --- |
| 1 | Sections 2-3 | Address `A[m, k]` for any view; fill the grouped program table by hand. |
| 2 | Section 4 | Derive FP16 `rtol`/`atol` at K = 4,096; justify an FP64 reference. |
| 3 | Section 5 | Run Lab A; explain every mask and the `INDEX_64` decision. |
| 4 | Section 6 | Count the bytes epilogue fusion saves; show why the benefit scales like `1/K`. |
| 5 | Sections 7-8 | Inspect `best_config`; separate cold from warm cost; fill the results table on a GPU. |
| 6 | Sections 9-11 | Finish two exercises; answer the review questions unaided. |

For each script: predict, run, explain, then change one assumption. Do not start by tuning block sizes.

## 2. What the interpreter can and cannot tell you

`TRITON_INTERPRET=1 python script.py` runs each script on CPU tensors; plain `python script.py` needs a CUDA/ROCm GPU. The interpreter executes programs one at a time with NumPy. It checks indexing, masks, strides, program mapping, casts, and accumulation logic. It does **not** check code generation, register/shared-memory limits, races under real concurrency, or speed. Four Triton 3.9 interpreter behaviors matter here, each confirmed in the source ([R6](#12-official-references)) and by experiment:

1. **`input_precision` is not emulated:** `"ieee"`, `"tf32"`, and `"tf32x3"` all run as plain FP32, so TF32 error never appears on CPU.
2. **BF16 `tl.dot` operands are not decoded:** BF16 is stored as raw bit patterns, which `dot` multiplies as integers. The scripts set `DOT_IN_FP32=True` **only under the interpreter**, widening BF16 tiles to FP32 (exactly) first; GPUs run the native BF16 dot.
3. **FP32-to-BF16 casts truncate** instead of rounding to nearest even, so BF16 outputs can use nearly all of section 4's `2u` relative budget.
4. **No minimum dot size:** GPU backends have one, so the wrappers require blocks of at least 16.

## 3. Lab A design

### Contract

`matmul(a, b, out=None)` computes `A @ B` for matching FP16, BF16, or FP32 inputs with FP32 accumulation and output in the input dtype. It accepts any strides for `A` and `B`. A caller-supplied `out` may use any strides under which no two elements share an address (checked exactly) and must not share storage with an input. It handles empty `M`/`N` and `K = 0` on the host and is forward-only, with no silent copies or conversions.

### Addresses come from strides

`A[m, k]` lives at `A + m*s_am + k*s_ak`, in elements ([Chapter 5](../chapters/05_tensor_layouts_and_vectorization.md#51-shape-describes-coordinates-strides-describe-addresses)). Same shape, different strides:

| How `A` (shape `(M, K)`) was produced | Strides | Contiguous along |
| --- | --- | --- |
| `torch.randn(M, K)` | `(K, 1)` | K |
| `torch.randn(K, M).t()` | `(1, M)` | M |
| `torch.randn(M + 2, 2*K + 1)[2:, 1::2]` | `(2K + 1, 2)` | neither |

An `nn.Linear` weight `W: (N, K)` used as `B = W.t()` has strides `(1, K)`. Correct strides give correct results, not equal speed: Triton 3.9 turns an integer argument equal to 1 into a compile-time constant, so the compiler knows which dimension is contiguous and can vectorize along it. The stride-2 slice has none.

### Grouped ordering: why it helps L2

A 1D grid must map each `pid` to an output tile `(pid_m, pid_n)`. Suppose about `P` programs are resident at once (a "wave") and start in increasing `pid` order (common, not guaranteed). Tile `(i, j)` streams A row-panel `i` (`BM x K`) and B column-panel `j` (`K x BN`), and programs sharing a panel can share its L2 lines. A wave covering `r` tile-rows and `P/r` tile-columns touches

$$
\text{panels}(r) = r + \frac{P}{r}, \qquad r^{*} = \sqrt{P}, \qquad \text{panels}(r^{*}) = 2\sqrt{P}
$$

distinct panels, versus `1 + P` for row-major order when `num_pid_n >= P`. Grouping hands `GROUP_M` consecutive tile-rows to consecutive pids, walking down a column of the group before moving right, so a wave covers about `GROUP_M x P/GROUP_M` tiles. With unequal tiles the bytes scale as `(r*BM + (P/r)*BN)*K*s`, minimized at `r* = sqrt(P*BN/BM)`. Whether DRAM traffic actually falls depends on L2 capacity and timing; confirm it with profiler L2/DRAM counters, not latency alone.

**Worked example:** 5 tile-rows, 4 tile-columns, `GROUP_M = 2`, so `pids_per_group = 8`. The last group has `min(5 - 4, 2) = 1` row:

| tile-row / tile-col | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 0 | 0 | 2 | 4 | 6 |
| 1 | 1 | 3 | 5 | 7 |
| 2 | 8 | 10 | 12 | 14 |
| 3 | 9 | 11 | 13 | 15 |
| 4 | 16 | 17 | 18 | 19 |

Assuming two rows there would map pids 17 and 19 to a nonexistent tile-row 5 and leave tiles `(4, 2)` and `(4, 3)` without an owner. This check confirms the table, proves bijectivity for many grids, and counts panels per wave:

<!-- book-test: stdlib -->
```python
def grouped_tile(pid, num_pid_m, num_pid_n, group_m):
    pids_per_group = group_m * num_pid_n
    first_pid_m = (pid // pids_per_group) * group_m
    group_rows = min(num_pid_m - first_pid_m, group_m)
    pid_m = first_pid_m + (pid % pids_per_group) % group_rows
    pid_n = (pid % pids_per_group) // group_rows
    return pid_m, pid_n


# Worked example: a 5 x 4 grid of output tiles with GROUP_M = 2.
owner = [[None] * 4 for _ in range(5)]
for pid in range(20):
    pid_m, pid_n = grouped_tile(pid, 5, 4, 2)
    owner[pid_m][pid_n] = pid
assert owner == [[0, 2, 4, 6], [1, 3, 5, 7], [8, 10, 12, 14], [9, 11, 13, 15], [16, 17, 18, 19]]

# Bijectivity: every tile has exactly one owner for every grid and group size.
for num_pid_m in range(1, 13):
    for num_pid_n in range(1, 13):
        total = num_pid_m * num_pid_n
        for group_m in range(1, 16):
            tiles = [grouped_tile(p, num_pid_m, num_pid_n, group_m) for p in range(total)]
            assert len(set(tiles)) == total
            assert all(0 <= m < num_pid_m and 0 <= n < num_pid_n for m, n in tiles)
            if group_m == 1:
                assert tiles == [(p // num_pid_n, p % num_pid_n) for p in range(total)]
            if group_m >= num_pid_m:
                assert tiles == [(p % num_pid_m, p // num_pid_m) for p in range(total)]


def panels_per_wave(num_pid_m, num_pid_n, group_m, wave):
    """Average distinct A row-panels plus B column-panels touched by each wave."""
    total = num_pid_m * num_pid_n
    counts = []
    for start in range(0, total, wave):
        tiles = [grouped_tile(p, num_pid_m, num_pid_n, group_m)
                 for p in range(start, min(start + wave, total))]
        counts.append(len({m for m, _ in tiles}) + len({n for _, n in tiles}))
    return sum(counts) / len(counts)


# Hypothetical: 64 x 64 output tiles, 64 programs resident at once.
for group_m in (1, 2, 4, 8, 16, 64):
    print(f"GROUP_M={group_m:2d}: {panels_per_wave(64, 64, group_m, 64):5.1f} panels per wave")
assert panels_per_wave(64, 64, 8, 64) == 16 and panels_per_wave(64, 64, 1, 64) == 65
print("Grouped mapping is a bijection for all tested grids.")
```

The count falls from 65 (`GROUP_M=1`, row-major) to 16 (`GROUP_M=8 = sqrt(64)`) and returns to 65 at `GROUP_M=64` (column-major). `tl.swizzle2d` offers a similar built-in reordering.

### 64-bit offsets, only where needed

`tl.program_id` and `tl.arange` yield int32, and Triton passes an integer argument as int64 only when it does not fit in 32 bits (verified in 3.9). So `rows * stride_am` is int32 arithmetic whenever both factors are small, even when the product is not: an FP16 `A` with 70,000 rows and K = 32,768 has `M*K ~ 2.29e9 > 2^31 - 1`, and offsets wrap silently. Masked lanes compute addresses too, so the host checks **padded** extents, `(cdiv(M, BM)*BM - 1)*s_am + (cdiv(K, BK)*BK - 1)*s_ak`, for all three tensors and sets the `constexpr` flag `INDEX_64` only if an offset could reach `2^31`; small problems keep cheaper 32-bit arithmetic. The kernel rebuilds each K step's addresses from `ks` rather than adding `BLOCK_K * stride_ak` to a pointer, a product that could itself overflow.

### FP32 inputs and `input_precision`

`tl.dot` ignores `input_precision` for FP16/BF16 inputs. For FP32 inputs, Triton 3.9 documents ([R2](#12-official-references)):

| `input_precision` | Targets (3.9) | FP32 x FP32 becomes |
| --- | --- | --- |
| `"ieee"` | all, incl. interpreter | Full FP32 FMA; no tensor-core TF32 path (usually much slower) |
| `"tf32"` | NVIDIA (default); AMD gfx942 only | Inputs reduced to TF32 (10 mantissa bits); docs warn they may be **truncated**, biasing results |
| `"tf32x3"` | NVIDIA and the interpreter; no AMD target | `big = tf32(x)`, `small = x - big`; three TF32 dots, near-FP32 accuracy |
| `"bf16x3"`, `"bf16x6"` | NVIDIA, AMD; not the interpreter | Inputs split into 2 or 3 BF16 pieces; 3 or 6 BF16 dots |

Each backend asserts its own allowed set (3.9: NVIDIA accepts all five, AMD gfx942 `ieee`/`tf32`/`bf16x3`/`bf16x6`, other AMD targets `ieee`/`bf16x3`/`bf16x6`), so Lab A asks the compiler backend for the current target's set and reports untested modes as skipped. The default is `TRITON_F32_DEFAULT` if set, else `"tf32"` where supported, else `"ieee"`. Lab A passes the choice explicitly and defaults to `"ieee"`, matching PyTorch's full-precision FP32 default ([Chapter 7](../chapters/07_precision_and_amp.md#75-make-fp32-arithmetic-policy-explicit); input versus accumulation precision is in [Chapter 18](../chapters/18_triton_matmul_and_tuning.md#accumulation-and-input-precision-are-separate-choices)).

## 4. Deriving tolerances and a test matrix

A tolerance is a **detection threshold**: any bug smaller than it passes. Derive it from the arithmetic ([Appendix B](../appendices/b_correctness_and_benchmark_recipes.md#3-understand-the-tolerance-rule)) instead of loosening until green.

For `c = sum_k a_k b_k` with inputs already in their stored dtype:

1. **Products** are exact in FP32 (barring overflow or underflow): FP16 has 11 significant bits and BF16 8, so a product needs at most 22 of FP32's 24.
2. **Input conversion** (FP32 only): TF32 perturbs each input by up to `u_in = 2^-10` (truncation). For `tf32x3` this lab assumes `u_in = 2^-20` (residual about `2^-21` per input plus the dropped `small*small` term), to be confirmed on hardware.
3. **FP32 accumulation** (`u = 2^-24`): the worst-case bound is `gamma_K * sum|a_k b_k|`, `gamma_K = Ku/(1 - Ku)`. For zero-mean random data, rounding errors random-walk: sequential summation has standard deviation about `u*K*sigma_a*sigma_b/sqrt(6)` ([R10](#12-official-references) develops probabilistic bounds); blocked orders like `tl.dot` do better.
4. **Output rounding**: at most `u_out*|c|`, with `u_out = 2^-11` (FP16), `2^-8` (BF16), `2^-24` (FP32).

Hence, comparing against an FP64 reference:

$$
\mathrm{rtol} = 2\,u_{\mathrm{out}}, \qquad
\mathrm{atol} = z\,\sigma_a\sigma_b\left(\frac{K u}{\sqrt{6}} + u_{\mathrm{in}}\sqrt{\frac{2K}{3}}\right), \quad z = 8 .
$$

`rtol` covers output rounding with a 2x margin; `atol` covers accumulation and input conversion at eight model standard deviations. FP16 with `sigma = 1`, K = 4,096 gives `rtol ~ 9.8e-4` and `atol ~ 8.0e-4`, against typical `|c| ~ 64`.

**Why not the worst-case bound?** At K = 4,096, `sum|a_k b_k| ~ 0.64K`, so the bound is about `0.64*K^2*u ~ 0.64`, one whole product: a mask bug dropping a K term would pass. The statistical `atol` is about 800 times tighter, and the exact integer case catches dropped terms at zero tolerance.

**Why FP64?** Its error (`2^-53`) is negligible against every tolerance, so differences are the kernel's alone. A low-precision reference adds its own rounding, so two correct results can disagree with no way to tell which is wrong. And GPU `torch.matmul` is a moving target: FP16/BF16 GEMMs may use reduced-precision reductions (`torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction` and its `bf16` twin, both default `True`; section 8 disables them for a matched comparison), and FP32 follows the process TF32 policy. Compute `a.double().cpu() @ b.double().cpu()` from the already-rounded inputs; for big shapes, sample rows (section 8).

This standard-library simulation rounds through FP16/BF16/FP32 bit patterns and compares with the correctly rounded `math.fsum`:

<!-- book-test: stdlib -->
```python
import math
import random
import struct


def to_fp16(x):
    return struct.unpack("e", struct.pack("e", x))[0]


def to_fp32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def to_bf16(x):
    bits = struct.unpack("I", struct.pack("f", x))[0]
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000  # round to nearest even
    return struct.unpack("f", struct.pack("I", bits))[0]


def dot_errors(k, rounder, trials, rng):
    """Max |error| / sqrt(k) for three accumulation/output policies."""
    worst = {"fp32 accumulator": 0.0, "fp32 acc + output rounding": 0.0, "low-precision accumulator": 0.0}
    for _ in range(trials):
        a = [rounder(rng.gauss(0.0, 1.0)) for _ in range(k)]
        b = [rounder(rng.gauss(0.0, 1.0)) for _ in range(k)]
        exact = math.fsum(x * y for x, y in zip(a, b))  # correctly rounded FP64 reference
        acc32 = acc_low = 0.0
        for x, y in zip(a, b):
            acc32 = to_fp32(acc32 + x * y)  # products of 16-bit floats are exact in FP32
            acc_low = rounder(acc_low + x * y)
        errors = (acc32 - exact, rounder(acc32) - exact, acc_low - exact)
        for name, error in zip(worst, errors):
            worst[name] = max(worst[name], abs(error) / math.sqrt(k))
    return worst


rng = random.Random(0)
results = {}
for name, rounder in (("fp16", to_fp16), ("bf16", to_bf16)):
    for k in (16, 256, 4096):
        results[name, k] = dot_errors(k, rounder, trials=20, rng=rng)
        row = ", ".join(f"{policy} {err:.1e}" for policy, err in results[name, k].items())
        print(f"{name} K={k:5d}: {row}")

for name in ("fp16", "bf16"):
    for k in (16, 256, 4096):
        r = results[name, k]
        assert r["fp32 accumulator"] < 0.05 * r["fp32 acc + output rounding"]
    assert results[name, 4096]["low-precision accumulator"] > 4 * results[name, 16]["low-precision accumulator"]
print("FP32 accumulation error is negligible next to output rounding; low-precision accumulation grows with K.")
```

FP32 accumulation error stays at or below about 1% of output rounding even at K = 4,096, while a 16-bit *accumulator* (what `tl.dot(..., out_dtype=tl.float16)` gives) grows with K. Sequential summation is a pessimistic order; the scripts print the largest fraction of the budget used, so you can see how tight the model is on your GPU. If a GPU run fails narrowly at large K, measure the error distribution before raising `z`.

### The test matrix

| Axis | Lab A cases | Catches |
| --- | --- | --- |
| Shape | `1x1x1`, M = 1, N = 1, `17x19x23`, `33x65x41` (tile + 1), `64^3` | Tail masks in M, N, K |
| Layout | contiguous; A transposed + B sliced; A sliced + B transposed | Wrong or swapped strides |
| Output | transposed `out`; sliced `out` inside a NaN-filled buffer; `as_strided` strides `(2, 3)` | Stores outside the view; over-strict layout checks |
| Dtype | FP16, BF16, FP32 with each of `ieee`/`tf32`/`tf32x3` the target accepts (others reported as skipped) | Casts, precision paths |
| Large K | `16x24x4096` | K loop, accumulation model |
| Exact | entries in `{-1, 0, 1}`, K = 200, zero tolerance | Dropped or duplicated K terms |
| Empty / invalid | M = 0, K = 0; dtype or K mismatch, gradients, aliasing or self-overlapping `out`, unsupported precision | Host paths and contract errors |

The exact case works because every partial sum is an integer below `2^24` and `|c| <= 200` is exact even in BF16 (integers up to 256). To test the matrix itself, four deliberate bugs were planted in Lab A one at a time: dropping the last K element, swapping A's strides, swapping C's strides, and assuming a full last group. Each one made the script fail.

## 5. Lab A: the stride-general matmul

Save as `lab03_matmul.py`; run `TRITON_INTERPRET=1 python lab03_matmul.py` on CPU or `python lab03_matmul.py` on a GPU.

```python
import functools
import itertools
import math
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
UNIT_ROUNDOFF = {torch.float16: 2.0**-11, torch.bfloat16: 2.0**-8, torch.float32: 2.0**-24}
FP32_PRECISIONS = ("ieee", "tf32", "tf32x3")


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@functools.cache
def supported_fp32_precisions(device):
    """The FP32_PRECISIONS this target's Triton 3.9 backend accepts (internal API; re-check on upgrade)."""
    if INTERPRET:
        from triton.runtime.interpreter import InterpreterOptions
        allowed = InterpreterOptions.allowed_dot_input_precisions
    else:
        from triton.compiler.compiler import make_backend
        with torch.cuda.device(device):
            target = triton.runtime.driver.active.get_current_target()
        allowed = make_backend(target).parse_options({}).allowed_dot_input_precisions
    return tuple(p for p in FP32_PRECISIONS if p in allowed)


@triton.jit
def _matmul_kernel(
    A, B, C, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    INPUT_PRECISION: tl.constexpr, INDEX_64: tl.constexpr, DOT_IN_FP32: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pids_per_group = GROUP_M * num_pid_n
    first_pid_m = (pid // pids_per_group) * GROUP_M
    group_rows = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % pids_per_group) % group_rows
    pid_n = (pid % pids_per_group) // group_rows

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    if INDEX_64:  # resolved at compile time
        rows = rows.to(tl.int64)
        cols = cols.to(tl.int64)
        offs_k = offs_k.to(tl.int64)
    row_ok = rows < M
    col_ok = cols < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + offs_k
        k_ok = ks < K
        a = tl.load(A + rows[:, None] * stride_am + ks[None, :] * stride_ak,
                    mask=row_ok[:, None] & k_ok[None, :], other=0.0)
        b = tl.load(B + ks[:, None] * stride_bk + cols[None, :] * stride_bn,
                    mask=k_ok[:, None] & col_ok[None, :], other=0.0)
        if DOT_IN_FP32:  # interpreter-only BF16 path; the widening is exact
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)

    tl.store(C + rows[:, None] * stride_cm + cols[None, :] * stride_cn,
             acc.to(C.dtype.element_ty), mask=row_ok[:, None] & col_ok[None, :])


def _padded_max_offset(t, tiles):
    return sum((triton.cdiv(size, tile) * tile - 1) * stride
               for size, tile, stride in zip(t.shape, tiles, t.stride()))


def _injective_2d(shape, strides):
    """Exact test that (i, j) -> i*s0 + j*s1 never maps two elements to one address."""
    (m, n), (s0, s1) = shape, strides
    if m * n <= 1 or m == 1 or n == 1:
        return m * n <= 1 or (s1 if m == 1 else s0) > 0
    if s0 == 0 or s1 == 0:
        return False
    g = math.gcd(s0, s1)  # every collision is a multiple of (di, dj) = (s1/g, -s0/g)
    return s1 // g >= m or s0 // g >= n


def matmul(a, b, out=None, *, input_precision="ieee", block_m=32, block_n=32, block_k=32,
           group_m=8, index_64=None, num_warps=4, num_stages=3):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Expected (M, K) @ (K, N); got {tuple(a.shape)} @ {tuple(b.shape)}.")
    if a.dtype not in UNIT_ROUNDOFF or b.dtype != a.dtype:
        raise TypeError("Inputs must share dtype float16, bfloat16, or float32.")
    if a.device.type != DEVICE.type or b.device != a.device:
        raise ValueError(f"Inputs must share one {DEVICE.type} device.")
    if a.requires_grad or b.requires_grad:
        raise ValueError("This lab operator is forward-only.")
    allowed = supported_fp32_precisions(a.device) if a.dtype == torch.float32 else ("ieee",)
    if input_precision not in allowed:
        raise ValueError(f"input_precision must be one of {allowed} for {a.dtype} on this target.")
    if any(s < 16 or s & (s - 1) for s in (block_m, block_n, block_k)) or group_m < 1:
        raise ValueError("Blocks must be powers of two >= 16 and group_m >= 1.")
    (m, k), n = a.shape, b.shape[1]
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    elif out.shape != (m, n) or out.dtype != a.dtype or out.device != a.device:
        raise ValueError("out must be (M, N) with the inputs' dtype and device.")
    elif not _injective_2d(out.shape, out.stride()) or (out.numel() and out.untyped_storage().data_ptr() in
                                       {a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr()}):
        raise ValueError("out must not overlap itself or share storage with an input.")
    if m == 0 or n == 0:
        return out
    if k == 0:
        return out.zero_()
    if index_64 is None:
        index_64 = max(_padded_max_offset(a, (block_m, block_k)), _padded_max_offset(b, (block_k, block_n)),
                       _padded_max_offset(out, (block_m, block_n))) >= 2**31
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    with _device_guard(a):
        _matmul_kernel[grid](
            a, b, out, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            out.stride(0), out.stride(1), BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            GROUP_M=group_m, INPUT_PRECISION=input_precision, INDEX_64=index_64,
            DOT_IN_FP32=INTERPRET and a.dtype == torch.bfloat16,
            num_warps=num_warps, num_stages=num_stages,
        )
    return out


def matmul_tolerances(out_dtype, k, input_precision="ieee", scale=1.0, z=8.0):
    """Section 4's rule for zero-mean inputs, compared against an FP64 reference."""
    u_in = {"tf32": 2.0**-10, "tf32x3": 2.0**-20}.get(input_precision, 0.0)
    atol = z * scale * (k * 2.0**-24 / math.sqrt(6.0) + u_in * math.sqrt(2.0 * k / 3.0))
    return 2.0 * UNIT_ROUNDOFF[out_dtype], atol


def operand(rows, cols, layout, dtype, gen):
    if layout == "transposed":
        return torch.randn(cols, rows, generator=gen).to(DEVICE, dtype).t()
    if layout == "sliced":
        return torch.randn(rows + 2, 2 * cols + 1, generator=gen).to(DEVICE, dtype)[2:, 1::2]
    return torch.randn(rows, cols, generator=gen).to(DEVICE, dtype)


def check(a, b, out=None, input_precision="ieee"):
    """Assert closeness to FP64; return the largest fraction of the tolerance used."""
    actual = matmul(a, b, out, input_precision=input_precision).double().cpu()
    expected = a.double().cpu() @ b.double().cpu()
    rtol, atol = matmul_tolerances(a.dtype, a.shape[1], input_precision)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return ((actual - expected).abs() / (atol + rtol * expected.abs())).max().item()


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 for a CPU logic check.")
    gen = torch.Generator().manual_seed(3)
    worst = 0.0
    for dtype in UNIT_ROUNDOFF:
        for m, n, k in ((1, 1, 1), (1, 37, 64), (45, 1, 33), (17, 19, 23), (33, 65, 41), (64, 64, 64)):
            for la, lb in (("contiguous", "contiguous"), ("transposed", "sliced"), ("sliced", "transposed")):
                worst = max(worst, check(operand(m, k, la, dtype, gen), operand(k, n, lb, dtype, gen)))
        worst = max(worst, check(operand(16, 4096, "contiguous", dtype, gen),  # large K
                                 operand(4096, 24, "transposed", dtype, gen)))
        a = torch.randint(-1, 2, (37, 200), generator=gen).to(DEVICE, dtype)  # exact case
        b = torch.randint(-1, 2, (200, 29), generator=gen).to(DEVICE, dtype)
        exact = (a.double().cpu() @ b.double().cpu()).to(dtype)
        torch.testing.assert_close(matmul(a, b).cpu(), exact, rtol=0.0, atol=0.0)
    for precision in FP32_PRECISIONS:  # AMD supports a subset; see the precision table
        if precision not in supported_fp32_precisions(DEVICE):
            print(f"skipped: input_precision={precision!r} is not supported by this target")
            continue
        a, b = operand(40, 300, "contiguous", torch.float32, gen), operand(300, 24, "sliced", torch.float32, gen)
        worst = max(worst, check(a, b, input_precision=precision))

    a, b = operand(33, 41, "sliced", torch.float16, gen), operand(41, 19, "transposed", torch.float16, gen)
    worst = max(worst, check(a, b, torch.empty(19, 33, device=DEVICE, dtype=torch.float16).t()))
    buffer = torch.full((34, 38), float("nan"), device=DEVICE, dtype=torch.float16)
    worst = max(worst, check(a, b, buffer[1:, ::2]))  # strided output inside a NaN sentinel
    outside = torch.ones_like(buffer, dtype=torch.bool)
    outside[1:, ::2] = False
    assert torch.isnan(buffer[outside]).all(), "a store escaped the output view"
    for m, n, s0, s1 in itertools.product(range(4), range(4), range(7), range(7)):  # vs brute force
        offsets = [i * s0 + j * s1 for i in range(m) for j in range(n)]
        assert _injective_2d((m, n), (s0, s1)) == (len(set(offsets)) == len(offsets))
    a2, b2 = operand(2, 5, "contiguous", torch.float16, gen), operand(5, 2, "contiguous", torch.float16, gen)
    worst = max(worst, check(a2, b2, torch.empty(6, device=DEVICE, dtype=torch.float16).as_strided((2, 2), (2, 3))))
    torch.testing.assert_close(matmul(a, b, index_64=True), matmul(a, b, index_64=False), rtol=0, atol=0)
    assert matmul(a[:0], b).shape == (0, 19) and (matmul(a[:, :0], b[:0]) == 0).all()
    graded = torch.ones(2, 2, device=DEVICE, requires_grad=True)
    f32 = torch.ones(2, 2, device=DEVICE)
    overlapping = torch.empty(4, device=DEVICE, dtype=torch.float16).as_strided((2, 2), (1, 1))
    for bad in (lambda: matmul(a, b.float()), lambda: matmul(a, b[:-1]), lambda: matmul(graded, graded),
                lambda: matmul(a, b, a[:, :19]), lambda: matmul(a2, b2, overlapping),
                lambda: matmul(f32, f32, input_precision="bf16x3")):
        try:
            bad()
        except (TypeError, ValueError):
            continue
        raise AssertionError("an invalid call was accepted")
    print(f"Stride-general matmul checks passed; worst element used {worst:.1%} of its tolerance.")
```

### Read it line by line

1. **Grouped mapping:** section 3's arithmetic; `group_rows` handles the partial last group.
2. **Index vectors:** int32 unless `INDEX_64`; that `if` is resolved at compile time, so each variant contains one branch.
3. **Masks:** `row_ok`/`col_ok` once, `k_ok` per step; loads pad with `0.0`, the identity of the sum.
4. **Addresses:** `base + index*stride` everywhere, rebuilt from `ks` each step, with no layout assumption.
5. **Dot and store:** `tl.dot` accumulates into FP32 (each precision string compiles separately); `acc.to(C.dtype.element_ty)` is the only output rounding, and the store mask keeps padded lanes from writing, which the NaN-sentinel test checks.
6. **Wrapper and report:** it validates the contract, rejects an `out` that aliases an input or overlaps itself, handles empty problems on the host, and chooses `INDEX_64`. `_injective_2d` is exact: two elements collide only if `di*s0 = -dj*s1` with `|di| < M`, `|dj| < N`, and every solution is a multiple of `(s1/g, -s0/g)` with `g = gcd(s0, s1)`; the script checks it against brute force. The final line reports the largest fraction of tolerance used; near 100% for FP16/FP32 would mean the model is too tight, while interpreter BF16 approaches it because of the truncating cast.

## 6. Lab B: a fused epilogue

After the K loop each program owns a finished FP32 `(BM, BN)` tile, so elementwise work needs no synchronization before the single store: add `bias[n]`, apply an activation, cast.

**Available math.** `triton.language` 3.9 has `tl.erf` and `tl.sigmoid` but **no `tl.tanh`** (a GPU-specific one lives in `triton.language.extra.libdevice`). Exact GELU is `0.5*x*(1 + erf(x/sqrt(2)))`. The tanh approximation `0.5*x*(1 + tanh(u))`, `u = sqrt(2/pi)*(x + 0.044715x^3)`, equals `x*sigmoid(2u)` because `0.5*(1 + tanh(u)) = 1/(1 + e^(-2u))`. Evaluate that sigmoid stably: with `e = exp(-|z|)`, use `1/(1 + e)` for `z >= 0` and `e/(1 + e)` otherwise, so `exp` never overflows and saturation is exact. Compare each variant with its matching FP64 reference, `F.gelu(..., approximate="none")` or `approximate="tanh"`: the two differ by up to about `5e-4` (near `x = -2.7`), enough to fail a test against the wrong one.

**Bytes saved.** Unfused, `Y = gelu(A @ B + bias)` writes `C`, reads `C` and `bias` and writes `T`, then reads `T` and writes `Y`: **four extra `M x N` passes**, `4MNs` bytes, plus another `4MN` read and `sMN` write if an FP32 result is cast separately. A fair baseline may fold the bias into the GEMM (`torch.addmm`, `F.linear`), leaving two. Dividing the extra memory time by compute-bound matmul time:

$$
\frac{4MNs/B_{\mathrm{mem}}}{2MNK/P_{\mathrm{peak}}} = \frac{2\,s\,P_{\mathrm{peak}}}{B_{\mathrm{mem}}\,K}.
$$

The benefit depends only on K and the device's ridge ratio, not on M or N, while the matmul stays compute-bound:

<!-- book-test: stdlib -->
```python
import math

peak_flops, bandwidth, s = 300e12, 2e12, 2  # hypothetical device; FP16 bytes per element
m, n, k = 4096, 11008, 4096                  # illustrative LLM MLP up-projection

matmul_seconds = 2 * m * n * k / peak_flops
assert matmul_seconds > s * (m * k + k * n + m * n) / bandwidth  # compute-bound idealization
separate = (2 * m * n + n) * s + 2 * m * n * s  # add: read C, bias; write T. GELU: read T; write Y
fused = n * s                                    # bias only; C never leaves registers
saved = separate - fused
assert saved == 4 * m * n * s
ratio = saved / bandwidth / matmul_seconds
assert math.isclose(ratio, 2 * s * peak_flops / (bandwidth * k))  # independent of M and N
print(f"saved {saved / 1e6:.0f} MB = {saved / bandwidth * 1e6:.0f} us vs {matmul_seconds * 1e6:.0f} us ({ratio:.1%})")
for depth in (256, 1024, 4096, 16384):
    print(f"K={depth:5d}: separate epilogue / matmul time = {2 * s * peak_flops / (bandwidth * depth):.1%}")
```

On this hypothetical device, fusion is worth about 15% of the matmul at K = 4,096, and an unfused epilogue would cost more than the matmul at K = 256. These are model numbers, not measurements.

**Tolerance propagation.** `|act(x_hat) - act(x)| <= max|act'| * |x_hat - x|`, and the slope is at most 1 for ReLU and about 1.13 for GELU, so section 4's `atol` is scaled by it. An extra `sqrt(K + 1)` FP32-ulp term covers bias-add and activation rounding, and FP32 GELU outputs get `2^-20` relative slack for GPU transcendental approximations. Lab B's code is in section 7's combined script.

## 7. Lab C: autotuning you can explain

The Triton 3.9 autotuner ([R5](#12-official-references)) behaves as follows:

- **Key:** the named arguments' values **plus every tensor argument's dtype** (appended automatically). A caller-passed `constexpr` is keyed only if listed, so this lab lists `HAS_BIAS` and `ACTIVATION` (a GELU epilogue may prefer different tiles). Strides and device are not keyed.
- **Key choice is a cost decision:** each new key compiles and benchmarks every surviving config. Keying on exact `M` re-tunes for every batch size, which can be ruinous in serving; `M_BUCKET = min(next_power_of_2(M), 4096)`, an argument that exists only for the key, lets M = 17 and M = 30 share an entry.
- **Pruning:** `early_config_prune(configs, named_args, **kwargs)` must return at least one config. This one drops tiles far larger than the problem and configs whose rough shared-memory estimate `stages*(BM + BN)*BK*s` exceeds the device limit. One survivor means no benchmarking at all. Configs that fail to compile (`OutOfResources` and similar) are timed as infinite anyway, so pruning mainly **saves tuning time**.
- **Inspection:** `kernel.best_config` is the config just used, `kernel.cache` maps keys to winners, and `TRITON_PRINT_AUTOTUNING=1` prints key, tuning time, and winner whenever tuning runs.
- **Mutation:** tuning reruns the kernel, so one that updates an input needs `reset_to_zero=[...]` or `restore_value=[...]`.
- **Cold versus warm:** the first call per key pays compilation and benchmarking for every candidate; later calls only launch. Report both ([Chapter 3](../chapters/03_measurement_and_experiments.md#separate-cold-warm-and-steady-state-behavior)). `cache_results=True` or `TRITON_CACHE_AUTOTUNING=1` persists timings on disk.

**Why results do not transfer.** A best config is an empirical fact about one target, dtype, and shape family. Another GPU changes SM count (wave quantization), shared memory (which `num_stages` fit), tensor-core instructions, and L2 size. Another dtype changes bytes per stage and instruction shapes; FP32 `"ieee"` skips tensor cores entirely. The 3.9 disk-cache key holds Triton version, backend target, kernel source, environment, tuning key, and configs; a target names an architecture, not a SKU, clock, or power limit. The in-memory cache ignores the device, so a process driving two GPU models shares entries.

### The combined Lab B + C script

Save as `lab03_fused.py`. It tunes the fused kernel, checks every activation and output dtype against FP64, and walks the cache. Under the interpreter it passes a wall-clock `do_bench` so the tuning machinery runs; those timings mean nothing for GPUs.

```python
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
UNIT_ROUNDOFF = {torch.float16: 2.0**-11, torch.bfloat16: 2.0**-8, torch.float32: 2.0**-24}
ACTIVATIONS = ("none", "relu", "gelu", "gelu_tanh")


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": g}, num_warps=w, num_stages=s)
    for bm, bn, bk, g, w, s in (
        (128, 256, 64, 8, 8, 3), (128, 128, 64, 8, 4, 4), (64, 128, 32, 8, 4, 4),
        (64, 64, 32, 8, 4, 4), (32, 64, 32, 8, 2, 5), (16, 64, 64, 1, 2, 4),
    )
]


def prune_configs(configs, named_args, **kwargs):
    a, m, n = named_args["A"], named_args["M_BUCKET"], triton.next_power_of_2(named_args["N"])
    limit = None if INTERPRET else \
        triton.runtime.driver.active.utils.get_device_properties(a.device.index)["max_shared_mem"]
    kept = [
        c for c in configs
        if c.kwargs["BLOCK_M"] <= max(16, m) and c.kwargs["BLOCK_N"] <= max(16, n)  # not mostly masked
        and (limit is None or  # rough shared-memory estimate; the compiler has the final word
             c.num_stages * (c.kwargs["BLOCK_M"] + c.kwargs["BLOCK_N"]) * c.kwargs["BLOCK_K"]
             * a.element_size() <= limit)
    ]
    return kept or [configs[-1]]


def _wall_clock_bench(kernel_call, quantiles):
    """Interpreter-only stand-in: exercises the tuning machinery, says nothing about GPUs."""
    start = time.perf_counter()
    kernel_call()
    return [(time.perf_counter() - start) * 1e3 for _ in quantiles]


@triton.autotune(
    configs=CONFIGS,
    key=["M_BUCKET", "N", "K", "HAS_BIAS", "ACTIVATION"],
    prune_configs_by={"early_config_prune": prune_configs},
    do_bench=_wall_clock_bench if INTERPRET else None,
)
@triton.jit
def _fused_matmul_kernel(
    A, B, Bias, C, M, N, K, M_BUCKET,  # M_BUCKET only feeds the autotuning key
    stride_am, stride_ak, stride_bk, stride_bn, stride_bias, stride_cm, stride_cn,
    HAS_BIAS: tl.constexpr, ACTIVATION: tl.constexpr, DOT_IN_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pids_per_group = GROUP_M * num_pid_n
    first_pid_m = (pid // pids_per_group) * GROUP_M
    group_rows = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % pids_per_group) % group_rows
    pid_n = (pid % pids_per_group) // group_rows
    rows = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)  # always 64-bit here
    cols = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    row_ok = rows < M
    col_ok = cols < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + offs_k
        k_ok = ks < K
        a = tl.load(A + rows[:, None] * stride_am + ks[None, :] * stride_ak,
                    mask=row_ok[:, None] & k_ok[None, :], other=0.0)
        b = tl.load(B + ks[:, None] * stride_bk + cols[None, :] * stride_bn,
                    mask=k_ok[:, None] & col_ok[None, :], other=0.0)
        if DOT_IN_FP32:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        acc = tl.dot(a, b, acc, input_precision="ieee")

    # Epilogue: FP32 registers only, then one rounding in the store.
    if HAS_BIAS:
        bias = tl.load(Bias + cols * stride_bias, mask=col_ok, other=0.0)
        acc = acc + bias.to(tl.float32)[None, :]
    if ACTIVATION == "relu":
        acc = tl.maximum(acc, 0.0)
    elif ACTIVATION == "gelu":
        acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))
    elif ACTIVATION == "gelu_tanh":  # x * sigmoid(2u) == 0.5 * x * (1 + tanh(u))
        xc = tl.minimum(tl.maximum(acc, -100.0), 100.0)  # past |x| = 100, sigmoid(2u) is exactly 0 or 1
        z = 1.5957691216057308 * (xc + 0.044715 * xc * xc * xc)  # z = 2u, finite
        e = tl.exp(-tl.abs(z))  # in (0, 1]: never overflows
        acc = acc * tl.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))  # stable sigmoid(z)
    tl.store(C + rows[:, None] * stride_cm + cols[None, :] * stride_cn,
             acc.to(C.dtype.element_ty), mask=row_ok[:, None] & col_ok[None, :])


def matmul_fused(a, b, bias=None, *, activation="none", out=None, out_dtype=None):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected (M, K) @ (K, N).")
    if a.dtype not in UNIT_ROUNDOFF or b.dtype != a.dtype:
        raise TypeError("Inputs must share dtype float16, bfloat16, or float32.")
    if a.device.type != DEVICE.type or b.device != a.device:
        raise ValueError(f"Inputs must share one {DEVICE.type} device.")
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}.")
    (m, k), n = a.shape, b.shape[1]
    if bias is not None and (bias.shape != (n,) or bias.dtype not in UNIT_ROUNDOFF or bias.device != a.device):
        raise ValueError("bias must be a float (N,) tensor on the inputs' device.")
    if any(t is not None and t.requires_grad for t in (a, b, bias)):
        raise ValueError("This lab operator is forward-only.")
    out_dtype = out_dtype or (a.dtype if out is None else out.dtype)
    out = torch.empty((m, n), device=a.device, dtype=out_dtype) if out is None else out
    if out.shape != (m, n) or out.dtype != out_dtype or out_dtype not in UNIT_ROUNDOFF \
            or out.device != a.device or not out.is_contiguous():
        raise ValueError("out must be a contiguous float (M, N) tensor on the inputs' device.")
    inputs = {t.untyped_storage().data_ptr() for t in (a, b, bias) if t is not None and t.numel()}
    if out.numel() and out.untyped_storage().data_ptr() in inputs:  # checked before any tuning run
        raise ValueError("out must not share storage with a, b, or bias.")
    if m == 0 or n == 0:
        return out
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
    with _device_guard(a):
        _fused_matmul_kernel[grid](
            a, b, bias if bias is not None else out, out, m, n, k,
            min(triton.next_power_of_2(m), 4096),
            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            0 if bias is None else bias.stride(0), out.stride(0), out.stride(1),
            HAS_BIAS=bias is not None, ACTIVATION=activation,
            DOT_IN_FP32=INTERPRET and a.dtype == torch.bfloat16,
        )
    return out


def reference(a, b, bias=None, activation="none"):
    x = a.double().cpu() @ b.double().cpu()
    x = x if bias is None else x + bias.double().cpu()
    if activation == "relu":
        return torch.relu(x)
    if activation.startswith("gelu"):
        return F.gelu(x, approximate="tanh" if activation == "gelu_tanh" else "none")
    return x


def tolerances(out_dtype, k, activation="none", z=8.0):
    """Section 4's rule, propagated through the activation (slope <= 1.13 for GELU)."""
    gelu = activation.startswith("gelu")
    u32 = 2.0**-24
    atol = (1.13 if gelu else 1.0) * z * u32 * (k / math.sqrt(6.0) + math.sqrt(k + 1.0))
    return 2.0 * UNIT_ROUNDOFF[out_dtype] + (2.0**-20 if gelu else 0.0), atol


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 for a CPU logic check.")
    gen = torch.Generator().manual_seed(5)
    tuner = _fused_matmul_kernel
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for m, n, k in ((1, 1, 1), (17, 19, 23), (33, 65, 300)):
            a = torch.randn(m, k, generator=gen).to(DEVICE, dtype)
            weight = torch.randn(n, k, generator=gen).to(DEVICE, dtype)  # nn.Linear layout
            bias = torch.randn(n, generator=gen).to(DEVICE, dtype)
            for activation in ACTIVATIONS:
                for out_dtype in (dtype, torch.float32):
                    actual = matmul_fused(a, weight.t(), bias, activation=activation, out_dtype=out_dtype)
                    assert actual.dtype == out_dtype
                    rtol, atol = tolerances(out_dtype, k, activation)
                    torch.testing.assert_close(actual.double().cpu(),
                                               reference(a, weight.t(), bias, activation),
                                               rtol=rtol, atol=atol)

    # Fused versus staged FP16 ops (simulated on CPU): staging rounds three times.
    a = torch.randn(64, 512, generator=gen).to(DEVICE, torch.float16)
    b = torch.randn(512, 48, generator=gen).to(DEVICE, torch.float16)
    bias = torch.randn(48, generator=gen).to(DEVICE, torch.float16)
    exact = reference(a, b, bias, "gelu")
    fused = matmul_fused(a, b, bias, activation="gelu").double().cpu()
    staged = F.gelu((a.cpu().float() @ b.cpu().float()).half() + bias.cpu()).double()
    print(f"max |error| vs FP64: fused {(fused - exact).abs().max():.2e}, "
          f"staged {(staged - exact).abs().max():.2e}")

    # Saturation: huge pre-activations must give exactly x or 0, as PyTorch's GELUs do.
    zeros_a, zeros_b = torch.zeros(2, 16, device=DEVICE), torch.zeros(16, 6, device=DEVICE)
    extremes = torch.tensor([-1e20, -1e4, -30.0, 30.0, 1e4, 1e20], device=DEVICE)
    for activation in ("gelu", "gelu_tanh"):
        torch.testing.assert_close(matmul_fused(zeros_a, zeros_b, extremes, activation=activation).double().cpu(),
                                   reference(zeros_a, zeros_b, extremes, activation), rtol=2**-23, atol=1e-30)

    x, w, y = (torch.randn(48, 48, generator=gen).to(DEVICE, torch.float16) for _ in range(3))
    for args, kwargs in (((x, w), {"out": x}), ((x, w), {"out": w}), ((x, w, y[0]), {"out": y})):
        try:
            matmul_fused(*args, **kwargs)  # out aliases a, b, or bias
        except ValueError:
            continue
        raise AssertionError("an aliasing out was accepted")

    # Autotuning: key = (M_BUCKET, N, K, HAS_BIAS, ACTIVATION) + every tensor argument's dtype.
    matmul_fused(a[:17], b)
    print("best_config:", tuner.best_config)
    entries = len(tuner.cache)
    matmul_fused(a[:30], b)                                  # same M bucket (32): no tuning
    assert len(tuner.cache) == entries
    matmul_fused(a, b)                                       # bucket 64: tunes again
    matmul_fused(a.bfloat16(), b.bfloat16())                 # dtype is part of the key
    assert len(tuner.cache) == entries + 2
    for key, config in list(tuner.cache.items())[-3:]:
        print(" ", key, "->", config.kwargs, f"warps={config.num_warps} stages={config.num_stages}")

    if INTERPRET:
        print("Cold/warm timing skipped: interpreter time is CPU simulation time.")
    else:
        x = torch.randn(1000, 1000, device=DEVICE, dtype=torch.float16)
        y = torch.empty_like(x)
        torch.cuda.synchronize()
        start = time.perf_counter()
        matmul_fused(x, x, out=y)  # new key: compile and benchmark every surviving config
        torch.cuda.synchronize()
        cold_ms = (time.perf_counter() - start) * 1e3
        warm_ms = triton.testing.do_bench(lambda: matmul_fused(x, x, out=y), return_mode="median")
        print(f"cold {cold_ms:.1f} ms, warm median {warm_ms:.4f} ms, config {tuner.best_config}")
    print("Fused, autotuned matmul checks passed.")
```

### Read the new parts

1. `CONFIGS` follows the official tutorial's style plus a `BLOCK_M = 16` config for skinny M. `@triton.autotune` wraps `@triton.jit`, and the grid is a `lambda meta:` because block sizes are unknown until a config is chosen.
2. `HAS_BIAS` and `ACTIVATION` are `constexpr`, so each combination compiles to straight-line code; without a bias, `out` is a never-dereferenced placeholder pointer. Before any launch or tuning run, the wrapper rejects an `out` sharing storage with `a`, `b`, or `bias`: other programs still need those operands, and tuning would rerun the kernel on mutated inputs.
3. The bias is loaded once per program, widened to FP32, and broadcast with `bias[None, :]`; nothing leaves FP32 until `tl.store`. The tanh GELU uses the stable sigmoid; clamping `x` to `[-100, 100]` inside the cubic only prevents `x^3` overflow, because beyond that range the FP32 sigmoid is exactly 0 or 1 either way. A saturation test feeds pre-activations up to `+-1e20` and expects exactly `x` or 0, as PyTorch returns. (A clamp on `u` itself would be wrong: `sigmoid(-40) ~ 4e-18` times `x = -1e20` gives about `-425`.)
4. The staged comparison simulates separate FP16 ops, which round three times. The fused result is usually closer to FP64; the script prints both rather than asserting an order.
5. The cache walk shows bucketing, a new bucket, and the automatic dtype key. On a GPU it prints cold (host clock around synchronizations) and warm (`do_bench`) times.

## 8. The benchmark harness

This **companion script** imports `lab03_fused.py`, so save it beside that file as `lab03_bench.py`. Under the interpreter it exits with an explanation. By default it runs a **matched-precision** comparison: PyTorch 2.15's `allow_fp16_reduced_precision_reduction` and `allow_bf16_reduced_precision_reduction` (both default `True`) and `allow_fp16_accumulation` are set to `False` so cuBLAS also reduces in FP32, printed, and restored afterwards; both outputs must pass the FP64 sample check. `--production-defaults` runs a separately labeled comparison with PyTorch's defaults and reports how much of the tolerance PyTorch used instead of asserting. Set `PEAK_TFLOPS` and `PEAK_TBPS` from your GPU's datasheet for the measured dtype.

```python
import contextlib
import sys

import torch
import triton
import triton.testing

from lab03_fused import INTERPRET, matmul_fused, tolerances

PEAK_TFLOPS = None  # dense peak for your GPU and dtype, from the vendor datasheet
PEAK_TBPS = None    # DRAM bandwidth in TB/s, from the same datasheet
SHAPES = {  # (M, N, K); the LLM-like rows are illustrative projection shapes
    "square": [(s, s, s) for s in (512, 1024, 2048, 4096, 8192)],
    "skinny_m": [(m, 4096, 4096) for m in (1, 8, 32, 128)],
    "tall_k": [(256, 256, k) for k in (8192, 32768, 131072)],
    "llm_like": [(4096, 12288, 4096), (4096, 11008, 4096), (4096, 4096, 11008), (16, 12288, 4096)],
}
REDUCTION_FLAGS = ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction")


@contextlib.contextmanager
def matched_precision():
    """Make cuBLAS FP16/BF16 GEMMs reduce in FP32, like the Triton kernel; restore settings after."""
    flags = torch.backends.cuda.matmul
    saved = {name: (getattr(flags, name), getattr(flags, name + "_split_k")) for name in REDUCTION_FLAGS}
    saved_fp16_acc = flags.allow_fp16_accumulation
    try:
        for name in REDUCTION_FLAGS:
            setattr(flags, name, False)
        flags.allow_fp16_accumulation = False
        yield
    finally:
        for name, value in saved.items():
            setattr(flags, name, value)
        flags.allow_fp16_accumulation = saved_fp16_acc


def budget_used(out, a, b, rows):
    """Largest fraction of the section 4 tolerance used on sampled rows (<= 1 passes)."""
    expected = a[rows].double().cpu() @ b.double().cpu()
    rtol, atol = tolerances(out.dtype, a.shape[1])
    return ((out[rows].double().cpu() - expected).abs() / (atol + rtol * expected.abs())).max().item()


def measure(m, n, k, dtype, matched):
    a = torch.randn(m, k, device="cuda", dtype=dtype)
    b = torch.randn(k, n, device="cuda", dtype=dtype)
    out_triton = torch.empty(m, n, device="cuda", dtype=dtype)
    out_torch = torch.empty_like(out_triton)
    matmul_fused(a, b, out=out_triton)  # cold call (compile + tune): excluded from timing
    torch.matmul(a, b, out=out_torch)
    rows = torch.randperm(m, device=a.device)[:8]  # FP64 spot check of sampled rows, both sides
    triton_used, torch_used = budget_used(out_triton, a, b, rows), budget_used(out_torch, a, b, rows)
    assert triton_used <= 1.0 and (torch_used <= 1.0 or not matched), (triton_used, torch_used)
    triton_ms = triton.testing.do_bench(lambda: matmul_fused(a, b, out=out_triton), return_mode="median")
    torch_ms = triton.testing.do_bench(lambda: torch.matmul(a, b, out=out_torch), return_mode="median")
    return triton_ms, torch_ms, 2 * m * n * k / (a.element_size() * (m * k + k * n + m * n)), torch_used


def run_sweep(matched):
    flags = torch.backends.cuda.matmul
    print(torch.cuda.get_device_name(), "| torch", torch.__version__, "| triton", triton.__version__)
    print("comparison:", "matched FP32 reductions" if matched else "PyTorch production defaults",
          {name: getattr(flags, name) for name in (*REDUCTION_FLAGS, "allow_fp16_accumulation")})
    print("| family | M | N | K | dtype | Triton ms | torch ms | Triton TFLOP/s | % of torch | FLOP/B | bound "
          "| torch tol. used |")
    print("|" + " --- |" * 12)
    ridge = PEAK_TFLOPS / PEAK_TBPS if PEAK_TFLOPS and PEAK_TBPS else None
    for family, shapes in SHAPES.items():
        for dtype in (torch.float16, torch.bfloat16):
            for m, n, k in shapes:
                t_ms, r_ms, intensity, torch_used = measure(m, n, k, dtype, matched)
                bound = "?" if ridge is None else ("memory" if intensity < ridge else "compute")
                print(f"| {family} | {m} | {n} | {k} | {str(dtype)[6:]} | {t_ms:.4f} | {r_ms:.4f} "
                      f"| {2 * m * n * k / t_ms / 1e9:.1f} | {100 * r_ms / t_ms:.0f}% "
                      f"| {intensity:.0f} | {bound} | {torch_used:.0%} |")


if __name__ == "__main__":
    if INTERPRET:
        print("Benchmark skipped: interpreter timings measure a CPU simulation, not GPU kernels.")
    elif not torch.cuda.is_available():
        raise RuntimeError("The benchmark needs a supported CUDA/ROCm GPU.")
    elif "--production-defaults" in sys.argv:  # a separately labeled, unmatched comparison
        run_sweep(matched=False)
    else:
        with matched_precision():
            run_sweep(matched=True)
```

**What the numbers mean:**

- **`do_bench`** (3.9) runs the function once, estimates its time over 5 calls, sizes warmup and repetitions from 25 ms and 100 ms budgets, and **clears L2 before every timed repetition**, so inputs start outside L2. It returns milliseconds (mean by default; here the median). Timing both candidates with it gives both the same cache policy.
- **TFLOP/s** `= 2MNK / t / 1e12`, counting a multiply-add as 2 FLOPs and ignoring masked padding. **% of torch** `= torch_ms / triton_ms * 100`, valid for one shape, dtype, and flag set.
- **Allocation policy:** both sides write preallocated outputs; if your application calls `a @ b` (allocating), measure both that way.
- **Roofline placement** ([Chapter 2](../chapters/02_hardware_and_cost_models.md#arithmetic-intensity-and-the-roofline)): compare `I = 2MNK / (s(MK + KN + MN))` with the ridge `P_peak / B_mem`. M = 1 in FP16 gives `I ~ 1` FLOP/byte, memory-bound, so report GB/s and fraction of bandwidth instead. Large squares sit far right of the ridge. Tall-K shapes like `256x256x131072` have high intensity but only 4-16 output tiles, too few programs to fill a GPU; split-K ([Chapter 21](../chapters/21_triton_advanced_patterns.md)) fixes that, tuning cannot.
- **Plots (optional):** decorate a function returning TFLOP/s with `@triton.testing.perf_report(triton.testing.Benchmark(x_names=..., x_vals=..., line_arg=..., line_vals=..., line_names=..., plot_name=..., args=...))` and call `.run(print_data=True, save_path=...)` (needs pandas and matplotlib).

**Results-table template** for your [experiment workbook](../appendices/c_experiment_workbook.md); also record GPU, driver, CUDA/ROCm, PyTorch and Triton versions, clock/power settings, and co-tenants:

| Family | M | N | K | dtype | Flags | `best_config` | Triton ms | torch ms | Triton TFLOP/s | % of torch | FLOP/B | Bound | Cold call ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| square | 4096 | 4096 | 4096 | fp16 |  |  |  |  |  |  |  |  |  |

**Fair-comparison checklist**, on top of [Appendix B's pre-approval checklist](../appendices/b_correctness_and_benchmark_recipes.md#7-a-pre-approval-checklist):

- The timed Triton configuration passed the FP64 spot check.
- Same dtype **and** precision flags (TF32 policy; reduced-precision reductions), printed with the results; an unmatched run is labeled as such.
- Same layouts (no `.contiguous()` copy on one side only) and output policy.
- Both warmed; compile/tune time excluded from warm numbers and **reported separately**.
- Same timing function and L2 policy; medians over repeated process runs.
- Several shape families, including skinny and irregular ones.
- Compared with what production runs, which may be `torch.compile` (exercise 2).

## 9. Exercises

### Exercise 1: Batched matmul with a 3D grid

Extend Lab A to `(Bt, M, K) @ (Bt, K, N)` with batch strides and the grid `(cdiv(M, BM), cdiv(N, BN), Bt)`.

**Acceptance:** matches FP64 `torch.bmm` within section 4 tolerances for `Bt = 1, 3, 7`, tail shapes, a transposed per-batch operand, and an `expand`-broadcast `B` (batch stride 0); rejects an `out` with batch stride 0; names the grid axis that hits a hardware limit first.

<details markdown="1">
<summary>Answer</summary>

Offset the base pointers in 64-bit before the K loop (`batch * stride` reaches `2^31` quickly):

```text
batch = tl.program_id(2).to(tl.int64)
A += batch * stride_ab;  B += batch * stride_bb;  C += batch * stride_cb
```

Stride 0 is fine for loads but in `out` makes programs write the same elements. CUDA allows `2^31 - 1` programs on grid axis 0 but only 65,535 on axes 1 and 2, so put the largest count on axis 0; to keep grouping, launch `(cdiv(M, BM)*cdiv(N, BN), Bt)` with section 3's mapping on axis 0. Check ROCm limits separately.

</details>

### Exercise 2: Compare with `torch.compile(mode="max-autotune")`

Compile `lambda a, b: a @ b` and `lambda a, b, bias: F.gelu(a @ b + bias)` with `mode="max-autotune"`, capture code with `TORCH_LOGS=output_code`, and compare with `lab03_fused.py` at three section 8 shapes.

**Acceptance:** cold and warm times for eager, compiled, and your kernel; which implementation Inductor chose (Triton template with its tile config, or ATen); whether bias + GELU were fused into the GEMM; a rerun with `mode="max-autotune-no-cudagraphs"` with differences explained.

<details markdown="1">
<summary>Answer</summary>

Results vary by GPU, version, and shape; check that you covered these points. Inductor benchmarks its Triton templates **against** ATen (default GEMM backends `ATEN,TRITON,CPP`) and may pick ATen, which appears as an external call in the output code. With `epilogue_fusion` (on by default) the epilogue may be fused into a Triton template or emitted as a pointwise kernel; Lab B's `1/K` model predicts when that matters. `max-autotune` enables CUDA graphs on GPU ([Chapter 8](../chapters/08_torch_compile.md#84-choose-knobs-according-to-the-cost-you-are-attacking)), which cuts launch overhead on small shapes without being a better GEMM; `no-cudagraphs` isolates kernel quality. Inductor's cold time includes its own autotuning.

</details>

### Exercise 3: Layout experiment for a transposed B

`B = W.t()` with contiguous `W: (N, K)` has strides `(1, K)`. **Write a dated prediction first:** faster, slower, or equal versus a contiguous `(K, N)` copy, and why? Then measure three shapes (one skinny-M), plus `W.t().contiguous()` inside the timed region.

**Acceptance:** prediction recorded before timing; medians from at least three process runs; an explanation consistent with the evidence; a data-backed decision on adding a layout flag to the autotune key.

<details markdown="1">
<summary>Answer</summary>

"Small difference, either direction" is reasonable: both layouts have a stride-1 dimension that Triton specializes, and the compiler inserts whatever operand-layout conversion `tl.dot` needs, at an architecture-dependent cost. A large slowdown suggests lost contiguity information; inspect the generated code ([Chapter 19](../chapters/19_triton_debugging_and_profiling.md)) before guessing. A per-call `.contiguous()` moves `2KNs` extra bytes, usually more than any layout effect; transposing weights **once at load time** is a legitimate amortized choice. Because layout is not keyed, the second layout reuses the first one's winner; add a flag only if measured winners differ.

</details>

### Exercise 4: Fuse a residual add

Compute `out = residual + act(A @ B + bias)` with an arbitrarily strided `residual: (M, N)`.

**Acceptance:** FP64 match for contiguous, transposed, and sliced residuals; bytes saved versus a separate add; in-place use allowed only when `out` and `residual` address every element identically, any other overlap rejected, with race and autotuning analysis.

<details markdown="1">
<summary>Answer</summary>

After the activation, load the residual tile with the output mask and add it in FP32. Unfused, the epilogue traffic is write `y`, read `y`, read `residual`, write `out`: `4MNs`. Fused, it is read `residual`, write `out`: `2MNs`. The saving is exactly the intermediate's write and read, `2MNs`. In place is race-free only when `residual` and `out` have the same data pointer and strides, so the program that reads element `(i, j)` is the only one that writes it. Any other overlap (for example `residual = out.T`) lets one program overwrite values another has not read yet, so reject it: start from `matmul_fused`'s storage check and relax it only for the exact-alias case. Exact aliasing is still **not** safe under autotuning without `restore_value=["R"]`: benchmarking reruns the kernel and would add the residual repeatedly.

</details>

### Exercise 5: Choose GROUP_M

Let `P` be your SM count times resident programs per SM. Use `panels_per_wave` to predict the best `GROUP_M` for an FP16 `8192^3` matmul with `128 x 128` tiles, then measure Lab A at `GROUP_M` in `{1, 4, 8, 16, 64}` for that shape and `128 x 8192 x 8192`.

**Acceptance:** prediction table first; medians from at least three process runs; a profiler L2 hit-rate or DRAM-bytes metric for the best and worst settings; an explanation of the skinny result.

<details markdown="1">
<summary>Answer</summary>

With `64 x 64` tiles and a hypothetical `P` of 100-150, the minimum is near `sqrt(P)`, so 8 or 16; the curve is flat there, which is why 8 is a common default. Gains over `GROUP_M = 1` should be largest when a row-major wave's B footprint far exceeds L2. For M = 128 and `BM = 128`, `num_pid_m = 1`, so every `GROUP_M` gives the same mapping and differences are noise: a built-in control. If time improves but DRAM bytes do not fall, the L2 explanation is unconfirmed.

</details>

## 10. Review questions

<details markdown="1">
<summary>1. What do GROUP_M = 1 and GROUP_M >= num_pid_m reduce to?</summary>

Row-major and column-major tile order: both correct, neither balances A- and B-panel reuse within a wave.

</details>

<details markdown="1">
<summary>2. Why must the 64-bit decision use padded extents?</summary>

Masked lanes still compute addresses, so padded offsets can overflow int32 even when every real element's offset fits.

</details>

<details markdown="1">
<summary>3. Why is rtol tied to the output dtype while atol grows with K?</summary>

Output rounding is proportional to `|c|`; accumulation and input-conversion errors build over K terms and do not vanish when `c` is near zero.

</details>

<details markdown="1">
<summary>4. Why is the worst-case error bound a poor test threshold at large K?</summary>

It grows like `K^2*u` for random data and at K = 4,096 equals one product, so a dropped K term would pass.

</details>

<details markdown="1">
<summary>5. When does epilogue fusion matter most?</summary>

At small K: saved bytes scale with `MN` and matmul time with `MNK`, so the relative benefit is `2*s*P_peak / (B_mem*K)`.

</details>

<details markdown="1">
<summary>6. What is in the Triton 3.9 autotune key, and what is not?</summary>

The values of arguments named in `key` plus every tensor argument's dtype; not unlisted `constexpr` values, strides, or the device.

</details>

<details markdown="1">
<summary>7. Why can a config tuned on one GPU be wrong on another of the same architecture?</summary>

SKUs differ in SM count, clocks, power limits, bandwidth, and L2, changing wave quantization and the compute/memory balance; the disk cache keys the architecture, not the SKU.

</details>

<details markdown="1">
<summary>8. What does "92% of torch.matmul" not tell you?</summary>

Anything about other shapes, dtypes, layouts, precision flags, allocation policies, cold start, or end-to-end impact.

</details>

## 11. Quick-reference sheet

| Need | Pattern (Triton 3.9) |
| --- | --- |
| Element address | `base + i*stride_i + j*stride_j` (elements, not bytes) |
| Grouped order | `first = (pid // (G*num_pid_n))*G`; `rows = min(num_pid_m - first, G)`; `pid_m = first + (pid % (G*num_pid_n)) % rows`; `pid_n = (pid % (G*num_pid_n)) // rows` |
| 64-bit indexing | `.to(tl.int64)` on index vectors **before** multiplying by strides; decide on host from padded extents |
| FP32 dot precision | `tl.dot(a, b, acc, input_precision="ieee")` (or `"tf32"`, `"tf32x3"`, `"bf16x3"`, `"bf16x6"`, as the target allows); default from `TRITON_F32_DEFAULT` or the target |
| GELU (exact / tanh) | `0.5*x*(1 + tl.erf(x*0.70710678))` / `x*tl.sigmoid(2*u)` |
| Tolerances vs FP64 | `rtol = 2*u_out`; `atol = 8*sigma_a*sigma_b*(K*2^-24/sqrt(6) + u_in*sqrt(2K/3))` |
| Unit roundoff | FP16 `2^-11`, BF16 `2^-8`, FP32 `2^-24`; TF32 input `2^-10` (truncation) |
| Autotune | `@triton.autotune(configs, key, prune_configs_by={"early_config_prune": f})` above `@triton.jit` |
| Inspect tuning | `kernel.best_config`, `kernel.cache`, `TRITON_PRINT_AUTOTUNING=1` |
| Persist tuning; mutating kernels | `cache_results=True` or `TRITON_CACHE_AUTOTUNING=1`; `reset_to_zero=[...]`, `restore_value=[...]` |
| Time a kernel | `triton.testing.do_bench(fn, return_mode="median")` (ms; clears L2 per repetition) |
| Throughput, intensity | `2MNK/t/1e12` TFLOP/s; `2MNK / (s(MK + KN + MN))` FLOP/byte |

Before calling a matmul kernel done, state its **layout contract, ownership map, offset width, precision path, tolerance derivation, tuning key, and benchmark conditions**.

## 12. Official references

| Ref | Resource | Use it for |
| --- | --- | --- |
| R1 | [Triton matrix multiplication tutorial (v3.9.0)](https://github.com/triton-lang/triton/blob/v3.9.0/python/tutorials/03-matrix-multiplication.py) | Grouped ordering, configs, fused activation |
| R2 | [`triton.language.dot`](https://triton-lang.org/main/python-api/generated/triton.language.dot.html) | `input_precision` options and defaults |
| R3 | [`triton.autotune`](https://triton-lang.org/main/python-api/generated/triton.autotune.html) | Configs, key, pruning, reset/restore |
| R4 | [`triton.testing.do_bench`](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html) | Timing units and statistics |
| R5 | [Autotuner source (v3.9.0)](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/autotuner.py) | Exact key, cache, and pruning behavior |
| R6 | [Interpreter source (v3.9.0)](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/interpreter.py) | What the CPU interpreter emulates |
| R7 | [PyTorch numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) | Reduced precision and TF32 |
| R8 | [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) | TF32 and reduced-precision-reduction flags |
| R9 | [`torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) | `max-autotune` modes |
| R10 | [Higham and Mary, "A New Approach to Probabilistic Rounding Error Analysis," SIAM J. Sci. Comput. 41(5), 2019](https://doi.org/10.1137/18M1226312) | Why typical errors grow like `sqrt(K)*u` |

Checked on 2026-12-01 against Triton v3.9.0 and current PyTorch documentation; consult the documentation for your installed release.
