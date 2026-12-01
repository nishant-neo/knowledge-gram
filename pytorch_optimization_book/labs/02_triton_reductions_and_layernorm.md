---
title: "Lab 2 - Reductions and Layer Normalization"
tags: [triton, lab, reductions, layernorm, numerics, benchmarking]
---

# Lab 2: Reductions and layer normalization

[Book contents](../README.md) | [Reductions chapter](../chapters/16_triton_memory_and_reductions.md) | [Normalization chapter](../chapters/17_triton_fusion_and_normalization.md) | [Lab 3](./03_triton_matmul_and_benchmarking.md)

**Audience:** You finished [Lab 1](./01_triton_vector_add_softmax.md) and chapters 15-17.
**Focus:** Reductions whose width is not limited by one tile, the numerical analysis behind them, and a LayerNorm forward pass that a backward pass can build on.
**Suggested pace:** Six sessions of 60-90 minutes; session 6 needs a GPU.

By the end, you should be able to:

- Write a row reduction that walks any width in fixed-size chunks with FP32 accumulation and correct masks.
- Build a test matrix whose cases each target a specific bug, and derive tolerances instead of guessing them.
- Demonstrate catastrophic cancellation and derive the parallel variance merge.
- Implement LayerNorm forward that saves the statistics a backward pass needs.
- Benchmark a memory-bound kernel against an explicit byte model.

**Execution status:** Every script was executed under the Triton CPU interpreter (`TRITON_INTERPRET=1`, Triton 3.9.0, PyTorch 2.15 CPU build, Python 3.14, Linux). No kernel has been compiled for or timed on a GPU for this edition, and the benchmark's GPU path has not been executed. Nothing here is a measured speedup.

## Contents

1. [Learning route](#1-learning-route)
2. [What this lab adds to chapters 16 and 17](#2-what-this-lab-adds-to-chapters-16-and-17)
3. [Running the scripts](#3-running-the-scripts)
4. [A reusable test matrix](#4-a-reusable-test-matrix)
5. [Lab A: arbitrary-width strided row reductions](#5-lab-a-arbitrary-width-strided-row-reductions)
6. [Lab B: numerically stable variance](#6-lab-b-numerically-stable-variance)
7. [Lab C: LayerNorm forward with saved statistics](#7-lab-c-layernorm-forward-with-saved-statistics)
8. [A bandwidth benchmark harness](#8-a-bandwidth-benchmark-harness)
9. [Exercises](#9-exercises)
10. [Review questions and answers](#10-review-questions-and-answers)
11. [Quick-reference sheet](#11-quick-reference-sheet)
12. [Official references](#12-official-references)

## 1. Learning route

| Session | Study | Finish when you can... |
| --- | --- | --- |
| 1 | Sections 2-4 | Name the bug each test-matrix dimension catches and explain both tolerance terms. |
| 2 | Section 5 | Trace the chunk loop for width `3*BLOCK + 17` and explain every mask and 64-bit cast. |
| 3 | Sections 6.1-6.2 | Run the cancellation demonstration and derive the merge formula unaided. |
| 4 | Sections 6.3 and 7 | Explain re-masking after centering and why `mean` and `rstd` are saved. |
| 5 | Exercises 1-4 under the interpreter | Pass each exercise's acceptance criteria using the shared test matrix. |
| 6 | Section 8 and exercise 5 on a GPU | Fill in the results table, with correctness checked before timing. |

For each lab: predict, run, explain the result, then break one assumption on purpose and confirm that a test catches it.

## 2. What this lab adds to chapters 16 and 17

The kernels in [chapter 16](../chapters/16_triton_memory_and_reductions.md#complete-example-strided-row-sums) and [chapter 17](../chapters/17_triton_fusion_and_normalization.md#complete-forward-only-layer-normalization-example) load a whole row as one padded tile, `BLOCK = next_power_of_2(width)`, and cap width at 4,096. The tile shape is tied to the problem size: width 4,097 needs 8,192 lanes, and width 100,000 needs a tile no program should hold.

This lab separates the two. `BLOCK` becomes a tuning parameter, a loop walks the row in chunks, and an accumulator carries state between chunks. That raises three questions: what state must survive between chunks, and in what precision (Lab A); whether a statistic that needs the mean can be chunked without losing accuracy (Lab B); and how often a row must be read and what backward needs saved (Lab C).

Save all files from this lab in one directory:

| File | Section | Needs a GPU? |
| --- | --- | --- |
| `lab2_testkit.py` | 4 | No; plain PyTorch |
| `lab2a_row_reductions.py` | 5 | No under `TRITON_INTERPRET=1` |
| `lab2b_variance_demo.py` | 6.1 | No; standard library only |
| `lab2b_row_variance.py` | 6.3 | No under `TRITON_INTERPRET=1` |
| `lab2c_layernorm.py` | 7 | No under `TRITON_INTERPRET=1` |
| `lab2_bench.py` | 8 | Yes for timing; prints a skip message under the interpreter |

Each Triton script is standalone apart from importing the test helpers from `lab2_testkit.py`.

## 3. Running the scripts

On a supported Linux GPU machine (see [Lab 1, section 3](./01_triton_vector_add_softmax.md#3-prepare-a-suitable-environment)):

```bash
python lab2a_row_reductions.py
```

Anywhere Triton installs, including a CPU-only Linux machine or VM, run the same file under the interpreter:

```bash
TRITON_INTERPRET=1 python lab2a_row_reductions.py
```

`DEVICE` is the CPU under the interpreter and `cuda` otherwise; wrappers reject tensors on any other device type, and each `__main__` block runs the full test matrix against an FP64 PyTorch reference.

The interpreter runs each program instance sequentially with NumPy. Passing under it **does** establish that indexing, strides, masks, loop bounds, dtype conversions, and arithmetic are right for every tested shape. It does **not** establish that the kernel compiles for a GPU, fits register or shared-memory limits, behaves under truly concurrent programs, or runs fast. `num_warps` is ignored, and the reduction order differs from the GPU's, one reason the tolerances below hold for any order. Rounding can differ too: Triton 3.9.0's interpreter converts FP32 to BF16 by truncation, while compiled kernels round to nearest-even by default, so interpreter BF16 results can be one unit in the last place away from GPU results. [Chapter 19](../chapters/19_triton_debugging_and_profiling.md) covers the interpreter and GPU-side tools in depth.

## 4. A reusable test matrix

A test matrix should not be "many random shapes". Each dimension below exists because a specific, common bug passes every case without it:

| Dimension | Values | Bug it is there to catch |
| --- | --- | --- |
| Rows | 0, 1, 7 | Launching a zero-sized grid; tests that only ever see one program; accidental row-tiling assumptions (odd count) |
| Width | 1, `B-1`, `B`, `B+1`, `3B+17` | Degenerate rows; a tail with no full chunk; an off-by-one extra or missing chunk at an exact fit; a second chunk with one valid lane; several full chunks plus a tail |
| Layout | contiguous, column-sliced, transposed | Ignoring the column stride or storage offset (`base[:, 1::2]` has offset 1, stride 2); swapping stride roles (`.T` has strides `(1, rows)`) |
| Dtype | FP32, FP16, BF16 | Accumulating in the input dtype; storing the wrong output dtype |
| Values | random, constant rows, large offset, mixed magnitude | Constant rows: padding leaking into a variance, the epsilon path. Large offset (`1000 + N(0, 1)`): cancellation. Mixed magnitude (six decades): order-sensitive absorption |

Widths are expressed in units of the block size `B` under test, because "boundary" means a chunk boundary. The matrix has `3 x 5 x 3 x 3 x 4 = 540` cases per block size.

### How the tolerances are chosen

Values are generated in FP64 and rounded **once** to the test dtype; the kernel and the FP64 PyTorch reference then see the same rounded inputs, so input quantization is not counted as kernel error. Two error sources remain:

1. **FP32 arithmetic inside the kernel.** A floating-point sum whose longest chain of dependent additions has length `k` satisfies the classical bound

    $$
    |\hat{s}-s| \le \gamma_k \sum_i |x_i|,\qquad \gamma_k=\frac{k u}{1-k u},\quad u=2^{-24}.
    $$

    The chunk loop adds at most `ceil(width / B)` values per lane, then `tl.sum` combines lanes in a tree of depth about `log2(B)`. `fp32_rel` sets `k` to that chain length plus 2 and returns `4 k u`; the factor 4 covers the surrounding multiplications and divisions and a different summation tree, such as the interpreter's. Each lab multiplies this budget by the quantity its error scales with, such as `sum |x|` for a sum.
2. **The final rounding into the output dtype**, at most `u_dtype |y|`. `store_tol` returns `rtol = finfo.eps`, twice that, which also admits the interpreter's BF16 truncation, and an absolute floor of one subnormal spacing, `finfo.tiny * finfo.eps`:

| Output dtype | `rtol` | `atol` floor |
| --- | --- | --- |
| FP32 | `1.19e-07` | `1.40e-45` |
| FP16 | `9.77e-04` | `5.96e-08` |
| BF16 | `7.81e-03` | `9.18e-41` |

Why not one fixed `rtol=1e-3, atol=1e-5`? Because the right absolute tolerance depends on the data. An FP32 mean of `1000 + N(0, 1)` rows is accurate only to about `1000 u`. A fixed `atol` small enough to catch a dropped element in `N(0, 1) * 1e-3` data fails a correct kernel on the large-offset rows, and one loose enough to pass them hides that bug. Scaling by the data keeps every case both passable and sensitive. Never widen a bound to make a failure disappear ([appendix B, section 3](../appendices/b_correctness_and_benchmark_recipes.md#3-understand-the-tolerance-rule)).

We do not compare against `x.sum(dim=1)` in the input dtype: PyTorch rounds that result to FP16 or BF16, a different output contract.

Save as `lab2_testkit.py`. Running it directly checks the shapes and strides and prints the tolerance table above:

```python
"""Shared test matrix, tolerances, and checks for Lab 2 (lab2_testkit.py)."""
import itertools
import math
import zlib
from dataclasses import dataclass

import torch

DTYPES = (torch.float32, torch.float16, torch.bfloat16)
LAYOUTS = ("contiguous", "column_sliced", "transposed")
VALUE_KINDS = ("random", "constant", "large_offset", "mixed_magnitude")
ROWS = (0, 1, 7)
U32 = 2.0**-24  # unit roundoff of the FP32 arithmetic inside every lab kernel


@dataclass(frozen=True)
class Case:
    rows: int
    width: int
    layout: str
    dtype: torch.dtype
    values: str

    def __str__(self) -> str:
        dtype = str(self.dtype).replace("torch.", "")
        return f"rows={self.rows} width={self.width} {self.layout} {dtype} {self.values}"


def widths_for(block: int) -> tuple[int, ...]:
    return (1, block - 1, block, block + 1, 3 * block + 17)


def iter_cases(block: int, dtypes=DTYPES, rows=ROWS):
    grid = itertools.product(rows, widths_for(block), LAYOUTS, dtypes, VALUE_KINDS)
    for r, width, layout, dtype, values in grid:
        yield Case(r, width, layout, dtype, values)


def _logical_values(case: Case, gen: torch.Generator) -> torch.Tensor:
    shape = (case.rows, case.width)
    noise = torch.randn(shape, generator=gen, dtype=torch.float64)
    if case.values == "random":
        values = noise
    elif case.values == "constant":  # a different constant in every row
        values = 3.0 * torch.randn((case.rows, 1), generator=gen, dtype=torch.float64)
        values = values.expand(shape)
    elif case.values == "large_offset":
        values = 1000.0 + noise
    elif case.values == "mixed_magnitude":  # |x| spans about six decades
        exponent = 6.0 * torch.rand(shape, generator=gen, dtype=torch.float64) - 3.0
        values = noise * 10.0**exponent
    else:
        raise ValueError(f"unknown value kind {case.values!r}")
    return values.to(case.dtype)  # round once; the reference sees the same values


def make_input(case: Case, device: torch.device) -> torch.Tensor:
    gen = torch.Generator().manual_seed(zlib.crc32(str(case).encode()))
    values = _logical_values(case, gen)
    if case.layout == "contiguous":
        return values.contiguous().to(device)
    if case.layout == "column_sliced":  # storage offset 1, column stride 2
        base = torch.zeros((case.rows, 2 * case.width + 1), dtype=case.dtype)
        base[:, 1::2] = values
        return base.to(device)[:, 1::2]
    if case.layout == "transposed":  # strides (1, rows)
        return values.T.contiguous().to(device).T
    raise ValueError(f"unknown layout {case.layout!r}")


def fp32_rel(width: int, block: int) -> float:
    """4x the worst-case relative bound k*u for an FP32 reduction chain of k steps."""
    chain = math.ceil(width / block) + math.ceil(math.log2(block)) + 2
    return 4 * chain * U32


def store_tol(dtype: torch.dtype) -> tuple[float, float]:
    """(rtol, atol) for one final rounding into dtype: 2u relative, subnormal spacing."""
    info = torch.finfo(dtype)
    return info.eps, info.tiny * info.eps


def assert_bounded(actual, expected, atol, rtol, case, what) -> None:
    """Require |actual - expected| <= atol + rtol * |expected| elementwise."""
    actual = actual.detach().cpu().double()
    if actual.shape != expected.shape:
        raise AssertionError(f"{what} [{case}]: shape {tuple(actual.shape)}")
    error = (actual - expected).abs()
    bound = atol + rtol * expected.abs()
    bad = ~(error <= bound)  # also flags NaN
    if bad.any():
        worst = torch.where(bad, error - bound, torch.zeros_like(error)).argmax()
        raise AssertionError(
            f"{what} [{case}]: {int(bad.sum())} values out of bound; worst error "
            f"{error.flatten()[worst].item():.3e} > bound {bound.flatten()[worst].item():.3e}"
        )


def assert_rejects(fn, exception: type, label: str) -> None:
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"{label}: expected {exception.__name__}")


if __name__ == "__main__":
    cases = list(iter_cases(block=128))
    for case in cases:
        x = make_input(case, torch.device("cpu"))
        assert x.shape == (case.rows, case.width) and x.dtype == case.dtype
    sliced = make_input(Case(3, 5, "column_sliced", torch.float16, "random"), "cpu")
    transposed = make_input(Case(3, 5, "transposed", torch.float32, "random"), "cpu")
    assert sliced.stride() == (11, 2) and sliced.storage_offset() == 1
    assert transposed.stride() == (1, 3)
    for dtype in DTYPES:
        print(str(dtype), "rtol=%.3g atol=%.3g" % store_tol(dtype))
    print(f"Test matrix has {len(cases)} cases per block size.")
```

Reading notes:

- The per-case seed comes from the case label, so any failure reproduces in isolation.
- `values.to(case.dtype)` happens before the layout is built, so all three layouts carry identical logical values.
- `assert_bounded` checks the same inequality as `torch.testing.assert_close`, `|a - r| <= atol + rtol |r|`, but accepts per-row or per-element `atol` tensors. `~(error <= bound)` makes NaN fail.
- `assert_rejects` tests the contract's rejection paths; an operator that silently accepts unsupported input has an untested contract.

## 5. Lab A: arbitrary-width strided row reductions

**Contract:** `x` is a 2D tensor on `DEVICE` with dtype FP16, BF16, or FP32 and any strides, including a storage offset. Rows may be zero; width must be at least 1 because the mean of nothing is undefined. Tensors that require gradients are rejected. The result is two new contiguous FP32 vectors, `sums` and `means`. `block` is a power of two of at least 16; by default it is the next power of two of the width, capped at 1,024.

Ownership: program `r` owns row `r` and both of its outputs. Inside the program, lane `j` of the accumulator owns columns `j, j + B, j + 2B, ...`. For width `3B + 17` the loop runs four times, and in the last iteration only lanes `0-16` are valid.

Save as `lab2a_row_reductions.py`:

```python
"""Lab A: arbitrary-width strided row sums and means (lab2a_row_reductions.py)."""
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from lab2_testkit import assert_bounded, assert_rejects, fp32_rel, iter_cases
from lab2_testkit import make_input, store_tol

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
SUPPORTED = (torch.float16, torch.bfloat16, torch.float32)


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _row_sum_mean_kernel(X, Sum, Mean, stride_r, stride_c, width,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_r
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + lanes
        x = tl.load(x_row + cols.to(tl.int64) * stride_c,
                    mask=cols < width, other=0.0)
        acc += x.to(tl.float32)
    total = tl.sum(acc, axis=0)
    tl.store(Sum + row, total)
    tl.store(Mean + row, total / width)


def _check_rows_input(x: torch.Tensor, block) -> int:
    """Validate the contract and return the column block size to use."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a 2D tensor (rows, width).")
    if x.device.type != DEVICE.type:
        raise ValueError(f"x must be on a {DEVICE.type} device.")
    if x.dtype not in SUPPORTED:
        raise TypeError("x must be float16, bfloat16, or float32.")
    if x.requires_grad:
        raise ValueError("This lab operator is forward-only.")
    if x.shape[1] == 0:
        raise ValueError("width must be at least 1 (the mean is undefined).")
    if block is None:
        block = min(1024, max(16, triton.next_power_of_2(x.shape[1])))
    if block < 16 or block & (block - 1):
        raise ValueError("block must be a power of two >= 16.")
    return block


def row_sum_mean(x: torch.Tensor, *, block=None, num_warps: int = 4):
    """Return FP32 (sums, means) of each row of a strided 2D tensor."""
    block = _check_rows_input(x, block)
    rows, width = x.shape
    sums = torch.empty(rows, dtype=torch.float32, device=x.device)
    means = torch.empty_like(sums)
    if rows > 0:
        with _device_guard(x):
            _row_sum_mean_kernel[(rows,)](
                x, sums, means, x.stride(0), x.stride(1), width,
                BLOCK=block, num_warps=num_warps,
            )
    return sums, means


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set "
                           "TRITON_INTERPRET=1 for a CPU logic check.")
    BLOCK = 128
    rtol = store_tol(torch.float32)[0]
    count = 0
    for case in iter_cases(BLOCK):
        x = make_input(case, DEVICE)
        sums, means = row_sum_mean(x, block=BLOCK)
        ref = x.cpu().double()
        abs_sum = ref.abs().sum(dim=1)
        rel = fp32_rel(case.width, BLOCK)
        assert_bounded(sums, ref.sum(dim=1), rel * abs_sum, rtol, case, "sum")
        assert_bounded(means, ref.mean(dim=1), rel * abs_sum / case.width,
                       rtol, case, "mean")
        count += 1
    x = torch.randn(3, 5, device=DEVICE)
    assert_rejects(lambda: row_sum_mean(x.int()), TypeError, "int dtype")
    assert_rejects(lambda: row_sum_mean(x[:, :0]), ValueError, "zero width")
    assert_rejects(lambda: row_sum_mean(x[0]), ValueError, "1D input")
    assert_rejects(lambda: row_sum_mean(x.to("meta")), ValueError, "device")
    assert_rejects(lambda: row_sum_mean(x, block=96), ValueError, "block")
    assert_rejects(lambda: row_sum_mean(x.clone().requires_grad_()),
                   ValueError, "autograd")
    print(f"Lab A: {count} row-sum/mean cases and 6 contract checks passed.")
```

### Read the kernel line by line

1. `tl.program_id(0).to(tl.int64)` widens before `row * stride_r`. A `(70_000, 32_768)` tensor has over `2^31` elements, and a 32-bit product would wrap silently. `cols.to(tl.int64) * stride_c` does the same for transposed inputs, where `stride_c` equals the row count.
2. `x_row` hoists the row's base pointer out of the loop.
3. `acc` is a **vector** of `BLOCK` FP32 partial sums. Each chunk adds elementwise, which is cheap; the cross-lane tree reduction (`tl.sum`) runs once after the loop instead of once per chunk.
4. `for start in range(0, width, BLOCK)` has a runtime trip count while the tile shape stays `BLOCK`, so one compiled kernel serves every width. That removes the cap.
5. The mask `cols < width` keeps the tail in bounds, and `other=0.0`, the identity of addition, leaves `acc` unchanged in masked lanes.
6. `.to(tl.float32)` comes before accumulation. FP16 overflows above 65,504, and BF16 has 8 significand bits, so `256 + 1` rounds back to `256`.
7. `total / width` divides by the true width, never by `BLOCK`.
8. The scalar stores need no mask: each of the `rows` programs owns one output position.

On the host, zero rows return empty outputs without a launch, and `_device_guard` selects the input's GPU (a no-op under the interpreter).

**Break it on purpose.** Change the accumulator to `tl.zeros([BLOCK], dtype=X.dtype.element_ty)` and remove `.to(tl.float32)`. Under the interpreter the first failure is `rows=1 width=127 contiguous float16 random`, even though each lane adds only one value at that width: `tl.sum` returns its input's floating-point dtype, so the cross-lane tree itself now rounds to FP16. Restore the FP32 accumulator before continuing.

**Checkpoint:** For width 256 and `BLOCK=128`, how many iterations run, and how many lanes are masked in the last one? (Two; none. An exact fit must not run an extra, fully masked iteration, and `range` guarantees it does not.)

## 6. Lab B: numerically stable variance

### 6.1 Cancellation on the CPU

The identity `Var(x) = E[x^2] - E[x]^2` is exact in real arithmetic and dangerous in floating point. With mean `mu` and standard deviation `sigma`, both terms are about `mu^2 + sigma^2` while their difference is `sigma^2`. Rounding `E[x^2]` **even once** to FP32 costs about `u (mu^2 + sigma^2)`, a relative variance error of roughly `u (mu / sigma)^2`, already about `0.06` for `mu / sigma = 1000`. No summation order can recover information lost in that rounding.

This standard-library script emulates FP32 exactly: `f32(...)` rounds each binary64 result to binary32, which for a single `+`, `-`, `*`, or `/` on binary32 operands equals the correctly rounded binary32 result, because binary64's 53-bit significand exceeds the `2 * 24 + 2` bits that this double-rounding argument needs. It compares four methods with an exact rational reference on 4,096 samples of `offset + N(0, 1)`. Save as `lab2b_variance_demo.py` and run it with `python3`:

<!-- book-test: stdlib -->
```python
"""Lab B, part 1: variance cancellation in emulated FP32 (lab2b_variance_demo.py)."""
import random
import struct
from fractions import Fraction


def f32(value: float) -> float:
    """Round a binary64 result to the nearest binary32 value."""
    return struct.unpack("f", struct.pack("f", value))[0]


def naive_var(xs):
    s = q = 0.0
    for x in xs:
        s = f32(s + x)
        q = f32(q + f32(x * x))
    mean = f32(s / len(xs))
    return f32(f32(q / len(xs)) - f32(mean * mean))


def chunk_stats(xs):
    """Two-pass statistics of one chunk: (count, mean, M2)."""
    s = 0.0
    for x in xs:
        s = f32(s + x)
    mean = f32(s / len(xs))
    m2 = 0.0
    for x in xs:
        d = f32(x - mean)
        m2 = f32(m2 + f32(d * d))
    return len(xs), mean, m2


def welford_var(xs):
    mean = m2 = 0.0
    for n, x in enumerate(xs, start=1):
        delta = f32(x - mean)
        mean = f32(mean + f32(delta / n))
        m2 = f32(m2 + f32(delta * f32(x - mean)))
    return f32(m2 / len(xs))


def merge(a, b):
    """Combine (count, mean, M2) of two disjoint sets."""
    na, mean_a, m2_a = a
    nb, mean_b, m2_b = b
    n = na + nb
    delta = f32(mean_b - mean_a)
    mean = f32(mean_a + f32(delta * f32(nb / n)))
    m2 = f32(f32(m2_a + m2_b) + f32(f32(delta * delta) * f32(na * nb / n)))
    return n, mean, m2


def chunk_merge_var(xs, chunk=256):
    stats = [chunk_stats(xs[i:i + chunk]) for i in range(0, len(xs), chunk)]
    while len(stats) > 1:  # pairwise tree, like a parallel reduction
        stats = [merge(*stats[i:i + 2]) if i + 1 < len(stats) else stats[i]
                 for i in range(0, len(stats), 2)]
    n, _, m2 = stats[0]
    return f32(m2 / n)


def exact_var(xs):
    mean = sum(map(Fraction, xs)) / len(xs)
    return sum((Fraction(x) - mean) ** 2 for x in xs) / len(xs)


rng = random.Random(0)
methods = {"naive": naive_var, "two-pass": lambda xs: f32(chunk_stats(xs)[2] / len(xs)),
           "Welford": welford_var, "chunk-merge": chunk_merge_var}
print(f"{'offset':>8}" + "".join(f"{name:>13}" for name in methods))
for offset in (0.0, 1e2, 1e3, 1e4):
    xs = [f32(offset + rng.gauss(0.0, 1.0)) for _ in range(4096)]
    exact = exact_var(xs)
    errors = {name: abs(Fraction(fn(xs)) - exact) / exact for name, fn in methods.items()}
    print(f"{offset:>8.0e}" + "".join(f"{float(e):>13.2e}" for e in errors.values()))
    assert all(errors[name] < 1e-3 for name in ("two-pass", "Welford", "chunk-merge"))
assert errors["naive"] > 1e-1, "E[x^2] - E[x]^2 should have failed at offset 1e4"
print("Stable variants stayed accurate; the naive formula lost the variance.")
```

Output (deterministic for this seed):

```text
  offset        naive     two-pass      Welford  chunk-merge
   0e+00     1.75e-06     1.31e-06     9.60e-07     1.02e-07
   1e+02     3.38e-03     8.37e-07     1.09e-06     4.16e-07
   1e+03     1.15e+00     9.58e-07     5.20e-05     1.41e-05
   1e+04     1.33e+02     1.32e-05     3.97e-05     4.62e-05
Stable variants stayed accurate; the naive formula lost the variance.
```

Read the table by columns:

- **Naive** degrades in proportion to `(offset / sigma)^2`: 115% relative error at offset 1,000 and over 13,000% at 10,000. It can even return a negative variance.
- **Two-pass** computes the mean, then `sum (x - mean)^2`. Its mean is inexact too, but `sum (x - m)^2 = sum (x - xbar)^2 + n (xbar - m)^2`, so a mean error `delta` enters only as `delta^2`.
- **Welford** updates the mean and the sum of squared deviations one element at a time, reading the data once.
- **Chunk-merge** computes two-pass statistics per 256-element chunk and merges them pairwise in a tree, the shape of a parallel reduction. Chunk-mean errors enter the merge linearly, so it trails two-pass slightly, yet stays four to six orders of magnitude better than naive at large offsets.

### 6.2 Deriving the merge formula

Let set `A` have `n_a` elements, mean `mu_a`, and `M2_a = sum_{x in A} (x - mu_a)^2`, and likewise for a disjoint set `B`. Write `n = n_a + n_b` and `delta = mu_b - mu_a`. The combined mean is the weighted average:

$$
\mu=\frac{n_a\mu_a+n_b\mu_b}{n}=\mu_a+\delta\,\frac{n_b}{n}.
$$

For the sum of squares, center each set at its own mean. For any constant `c`, `sum_{x in A} (x - c)^2 = M2_a + n_a (mu_a - c)^2`, because the cross term `2 (mu_a - c) sum_{x in A} (x - mu_a)` is zero. Apply this with `c = mu`, using `mu_a - mu = -delta n_b / n` and `mu_b - mu = delta n_a / n`:

$$
M_2=M_{2,a}+M_{2,b}+n_a\frac{\delta^2 n_b^2}{n^2}+n_b\frac{\delta^2 n_a^2}{n^2}
=M_{2,a}+M_{2,b}+\delta^2\,\frac{n_a n_b}{n}.
$$

Two special cases are worth recognizing:

- **Welford's update** is the merge with `n_b = 1` and `M2_b = 0`: `mu = mu_a + (x - mu_a) / n` and `M2 = M2_a + (x - mu_a)(x - mu)`, which is the `welford_var` loop above.
- **A tree of merges** is associative in exact arithmetic, so chunk, lane, or program statistics can be combined in any fixed tree, which is what a split-row variance (exercise 4) relies on.

The population variance is `M2 / n` and the sample variance is `M2 / (n - 1)`. LayerNorm uses the population form.

### 6.3 A chunked two-pass variance kernel

A one-pass merge reads the row once but adds arithmetic and a first-order sensitivity to chunk-mean errors. A chunked two-pass reads the row twice, the second time often from cache for moderate widths, and has the cleanest error analysis: the mean error appears only squared. This kernel uses two passes; exercise 4 uses the merge where splitting a row makes it unavoidable.

**Contract:** Same as Lab A. Returns FP32 `(means, variances)` with the population (`correction=0`) definition.

Save as `lab2b_row_variance.py`:

```python
"""Lab B, part 2: chunked two-pass row variance (lab2b_row_variance.py)."""
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from lab2_testkit import assert_bounded, assert_rejects, fp32_rel, iter_cases
from lab2_testkit import make_input, store_tol

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
SUPPORTED = (torch.float16, torch.bfloat16, torch.float32)


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _row_mean_var_kernel(X, Mean, Var, stride_r, stride_c, width,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_r
    lanes = tl.arange(0, BLOCK)
    # Pass 1: the mean, accumulated in FP32 lanes.
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + lanes
        x = tl.load(x_row + cols.to(tl.int64) * stride_c,
                    mask=cols < width, other=0.0)
        acc += x.to(tl.float32)
    mean = tl.sum(acc, axis=0) / width
    # Pass 2: re-read the row and sum squared deviations from that mean.
    sq_acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + lanes
        valid = cols < width
        x = tl.load(x_row + cols.to(tl.int64) * stride_c,
                    mask=valid, other=0.0)
        centered = tl.where(valid, x.to(tl.float32) - mean, 0.0)
        sq_acc += centered * centered
    tl.store(Mean + row, mean)
    tl.store(Var + row, tl.sum(sq_acc, axis=0) / width)


def _check_rows_input(x: torch.Tensor, block) -> int:
    """Validate the contract and return the column block size to use."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a 2D tensor (rows, width).")
    if x.device.type != DEVICE.type:
        raise ValueError(f"x must be on a {DEVICE.type} device.")
    if x.dtype not in SUPPORTED:
        raise TypeError("x must be float16, bfloat16, or float32.")
    if x.requires_grad:
        raise ValueError("This lab operator is forward-only.")
    if x.shape[1] == 0:
        raise ValueError("width must be at least 1.")
    if block is None:
        block = min(1024, max(16, triton.next_power_of_2(x.shape[1])))
    if block < 16 or block & (block - 1):
        raise ValueError("block must be a power of two >= 16.")
    return block


def row_mean_var(x: torch.Tensor, *, block=None, num_warps: int = 4):
    """Return FP32 (means, population variances) of each row."""
    block = _check_rows_input(x, block)
    rows, width = x.shape
    means = torch.empty(rows, dtype=torch.float32, device=x.device)
    variances = torch.empty_like(means)
    if rows > 0:
        with _device_guard(x):
            _row_mean_var_kernel[(rows,)](
                x, means, variances, x.stride(0), x.stride(1), width,
                BLOCK=block, num_warps=num_warps,
            )
    return means, variances


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set "
                           "TRITON_INTERPRET=1 for a CPU logic check.")
    BLOCK = 128
    rtol = store_tol(torch.float32)[0]
    count = 0
    for case in iter_cases(BLOCK):
        x = make_input(case, DEVICE)
        means, variances = row_mean_var(x, block=BLOCK)
        ref = x.cpu().double()
        rel = fp32_rel(case.width, BLOCK)
        mean_atol = rel * ref.abs().mean(dim=1)
        var_ref = (ref - ref.mean(dim=1, keepdim=True)).square().mean(dim=1)
        assert_bounded(means, ref.mean(dim=1), mean_atol, rtol, case, "mean")
        assert_bounded(variances, var_ref, rel * var_ref + 2 * mean_atol**2,
                       rtol, case, "variance")
        count += 1
    x = torch.randn(3, 5, device=DEVICE)
    assert_rejects(lambda: row_mean_var(x.double()), TypeError, "float64")
    assert_rejects(lambda: row_mean_var(x[:, :0]), ValueError, "zero width")
    assert_rejects(lambda: row_mean_var(x.to("meta")), ValueError, "device")
    print(f"Lab B: {count} mean/variance cases and 3 contract checks passed.")
```

What to notice:

1. Pass 1 is Lab A's loop; the mean is a scalar live across the second loop.
2. Pass 2 re-reads the row. `tl.where(valid, x - mean, 0.0)` is essential: a masked lane loaded as `0` becomes `-mean` after centering and would add `mean^2`. This is [chapter 16's](../chapters/16_triton_memory_and_reductions.md#exercises) padding subtlety, now inside a loop where only the last chunk has padding.
3. The test's bound `rel * var + 2 * mean_atol^2` mirrors the two-pass error structure: a relative term from summing squares plus a squared mean-error term. For constant rows only the squared term remains.

**Break it on purpose.** Replace pass 2 by accumulating `x * x` in pass 1 and returning `E[x^2] - mean^2`. Under the interpreter the first failure is `rows=1 width=127 contiguous float32 constant`: the true variance is zero, and the naive formula leaves a rounding residue. Collect all failures instead of stopping, and nearly every large-offset case wider than one column fails too, with relative errors up to about 30%, while every random and mixed-magnitude case passes. A matrix of random values alone would have approved the broken kernel. Restore pass 2.

## 7. Lab C: LayerNorm forward with saved statistics

For a row of width `D`:

$$
\mu=\frac{1}{D}\sum_i x_i,\qquad
r=\Big(\frac{1}{D}\sum_i (x_i-\mu)^2+\epsilon\Big)^{-1/2},\qquad
y_i=(x_i-\mu)\,r\,\gamma_i+\beta_i .
$$

**Contract:**

- `x`: 2D `(rows, width)` on `DEVICE`; FP16, BF16, or FP32; any strides; `rows >= 0`, `width >= 1`. Higher-rank callers reshape to `(-1, D)` with the normalized dimension last.
- `weight`, `bias`: each `None` or a contiguous `(width,)` tensor with `x`'s dtype and device; mixed dtypes are rejected, not converted.
- `eps`: finite and positive. Forward-only: inputs requiring gradients are rejected.
- Returns new contiguous tensors: `y` in `x.dtype`, and FP32 `mean` and `rstd` of length `rows`.

**Why save `mean` and `rstd`?** With `xhat = (x - mean) * rstd` and `g = dy * gamma`, the input gradient is `rstd * (g - mean(g) - xhat * mean(g * xhat))`. Saving 8 bytes per row avoids recomputing two reductions in backward and guarantees that backward uses exactly the forward statistics, `eps` and rounding included. Storing `rstd` rather than the variance also keeps `eps` and the square root out of backward. [Chapter 17](../chapters/17_triton_fusion_and_normalization.md#what-training-would-additionally-require) derives the gradient, and [chapter 20](../chapters/20_triton_backward_and_custom_ops.md) builds the backward kernels on this design.

Save as `lab2c_layernorm.py`:

```python
"""Lab C: LayerNorm forward with saved statistics (lab2c_layernorm.py)."""
import math
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from lab2_testkit import assert_bounded, assert_rejects, fp32_rel, iter_cases
from lab2_testkit import make_input, store_tol

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
SUPPORTED = (torch.float16, torch.bfloat16, torch.float32)


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _layer_norm_fwd_kernel(
    X, W, B, Y, Mean, Rstd, stride_xr, stride_xc, stride_yr, width, eps,
    HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_xr
    y_row = Y + row * stride_yr
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):  # pass 1: mean
        cols = start + lanes
        x = tl.load(x_row + cols.to(tl.int64) * stride_xc,
                    mask=cols < width, other=0.0)
        acc += x.to(tl.float32)
    mean = tl.sum(acc, axis=0) / width
    sq_acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):  # pass 2: centered variance
        cols = start + lanes
        valid = cols < width
        x = tl.load(x_row + cols.to(tl.int64) * stride_xc,
                    mask=valid, other=0.0)
        centered = tl.where(valid, x.to(tl.float32) - mean, 0.0)
        sq_acc += centered * centered
    rstd = tl.rsqrt(tl.sum(sq_acc, axis=0) / width + eps)
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)
    for start in range(0, width, BLOCK):  # pass 3: normalize and store
        cols = start + lanes
        valid = cols < width
        x = tl.load(x_row + cols.to(tl.int64) * stride_xc,
                    mask=valid, other=0.0)
        y = tl.where(valid, (x.to(tl.float32) - mean) * rstd, 0.0)
        if HAS_WEIGHT:
            y = y * tl.load(W + cols, mask=valid, other=0.0).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(B + cols, mask=valid, other=0.0).to(tl.float32)
        tl.store(y_row + cols, y.to(Y.dtype.element_ty), mask=valid)


def layer_norm_forward(x, weight=None, bias=None, eps=1e-5, *, block=None,
                       num_warps=4):
    """Return (y, mean, rstd); y has x's dtype, mean/rstd are FP32 per row."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a 2D tensor (rows, width).")
    if x.device.type != DEVICE.type:
        raise ValueError(f"x must be on a {DEVICE.type} device.")
    if x.dtype not in SUPPORTED:
        raise TypeError("x must be float16, bfloat16, or float32.")
    rows, width = x.shape
    if width == 0:
        raise ValueError("width must be at least 1.")
    for name, p in (("weight", weight), ("bias", bias)):
        if p is not None and not (
            isinstance(p, torch.Tensor) and p.shape == (width,)
            and p.dtype == x.dtype and p.device == x.device and p.is_contiguous()
        ):
            raise ValueError(f"{name} must be a contiguous ({width},) tensor "
                             "with x's dtype and device, or None.")
    if any(t is not None and t.requires_grad for t in (x, weight, bias)):
        raise ValueError("Forward-only; see chapter 20 for the backward pass.")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) \
            or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive number.")
    if block is None:
        block = min(1024, max(16, triton.next_power_of_2(width)))
    if block < 16 or block & (block - 1):
        raise ValueError("block must be a power of two >= 16.")
    y = torch.empty((rows, width), dtype=x.dtype, device=x.device)
    mean = torch.empty(rows, dtype=torch.float32, device=x.device)
    rstd = torch.empty_like(mean)
    if rows > 0:
        with _device_guard(x):
            _layer_norm_fwd_kernel[(rows,)](
                x, x if weight is None else weight, x if bias is None else bias,
                y, mean, rstd, x.stride(0), x.stride(1), y.stride(0), width,
                float(eps), HAS_WEIGHT=weight is not None,
                HAS_BIAS=bias is not None, BLOCK=block, num_warps=num_warps,
            )
    return y, mean, rstd


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set "
                           "TRITON_INTERPRET=1 for a CPU logic check.")
    BLOCK, EPS = 128, 1e-5
    count = 0
    for i, case in enumerate(iter_cases(BLOCK)):
        x = make_input(case, DEVICE)
        gen = torch.Generator().manual_seed(i)
        w = (1 + 0.5 * torch.randn(case.width, generator=gen)).to(case.dtype)
        b = torch.randn(case.width, generator=gen).to(case.dtype)
        affine = (("none", None, None), ("affine", w, b), ("weight-only", w, None))
        for label, w_arg, b_arg in affine:
            w_arg = None if w_arg is None else w_arg.to(DEVICE)
            b_arg = None if b_arg is None else b_arg.to(DEVICE)
            y, mean, rstd = layer_norm_forward(x, w_arg, b_arg, EPS, block=BLOCK)
            ref = x.cpu().double()
            w64 = None if w_arg is None else w_arg.cpu().double()
            b64 = None if b_arg is None else b_arg.cpu().double()
            y_ref = torch.nn.functional.layer_norm(ref, (case.width,), w64, b64, EPS)
            mean_ref = ref.mean(dim=1)
            var_ref = (ref - mean_ref[:, None]).square().mean(dim=1)
            rstd_ref = (var_ref + EPS).rsqrt()
            # First-order error propagation from FP32 statistics into y.
            rel = fp32_rel(case.width, BLOCK)
            mean_atol = rel * ref.abs().mean(dim=1)
            rstd_rel = 0.5 * (rel * var_ref + 2 * mean_atol**2) / (var_ref + EPS) + rel
            xhat = ((ref - mean_ref[:, None]) * rstd_ref[:, None]).abs()
            w_abs = 1.0 if w64 is None else w64.abs()
            b_abs = 0.0 if b64 is None else b64.abs()
            y_rtol, y_floor = store_tol(case.dtype)
            y_atol = (w_abs * (rstd_ref[:, None] * mean_atol[:, None]
                               + xhat * rstd_rel[:, None])
                      + rel * (w_abs * xhat + b_abs) + y_floor)
            tag = f"{case} {label}"
            assert_bounded(y, y_ref, y_atol, y_rtol, tag, "y")
            assert_bounded(mean, mean_ref, mean_atol, rel, tag, "mean")
            assert_bounded(rstd, rstd_ref, 0.0, rstd_rel, tag, "rstd")
            assert y.dtype == case.dtype and y.is_contiguous()
            count += 1
    x = torch.randn(3, 5, device=DEVICE)
    w = torch.ones(5, device=DEVICE)
    assert_rejects(lambda: layer_norm_forward(x, w[:4]), ValueError, "weight shape")
    assert_rejects(lambda: layer_norm_forward(x, w.half()), ValueError, "weight dtype")
    assert_rejects(lambda: layer_norm_forward(x, eps=0.0), ValueError, "eps")
    assert_rejects(lambda: layer_norm_forward(x, eps=float("nan")), ValueError, "eps")
    assert_rejects(lambda: layer_norm_forward(x.to("meta")), ValueError, "device")
    assert_rejects(lambda: layer_norm_forward(x.int()), TypeError, "int dtype")
    assert_rejects(lambda: layer_norm_forward(x, w.clone().requires_grad_()),
                   ValueError, "autograd")
    print(f"Lab C: {count} LayerNorm cases and 7 contract checks passed.")
```

### Read the kernel line by line

1. Passes 1 and 2 are Lab B's two-pass statistics. `tl.rsqrt` may be an approximate instruction on a GPU; the tolerance's `rel` term covers that.
2. `mean` and `rstd` are stored before pass 3, one unmasked scalar per program.
3. Pass 3 reads `x` a third time and normalizes in FP32. `HAS_WEIGHT` and `HAS_BIAS` are `constexpr`, so each combination compiles separately without the unused branch; an absent parameter gets `x` as a never-dereferenced placeholder pointer.
4. `tl.where(valid, ..., 0.0)` keeps masked lanes finite. They load `x = 0`, and `(0 - mean) * rstd` can exceed the FP16 range (mean 1,000 and `rstd` 316 for a width-1 row). Those lanes are never stored, but the overflowing cast makes the interpreter emit a NumPy warning, and finite dead lanes keep debugging output readable.
5. `y.to(Y.dtype.element_ty)` makes the only lossy rounding explicit, once, at the store.

**Three reads versus one.** Compulsory traffic is one read of `x` and one write of `y`, but this kernel reads each row three times. For rows of a few kilobytes the re-reads usually hit in cache; for very wide rows they may not. The alternatives are chapter 17's single tile when the row fits in registers, or one-pass merged statistics (section 6.2) plus one normalization pass. Measure which case applies.

**Test design.** Each case runs three affine modes: none, weight and bias, and weight only. If the kernel's mean is off by `dmu` and its `rstd` by a relative `dr`, first-order error propagation gives

$$
|\delta y_i| \lesssim |\gamma_i|\big(r\,\delta\mu+|\hat{x}_i|\,\delta r\big)+\text{rel}\,\big(|\gamma_i\hat{x}_i|+|\beta_i|\big),
$$

plus the per-dtype store tolerance. The `r * dmu` term explains a case that fixed tolerances get wrong. For constant rows, `r = eps^(-1/2)`, about 316 for `eps = 1e-5`, so a harmless FP32 rounding of the mean is amplified 316 times in `y`. PyTorch's FP32 LayerNorm has the same sensitivity.

**Mixed precision.** CUDA autocast runs `layer_norm` in FP32 and returns FP32, so a model under autocast has a different baseline from this kernel's "output in `x.dtype`" contract. Compare against the path your model executes ([chapter 7](../chapters/07_precision_and_amp.md#73-autocast-chooses-operation-precision-not-a-universal-model-dtype)).

## 8. A bandwidth benchmark harness

These kernels do a few FLOPs per byte, so the question is how close they come to moving the necessary bytes at the device's memory bandwidth.

### Derive the byte count first

Count **compulsory** traffic: the bytes any correct implementation must move at least once. For LayerNorm forward with `R` rows, width `D`, element size `s`, and affine parameters:

$$
B_{\text{LN}} = \underbrace{R D s}_{\text{read }x} + \underbrace{R D s}_{\text{write }y} + \underbrace{2 D s}_{\text{read }\gamma,\beta} \;(+\;8R\text{ for FP32 mean and rstd}).
$$

The harness omits the `8R` term so every implementation is charged for the same outputs; eager `F.layer_norm` does not return the statistics. The term is under 0.3% of the total for `D = 768` in FP16. For Labs A and B the formula is `R D s + 8R`.

Effective bandwidth is `B / t`; with `t` in milliseconds, `GB/s = B / (t * 1e-3) / 1e9`, in the decimal gigabytes vendors use for peak bandwidth. Interpret it carefully:

- It is **not** a hardware-counter measurement of DRAM traffic. If Lab C's re-reads miss in cache, real traffic exceeds `B` and the effective number drops.
- A value **above** the device's peak means the formula is wrong or the data was cache-resident. In Triton 3.9.0, `do_bench` clears the L2 cache before each timed repetition, which removes the second cause for inputs larger than L2.
- Small shapes are often launch-bound and look slow at any bandwidth.

### The harness

Save as `lab2_bench.py` next to `lab2c_layernorm.py`. Under the interpreter it prints the byte counts and skips timing. On a GPU it checks all three implementations, compiles before timing, and prints a Markdown table:

```python
"""Lab 2 benchmark harness, GPU only (lab2_bench.py, next to lab2c_layernorm.py)."""
import os

import torch
import torch.nn.functional as F
import triton
import triton.testing

from lab2c_layernorm import layer_norm_forward

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
SHAPES = ((4096, 768), (4096, 1023), (4096, 4096), (1024, 16385))
DTYPES = (torch.float16, torch.bfloat16)
EPS = 1e-5


def layer_norm_bytes(rows: int, width: int, element_size: int) -> int:
    """Compulsory traffic: read x, write y, read weight and bias once."""
    return 2 * rows * width * element_size + 2 * width * element_size


def torch_layer_norm(x, w, b):
    return F.layer_norm(x, (x.shape[-1],), w, b, EPS)


def time_ms(fn) -> float:
    return triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median")


def main() -> None:
    if INTERPRET:
        print("TRITON_INTERPRET=1: interpreter timings are meaningless; "
              "benchmark skipped. Compulsory bytes per shape:")
        for rows, width in SHAPES:
            print(f"  fp16 {rows}x{width}: {layer_norm_bytes(rows, width, 2):,} B")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark needs a supported CUDA/ROCm GPU.")
    print(f"GPU={torch.cuda.get_device_name()} torch={torch.__version__} "
          f"triton={triton.__version__}")
    print("| dtype | rows | width | implementation | median ms | effective GB/s |")
    print("| --- | ---: | ---: | --- | ---: | ---: |")
    for dtype in DTYPES:
        for rows, width in SHAPES:
            torch.manual_seed(0)
            x = torch.randn(rows, width, device="cuda", dtype=dtype)
            w = torch.randn(width, device="cuda", dtype=dtype)
            b = torch.randn(width, device="cuda", dtype=dtype)
            torch.compiler.reset()
            compiled = torch.compile(torch_layer_norm, dynamic=False)
            impls = {
                "triton (lab C)": lambda: layer_norm_forward(x, w, b, EPS)[0],
                "torch eager": lambda: torch_layer_norm(x, w, b),
                "torch.compile": lambda: compiled(x, w, b),
            }
            expected = torch_layer_norm(x.float(), w.float(), b.float())
            for fn in impls.values():  # smoke check (full matrix: lab C); compiles
                torch.testing.assert_close(fn().float(), expected,
                                           rtol=2e-2, atol=2e-2)
            torch.cuda.synchronize()
            nbytes = layer_norm_bytes(rows, width, x.element_size())
            for name, fn in impls.items():
                ms = time_ms(fn)
                gbps = nbytes / (ms * 1e-3) / 1e9
                print(f"| {str(dtype)[6:]} | {rows} | {width} | {name} "
                      f"| {ms:.4f} | {gbps:.0f} |")


if __name__ == "__main__":
    main()
```

Design choices to keep when you adapt it:

- Correctness is checked **before** timing, and that first call also absorbs Triton JIT and `torch.compile` compilation.
- `torch.compiler.reset()` with `dynamic=False` gives each shape a fresh, shape-specialized graph, avoiding recompilation limits and dynamic-shape kernels. If production uses dynamic shapes, benchmark that too.
- Each timed callable includes its own output allocation, as in real use. `do_bench` times device events, and its cache clear keeps the GPU busy while Python runs, so wrapper overhead is largely hidden. For small, launch-bound shapes, also time a synchronized wall-clock loop ([chapter 3](../chapters/03_measurement_and_experiments.md#gpu-events-and-host-wall-time-answer-different-questions)).
- `return_mode="median"` resists occasional slow repetitions; record the spread across runs as well.
- Widths 1,023 and 16,385 exercise chunk tails and the default block choice.

### Results table template

Record the GPU, its vendor peak bandwidth, driver, and `torch`/`triton` versions above the table, and fill it from your own runs only:

| dtype | R x D | Implementation | Median ms | Spread across runs | Effective GB/s | % of peak | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| fp16 | 4096 x 768 | triton (lab C) | | | | | |
| fp16 | 4096 x 768 | torch eager | | | | | |
| fp16 | 4096 x 768 | torch.compile | | | | | |

### Fair-comparison checklist

- Correctness passed for every implementation and shape before timing ([appendix B, section 2](../appendices/b_correctness_and_benchmark_recipes.md#2-build-an-adversarial-but-focused-input-matrix)).
- Same semantics: dtypes, affine terms, `eps`, outputs, and autocast policy.
- Compilation excluded from steady-state timing and measured separately if cold start matters.
- Same allocation policy and layout everywhere; no input generation or copies inside the timed callable.
- One written byte formula, identical for every implementation.
- GPU, driver, package versions, and contention recorded; several runs, not one.
- The operator's share of end-to-end time measured before claiming application impact ([appendix B, section 7](../appendices/b_correctness_and_benchmark_recipes.md#7-a-pre-approval-checklist)).

A lower effective bandwidth than `torch.compile` is a legitimate result. Inductor generates fused Triton kernels for normalization too, and its generated code includes Welford-style reduction helpers.

## 9. Exercises

Each exercise is complete only when its acceptance criteria pass. Reuse `lab2_testkit.py` for the matrix and the tolerance helpers. The answers show the kernel; wrappers follow the contracts above.

### Exercise 1: Column (dim 0) reduction with tile ownership

Compute `out[c] = sum_r x[r, c]` in FP32 for a strided 2D input.

**Acceptance:**

- Each program owns a tile of `BLOCK_N` columns and loops over rows in `BLOCK_M` chunks; no atomics, and every column has exactly one owner.
- Passes the full matrix with `x = make_input(case, DEVICE).T`, so the "width" values become the reduced dimension, using the bound `fp32_rel(rows, BLOCK_M) * sum |x|` per column.
- Rows = 0 returns zeros (an empty sum), matching `x.sum(dim=0)`.

<details markdown="1">
<summary>Answer</summary>

```python
@triton.jit
def _col_sum_kernel(X, Out, rows, cols, stride_r, stride_c,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_ok = col < cols
    col_off = col.to(tl.int64)[None, :] * stride_c
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for start in range(0, rows, BLOCK_M):
        r = start + tl.arange(0, BLOCK_M)
        mask = (r[:, None] < rows) & col_ok[None, :]
        x = tl.load(X + r.to(tl.int64)[:, None] * stride_r + col_off,
                    mask=mask, other=0.0)
        acc += x.to(tl.float32)
    tl.store(Out + col, tl.sum(acc, axis=0), mask=col_ok)

# out = torch.empty(cols, dtype=torch.float32, device=x.device)
# _col_sum_kernel[(triton.cdiv(cols, BLOCK_N),)](x, out, rows, cols, ...)
```

Launch with `grid = (triton.cdiv(cols, BLOCK_N),)` into `out = torch.empty(cols, dtype=torch.float32, device=x.device)`; every output and scratch buffer must live on the input's device. Program `p` owns columns `[p * BLOCK_N, (p + 1) * BLOCK_N)`, so ownership is unique by construction. The 2D accumulator defers the cross-row tree to one `tl.sum(axis=0)` after the loop, and the mask needs both a row and a column condition. For row-major inputs each tile row is a contiguous segment, which is the coalescing-friendly way to reduce over dim 0. With few columns and many rows the grid is too small to fill a GPU; split the rows as in exercise 4. With zero rows the loop never runs and zeros are stored.

</details>

### Exercise 2: RMSNorm forward

Implement `y = x * rsqrt(mean(x^2) + eps) * weight` with FP32 statistics, saving `rstd` per row.

**Acceptance:**

- Same contract style as Lab C, with a required `weight`.
- Passes the full matrix against an FP64 reference; if your PyTorch provides `torch.nn.functional.rms_norm`, confirm your reference agrees with it.
- Explain why the `large_offset` case is not a cancellation hazard here, and what replaces it as the risk.

<details markdown="1">
<summary>Answer</summary>

```python
@triton.jit
def _rms_norm_fwd_kernel(X, W, Y, Rstd, stride_xr, stride_xc, stride_yr,
                         width, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_xr
    lanes = tl.arange(0, BLOCK)
    sq_acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):  # pass 1: mean of squares
        cols = start + lanes
        x = tl.load(x_row + cols.to(tl.int64) * stride_xc,
                    mask=cols < width, other=0.0).to(tl.float32)
        sq_acc += x * x
    rstd = tl.rsqrt(tl.sum(sq_acc, axis=0) / width + eps)
    tl.store(Rstd + row, rstd)
    for start in range(0, width, BLOCK):  # pass 2: scale and store
        cols = start + lanes
        valid = cols < width
        x = tl.load(x_row + cols.to(tl.int64) * stride_xc,
                    mask=valid, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=valid, other=0.0).to(tl.float32)
        tl.store(Y + row * stride_yr + cols,
                 (x * rstd * w).to(Y.dtype.element_ty), mask=valid)
```

Without a subtraction there is nothing to cancel: `mean(x^2)` of `1000 + N(0, 1)` data is accurate to about `k u` relative. The risk moves to range. FP16 `x^2` overflows above 255.9, so the `.to(tl.float32)` must come before squaring. `rstd` has relative error about `rel / 2` and `y` inherits it, so `|y_ref| (rstd_rel + rel)` plus the store tolerance is a sound bound. RMSNorm is a different model operation from LayerNorm; use it only where the architecture specifies it ([Zhang and Sennrich, 2019](https://arxiv.org/abs/1910.07467)).

</details>

### Exercise 3: Fused residual add and LayerNorm

Transformer blocks compute `h = x + residual` and then `y = LayerNorm(h)`, and they need `h` for the next residual connection. Fuse both into one kernel that writes `h`, `y`, `mean`, and `rstd`.

**Acceptance:**

- On a GPU, `h` is **bitwise equal** to eager `x + residual` in the input dtype; decide and document where rounding happens. Under the interpreter this holds for FP16 and FP32, and BF16 may differ by one ulp (section 3).
- `y`, `mean`, and `rstd` pass Lab C's bounds, with the reference computed from the returned `h`.
- State the compulsory bytes for the unfused and fused versions.
- The kernel never loads data that the same program stored earlier in the launch.

<details markdown="1">
<summary>Answer</summary>

```python
@triton.jit
def _load_h(X, R, cols, valid, stride_xc, stride_rc):
    x = tl.load(X + cols.to(tl.int64) * stride_xc, mask=valid, other=0.0)
    r = tl.load(R + cols.to(tl.int64) * stride_rc, mask=valid, other=0.0)
    h = x.to(tl.float32) + r.to(tl.float32)
    return h.to(X.dtype.element_ty)  # round like eager x + r


@triton.jit
def _add_layer_norm_fwd_kernel(
    X, R, W, B, H, Y, Mean, Rstd, stride_xr, stride_xc, stride_rr,
    stride_rc, width, eps, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row, r_row = X + row * stride_xr, R + row * stride_rr
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):  # pass 1: h, its store, its mean
        cols = start + lanes
        valid = cols < width
        h = _load_h(x_row, r_row, cols, valid, stride_xc, stride_rc)
        tl.store(H + row * width + cols, h, mask=valid)
        acc += h.to(tl.float32)  # masked lanes are 0 + 0
    mean = tl.sum(acc, axis=0) / width
    sq_acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):  # pass 2: recompute h, variance
        cols = start + lanes
        valid = cols < width
        h = _load_h(x_row, r_row, cols, valid, stride_xc, stride_rc)
        centered = tl.where(valid, h.to(tl.float32) - mean, 0.0)
        sq_acc += centered * centered
    rstd = tl.rsqrt(tl.sum(sq_acc, axis=0) / width + eps)
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)
    for start in range(0, width, BLOCK):  # pass 3: recompute h, normalize
        cols = start + lanes
        valid = cols < width
        h = _load_h(x_row, r_row, cols, valid, stride_xc, stride_rc)
        w = tl.load(W + cols, mask=valid, other=0.0).to(tl.float32)
        b = tl.load(B + cols, mask=valid, other=0.0).to(tl.float32)
        y = (h.to(tl.float32) - mean) * rstd * w + b
        tl.store(Y + row * width + cols, y.to(Y.dtype.element_ty), mask=valid)
```

Eager FP16 or BF16 addition rounds `x + residual` to the input dtype before LayerNorm sees it, so `_load_h` rounds the FP32 sum back to `X`'s element type. Skipping that rounding gives slightly *better* numbers that no longer match the model.

Passes 2 and 3 recompute `h` instead of loading `H`: different threads of one program may store and later load the same address, and without a barrier the load is not guaranteed to see the store. Recomputing costs only cached re-reads.

Compulsory bytes with element size `s`: unfused, the add reads `2RDs` and writes `RDs`, then LayerNorm reads `RDs` and writes `RDs`, for `5RDs`. Fused, it reads `2RDs` and writes `h` and `y`, for `4RDs`, or `3RDs` if no consumer needs `h`. Parameters and statistics are extra in both.

</details>

### Exercise 4: Deterministic split-row reduction for very wide rows

With 8 rows of width 1,000,000, Lab A launches 8 programs, far too few to occupy a GPU. Split each row across programs without atomics.

**Acceptance:**

- Stage 1 uses grid `(rows, n_splits)`; each program reduces one `SPLIT`-wide slice into `partials[row, split]`. Stage 2 runs one program per row and combines that row's partials in a fixed order.
- Repeated runs are **bitwise identical** (`torch.equal`), and results match the FP64 reference for widths `1, SPLIT-1, SPLIT, SPLIT+1`, and a large odd width, contiguous and transposed.
- Explain why `tl.atomic_add` into one output per row would fail the determinism criterion.
- Extension: row variances from `(count, mean, M2)` partials merged with section 6.2's formula.

<details markdown="1">
<summary>Answer</summary>

```python
@triton.jit
def _partial_sum_kernel(X, Partials, stride_r, stride_c, width, n_splits,
                        SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for offset in range(0, SPLIT, BLOCK):  # SPLIT is a multiple of BLOCK
        cols = split * SPLIT + offset + lanes
        x = tl.load(X + row * stride_r + cols * stride_c,
                    mask=cols < width, other=0.0)
        acc += x.to(tl.float32)
    tl.store(Partials + row * n_splits + split, tl.sum(acc, axis=0))


@triton.jit
def _combine_partials_kernel(Partials, Sum, n_splits, BLOCK_S: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK_S)
    acc = tl.zeros([BLOCK_S], dtype=tl.float32)
    for start in range(0, n_splits, BLOCK_S):  # fixed order, no atomics
        idx = start + lanes
        acc += tl.load(Partials + row * n_splits + idx,
                       mask=idx < n_splits, other=0.0)
    tl.store(Sum + row, tl.sum(acc, axis=0))
```

The host allocates `partials = torch.empty((rows, n_splits), dtype=torch.float32, device=x.device)` with `n_splits = triton.cdiv(width, SPLIT)` and `out = torch.empty(rows, dtype=torch.float32, device=x.device)`, then launches `_partial_sum_kernel[(rows, n_splits)]` and `_combine_partials_kernel[(rows,)]` on the same stream. The second launch is the dependency boundary, so no grid-wide barrier is needed, and `torch.empty` is safe because every partial is written before it is read.

Determinism follows from fixed ownership: each partial comes from one program with a fixed in-program tree, and stage 2 combines partials in a fixed tree. An atomic add accumulates partials in whatever order programs finish; floating-point addition is not associative, so the low bits change between runs. "Deterministic" means for a fixed GPU, compiled kernel, and launch configuration; changing `BLOCK`, `SPLIT`, or `num_warps` changes the tree. The error-bound chain is `SPLIT / BLOCK + log2(BLOCK)` in stage 1 plus `ceil(n_splits / BLOCK_S) + log2(BLOCK_S)` in stage 2.

For the variance extension, stage 1 stores each slice's count, mean, and `M2` from a two-pass over the slice, and stage 2 folds them left to right with the merge formula, using the real count of the last slice.

</details>

### Exercise 5: Choose `BLOCK` and `num_warps` experimentally (GPU)

**Acceptance:**

- Sweep `BLOCK` in `{128, ..., 4096}` and `num_warps` in `{1, 2, 4, 8, 16}` for Lab A or Lab C on at least three widths, one just above a power of two, in FP16 and BF16.
- Each configuration passes the correctness bound before timing; compile or launch failures are recorded, not dropped.
- Report median time, effective bandwidth, and spread over at least three repetitions of the sweep.
- Choose a default per width range from the data. "Nothing beats the default within noise" is a valid conclusion.

<details markdown="1">
<summary>Answer</summary>

An integration fragment, for a GPU only, run next to the lab files:

```python
import torch

from lab2_bench import time_ms
from lab2_testkit import assert_bounded, fp32_rel, store_tol
from lab2a_row_reductions import row_sum_mean

rtol = store_tol(torch.float32)[0]
for width in (1023, 4096, 8209):
    x = torch.randn(8192, width, device="cuda", dtype=torch.float16)
    ref = x.cpu().double()
    expected, abs_sum = ref.sum(dim=1), ref.abs().sum(dim=1)
    nbytes = x.numel() * x.element_size() + 8 * x.shape[0]
    for block in (128, 256, 512, 1024, 2048, 4096):
        for warps in (1, 2, 4, 8, 16):
            def run():
                return row_sum_mean(x, block=block, num_warps=warps)
            try:
                assert_bounded(run()[0], expected, fp32_rel(width, block) * abs_sum,
                               rtol, f"{width=} {block=} {warps=}", "sum")
                ms = time_ms(run)
            except Exception as error:  # record failures; never hide them
                print(width, block, warps, "FAILED:", type(error).__name__)
                continue
            gbps = nbytes / (ms * 1e-3) / 1e9
            print(width, block, warps, f"{ms:.4f} ms", f"{gbps:.0f} GB/s")
```

Treat these as hypotheses to test. Each chunk spreads `BLOCK / (warp_size * num_warps)` elements per thread, with a warp size of 32 on NVIDIA GPUs and 64 on many AMD GPUs. Too few elements per thread gives short loads and many iterations; too many raises register pressure and can spill. A width just above a multiple of `BLOCK` adds a nearly empty final iteration. With tens of rows, no per-row setting fills the GPU; exercise 4's split is the fix. Prefer a configuration within noise of the best across the whole shape set over one shape's winner. If the best choice varies by width, key `@triton.autotune` on width as in [chapter 18](../chapters/18_triton_matmul_and_tuning.md#a-small-autotuning-integration-fragment), and account for the added tuning time.

</details>

## 10. Review questions and answers

Try answering before expanding.

<details markdown="1">
<summary>1. What removes chapter 16's 4,096-column cap, and what does the kernel keep between iterations?</summary>

A runtime loop over `BLOCK`-wide chunks with a fixed tile shape. Between iterations the program keeps only its FP32 lane accumulator (plus scalars such as the mean in later passes), so width no longer determines the tile size. A vector accumulator also runs the cross-lane tree once rather than once per chunk.

</details>

<details markdown="1">
<summary>2. Pass 1 loads masked lanes as zero. Why is that enough there but not in pass 2?</summary>

Zero is the identity of addition. In pass 2 the padded zero becomes `0 - mean` after centering and contributes `mean^2`, so the centered value must be masked back to zero with `tl.where`.

</details>

<details markdown="1">
<summary>3. Why convert the program ID and column indices to int64 before multiplying by strides?</summary>

`row * stride_r` and `col * stride_c` can exceed `2^31 - 1` for large or transposed tensors, and the overflow silently produces a wrong address.

</details>

<details markdown="1">
<summary>4. Would a perfectly accurate summation algorithm rescue E[x^2] - E[x]^2?</summary>

No. Even a correctly rounded `E[x^2]` carries an error of about `u (mu^2 + sigma^2)`, about `u (mu / sigma)^2` relative to the variance. The cancellation is in the formula, not the summation.

</details>

<details markdown="1">
<summary>5. Why does the two-pass variance's mean error enter only squared?</summary>

For any constant `m`, `sum (x - m)^2 = sum (x - xbar)^2 + n (xbar - m)^2`. The first-order term vanishes because deviations from the true mean sum to zero.

</details>

<details markdown="1">
<summary>6. Why does LayerNorm forward save mean and rstd, and why rstd rather than the variance?</summary>

Backward needs `xhat = (x - mean) * rstd` and `rstd`. Saving them costs 8 bytes per row, avoids two reductions in backward, and guarantees identical statistics. `rstd` is what backward multiplies by, and it already includes `eps`.

</details>

<details markdown="1">
<summary>7. Why do constant rows need a larger absolute tolerance on y than random rows?</summary>

Their variance is zero, so `rstd = eps^(-1/2)`, about 316 for `eps = 1e-5`, and any FP32 rounding error in the mean is multiplied by that in `y`. The tolerance must scale with `rstd * dmu`, which a fixed constant cannot express.

</details>

<details markdown="1">
<summary>8. Your kernel passes all 540 cases under TRITON_INTERPRET=1. What do you still not know?</summary>

Whether it compiles for your GPU, fits register and shared-memory limits without spilling, behaves correctly with truly concurrent programs, and performs well. The interpreter also ignores `num_warps`, reduces in a different order, and truncates BF16 conversions.

</details>

<details markdown="1">
<summary>9. Lab C reads each row three times. Why does the benchmark charge it for one read?</summary>

Effective bandwidth uses compulsory bytes so that every implementation is measured against the same useful work. Extra reads that miss in cache show up as lower effective bandwidth, which is the information you want.

</details>

<details markdown="1">
<summary>10. Is exercise 4's split-row reduction bitwise reproducible across num_warps settings?</summary>

Not necessarily. It is reproducible across runs of one compiled configuration. Changing `num_warps`, `BLOCK`, or `SPLIT` changes the reduction tree and therefore the rounding.

</details>

## 11. Quick-reference sheet

| Need | Pattern |
| --- | --- |
| Any-width row loop | `for start in range(0, width, BLOCK): cols = start + tl.arange(0, BLOCK)` |
| Lane accumulator | `acc = tl.zeros([BLOCK], dtype=tl.float32)`; `acc += x.to(tl.float32)`; `tl.sum(acc, axis=0)` after the loop |
| Safe strided address | `X + row.to(tl.int64) * stride_r + cols.to(tl.int64) * stride_c` |
| Centered sum of squares | `d = tl.where(valid, x - mean, 0.0)`; `acc += d * d` |
| Variance merge | `delta = mu_b - mu_a`; `mu = mu_a + delta * n_b / n`; `M2 = M2_a + M2_b + delta^2 * n_a * n_b / n` |
| Optional parameter | `HAS_W: tl.constexpr` plus `if HAS_W:` in the kernel; placeholder pointer on the host |
| Store in output dtype | `tl.store(ptr, y.to(Y.dtype.element_ty), mask=valid)` |
| Deterministic wide reduction | Partials with unique owners, then a second launch combining them in a fixed order |
| Summation tolerance | `4 k u sum abs(x)` with `k` set by the longest dependency chain |
| Store tolerance | `rtol = finfo(dtype).eps`, floor `finfo.tiny * finfo.eps` |
| LayerNorm compulsory bytes | `2 R D s + 2 D s (+ 8 R)` |
| Effective bandwidth | `bytes / (ms * 1e-3) / 1e9` GB/s |
| Timing | `triton.testing.do_bench(fn, return_mode="median")` after a correctness check |

Before calling a reduction done, state its contract, ownership, chunk loop, padding identity, accumulation dtype, error bound, saved state, and byte model.

## 12. Official references

| Reference | Use it for |
| --- | --- |
| [Triton layer-norm tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/05-layer-norm.py) | The looped two-pass forward, saved `Mean`/`Rstd`, and backward |
| [Triton fused-softmax tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/02-fused-softmax.py) | Single-tile row reductions and resource-aware launch choices |
| [`triton.language` API](https://triton-lang.org/main/python-api/triton.language.html) | `tl.load`, `tl.where`, `tl.sum`, `tl.rsqrt`, `tl.reduce`, `constexpr` |
| [`triton.testing.do_bench`](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html) and [source](https://github.com/triton-lang/triton/blob/main/python/triton/testing.py) | Timing units, warm-up, cache clearing, statistics |
| [Triton debugging guide](https://github.com/triton-lang/triton/blob/main/docs/programming-guide/chapter-3/debugging.rst) | Interpreter behavior and limitations |
| [`torch.nn.functional.layer_norm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.layer_norm.html) and [`torch.testing`](https://docs.pytorch.org/docs/stable/testing.html) | Reference semantics and tolerance checks |
| [Automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html) | Which ops autocast runs in FP32 |
| [`torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) | The compiled baseline and its options |
| [Ba, Kiros, and Hinton, 2016](https://arxiv.org/abs/1607.06450) | Layer normalization |
| [Welford, 1962](https://doi.org/10.1080/00401706.1962.10490022) | The one-pass update |
| [Chan, Golub, and LeVeque, 1983](https://doi.org/10.1080/00031305.1983.10483115) | Pairwise merging and error analysis of variance algorithms |

Sources checked on 2026-12-01. APIs change; consult the documentation matching your installed releases.
