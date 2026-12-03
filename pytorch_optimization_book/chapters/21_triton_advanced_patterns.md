---
title: "21 - Advanced Triton Patterns"
tags: [triton, atomics, split-k, persistent-kernels, tensor-descriptors, quantization]
---

# 21. Advanced Triton patterns

[Contents](../README.md) | [Previous](./20_triton_backward_and_custom_ops.md) | [Next](./22_triton_fused_attention.md)

## Each pattern relaxes a simple rule

In [chapters 15–18](./15_triton_programming_model.md), one Triton program could usually finish one tile (a small block of elements) and store it without talking to anyone else. Suppose instead we're counting colors: two input tiles can both contain blue, but there is only one output counter for blue. The one-writer rule no longer fits the problem.

Work outward from that example. First change *who can write* to a result, then *how much work* a program handles. The remaining patterns change how a tile is described, how randomness is addressed, how numbers are represented, or how the configuration is chosen. For each one, ask what previous guarantee you are giving up and what check replaces it:

| Pattern | Rule it relaxes | New obligation |
| --- | --- | --- |
| Atomics | One writer per output | Identity initialization, contention, determinism policy |
| Split-K | One program owns a reduction | Combine partials atomically or deterministically |
| Persistent kernels | One program per tile | Tile loop covers every tile once; imbalance |
| Tensor descriptors | Explicit pointer tensors | Alignment, stride, and allocator rules |
| In-kernel randomness | Output depends only on inputs | A `(seed, offset)` contract |
| Low precision | Inputs used as stored | Scales, saturation, error budget |
| Selection machinery | One fixed configuration | Tuning and hints must not change semantics |

The chapter targets **Triton 3.9.0**, checked against its source and release notes. That release removed block pointers, added `tl.atomic_load`/`tl.atomic_store`/`tl.atomic_poll`, and made ordered atomics insert block-wide barriers. Re-check these claims on other versions.

All standalone scripts run on a supported GPU or on the CPU with `TRITON_INTERPRET=1`. The interpreter checks indexing, masking, ownership, and numerics against FP64 references. It does **not** check code generation, resource limits, real concurrency (it runs programs one after another, so atomic races and reordering never appear), FP8 tensor cores, TMA, or speed. [Chapter 19](./19_triton_debugging_and_profiling.md) shows how to inspect generated code. [Lab 3](../labs/03_triton_matmul_and_benchmarking.md) develops stride-general matmul, grouped ordering, fused epilogues, and benchmarking, which this chapter reuses without re-deriving them.

## Atomics: shared ownership at a price

An atomic read-modify-write (RMW) loads, combines, and stores one memory location as an indivisible step. It lets many programs update one output without a separate reduction stage. [Chapter 16](./16_triton_memory_and_reductions.md#reducing-beyond-one-convenient-tile) listed the obligations. Here they become concrete.

With the blue counter at `0`, tile A wants to add `2` and tile B wants to add `3`. **Predict:** Can plain load/add/store give `3` instead of `5`? **Check:** Both programs could load `0`, then A stores `2` and B overwrites it with `3`. An atomic add prevents that lost update. It does not initialize the destination or make competing updates free: updates to the same location still have to serialize. That competition is **contention**.

### The atomic API in Triton 3.9

```text
old = tl.atomic_add(pointer, val, mask=None, sem=None, scope=None)
      # same signature: atomic_max, atomic_min, atomic_and, atomic_or, atomic_xor, atomic_xchg
old = tl.atomic_cas(pointer, cmp, val, sem=None, scope=None)   # no mask argument
```

| Aspect | Triton 3.9 behavior |
| --- | --- |
| Return value | The value *before* the update; for CAS, compare it with `cmp` to learn whether the swap happened |
| `sem` | `"acq_rel"` (default), `"acquire"`, `"release"`, `"relaxed"`. Ordered modes insert program-wide barriers; `"relaxed"` avoids them |
| `scope` | `"gpu"` (default), `"cta"` (the issuing program only), `"sys"` (memory shared with host or peers) |
| Element types | `atomic_add`: 32/64-bit integers and floats, `float16`, `bfloat16`. `atomic_max`/`min`: integers, `float32`, `float64`. No 8-bit or 16-bit-integer RMW. CAS: 16/32/64-bit |

Counting and summing need no ordering relative to *other* memory, so the examples use `sem="relaxed"`. Ordering matters when an atomic publishes other data, such as a "partial tile written" flag that another program acquires. Triton 3.9 added `tl.atomic_store` (default `release`), `tl.atomic_load` (default `acquire`), and `tl.atomic_poll` (spin until a value appears, with an optional timeout) for such protocols. Cross-program handshakes still deadlock if the producer is not resident ([chapter 15](./15_triton_programming_model.md#memory-safety-and-concurrency-are-still-your-responsibility)); a timeout bounds the wait but does not make the design correct.

The return value makes a counter into a slot allocator. `slot = tl.atomic_add(counter + zeros, 1, mask=keep)` gives each kept lane a unique slot, as in stream compaction, but the slot *order* follows hardware arrival order. Compare such outputs as multisets.

### Why integer atomics are deterministic and float atomics are not

Updates to one address are serialized in an order chosen by the hardware. The result is $v_0 \oplus x_{\pi(1)} \oplus \cdots \oplus x_{\pi(n)}$ for some permutation $\pi$. If $\oplus$ is associative and commutative, every permutation gives the same bits. That holds for integer add (two's-complement wraparound included), integer max/min, bitwise operations, and float max/min on non-NaN values. Floating-point addition is not associative. [Chapter 20](./20_triton_backward_and_custom_ops.md#who-owns-dgamma-and-dbeta) simulated float arrival orders for `dgamma`; this check adds the contrast:

<!-- book-test: stdlib -->
```python
import operator
import random
from functools import reduce

rng = random.Random(21)
floats = [rng.uniform(-1.0, 1.0) * 10.0 ** rng.randint(-6, 6) for _ in range(2000)]
ints = [rng.randint(-2**20, 2**20) for _ in range(2000)]


def distinct_results(values, combine, orders=20):
    seen = set()
    for _ in range(orders):
        arrival = values[:]
        rng.shuffle(arrival)  # one possible arrival order of atomic updates
        seen.add(reduce(combine, arrival))
    return len(seen)


assert distinct_results(ints, operator.add) == 1
assert distinct_results(ints, max) == 1
assert distinct_results(ints, operator.xor) == 1
assert distinct_results(floats, max) == 1  # order-free for non-NaN values
float_sums = distinct_results(floats, operator.add)
assert float_sums > 1
print(f"int add/max/xor and float max: 1 result each; float add: {float_sums}")
```

An integer bincount is therefore bitwise deterministic; a float scatter-add or atomic split-K can change its last bits between runs and must be compared with a tolerance. `torch.use_deterministic_algorithms(True)` governs PyTorch's operators, not your kernel. A wrapper can consult `torch.are_deterministic_algorithms_enabled()` and choose a deterministic path. Test NaN handling separately if inputs can contain NaN.

### Contention and privatization

Atomics to distinct addresses proceed in parallel; on current NVIDIA GPUs they are typically executed near L2. Atomics to the *same* address serialize. A histogram whose values all fall in one bin is a serial chain of `n` updates, so benchmark skewed inputs, not only uniform ones. **Privatization** reduces inside each program first: `tl.histogram(values, NUM_BINS, mask=...)` builds a per-program histogram, and one atomic per non-empty bin publishes it. Global atomics drop from `n` to at most `programs * NUM_BINS`, which helps when each program sees many more elements than bins.

### Complete example: bincount and scatter-add

This standalone script has a per-element atomic bincount, a privatized bincount (power-of-two bin count), and an FP32 row scatter-add, `out[index[i]] += src[i]`. Inputs are contiguous and forward-only. Out-of-range indices are masked in-kernel so they never become addresses. The range check runs on the loaded index width, *before* any narrowing: an `int64` index of `2**32` truncated to `int32` first would become bin 0. Row offsets are widened to `int64` before multiplying, because an `int32` index times the row width can pass `2**31` (65,536 * 32,768 already does). By default the wrapper also rejects bad indices, at the cost of a min/max reduction and host sync; `validate=False` silently drops them.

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
def _bincount_atomic(X, COUNTS, n, num_bins, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < n
    bins = tl.load(X + offs, mask=valid, other=0)
    in_range = valid & (bins >= 0) & (bins < num_bins)
    tl.atomic_add(COUNTS + bins, 1, mask=in_range, sem="relaxed")


@triton.jit
def _bincount_private(X, COUNTS, n, NUM_BINS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < n
    raw = tl.load(X + offs, mask=valid, other=0)
    in_range = valid & (raw >= 0) & (raw < NUM_BINS)  # check before narrowing
    bins = tl.where(in_range, raw, 0).to(tl.int32)
    local = tl.histogram(bins, NUM_BINS, mask=in_range)
    tl.atomic_add(COUNTS + tl.arange(0, NUM_BINS), local, mask=local > 0,
                  sem="relaxed")


@triton.jit
def _row_offsets(row, cols, width):
    # Widen before multiplying: an int32 row times width can wrap past 2**31.
    return row.to(tl.int64)[:, None] * width + cols.to(tl.int64)[None, :]


@triton.jit
def _scatter_add_rows(SRC, INDEX, OUT, n, width, num_rows,
                      BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    row_ok = rows < n
    target = tl.load(INDEX + rows, mask=row_ok, other=0)
    row_ok = row_ok & (target >= 0) & (target < num_rows)
    mask = row_ok[:, None] & (cols[None, :] < width)
    values = tl.load(SRC + _row_offsets(rows, cols, width), mask=mask, other=0.0)
    tl.atomic_add(OUT + _row_offsets(target, cols, width), values,
                  mask=mask, sem="relaxed")


@triton.jit
def _probe_row_offsets(TARGET, RESULT, width, BLOCK_D: tl.constexpr):
    lanes = tl.arange(0, 2)
    offsets = _row_offsets(tl.load(TARGET + lanes), tl.arange(0, BLOCK_D), width)
    tl.store(RESULT + lanes[:, None] * BLOCK_D + tl.arange(0, BLOCK_D)[None, :], offsets)


def _check_index_vector(x: torch.Tensor, upper: int, validate: bool) -> None:
    if x.ndim != 1 or x.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected a 1D int32/int64 index tensor.")
    if x.device.type != DEVICE.type:
        raise ValueError(f"Expected a {DEVICE.type} tensor.")
    if not x.is_contiguous():
        raise ValueError("Expected a contiguous index tensor.")
    if validate and x.numel() > 0:
        low, high = int(x.min()), int(x.max())  # host synchronization
        if low < 0 or high >= upper:
            raise ValueError(f"Indices must lie in [0, {upper}).")


def bincount(x: torch.Tensor, num_bins: int, privatize: bool = False,
             validate: bool = True) -> torch.Tensor:
    if num_bins < 1:
        raise ValueError("num_bins must be positive.")
    if privatize and (num_bins & (num_bins - 1)) != 0:
        raise ValueError("The privatized kernel needs a power-of-two num_bins.")
    _check_index_vector(x, num_bins, validate)
    counts = torch.zeros(num_bins, device=x.device, dtype=torch.int32)
    n = x.numel()
    if n == 0:
        return counts
    block = 1024
    grid = (triton.cdiv(n, block),)
    with _device_guard(x):
        if privatize:
            _bincount_private[grid](x, counts, n, NUM_BINS=num_bins,
                                    BLOCK=block, num_warps=4)
        else:
            _bincount_atomic[grid](x, counts, n, num_bins, BLOCK=block,
                                   num_warps=4)
    return counts


def scatter_add_rows(src: torch.Tensor, index: torch.Tensor, num_rows: int,
                     validate: bool = True) -> torch.Tensor:
    if src.ndim != 2 or src.dtype != torch.float32 or not src.is_contiguous():
        raise TypeError("Expected a contiguous 2D float32 source.")
    if src.device != index.device:
        raise ValueError("Source and index must share a device.")
    if src.requires_grad:
        raise ValueError("This example is forward-only.")
    _check_index_vector(index, num_rows, validate)
    if index.numel() != src.shape[0]:
        raise ValueError("Expected one index per source row.")
    n, width = src.shape
    out = torch.zeros((num_rows, width), device=src.device, dtype=torch.float32)
    if n == 0 or width == 0:
        return out
    grid = (triton.cdiv(n, 32), triton.cdiv(width, 64))
    with _device_guard(src):
        _scatter_add_rows[grid](src, index, out, n, width, num_rows,
                                BLOCK_N=32, BLOCK_D=64, num_warps=4)
    return out


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
                           "for a CPU logic check.")
    torch.manual_seed(21)
    for n, bins in ((0, 8), (1, 8), (1000, 16), (5000, 64)):
        x = torch.randint(0, bins, (n,), device=DEVICE)
        expected = torch.bincount(x.cpu(), minlength=bins).to(torch.int32)
        for privatize in (False, True):
            got = bincount(x, bins, privatize=privatize).cpu()
            assert torch.equal(got, expected), (n, bins, privatize)
    skewed = torch.zeros(3000, device=DEVICE, dtype=torch.int64)
    assert int(bincount(skewed, 4)[0]) == 3000
    wraps = torch.tensor([2**32, 1, -2**32, 2**32 + 3, -1], device=DEVICE)
    for privatize in (False, True):  # unvalidated values that wrap in int32
        got = bincount(wraps, 8, privatize=privatize, validate=False).cpu()
        assert got.tolist() == [0, 1, 0, 0, 0, 0, 0, 0], (privatize, got)
    try:
        bincount(torch.tensor([0, 9], device=DEVICE), 4)
        raise AssertionError("Out-of-range bins were accepted.")
    except ValueError:
        pass
    for n, width, rows in ((0, 5, 3), (1, 1, 1), (300, 70, 7), (257, 129, 50)):
        src = torch.randn((n, width), device=DEVICE)
        index = torch.randint(0, rows, (n,), device=DEVICE)
        expected = torch.zeros((rows, width), dtype=torch.float64).index_add_(
            0, index.cpu(), src.cpu().double())
        got = scatter_add_rows(src, index, rows).cpu().double()
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    target = torch.tensor([65536, 1], device=DEVICE, dtype=torch.int32)
    result = torch.empty((2, 4), device=DEVICE, dtype=torch.int64)
    _probe_row_offsets[(1,)](target, result, 32768, BLOCK_D=4)  # no huge OUT
    expected = target.cpu().long()[:, None] * 32768 + torch.arange(4)
    assert torch.equal(result.cpu(), expected), "row offset wrapped in int32"
    print("Atomic bincount and scatter-add checks passed.")
```

Integer results are compared exactly, and that comparison stays valid on a GPU. Unvalidated indices of `±2**32` must land in no bin. A tiny probe kernel runs the scatter-add's offset helper on an `int32` row index of 65,536 and checks the `int64` result without allocating a 2**31-element output. Both checks fail under the interpreter on the unfixed code; Triton 3.9's interpreter matches compiled kernels for integer overflow. The float scatter-add uses a tolerance against FP64 `index_add_`; GPU runs may differ in the last bits. The 3.9 interpreter does not emulate every atomic/dtype combination (float `atomic_xchg` and `bfloat16` `atomic_add` raise there), so such combinations need GPU tests.

[Chapter 18](./18_triton_matmul_and_tuning.md#a-small-autotuning-integration-fragment) warned that the autotuner runs each candidate several times on your real arguments, and an atomic kernel accumulates on every run. Its `reset_to_zero` and `restore_value` options behave more narrowly than their names suggest; the [kernel-selection section](#complete-example-what-reset_to_zero-really-does) tests exactly how.

## Split-K matmul

### When splitting the reduction helps

In `C = A @ B`, `K` is the shared dimension summed over, not a row or column of `C`. For an output that is just one number, take `[1, 2, 3, 4]` dotted with `[4, 3, 2, 1]`. **Predict:** Do two programs splitting `K` return two outputs? **Check:** Their partials are `10` and `10`, but the only final output is `20`. The scheduler now has two pieces of work at the cost of having to combine them.

The chapter 18 kernel's parallelism is the number of output tiles, `ceil(M/BM) * ceil(N/BN)`. When that is small relative to the SM count and K is long, most SMs idle while a few programs walk long K loops. Split-K partitions K into `S` ranges $\mathcal{K}_s$, lets program `(tile, s)` compute a partial product, and sums the partials:

$$
C = \sum_{s=0}^{S-1} A_{:,\mathcal{K}_s}\, B_{\mathcal{K}_s,:}.
$$

Parallelism grows `S`-fold. The costs are `2 * 4 * S * M * N` bytes of FP32 partial traffic, shorter K loops to amortize each program's prologue and epilogue, and a combine step. This model uses hypothetical shapes and a hypothetical 132-SM GPU:

<!-- book-test: stdlib -->
```python
def cdiv(a, b):
    return -(-a // b)


def split_k_plan(m, n, k, bm, bn, splits, sms):
    tiles = cdiv(m, bm) * cdiv(n, bn)
    programs = tiles * splits
    input_bytes = 2 * (m * k + k * n)  # FP16 A and B, each read once (ideal)
    workspace_bytes = 0 if splits == 1 else 2 * 4 * splits * m * n  # FP32 write+read
    return tiles, programs, min(programs, sms) / sms, workspace_bytes / input_bytes


# Hypothetical shapes, 128x128 tiles, and a hypothetical 132-SM GPU.
for m, n, k, splits in ((256, 256, 16384, 1), (256, 256, 16384, 32),
                        (4096, 4096, 4096, 1), (4096, 4096, 4096, 4)):
    tiles, programs, filled, extra = split_k_plan(m, n, k, 128, 128, splits, 132)
    print(f"M=N={m:<5d} K={k:<6d} S={splits:<3d} tiles={tiles:<5d} "
          f"programs={programs:<5d} SMs busy={filled:4.0%} "
          f"extra traffic/input traffic={extra:.2f}")
```

For the skinny case, 4 programs become 128 for extra traffic equal to the ideal input traffic, a plausible trade. For the large square case the GPU is already full and splitting only adds traffic. Vendor GEMM libraries apply split-K internally for some shapes, so compare with `torch.matmul` first.

### Two ways to combine partial tiles

| | Atomic accumulation | Workspace + second stage |
| --- | --- | --- |
| Storage | FP32 `(M, N)` output, **zeroed every call** | FP32 `(S, M, N)` workspace; `torch.empty` is fine if every slab is written |
| Launches | One, plus zero fill and final cast | Two: partials, then a fixed-order sum |
| Bits | Nondeterministic | Reproducible for a fixed configuration and stack |
| Under autotuning | Needs `reset_to_zero` | Partials are overwritten |
| Classic bug | No zero fill; adding into FP16 (each add rounds) | An empty K range that skips its store |

"Deterministic" has a precise scope: fixed `S`, `BK`, reduction order, GPU, and compiler. If an autotuner picks `S` by timing, two machines can produce different bits; pin the configuration when reproducibility matters.

### Complete example: atomic and deterministic split-K

One partial-product kernel serves both variants through the compile-time flag `ATOMIC`. Contract: FP16 2D inputs with arbitrary strides, no gradients, FP16 output, `S >= 1`. Each split's K range is a multiple of `BK`, so trailing splits can be empty; in the workspace variant they still store zero tiles. Workspace offsets reach `S * M * N`, which outgrows `int32` long before it outgrows memory. `M = N = 16,384` with `S = 16` is 2^32 elements (16 GiB of FP32), and slab 8 alone starts at 2^31, even though `M * N` fits in `int32`. Both kernels therefore form slab offsets in `int64`.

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
def _splitk_partial(
    A, B, DST, M, N, K, k_per_split,
    stride_am, stride_ak, stride_bk, stride_bn,
    ATOMIC: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    split = tl.program_id(2)
    rows = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    k_begin = split * k_per_split
    k_end = tl.minimum(k_begin + k_per_split, K)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_begin, k_end, BK):
        ks = (k0 + tl.arange(0, BK)).to(tl.int64)
        k_ok = ks < k_end
        a = tl.load(A + rows[:, None] * stride_am + ks[None, :] * stride_ak,
                    mask=(rows[:, None] < M) & k_ok[None, :], other=0.0)
        b = tl.load(B + ks[:, None] * stride_bk + cols[None, :] * stride_bn,
                    mask=k_ok[:, None] & (cols[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    out_mask = (rows[:, None] < M) & (cols[None, :] < N)
    offsets = rows[:, None] * N + cols[None, :]
    if ATOMIC:
        tl.atomic_add(DST + offsets, acc, mask=out_mask, sem="relaxed")
    else:
        slab = split.to(tl.int64) * M * N
        tl.store(DST + slab + offsets, acc, mask=out_mask)


@triton.jit
def _reduce_splits(WS, C, total, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < total
    slab = tl.cast(total, tl.int64)  # s * total exceeds int32 for large S*M*N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(WS + s * slab + offs, mask=valid, other=0.0)
    tl.store(C + offs, acc.to(C.dtype.element_ty), mask=valid)


@triton.jit
def _probe_slab_offsets(RESULT, total, SPLITS: tl.constexpr):
    slab = tl.cast(total, tl.int64)
    for s in tl.static_range(SPLITS):
        tl.store(RESULT + s, s * slab)


def splitk_matmul(a: torch.Tensor, b: torch.Tensor, splits: int,
                  deterministic: bool = True) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected compatible 2D matrices.")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise TypeError("This example accepts float16 inputs only.")
    if a.device != b.device or a.device.type != DEVICE.type:
        raise ValueError(f"Inputs must share one {DEVICE.type} device.")
    if a.requires_grad or b.requires_grad:
        raise ValueError("This example is forward-only.")
    if splits < 1:
        raise ValueError("splits must be positive.")
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.float16)
    if m == 0 or n == 0:
        return out
    if k == 0:
        return out.zero_()
    BM, BN, BK = 32, 32, 32
    k_per_split = triton.cdiv(triton.cdiv(k, splits), BK) * BK
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN), splits)
    with _device_guard(a):
        if deterministic:
            dst = torch.empty((splits, m, n), device=a.device, dtype=torch.float32)
        else:
            dst = torch.zeros((m, n), device=a.device, dtype=torch.float32)
        _splitk_partial[grid](
            a, b, dst, m, n, k, k_per_split,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            ATOMIC=not deterministic, BM=BM, BN=BN, BK=BK,
            num_warps=4, num_stages=3,
        )
        if not deterministic:
            return out.copy_(dst)
        total = m * n
        _reduce_splits[(triton.cdiv(total, 1024),)](
            dst, out, total, SPLITS=splits, BLOCK=1024, num_warps=4,
        )
    return out


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
                           "for a CPU logic check.")
    torch.manual_seed(21)
    shapes = ((1, 1, 1), (17, 19, 300), (33, 40, 1000), (64, 64, 96))
    for m, n, k in shapes:
        a = torch.randn((m, k), device=DEVICE, dtype=torch.float16) * 0.1
        b = torch.randn((k, n), device=DEVICE, dtype=torch.float16) * 0.1
        reference = (a.cpu().double() @ b.cpu().double()).to(torch.float16)
        for splits in (1, 3, 8):
            for deterministic in (True, False):
                got = splitk_matmul(a, b, splits, deterministic).cpu()
                torch.testing.assert_close(got, reference, rtol=1e-2, atol=1e-3)
        first = splitk_matmul(a, b, 4, deterministic=True)
        again = splitk_matmul(a, b, 4, deterministic=True)
        assert torch.equal(first, again), "deterministic variant changed bits"
    a = torch.randn((24, 256), device=DEVICE, dtype=torch.float16).T
    b = torch.randn((24, 9), device=DEVICE, dtype=torch.float16)
    reference = (a.cpu().double() @ b.cpu().double()).to(torch.float16)
    torch.testing.assert_close(splitk_matmul(a, b, 5).cpu(), reference,
                               rtol=1e-2, atol=1e-2)
    slabs = torch.empty(16, device=DEVICE, dtype=torch.int64)
    _probe_slab_offsets[(1,)](slabs, 16384 * 16384, SPLITS=16)  # no workspace
    assert slabs.cpu().tolist() == [s * 16384 * 16384 for s in range(16)]
    print("Split-K checks passed (atomic and deterministic variants).")
```

The checks cover tiny and ragged shapes, more splits than K blocks, a transposed input, and bitwise repetition of the deterministic variant. A probe kernel checks the reduction's slab offsets for that 16-split, 16,384-squared case without allocating the workspace. Under the interpreter the atomic variant also *looks* reproducible, because programs run in a fixed sequence; that conclusion does not transfer to a GPU.

## Persistent kernels

An ordinary launch creates one program per tile and lets the hardware assign programs to streaming multiprocessors (SMs, the GPU's groups of execution units). A **persistent** kernel launches about one program per SM, and each program loops over tiles with a stride:

```text
NUM_SMS = torch.cuda.get_device_properties(device).multi_processor_count
grid    = min(NUM_SMS, num_tiles)
program p:  for tile_id in p, p + NUM_SMS, p + 2*NUM_SMS, ... < num_tiles:
                (pid_m, pid_n) = grouped_coordinates(tile_id)
                compute and store that tile
```

For seven tiles and three SMs, program 0 visits `0, 3, 6`; program 1 visits `1, 4`; program 2 visits `2, 5`. Every tile ID uniquely identifies its program (the remainder on division by 3) and its turn within that program (the quotient). That one-to-one mapping, or **bijection**, proves coverage, but not equal work: program 0 has one more tile.

With fewer tiles than SMs, the grid shrinks while the stride stays `NUM_SMS`, so the compiled kernel does not depend on problem size. [Grouped ordering](../labs/03_triton_matmul_and_benchmarking.md#grouped-ordering-why-it-helps-l2) from Lab 3 is a second bijection. Both can be checked exhaustively on small cases:

<!-- book-test: stdlib -->
```python
def tile_coords(tile_id, num_pid_m, num_pid_n, group_m):
    tiles_per_group = group_m * num_pid_n
    group = tile_id // tiles_per_group
    first_m = group * group_m
    group_rows = min(num_pid_m - first_m, group_m)
    pid_m = first_m + (tile_id % tiles_per_group) % group_rows
    pid_n = (tile_id % tiles_per_group) // group_rows
    return pid_m, pid_n


def schedule(num_tiles, programs):
    return [list(range(p, num_tiles, programs)) for p in range(programs)]


for pm, pn, group in ((1, 1, 4), (5, 3, 4), (7, 9, 8), (13, 2, 4)):
    coords = [tile_coords(t, pm, pn, group) for t in range(pm * pn)]
    assert sorted(coords) == [(i, j) for i in range(pm) for j in range(pn)]
    for programs in (1, 3, 7, pm * pn):
        work = schedule(pm * pn, programs)
        assert sorted(t for w in work for t in w) == list(range(pm * pn))

for tiles, sms in ((132, 132), (133, 132), (200, 132), (264, 132)):
    rounds = max(len(w) for w in schedule(tiles, sms))
    efficiency = tiles / (sms * rounds)
    print(f"{tiles:4d} tiles on {sms} programs: {rounds} rounds, "
          f"{efficiency:.0%} of program-rounds busy")
```

The output shows what persistence does **not** fix: wave quantization. 133 equal tiles on 132 programs take two rounds, and an ordinary launch has the same tail. Remedies are a different tile size, or **stream-K**, which divides the total K-iterations evenly among programs and combines split tiles with split-K machinery.

Expected benefits, each to be measured:

- **Setup amortization:** constants, index setup, and device-side descriptors are created once per program.
- **Overlap:** a long-lived program lets the compiler overlap one tile's epilogue with the next tile's loads. The official tutorial requests this with `tl.range(..., flatten=True)` and, on newer NVIDIA GPUs, `warp_specialize=True`. It also carries a workaround for a pipelining issue around epilogue values, so the teaching script below leaves both off.
- **Order control:** concurrently running programs walk tiles in grouped order for L2 reuse.

Risks:

- **Imbalance:** with unequal tile costs (causal attention, ragged GEMM), static assignment can overload one program. Fetching tiles from an atomic work counter balances them but needs a per-launch reset.
- **Residency:** if resources allow fewer resident programs, or other streams occupy SMs, late programs finish their whole tile list late. Correctness survives only because programs never wait for each other. Never add spin-waits between them; the interpreter would simply hang.
- **Wrong SM count:** query the tensor's device, and expect fewer usable SMs on a shared GPU.

Triton 3.9 also adds a `clc=True` launch option (compute capability 10.0+) that turns a one-tile-per-program kernel into a hardware-assisted persistent loop. It is not validated here.

### Complete example: a persistent grouped matmul

Contract: FP16 2D inputs, arbitrary strides, no gradients, FP16 output. On a GPU, `sm_count` defaults to the device's SM count; under the interpreter you pass a small fake one. The optional `visits` vector counts writes per tile with an integer atomic, turning the ownership proof into a runtime check. `RECORD` is compile-time, so production launches omit that code.

```python
import os
from contextlib import nullcontext
from typing import Optional

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _tile_coords(tile_id, num_pid_m, num_pid_n, GROUP_M: tl.constexpr):
    tiles_per_group = GROUP_M * num_pid_n
    group = tile_id // tiles_per_group
    first_m = group * GROUP_M
    group_rows = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (tile_id % tiles_per_group) % group_rows
    pid_n = (tile_id % tiles_per_group) // group_rows
    return pid_m, pid_n


@triton.jit
def _persistent_matmul(
    A, B, C, VISITS, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    NUM_SMS: tl.constexpr, GROUP_M: tl.constexpr, RECORD: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_tiles = num_pid_m * num_pid_n
    for tile_id in tl.range(tl.program_id(0), num_tiles, NUM_SMS):
        pid_m, pid_n = _tile_coords(tile_id, num_pid_m, num_pid_n, GROUP_M)
        rows = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        cols = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            ks = (k0 + tl.arange(0, BK)).to(tl.int64)
            a = tl.load(A + rows[:, None] * stride_am + ks[None, :] * stride_ak,
                        mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
            b = tl.load(B + ks[:, None] * stride_bk + cols[None, :] * stride_bn,
                        mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc)
        tl.store(C + rows[:, None] * stride_cm + cols[None, :] * stride_cn,
                 acc.to(C.dtype.element_ty),
                 mask=(rows[:, None] < M) & (cols[None, :] < N))
        if RECORD:
            tl.atomic_add(VISITS + tile_id, 1, sem="relaxed")


def persistent_matmul(a: torch.Tensor, b: torch.Tensor,
                      sm_count: Optional[int] = None,
                      visits: Optional[torch.Tensor] = None) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected compatible 2D matrices.")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise TypeError("This example accepts float16 inputs only.")
    if a.device != b.device or a.device.type != DEVICE.type:
        raise ValueError(f"Inputs must share one {DEVICE.type} device.")
    if a.requires_grad or b.requires_grad:
        raise ValueError("This example is forward-only.")
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.float16)
    if m == 0 or n == 0:
        return out
    if k == 0:
        return out.zero_()
    BM, BN, BK, GROUP_M = 32, 32, 32, 4
    num_tiles = triton.cdiv(m, BM) * triton.cdiv(n, BN)
    if sm_count is None:
        if INTERPRET:
            raise ValueError("Pass a fake sm_count under the interpreter.")
        sm_count = torch.cuda.get_device_properties(a.device).multi_processor_count
    if sm_count < 1:
        raise ValueError("sm_count must be positive.")
    if visits is not None and (visits.shape != (num_tiles,) or visits.dtype != torch.int32):
        raise ValueError("visits must be an int32 vector with one entry per tile.")
    with _device_guard(a):
        _persistent_matmul[(min(sm_count, num_tiles),)](
            a, b, out, visits if visits is not None else out, m, n, k,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            out.stride(0), out.stride(1),
            NUM_SMS=sm_count, GROUP_M=GROUP_M,
            RECORD=visits is not None, BM=BM, BN=BN, BK=BK,
            num_warps=4, num_stages=3,
        )
    return out


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
                           "for a CPU logic check.")
    torch.manual_seed(21)
    fake_sm_counts = (1, 3, 7, 1000)
    for m, n, k in ((1, 1, 1), (70, 45, 33), (161, 97, 64), (128, 256, 40)):
        a = torch.randn((m, k), device=DEVICE, dtype=torch.float16) * 0.1
        b = torch.randn((k, n), device=DEVICE, dtype=torch.float16) * 0.1
        reference = (a.cpu().double() @ b.cpu().double()).to(torch.float16)
        tiles = triton.cdiv(m, 32) * triton.cdiv(n, 32)
        for sms in fake_sm_counts:
            visits = torch.zeros(tiles, device=DEVICE, dtype=torch.int32)
            got = persistent_matmul(a, b, sm_count=sms, visits=visits)
            torch.testing.assert_close(got.cpu(), reference, rtol=1e-2, atol=1e-3)
            assert torch.all(visits == 1), "a tile was skipped or computed twice"
    a = torch.randn((40, 96), device=DEVICE, dtype=torch.float16)[:, ::2]
    b = torch.randn((48, 66), device=DEVICE, dtype=torch.float16).T.contiguous().T
    reference = (a.cpu().double() @ b.cpu().double()).to(torch.float16)
    torch.testing.assert_close(persistent_matmul(a, b, sm_count=5).cpu(),
                               reference, rtol=1e-2, atol=1e-2)
    if not INTERPRET:  # the real SM count of this GPU
        torch.testing.assert_close(persistent_matmul(a, b).cpu(), reference,
                                   rtol=1e-2, atol=1e-2)
    print("Persistent matmul checks passed (one visit per tile for every SM count).")
```

Fake SM counts of 1, values that do not divide the tile count, and values above the tile count all must give exactly one visit per tile; on a GPU the script also runs with the real SM count. Whether persistence pays off is a question for [Lab 3's benchmark harness](../labs/03_triton_matmul_and_benchmarking.md#8-the-benchmark-harness).

## Block pointers and tensor descriptors

### Block pointers were removed in Triton 3.9

Older code uses `tl.make_block_ptr(base, shape, strides, offsets, block_shape, order)`, `tl.advance`, and `tl.load(ptr, boundary_check=..., padding_option=...)`. Triton 3.7 deprecated block pointers. In 3.9, `tl.make_block_ptr` raises `NotImplementedError` (confirmed under the interpreter), `tl.advance` is gone from `triton.language`, and `tl.load`/`tl.store` no longer accept `boundary_check` or `padding_option`. Port to tensor descriptors:

| Triton 3.8 and earlier | Triton 3.9 |
| --- | --- |
| `p = tl.make_block_ptr(A, (M, K), (sam, sak), (m0, 0), (BM, BK), (1, 0))` | `d = tl.make_tensor_descriptor(A, [M, K], [sam, 1], [BM, BK])` |
| `tl.load(p, boundary_check=(0, 1), padding_option="zero")` | `d.load([m0, k0])` (out-of-bounds reads give zero) |
| `p = tl.advance(p, (0, BK))` | No cursor: `d.load([m0, k0 + BK])` |
| `tl.store(p, v, boundary_check=(0, 1))` | `d.store([m0, n0], v)` (out-of-bounds elements are skipped) |
| Any strides | Last stride 1; other strides multiples of 16 bytes |

For a transposed operand, describe memory as it is laid out and transpose the loaded tile with `tl.trans`, or materialize a copy and count its cost.

### Tensor descriptors

A tensor descriptor bundles base address, shape, strides, and block shape so the compiler can move whole tiles. Instead of supplying one pointer for each element of a rectangle, describe how the matrix is laid out and give the coordinates of the rectangle's corner. Do not confuse logical row width with row stride: a 23-element slice from each row of a 24-column allocation still advances 24 elements to reach the next row.

On NVIDIA Hopper (compute capability 9.0) and Blackwell (10.x+), descriptor accesses can use **TMA** (Tensor Memory Accelerator), a copy engine that moves boxes between global and shared memory asynchronously with bounds checks. On older NVIDIA GPUs, the 3.9 backend rewrites descriptor operations into ordinary loads and stores. Other backends have their own lowerings (translations into instructions for the target).

| | Host-side `TensorDescriptor` | Device-side `tl.make_tensor_descriptor` |
| --- | --- | --- |
| Construction | `TensorDescriptor(base, shape, strides, block_shape, padding="zero")` or `TensorDescriptor.from_tensor(t, block_shape)`, from `triton.tools.tensor_descriptor` | In the kernel: `tl.make_tensor_descriptor(base, shape, strides, block_shape, padding_option="zero")` |
| Checks | Host asserts: rank 1-5, 16-byte-aligned base, last stride 1, other strides 16-byte multiples, positive shape | Compile time: last stride 1, block's last dimension at least 16 bytes, constant strides 16-byte aligned. Runtime strides and base alignment are **your** job |
| Extra | None | On TMA targets the kernel writes the descriptor into global scratch memory allocated at launch: call `triton.set_allocator(fn)` with `fn(size, alignment, stream)` returning an object with `data_ptr()`, or the launch fails |

`set_allocator` stores the allocator in a `contextvars.ContextVar`, so a thread that never set it may not see it. Libraries should set it once at initialization or document it, not overwrite an application's allocator per call.

The 16-byte rule means an FP16 leading stride must be a multiple of 8 elements. A 23-column FP16 matrix needs a padded allocation, such as `torch.empty((M, 24))[:, :23]`, for inputs and outputs alike. The 3.9 docstrings also require 16-byte-multiple load/store offsets, which tile-aligned offsets satisfy. Padding defaults to `"zero"`. `"nan"` exists for floating-point data and exposes stray reads while debugging, but the 3.9 release notes say it now raises on AMD's Tensor Data Movement path, so treat it as target-dependent.

### Complete example: descriptor matmul, host- and device-side

Both kernels call one `@triton.jit` helper that takes descriptors as ordinary values. Contract: FP16 2D inputs satisfying the layout rules (checked on the host, which rejects rather than copies), no gradients, FP16 output. Any K or N works if unaligned inputs arrive as padded views. The wrapper allocates output rows padded to a multiple of 8 elements and returns the logical `(M, N)` view, whose row stride can exceed N. Edge tiles rely on descriptor zero padding and store clipping, so no masks appear, and the padding columns of a padded input are never read.

```python
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
BM, BN, BK = 32, 32, 32


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _tile_loop(a_desc, b_desc, c_desc, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    off_m = tl.program_id(0) * BM
    off_n = tl.program_id(1) * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = a_desc.load([off_m, k0])
        b = b_desc.load([k0, off_n])
        acc = tl.dot(a, b, acc)
    c_desc.store([off_m, off_n], acc.to(c_desc.dtype))


@triton.jit
def _matmul_host_desc(a_desc, b_desc, c_desc, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    _tile_loop(a_desc, b_desc, c_desc, K, BM, BN, BK)


@triton.jit
def _matmul_device_desc(A, B, C, M, N, K, stride_am, stride_bk, stride_cm,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    a_desc = tl.make_tensor_descriptor(A, shape=[M, K], strides=[stride_am, 1],
                                       block_shape=[BM, BK])
    b_desc = tl.make_tensor_descriptor(B, shape=[K, N], strides=[stride_bk, 1],
                                       block_shape=[BK, BN])
    c_desc = tl.make_tensor_descriptor(C, shape=[M, N], strides=[stride_cm, 1],
                                       block_shape=[BM, BN])
    _tile_loop(a_desc, b_desc, c_desc, K, BM, BN, BK)


def _check_descriptor_layout(t: torch.Tensor, name: str) -> None:
    if t.stride(-1) != 1:
        raise ValueError(f"{name}: the last dimension must be contiguous.")
    if (t.stride(0) * t.element_size()) % 16 != 0:
        raise ValueError(f"{name}: the leading stride must be a multiple of 16 bytes.")
    if t.data_ptr() % 16 != 0:
        raise ValueError(f"{name}: the base address must be 16-byte aligned.")


def descriptor_matmul(a: torch.Tensor, b: torch.Tensor,
                      device_side: bool = False) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected compatible 2D matrices.")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise TypeError("This example accepts float16 inputs only.")
    if a.device != b.device or a.device.type != DEVICE.type:
        raise ValueError(f"Inputs must share one {DEVICE.type} device.")
    if a.requires_grad or b.requires_grad:
        raise ValueError("This example is forward-only.")
    m, k = a.shape
    n = b.shape[1]
    n_pad = triton.cdiv(n, 8) * 8  # 16-byte FP16 output rows for any N
    out = torch.empty((m, n_pad), device=a.device, dtype=torch.float16)[:, :n]
    if m == 0 or n == 0:
        return out
    if k == 0:
        return out.zero_()
    for t, name in ((a, "a"), (b, "b"), (out, "out")):
        _check_descriptor_layout(t, name)
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    with _device_guard(a):
        if device_side:
            _matmul_device_desc[grid](
                a, b, out, m, n, k, a.stride(0), b.stride(0), out.stride(0),
                BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3,
            )
        else:
            a_desc = TensorDescriptor.from_tensor(a, [BM, BK])
            b_desc = TensorDescriptor.from_tensor(b, [BK, BN])
            c_desc = TensorDescriptor.from_tensor(out, [BM, BN])
            _matmul_host_desc[grid](a_desc, b_desc, c_desc, k,
                                    BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3)
    return out


def _alloc_scratch(size: int, alignment: int, stream):
    return torch.empty(size, device=DEVICE, dtype=torch.int8)


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
                           "for a CPU logic check.")
    triton.set_allocator(_alloc_scratch)
    torch.manual_seed(21)
    for m, n, k in ((1, 8, 8), (50, 40, 24), (64, 96, 72), (97, 33 + 7, 136)):
        a = torch.randn((m, k), device=DEVICE, dtype=torch.float16) * 0.1
        b = torch.randn((k, n), device=DEVICE, dtype=torch.float16) * 0.1
        reference = (a.cpu().double() @ b.cpu().double()).to(torch.float16)
        for device_side in (False, True):
            got = descriptor_matmul(a, b, device_side=device_side).cpu()
            torch.testing.assert_close(got, reference, rtol=1e-2, atol=1e-3)
    a = torch.randn((50, 32), device=DEVICE, dtype=torch.float16)[:, :23]
    b = torch.randn((23, 32), device=DEVICE, dtype=torch.float16)[:, :23]
    reference = (a.cpu().double() @ b.cpu().double()).to(torch.float16)
    for device_side in (False, True):  # K = N = 23 through padded views
        got = descriptor_matmul(a, b, device_side=device_side)
        assert got.shape == (50, 23) and got.stride() == (24, 1)
        torch.testing.assert_close(got.cpu(), reference, rtol=1e-2, atol=1e-2)
    try:
        descriptor_matmul(torch.randn((8, 23), device=DEVICE, dtype=torch.float16),
                          torch.randn((23, 8), device=DEVICE, dtype=torch.float16))
        raise AssertionError("A 46-byte row stride was accepted.")
    except ValueError:
        pass
    print("Tensor-descriptor matmul checks passed (host- and device-side).")
```

The 3.9 interpreter emulates both descriptor kinds with bounds-checked accesses and needs no allocator. It validates offsets, zero padding, clipping (including `K = N = 23` through padded views whose padding holds random data), and the host layout contract, but not TMA lowering, hardware alignment beyond the asserted rules, or the allocator path.

## Randomness inside kernels

### Counter-based generation

Triton's random functions are **counter-based**: the result is a pure function of `(seed, offset)`, computed with Philox-4x32 (10 rounds by default, via the compile-time `n_rounds`). There is no generator state, so every lane computes independently. `tl.randint` returns 32-bit integers, `tl.rand` returns `float32` uniforms on `[0, 1)`, and `tl.randn` returns `float32` standard normals. `tl.randint4x`, `tl.rand4x`, and `tl.randn4x` return four values from one Philox evaluation.

The **reproducibility contract** is that the same seed and offset give the same bits, whatever the grid or block size. Its obligations:

- **Offsets must be unique per element.** Shared `(seed, offset)` pairs give identical numbers. The classic bug is `tl.rand(seed, tl.arange(0, BLOCK))` without the program's base offset, which repeats one mask in every block. Two dropout sites with one seed and offsets `0..n-1` are correlated the same way, so vary the seed or offset base per site and step.
- **Use `int64` offsets in general code.** With `int32` offsets only 32 counter bits are used. Below 2^32 both widths give identical values (checked under the interpreter).
- **Use logical indices, not addresses.** Then a transposed input gets the same mask as its contiguous copy.
- **Expect different bits from PyTorch.** `torch.nn.functional.dropout` has its own generator state and element mapping. Compare statistics and semantics, never masks.

For logical element 5, a four-lane tile puts it in program 1, lane 1; an eight-lane tile puts it in program 0, lane 5. Dropping out the same elements after that launch change is possible only if both lanes request the random value at logical offset 5, not their different lane numbers.

### Complete example: seeded dropout that regenerates its mask

Dropout computes `y_i = x_i * m_i / (1 - p)` with `m_i = [u_i >= p]`. Its backward is the same operation on the incoming gradient. With `u_i = rand(seed, i)`, backward regenerates the mask from the saved seed instead of storing it. That trades one byte per element of saved memory for a Philox evaluation, a hypothesis to measure. Contract: FP16, BF16, or FP32 input of any layout, `0 <= p < 1`, seed in `[0, 2^31)`. The mask is defined over the row-major logical index.

```python
import math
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
def _seeded_dropout(X, Y, n, p, scale, seed, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < n
    x = tl.load(X + offs, mask=valid, other=0.0)
    keep = tl.rand(seed, offs) >= p
    y = tl.where(keep, x.to(tl.float32) * scale, 0.0)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=valid)


def _apply_mask(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    x = x.contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    if n > 0:
        with _device_guard(x):
            _seeded_dropout[(triton.cdiv(n, 1024),)](
                x, out, n, p, 1.0 / (1.0 - p), seed, BLOCK=1024, num_warps=4,
            )
    return out


class SeededDropout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, seed):
        ctx.p, ctx.seed = p, seed
        return _apply_mask(x, p, seed)

    @staticmethod
    def backward(ctx, grad_out):
        return _apply_mask(grad_out, ctx.p, ctx.seed), None, None


def seeded_dropout(x: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Expected a float16, bfloat16, or float32 tensor.")
    if x.device.type != DEVICE.type:
        raise ValueError(f"Expected a {DEVICE.type} tensor.")
    if not (math.isfinite(p) and 0.0 <= p < 1.0):
        raise ValueError("p must satisfy 0 <= p < 1.")
    if not 0 <= seed < 2**31:
        raise ValueError("seed must lie in [0, 2**31).")
    return SeededDropout.apply(x, p, seed)


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
                           "for a CPU logic check.")
    torch.manual_seed(21)
    x = torch.randn((256, 513), device=DEVICE)
    p, seed = 0.3, 1234
    y1 = seeded_dropout(x, p, seed)
    y2 = seeded_dropout(x, p, seed)
    assert torch.equal(y1, y2), "same seed and offsets must give the same output"
    assert not torch.equal(y1, seeded_dropout(x, p, seed + 1)), "seed was ignored"
    kept = y1 != 0
    torch.testing.assert_close(y1[kept], x[kept] / (1 - p), rtol=1e-6, atol=0.0)
    rate = kept.double().mean().item()
    sigma = math.sqrt(p * (1 - p) / x.numel())
    assert abs(rate - (1 - p)) < 5 * sigma, f"keep rate {rate:.4f} is implausible"
    first, second = kept.flatten()[:1024], kept.flatten()[1024:2048]
    assert not torch.equal(first, second), "blocks reused the same offsets"

    ones = torch.ones((300, 77), device=DEVICE, requires_grad=True)
    out = seeded_dropout(ones, p, seed=99)
    out.backward(torch.ones_like(out))
    assert torch.equal(ones.grad, out.detach()), "backward regenerated a different mask"

    view = torch.randn((77, 300), device=DEVICE).T
    torch.testing.assert_close(seeded_dropout(view, p, 7),
                               seeded_dropout(view.contiguous(), p, 7), rtol=0, atol=0)
    assert torch.equal(seeded_dropout(x, 0.0, seed), x)
    ones32 = torch.ones((64, 99), device=DEVICE)
    mask32 = seeded_dropout(ones32, p, seed) != 0
    mask16 = seeded_dropout(ones32.half(), p, seed) != 0
    assert torch.equal(mask32, mask16), "mask must not depend on dtype"
    print(f"Seeded dropout checks passed (keep rate {rate:.4f}, expected {1 - p:.4f}).")
```

The checks cover determinism, seed sensitivity, exact scaling of kept values, and a keep rate within five binomial standard deviations (fixed seed, so not flaky). They also cover distinct masks in neighboring blocks, backward regenerating the forward mask (with all-ones input, `y` equals the input gradient), layout and dtype invariance, and `p = 0`. [Chapter 20](./20_triton_backward_and_custom_ops.md) covers registering such a function as a custom op. In training, draw per-step seeds from a CPU `torch.Generator` and record them in checkpoints. Under activation checkpointing ([chapter 9](./09_memory_and_checkpointing.md)), recomputation reproduces the mask without saved RNG state, provided the seed is passed into the checkpointed region rather than drawn inside it.

## Low precision: FP8 and INT8 inside kernels

### Formats and scales

| Triton | PyTorch | Sign/exponent/mantissa | Largest finite |
| --- | --- | --- | --- |
| `tl.float8e4nv` | `torch.float8_e4m3fn` | 1/4/3 | 448 |
| `tl.float8e5` | `torch.float8_e5m2` | 1/5/2 | 57,344 |
| `tl.float8e4b8` | `torch.float8_e4m3fnuz` | 1/4/3 (AMD CDNA3) | 240 |
| `tl.float8e5b16` | `torch.float8_e5m2fnuz` | 1/5/2 (AMD CDNA3) | 57,344 |
| `tl.int8` | `torch.int8` | two's complement | 127 |

E4M3 favors precision and suits forward weights and activations. E5M2 favors range and suits gradients. Values are stored as `x ≈ s * q` with scales per tensor (`s = amax(|x|) / 448` for E4M3), per row (token), per column (output channel), or per group of K elements. A dot product factors when scales are constant along K:

$$
y_{mn} = \sum_k \left(s^a_m q^a_{mk}\right)\left(s^b_n q^b_{kn}\right) = s^a_m\, s^b_n \sum_k q^a_{mk}\, q^b_{kn}.
$$

The kernel then accumulates raw products and applies `s^a_m * s^b_n` once in a **dequantization epilogue**. Per-group scales along K cannot be factored out and must be applied inside the K loop. `tl.dot_scaled` handles microscaling (MX) formats with hardware block scales; see the official block-scaled matmul tutorial.

Facts for Triton 3.9 and the PyTorch in this book's VM:

- **FP8 `tl.dot`** uses tensor cores on NVIDIA compute capability 8.9 (Ada), 9.0 (Hopper), and Blackwell; the 3.9 NVIDIA backend accepts `float8e4nv` only from 8.9. On Hopper, `max_num_imprecise_acc` bounds how many FP8 products accumulate at reduced precision before promotion to FP32; the 3.9 default on 9.0 is `2^30`, which never triggers promotion at realistic K. AMD CDNA3 uses the `fnuz` types.
- **PyTorch FP8 casts are format-dependent.** In this book's VM (PyTorch 2.15, CPU), out-of-range values became 448 for E4M3FN, `inf` for E5M2, and NaN for E4M3FNUZ. Clamp to `±finfo.max` explicitly.
- **INT8 `tl.dot`** multiplies two `int8` operands into an `int32` accumulator. It is exact and order-independent until it overflows, and overflow wraps silently. Each product is at most `2^14` in magnitude, so `K <= (2^31 - 1) / 2^14`, about 131,071, is safe.
- **Operand dtypes must match** (FP8 pairs aside). INT8 weights times FP16 activations needs a conversion first.

### Complete example: weight-only INT8 matmul

Weight-only quantization (W8A16) stores INT8 weights with one scale per output channel and keeps FP16 or FP32 activations. It halves weight traffic relative to FP16 while compute stays in activation precision, so any gain is expected in memory-bound cases such as small-batch decode. The kernel converts each INT8 tile to the activation dtype in registers (exact: FP16 represents every integer in `[-127, 127]`), accumulates in FP32, and applies the per-column scale in the epilogue. Contract: activations `(M, K)` with arbitrary strides; INT8 weights `(N, K)` in `nn.Linear` layout, read through a transposed view without copying; contiguous FP32 scales `(N,)`; inference only. `input_precision="ieee"` keeps FP32 out of TF32, so the FP32 check stays tight.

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
def _w8_matmul(
    X, WQ, SCALE, Y, M, N, K,
    stride_xm, stride_xk, stride_wk, stride_wn, stride_ym, stride_yn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = (k0 + tl.arange(0, BK)).to(tl.int64)
        x = tl.load(X + rows[:, None] * stride_xm + ks[None, :] * stride_xk,
                    mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        q = tl.load(WQ + ks[:, None] * stride_wk + cols[None, :] * stride_wn,
                    mask=(ks[:, None] < K) & (cols[None, :] < N), other=0)
        acc = tl.dot(x, q.to(x.dtype), acc, input_precision="ieee")
    scale = tl.load(SCALE + cols, mask=cols < N, other=0.0)
    y = acc * scale[None, :]
    tl.store(Y + rows[:, None] * stride_ym + cols[None, :] * stride_yn,
             y.to(Y.dtype.element_ty), mask=(rows[:, None] < M) & (cols[None, :] < N))


def quantize_per_output_channel(weight: torch.Tensor):
    """weight has nn.Linear layout (out_features, in_features)."""
    if weight.ndim != 2 or not weight.is_floating_point():
        raise TypeError("Expected a 2D floating-point weight.")
    amax = weight.detach().abs().amax(dim=1).float()
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.round(weight.detach().float() / scale[:, None]).clamp_(-127, 127)
    return q.to(torch.int8), scale


def w8_linear(x: torch.Tensor, q_weight: torch.Tensor,
              scale: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2 or q_weight.ndim != 2 or x.shape[1] != q_weight.shape[1]:
        raise ValueError("Expected x (M, K) and q_weight (N, K).")
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError("Activations must be float16 or float32.")
    if q_weight.dtype != torch.int8 or scale.dtype != torch.float32:
        raise TypeError("Expected int8 weights and float32 scales.")
    n, k = q_weight.shape
    if scale.shape != (n,) or not scale.is_contiguous():
        raise ValueError("Expected one contiguous scale per output channel.")
    if len({t.device for t in (x, q_weight, scale)}) != 1 or x.device.type != DEVICE.type:
        raise ValueError(f"All tensors must share one {DEVICE.type} device.")
    if x.requires_grad:
        raise ValueError("This example is inference-only.")
    m = x.shape[0]
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m == 0 or n == 0:
        return y
    if k == 0:
        return y.zero_()
    wt = q_weight.T  # (K, N) view; no copy
    grid = (triton.cdiv(m, 32), triton.cdiv(n, 32))
    with _device_guard(x):
        _w8_matmul[grid](
            x, wt, scale, y, m, n, k,
            x.stride(0), x.stride(1), wt.stride(0), wt.stride(1),
            y.stride(0), y.stride(1),
            BM=32, BN=32, BK=32, num_warps=4, num_stages=3,
        )
    return y


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
                           "for a CPU logic check.")
    torch.manual_seed(21)
    for m, n, k in ((1, 1, 1), (5, 70, 33), (33, 64, 200), (64, 48, 512)):
        weight = torch.randn((n, k), device=DEVICE) * 0.05
        weight[0] = 0.0
        q, s = quantize_per_output_channel(weight)
        for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
            x = torch.randn((m, k), device=DEVICE).to(dtype)
            y = w8_linear(x, q, s).double().cpu()
            x64 = x.double().cpu()
            dequant = q.double().cpu() * s.double().cpu()[:, None]
            kernel_ref = x64 @ dequant.T
            torch.testing.assert_close(y, kernel_ref, rtol=tol, atol=tol)
            exact = x64 @ weight.double().cpu().T
            bound = 0.5 * x64.abs().sum(dim=1, keepdim=True) * s.double().cpu()[None, :]
            slack = tol * (1 + kernel_ref.abs())
            assert torch.all((y - exact).abs() <= bound + slack), "error bound violated"
    print("Weight-only int8 matmul checks passed (kernel error and quantization bound).")
```

### Error analysis

If a weight of `0.31` is stored as integer `3` with scale `0.1`, the reconstructed weight is `0.3`. For an input of `2`, `0.60` is the right product for the stored weight even though `0.62` is right for the original. A test against `0.62` alone cannot tell whether the kernel used the wrong scale or the representation rounded the weight.

The script separates two errors. **Kernel error** compares with an FP64 product of the *dequantized* weights `q * s`, leaving only accumulation order, precision, and output rounding (tolerance `1e-5` for FP32, `2e-3` for FP16 output). To isolate **quantization error**, compare that reference product with the product of the *original* weights. Round-to-nearest with `s_n = max_k |w_kn| / 127` gives `|w_kn - s_n q_kn| <= s_n / 2`, so

$$
\left|y_{mn} - \hat{y}_{mn}\right| \le \frac{s_n}{2} \sum_k \left|x_{mk}\right| = \frac{\max_k |w_{kn}|}{254}\, \lVert x_{m,:} \rVert_1 .
$$

The script asserts this worst-case bound per element. If rounding errors act like independent uniform errors, the typical error is near `(s_n / sqrt(12)) * ||x_m||_2`, far smaller. The bound also exposes the main failure mode: one outlier weight inflates `s_n` and coarsens its whole channel. That is why per-channel scales beat per-tensor scales and per-group scales go further, at the cost of in-loop scaling. No such bound predicts model quality; evaluate task metrics as in [chapter 12](./12_inference_attention_and_quantization.md).

### FP8 per-tensor scaled matmul (GPU-only fragment)

This **integration fragment** assumes 2D E4M3 inputs that passed a host contract like the scripts above, and a GPU with compute capability 8.9 or newer (or an AMD target with FP8 support). The scales stay on the device as one-element tensors. Under the interpreter it runs with software-emulated FP8 and matched an FP64 dequantized reference in this book's VM. That checks indexing and scaling only, not tensor-core accuracy or speed.

```python
import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_matmul(A, B, C, SCALE_A, SCALE_B, M, N, K,
                stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        ks = (k0 + tl.arange(0, BK)).to(tl.int64)
        a = tl.load(A + rows[:, None] * stride_am + ks[None, :] * stride_ak,
                    mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(B + ks[:, None] * stride_bk + cols[None, :] * stride_bn,
                    mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)  # float8e4nv x float8e4nv -> float32
    acc = acc * (tl.load(SCALE_A) * tl.load(SCALE_B))  # dequantization epilogue
    tl.store(C + rows[:, None] * stride_cm + cols[None, :] * stride_cn,
             acc.to(C.dtype.element_ty),
             mask=(rows[:, None] < M) & (cols[None, :] < N))


def quantize_fp8_per_tensor(x: torch.Tensor):
    fmax = torch.finfo(torch.float8_e4m3fn).max  # 448.0
    scale = x.abs().amax().float().clamp_min(1e-12) / fmax
    q = (x.float() / scale).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
    return q, scale.reshape(1)  # scale stays on the device


def fp8_matmul(a_q, b_q, scale_a, scale_b, out_dtype=torch.bfloat16):
    m, k = a_q.shape
    n = b_q.shape[1]
    out = torch.empty((m, n), device=a_q.device, dtype=out_dtype)
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
    _fp8_matmul[grid](
        a_q, b_q, out, scale_a, scale_b, m, n, k,
        a_q.stride(0), a_q.stride(1), b_q.stride(0), b_q.stride(1),
        out.stride(0), out.stride(1), BM=64, BN=64, BK=64,
        num_warps=4, num_stages=3,
    )
    return out
```

## Kernel-selection machinery

### Heuristics, pruning, and keys

`@triton.heuristics(values={"NAME": fn})` computes compile-time parameters from the argument dictionary at every launch, without benchmarking: for example `BLOCK = next_power_of_2(width)`, or an `EVEN` flag that removes masks. Stack `@triton.autotune` *above* `@triton.heuristics` so the heuristic sees the tuned `BLOCK`; this ordering was checked in the VM. A mask-removing flag is a correctness claim, so test both sides of it.

`prune_configs_by` takes `early_config_prune(configs, named_args, **kwargs)`, which must return at least one config, plus an optional `perf_model` (estimated time per config) with `top_k` (an integer, or a fraction up to 1.0) to benchmark only the most promising configs. Prune invalid configurations before they cost compile and benchmark time.

The autotuner caches one configuration per **key tuple**. Triton 3.9 appends each tensor argument's dtype automatically and raises `ValueError` for `key`, `reset_to_zero`, or `restore_value` names that are not kernel arguments. Key design is a contract decision:

- **Too fine:** a raw batch size retunes for every new size, running every config with all side effects. Pass a bucket such as `n_bucket = next_power_of_2(n)` as an extra, unused argument and key on it.
- **Too coarse:** one config for decode-sized and prefill-sized problems can suit neither.
- **Missing semantics:** layout flags, `ATOMIC`-style switches, and anything else that changes validity belong in the key.
- **Noisy:** timing-based choices differ across machines, which changes bits for configuration-dependent rounding (split-K). Pin configs when reproducibility matters. `cache_results=True` persists tuning results; `TRITON_PRINT_AUTOTUNING=1` prints choices.

The Triton 3.9 source defines the mutation options precisely:

1. `reset_to_zero` zeroes the named arguments before each benchmark run. `restore_value` snapshots them before each benchmark run and restores them afterwards.
2. Both act **only during tuning**, plus one final reset before the launch that follows tuning. Cache hits reset nothing, so wrappers must still initialize outputs on every call.
3. A custom `pre_hook` or `post_hook` replaces the default hooks that implement both options.

### Complete example: what `reset_to_zero` really does

This script autotunes an atomic bincount with pruning and a heuristic `EVEN` flag. The 3.9 interpreter has no GPU benchmarker, so under `TRITON_INTERPRET=1` the script supplies a CPU-timing `do_bench`, which exercises selection but not meaningful timing. The assertions show that stale output is zeroed on the tuning call but not on a cache hit. This API shape is deliberately unsafe; production wrappers allocate and zero their own output.

```python
import os
import time
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


def _interpreter_bench(kernel_call, quantiles):
    # The interpreter has no GPU benchmarker; CPU timings only exercise selection.
    start = time.perf_counter()
    kernel_call()
    elapsed = time.perf_counter() - start
    return [elapsed] * len(quantiles)


def _drop_oversized_blocks(configs, named_args, **kwargs):
    limit = max(128, triton.next_power_of_2(named_args["n"]))
    return [c for c in configs if c.kwargs["BLOCK"] <= limit]


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 128}, num_warps=2),
        triton.Config({"BLOCK": 512}, num_warps=4),
        triton.Config({"BLOCK": 2048}, num_warps=8),
    ],
    key=["n_bucket", "num_bins"],
    prune_configs_by={"early_config_prune": _drop_oversized_blocks},
    reset_to_zero=["COUNTS"],
    do_bench=_interpreter_bench if INTERPRET else None,
)
@triton.heuristics(values={"EVEN": lambda args: args["n"] % args["BLOCK"] == 0})
@triton.jit
def _tuned_bincount(X, COUNTS, n, n_bucket, num_bins,
                    BLOCK: tl.constexpr, EVEN: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        bins = tl.load(X + offs)
        ok = (bins >= 0) & (bins < num_bins)
    else:
        valid = offs < n
        bins = tl.load(X + offs, mask=valid, other=0)
        ok = valid & (bins >= 0) & (bins < num_bins)
    tl.atomic_add(COUNTS + bins, 1, mask=ok, sem="relaxed")


def tuned_bincount_into(counts: torch.Tensor, x: torch.Tensor) -> None:
    """Adds bin counts of x into counts *only on cache hits*; see the text."""
    if x.ndim != 1 or x.dtype != torch.int64 or not x.is_contiguous():
        raise TypeError("Expected a contiguous 1D int64 tensor.")
    if counts.dtype != torch.int32 or counts.ndim != 1 or counts.device != x.device:
        raise TypeError("Expected 1D int32 counts on the same device.")
    if x.device.type != DEVICE.type:
        raise ValueError(f"Expected {DEVICE.type} tensors.")
    n = x.numel()
    if n == 0:
        return
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    with _device_guard(x):
        _tuned_bincount[grid](x, counts, n, triton.next_power_of_2(n), counts.numel())


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
                           "for a CPU logic check.")
    torch.manual_seed(21)
    x = torch.randint(0, 16, (1000,), device=DEVICE)
    expected = torch.bincount(x.cpu(), minlength=16).to(torch.int32)

    stale = torch.full((16,), 7, device=DEVICE, dtype=torch.int32)
    tuned_bincount_into(stale, x)  # first call for this key: tuning runs
    assert torch.equal(stale.cpu(), expected), "tuning call should zero COUNTS first"
    note = " (interpreter timings are meaningless)" if INTERPRET else ""
    print(f"selected {_tuned_bincount.best_config}{note}")

    stale = torch.full((16,), 7, device=DEVICE, dtype=torch.int32)
    tuned_bincount_into(stale, x)  # cache hit: no reset happens
    assert torch.equal(stale.cpu(), expected + 7), "cache hits must not reset"

    fresh = torch.zeros(16, device=DEVICE, dtype=torch.int32)
    tuned_bincount_into(fresh, x)
    assert torch.equal(fresh.cpu(), expected)
    print("Autotune reset_to_zero semantics checked: reset during tuning only.")
```

In a separate VM experiment, a custom `pre_hook` disabled `reset_to_zero`: the output accumulated over all benchmark runs. With `restore_value`, the first call correctly added to the caller's existing contents. Use `restore_value` for accumulate-into contracts.

### Compiler hints and loop options

`tl.multiple_of(x, 16)`, `tl.max_contiguous(x, BLOCK)`, `tl.max_constancy`, and `tl.assume(cond)` promise divisibility, contiguity, constancy, or a condition, enabling wider aligned memory instructions. They are **promises, not checks**. A false hint is undefined behavior: wrong data, a misaligned-address fault, or silence until another shape arrives. The 3.9 interpreter ignores hints. A deliberately false `multiple_of` ran cleanly in the VM, so interpreter tests cannot catch false hints. Prefer facts Triton derives itself: by default it specializes integer arguments divisible by 16 and 16-byte-aligned pointers. Add a hint only when a host-checked contract implies it, and test boundary shapes on the GPU.

`tl.range` options in 3.9 are all accepted and ignored by the interpreter, so a loop must mean the same with or without them:

| Option | Meaning (3.9 docstring) |
| --- | --- |
| `num_stages=n` | Pipeline this loop with `n` stages; unlike kernel-level `num_stages`, it targets most loads in the loop, not only those feeding `tl.dot` |
| `loop_unroll_factor=n` | Unroll at the Triton IR level |
| `disallow_acc_multi_buffer=True` | Do not multi-buffer the `tl.dot` accumulator |
| `flatten=True` | Flatten the loop nest into one pipelined loop |
| `warp_specialize=True` | Split memory, MMA, and other work into asynchronous warp groups. Documented for Blackwell and simple matmul loops; the 3.9 tutorial also enables it on Hopper with `flatten` off |
| `disable_licm=True` | Keep loop-invariant code in the loop to shorten live ranges |

`tl.static_range` instead unrolls at compile time over compile-time bounds, as in the split-K reduction kernel.

## Choosing a pattern

Start from the symptom, not the most advanced kernel you know. For example, if a matmul already has thousands of output tiles, Split-K is unlikely to fix a shortage of independent programs; first check that such a shortage exists. Use the table to choose both an intervention and a test that would catch the new kind of mistake it permits.

| Pattern | Use when | Correctness obligation | How to test |
| --- | --- | --- | --- |
| Integer atomics | Many-to-few counts with moderate contention | Zero per call; mask gathered indices; counter cannot overflow | Exact match with `torch.bincount`; skewed and out-of-range inputs; tuning versus cached call |
| Float atomics | Combining partials without bitwise reproducibility | FP32 accumulator zeroed per call; nondeterminism documented; tuning hooks | Tolerance against FP64; repeated GPU runs; deterministic path when PyTorch's flag is set |
| Deterministic split-K | Few output tiles, long K, reproducibility | Every slab written; fixed order; pinned `S` | Bitwise repeat; FP64 reference; K shorter than one split |
| Persistent kernel | Setup amortization, overlap, ordering, stream-K | Tile bijection; no inter-program waits; right device's SM count | Visit counters; fake SM counts; GPU tail profiles |
| Tensor descriptors | Tile-shaped access; TMA on Hopper/Blackwell | Unit inner stride; 16-byte strides and base; allocator | Padded views; rejection of misaligned layouts; target-GPU run |
| Philox randomness | Dropout or noise in fused kernels | Unique logical `int64` offsets; per-site, per-step seeds | Determinism, seed, rate, distinct blocks, forward/backward equality |
| INT8/FP8 with scales | Memory-bound GEMMs; FP8 on capable GPUs | Scales constant along K for epilogues; clamping; `int32` range | Kernel error against dequantized FP64; quantization bound; task metrics |
| Heuristics, autotune, hints | Varying shapes and configurations | Tuning never changes semantics; complete keys; true hints | First versus cached calls; per-key tests; GPU boundary tests |

## Exercises

1. A stream-compaction kernel stores each kept value at `out[slot]`, where `slot = tl.atomic_add(counter + zeros, 1, mask=keep)`. What does it guarantee about `out`, how should tests compare results, and what happens on a second call if `counter` is not reset?
2. For `M = N = 128`, `K = 65,536`, and `BM = BN = 64` on a hypothetical 108-SM GPU, how many output tiles are there, and what is the smallest split count giving one program per SM? Compare the workspace variant's FP32 traffic with ideal FP16 input traffic.
3. A colleague's dropout kernel uses `tl.rand(seed, tl.arange(0, BLOCK))` with otherwise correct offsets. Predict which checks of the dropout script fail.
4. One channel has weights mostly in `[-0.02, 0.02]` plus a single `2.0`. Under per-channel symmetric INT8 quantization, what are `s_n` and the worst-case per-weight error? What happens to typical weights, and what are two remedies?
5. A kernel implements `out += a @ b` with float atomics and `reset_to_zero=["out"]`. All tests pass with a fresh zero `out`. What goes wrong in production, and how do you fix and test it?

### Solutions

1. Only the *multiset* of kept values and the final count are guaranteed; order follows hardware arrival and can change between runs. Sort, or compare multisets plus the count. Without a reset, the second call starts at the old count and writes out of bounds unless stores are masked with `slot < capacity`. Under autotuning, `counter` also needs `reset_to_zero`.
2. `2 * 2 = 4` tiles; `ceil(108 / 4) = 27` splits gives 108 programs. Workspace traffic is `2 * 4 * 27 * 128 * 128 = 3,538,944` bytes against `2 * (128 * 65,536 * 2) = 33,554,432` input bytes, about 0.105. In this model the extra traffic is cheap, but measure before trusting it.
3. In this book's VM, determinism, seed sensitivity, scaling, backward consistency, layout, dtype, and `p = 0` all still passed. The distinct-blocks check failed, as structure requires. The keep-rate check also failed (0.7148), but only because 1,024 reused uniforms have a standard deviation near 0.014, while the bound assumed 131,328 independent draws (5σ ≈ 0.0063). Roughly a third of seeds would pass it. Statistics catch correlation by accident; test uniqueness of offsets structurally.
4. `s_n = 2 / 127 ≈ 0.0157`, so the worst-case error is about `0.0079`, roughly 39% of a typical weight. Most weights round to 0 or ±1, and the channel loses its information. Remedies: per-group scales along K (in-loop scaling, more scale traffic), or outlier handling such as keeping outliers in higher precision (extra code paths). Validate either on task metrics.
5. On each *tuning* call, `reset_to_zero` discards the caller's `out`; cached calls accumulate correctly. The bug appears once per new key, and fresh-zero tests cannot see it. Use `restore_value=["out"]`, avoid a custom `pre_hook` that would disable it, and test with nonzero `out` on both a first and a cached call.

## Summary

Each pattern buys parallelism, memory, or bandwidth with a precise obligation:

- Atomics need identity initialization and a determinism policy; integer results are reproducible, float sums are not.
- Split-K needs a combination strategy whose reproducibility you choose.
- Persistent kernels need a provable tile bijection and no inter-program waits.
- Tensor descriptors replace the block pointers removed in 3.9 and bring alignment and allocator rules.
- Counter-based randomness is reproducible only with unique logical offsets.
- Low precision needs scales that factor correctly and separated error analyses.
- Autotuning, heuristics, and hints must never change what a kernel computes.

Test the logic of each obligation under the interpreter, then measure concurrency and performance on the target GPU.

## Official reading

- [Triton 3.9.0 release notes](https://github.com/triton-lang/triton/releases/tag/v3.9.0)
- [Triton language API reference](https://triton-lang.org/main/python-api/triton.language.html), [`triton.autotune`](https://triton-lang.org/main/python-api/generated/triton.autotune.html), and [`triton.heuristics`](https://triton-lang.org/main/python-api/generated/triton.heuristics.html)
- Triton 3.9 tutorials: [matrix multiplication](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/03-matrix-multiplication.py), [low-memory dropout](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/04-low-memory-dropout.py), [grouped GEMM](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/08-grouped-gemm.py), [persistent matmul](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/09-persistent-matmul.py), and [block-scaled matmul](https://github.com/triton-lang/triton/blob/release/3.9.x/python/tutorials/10-block-scaled-matmul.py)
- [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html) and [`torch.use_deterministic_algorithms`](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html)
- Salmon et al., [Parallel random numbers: as easy as 1, 2, 3](https://doi.org/10.1145/2063384.2063405) (SC 2011; Philox)
- Osama et al., [Stream-K: work-centric parallel decomposition for dense matrix multiplication](https://arxiv.org/abs/2301.03598)
- Micikevicius et al., [FP8 formats for deep learning](https://arxiv.org/abs/2209.05433)
