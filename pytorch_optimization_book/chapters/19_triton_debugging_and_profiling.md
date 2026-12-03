---
title: "19 - Debugging, Profiling, and Inspecting Triton Kernels"
tags: [triton, debugging, profiling]
---

# 19. Debugging, profiling, and inspecting Triton kernels

[Contents](../README.md) | [Previous](./18_triton_matmul_and_tuning.md) | [Next](./20_triton_backward_and_custom_ops.md)

## Debugging is an experiment, not a search

Your Triton kernel doubles a vector correctly at length 128 but leaves the final element untouched at length 129. Where would you look first: the arithmetic, the number of programs launched, or GPU bandwidth? If the last element was never written, start with the **grid** (the set of program instances launched) and the **mask** (the condition deciding which lanes may read or write). Faster memory cannot fix an absent write, and a larger tolerance cannot explain it.

First narrow down *which values* are wrong by comparing with a known-good reference. Then use the CPU interpreter, which executes Triton programs one at a time, to check your arithmetic and indexing. Only after that choose a GPU tool: a memory checker for illegal accesses, compiler output to see what instructions were generated, or a profiler to explain where time goes. As in [chapter 4](./04_profiling_and_diagnosis.md), state a prediction you could disprove and change one thing at a time.

Versions matter more here than anywhere else in the book, because environment variables, IR spellings, and log formats change between releases. Everything below was checked against Triton 3.9.0 and PyTorch 2.15.0. Quoted interpreter outputs, compiler messages, and code-generation results come from a CPU-only Linux machine with those versions. GPU-only commands are labeled and were not run.

## A systematic workflow

```mermaid
flowchart TD
    A[Reproduce with a fixed seed] --> B[Shrink to the smallest failing shape]
    B --> C[Compare against a high-precision reference]
    C --> D[Read the pattern of wrong elements]
    D --> E[Form one hypothesis]
    E --> F{Cheapest tool that can test it}
    F -->|indexing, masks, arithmetic| G[Interpreter, prints]
    F -->|invariants| H[static_assert, device_assert]
    F -->|code generation, resources| I[Compiled artifacts]
    F -->|memory errors, races| J[compute-sanitizer]
    F -->|performance| K[Benchmarks and profilers]
    G --> L[Fix, then rerun the whole test matrix]
    H --> L
    I --> L
    J --> L
    K --> L
```

### Shrink to the smallest failing shape

A failure at `(4096, 4093)` produces millions of numbers. Shrink one dimension at a time, keeping a smaller case only if it preserves the failure's signature. Do not shrink only through powers of two: many Triton bugs need a size that is *not* a multiple of the tile.

Try a row of length 9 with `BLOCK=4`. Program 0 owns indices 0–3, program 1 owns 4–7, and program 2 would own 8–11. **Predict:** If we launch only `9 // 4` programs, can changing the third program's mask fix index 8?

**Check:** No third program runs. Round the grid up to three programs, then let the mask admit index 8 but reject 9–11. Grid and mask answer different questions: *who turns up?* and *which of their lanes may touch memory?* The simulation makes this coverage mistake on purpose and searches for the first failure.

<!-- book-test: stdlib -->
```python
def missing_indices(n, block, programs):
    owned = {
        p * block + lane
        for p in range(programs)
        for lane in range(block)
        if p * block + lane < n
    }
    return sorted(set(range(n)) - owned)


def floor_grid(n, block):
    return n // block


def ceil_grid(n, block):
    return -(-n // block)


block = 4
failures = {}
for n in range(1, 11):
    missing = missing_indices(n, block, floor_grid(n, block))
    if missing:
        failures[n] = missing

assert all(not missing_indices(n, block, ceil_grid(n, block)) for n in range(65))
assert min(failures) == 1 and failures[6] == [4, 5]
assert all(n % block for n in failures)
print("smallest failing size:", min(failures), "missing", failures[1])
print("failing sizes:", sorted(failures), "e.g. n=6 misses", failures[6])
```

The first failing size is 1, where nothing is computed at all, while sizes 4 and 8 pass: a suite of "nice" shapes never sees the bug. [Appendix B](../appendices/b_correctness_and_benchmark_recipes.md#2-build-an-adversarial-but-focused-input-matrix) lists boundary sizes worth keeping permanently.

### Compare against a reference, then read the pattern

`torch.testing.assert_close` tells you *that* a result is wrong; debugging needs *where*. Compute the reference in FP64 on the CPU when affordable, list the mismatching indices, and group them by row and column. The shape of the error set is your best evidence:

| Pattern of wrong elements | First suspect | Confirming experiment |
| --- | --- | --- |
| Only the last `n mod BLOCK` columns or rows; multiples of `BLOCK` pass | Grid coverage, missing or wrong mask, wrong `other` | Sizes `BLOCK-1`, `BLOCK`, `BLOCK+1` |
| Values correct, but memory just past the tensor changed | Missing store mask | Guard band around the output |
| Contiguous passes, slices fail; periodic errors such as every other column | Ignored or misused stride | Index-encoded inputs |
| Whole rows wrong when the width is not a multiple of `BLOCK` | Wrong padding identity in a reduction | Constant rows; poisoned padding |
| Correct below some large index, wrong or crashing above it | 32-bit offset overflow | Offset probe; `TRITON_DEBUG=1` |
| Results change between runs, or with `num_warps` or grid order | Race, uninitialized memory, cross-program dependence | Repeat runs; NaN-filled outputs |
| Small relative errors everywhere | Precision, accumulation order, FMA contraction | FP64 reference |

Two cheap habits make patterns readable. Allocate outputs with `torch.full(shape, float("nan"))` while debugging, so an element nobody wrote shows up as NaN rather than plausible leftover memory. And fill inputs with values that *encode their coordinates*, such as `1000 * row + column`, so a wrong output reveals which input element produced it.

Read those probes together. If valid inputs are finite and a trailing cell remains NaN, test whether its store executed. If the cell instead contains the value for a neighboring column in an identity-copy test, inspect address arithmetic first. A **stride** is the number of storage elements you skip when an index increases by one; in a view taking every second column, adjacent logical columns can be two storage elements apart.

## The interpreter: sequential programs on the CPU

With `TRITON_INTERPRET=1`, `@triton.jit` returns an interpreted function instead of compiling. The decorator checks the setting when the kernel is defined, so set it before importing the module that defines your kernels. A launch then loops over the grid, axis 0 outermost, and runs each program instance to completion with NumPy, one after another. CPU tensors are used directly; GPU tensors are copied to the host and back.

Because the kernel body is now ordinary Python, ordinary tools work. `print(x)` shows a tile's NumPy contents and `x.handle.data[i]` one element. `breakpoint()` inside the kernel, or `TRITON_INTERPRET=1 python -m pdb script.py`, stops in the debugger. `tl.device_print("x", x)` adds the program coordinates, as in `(1, 0, 0)  x:  [0. 1. 2. 3.]`. Python `if` on a *scalar* tensor works, so `if tl.program_id(0) == 1:` limits output to one program.

Every standalone Triton script in this part of the book follows a convention so that one file runs in both modes:

```python
import os
from contextlib import nullcontext

import torch

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()
```

Wrappers check `x.device.type == DEVICE.type`, allocate on `x.device`, and launch under `_device_guard(x)`. The `__main__` block compares against a PyTorch reference and refuses to run with neither a GPU nor the interpreter. Benchmarks skip themselves, with an explanation, under the interpreter.

### What the interpreter cannot tell you

The interpreter answers one question well: does this kernel compute the right indices and values for these inputs? Several gaps are easy to fall into:

- **No concurrency.** Programs run one at a time in a fixed order, so races and order-dependent overwrites become deterministic and often invisible. The atomics of [chapter 21](./21_triton_advanced_patterns.md) cannot be tested this way.
- **No bounds checking.** An unmasked load past a tensor's end reads whatever host memory lies there. In a Triton 3.9.0 test, reading 64 elements from a 4-element tensor raised no error and returned zeros.
- **Device assertions do nothing.** The 3.9 interpreter runs with debug mode off: neither `tl.device_assert` nor a Python `assert` on a tensor fired in a 3.9.0 test, even with `TRITON_DEBUG=1` or `debug=True`. A Python `assert` on a *scalar*, such as `tl.max(offs, axis=0) < n`, does fire; one on a block of booleans always passes.
- **No code generation or resources.** `num_warps`, `num_stages`, layouts, vectorization, registers, and shared-memory limits are ignored.
- **No launch limits.** The interpreter loops over any grid. A CUDA launch fails if grid axis 0 exceeds `2**31 - 1` programs or axis 1 or 2 exceeds 65,535, so a `(1, 65536)` grid that ran fine on the CPU is rejected on the GPU. The worked example avoids this by flattening its programs onto axis 0 and checking the count.
- **Unsupported features.** Inline assembly and `extern_elementwise` library calls raise `NotImplementedError`; the official guide also lists `bfloat16` arithmetic and indirect pointer loads.
- **Different scalar types.** The JIT passes an unannotated Python `float` argument as `fp32`, but the 3.9 interpreter hands the kernel the Python float itself, with float64 range and precision. In-kernel scalar arithmetic can therefore pass on the CPU and fail on the GPU: `1.0 - beta2` with `beta2 = 1 - 1e-9` cancels to zero in fp32, and an `eps` of `1e-50` underflows to zero.
- **Different numerics.** NumPy's transcendental functions and lack of fused multiply-add differ from GPU code. Triton 3.9 warns that the default for FP fusion (contracting `a*b+c` into an FMA) changes in 3.10; set `TRITON_DEFAULT_FP_FUSION` explicitly if cross-version comparisons matter.
- **No performance meaning.** Interpreter time measures NumPy overhead.

The safe pattern for scalars is to compute derived values such as `1 - beta2` on the host in float64 and pass the result, and to validate that values like `eps` survive conversion to float32. To make interpreter tests honest, convert float arguments explicitly at the top of the kernel with `tl.cast(value, tl.float32)`; on a GPU the cast does nothing, and under the interpreter it applies the GPU's rounding. This standalone example runs on a GPU or under `TRITON_INTERPRET=1`, and its first kernel fails in both modes, as it should.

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
def _derive_in_kernel(OUT, beta2):
    beta2 = tl.cast(beta2, tl.float32)  # the interpreter now rounds like the GPU
    tl.store(OUT, 1.0 - beta2)  # bug: cancels to zero in fp32


@triton.jit
def _derived_on_host(OUT, one_minus_beta2):
    tl.store(OUT, tl.cast(one_minus_beta2, tl.float32))


def run(kernel, value: float) -> float:
    out = torch.zeros(1, device=DEVICE)
    with _device_guard(out):
        kernel[(1,)](out, value)
    return float(out[0])


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
            "for a CPU logic check."
        )
    beta2 = 1.0 - 1e-9
    in_kernel = run(_derive_in_kernel, beta2)
    on_host = run(_derived_on_host, 1.0 - beta2)  # derived in float64
    print(f"1 - beta2 computed in the kernel: {in_kernel!r}; on the host: {on_host!r}")
    assert in_kernel == 0.0
    assert abs(on_host - 1e-9) <= 1e-6 * 1e-9
    assert float(torch.tensor(1e-50, dtype=torch.float32)) == 0.0  # eps underflow
    print("Scalar arguments behaved as they would on a GPU.")
```

Without the `tl.cast` line, the interpreter returned about `1e-9` for the in-kernel version, and the bug would pass the CPU test.

Interpreter validation establishes indexing, masking, and arithmetic for the shapes and scalar types you tried. It does not establish GPU compilation, launch or resource limits, concurrent behavior, or speed.

## Compile-time and runtime introspection

**Compile time.** `tl.static_print` and `tl.static_assert` run during compilation, once per specialization, and see `constexpr` values and tensor *types*, not data. In a compiled kernel, `tl.static_print("x * 0.5 ->", x * 0.5)` printed `fp16[constexpr[16]]` for an FP16 tile: the quickest answer to "what dtype and shape is this?". A failing `tl.static_assert(BLOCK % 16 == 0, "...")` raises `CompileTimeAssertionFailure` before anything runs, which makes launch contracts explicit. Under the interpreter both become Python equivalents, and `static_print` prints values.

**Runtime.** `tl.device_print(prefix, *values, hex=False)` prints from the device, and a plain `print` in a compiled kernel becomes `device_print`. Every program prints every element, so use tiny shapes or a scalar guard. On CUDA, prints share a fixed-size buffer; `triton.runtime.driver.active.utils.set_printf_fifo_size(size_bytes)` enlarges it if lines go missing.

`tl.device_assert(cond, msg, mask=None)` checks a condition on the device; a Python `assert cond, "msg"` in a compiled kernel becomes the same operation. Both are compiled away unless debug mode is on: `TRITON_DEBUG=1` (read when `triton` is imported, so set it before the process starts), `@triton.jit(debug=True)`, or `debug=True` at launch. Debug mode is a compile option, so it produces a separate cached binary. In Triton 3.9 it also adds overflow checks to 32-bit `+`, `-`, and `*`: a wrapped offset fails with `int32 overflow detected for operation mul` instead of silently becoming a negative address. A failed device assertion aborts the kernel and, on NVIDIA GPUs, leaves the CUDA context unusable; restart the process after reading the message.

This GPU-only integration fragment asserts an invariant in the corrected kernel of the [worked example](#worked-example-diagnosing-three-planted-bugs). It assumes `x`, `scale`, and `out` were validated as in that script's `scale_rows`, and uses its `launch_grid`. The `mask` restricts the check to lanes that actually access memory.

```python
@triton.jit(debug=True)
def _scale_rows_checked(
    X, S, Y, n_cols, stride_xr, stride_xc, stride_yr, BLOCK: tl.constexpr
):
    tl.static_assert(BLOCK % 16 == 0, "BLOCK must be a multiple of 16")
    pid = tl.program_id(0).to(tl.int64)
    col_blocks = tl.cdiv(n_cols, BLOCK)
    row = pid // col_blocks
    cols = (pid % col_blocks) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < n_cols
    offsets = row * stride_xr + cols * stride_xc
    tl.device_assert(offsets >= 0, "negative input offset", mask=valid)
    x = tl.load(X + offsets, mask=valid, other=0.0)
    tl.store(Y + row * stride_yr + cols, x * tl.load(S + row), mask=valid)


_scale_rows_checked[launch_grid(*x.shape, 16)](
    x, scale, out, x.shape[1], x.stride(0), x.stride(1), out.stride(0), BLOCK=16
)
```

### Memory errors and asynchronous attribution

GPU launches are asynchronous, so an illegal access is usually reported at whichever later call synchronizes, and the traceback points at an innocent line. `CUDA_LAUNCH_BLOCKING=1` makes launches synchronous so the error surfaces at its source; use it for diagnosis only.

On NVIDIA systems, Compute Sanitizer observes every access. It is slow, so run it on the smallest failing shape:

```bash
PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
compute-sanitizer --tool memcheck --padding 32 python debug_row_scale.py
```

The environment variable matters. PyTorch's caching allocator carves many tensors out of one large device allocation, so an out-of-bounds access landing in a neighboring tensor looks valid to the sanitizer. Disabling the cache gives each tensor its own allocation, and `--padding` adds a guard region after each. A report such as `Invalid __global__ write of size 4 bytes ... in block (...)` names a block, which for this book's launches is the Triton program ID. Other tools answer other questions: `racecheck` (shared-memory hazards), `initcheck` (uninitialized global reads), and `synccheck` (invalid synchronization). On AMD GPUs, `TRITON_ENABLE_ASAN=1` compiles kernels with LLVM AddressSanitizer; it needs ROCm's sanitizer libraries, and the Triton README likewise recommends disabling caching allocators.

## An error taxonomy

### Compilation errors

The frontend reports these on the first compilation of a specialization, before any data is touched. A `triton.compiler.errors.CompilationError` shows the source line, a caret, and the reason. Triton 3.9.0 produced these:

```text
at 2:11:
def runtime_width(X, n):
    offs = tl.arange(0, n)
           ^
arange's arguments must be of type tl.constexpr

at 2:11:
def not_pow2(X, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
           ^
arange's range must be a power of 2

at 4:13:
def bad_broadcast(X, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.arange(0, BM)
    cols = tl.arange(0, BN)
    tl.store(X + rows + cols, 0.0)
             ^
Cannot make_shape_compatible: incompatible dimensions at index 0: 16 and 32

at 3:13:
def ptr_plus_float(X, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(X + offs * 0.5, 0.0)
             ^
invalid operands of type pointer<fp32> and triton.language.float32
```

The first two concern compile-time shapes: extents must be `constexpr` and, for `tl.arange`, powers of two (`BLOCK=10` here). The third is a forgotten `[:, None]`; the fourth shows that offsets must be integers. The interpreter raises the same messages inside `InterpreterError`, and `TRITON_FRONT_END_DEBUGGING=1` re-raises the original exception with its full stack trace.

Dtype promotion usually does *not* fail; it silently changes the computation. `tl.static_print` reported these types in Triton 3.9:

| Expression | Result type | Consequence |
| --- | --- | --- |
| FP16 tile `* 0.5` | `fp16` | Python scalars do not promote the tile |
| FP16 tile `+` FP32 tile | `fp32` | Mixed tiles promote |
| `int32` offsets `* 3` | `int32` | Products can overflow 32 bits |
| `int32 / int32` | `fp32` | True division gives floating point |
| `int32 // int32` | `int32` | Use `//` for index arithmetic |

Integer arguments are typed by value: `[-2**31, 2**31)` arrives as `i32`, larger values as `i64`, and the value `1` becomes a compile-time constant. `tl.program_id` is also 32-bit, so `row * stride` is a 32-bit multiply even when its result needs 64 bits. Convert an operand with `.to(tl.int64)` *before* multiplying.

### Out-of-resources errors

A kernel can compile and still not fit. When the binary is first loaded, Triton compares it with the device limits and raises `triton.runtime.errors.OutOfResources`, with a message like ``out of resource: shared memory, Required: <bytes>, Hardware limit: <bytes>. Reducing block sizes or `num_stages` may help.`` The same check covers threads per program and, on recent NVIDIA parts, tensor memory. Shared memory grows with tile sizes and `num_stages` ([chapter 18](./18_triton_matmul_and_tuning.md#tuning-as-a-controlled-experiment)). The autotuner silently skips configurations that fail this way. Register pressure rarely raises an error: the backend spills to thread-local memory and the kernel just runs slower, which you find by [inspecting the compiled kernel](#inspecting-compiled-artifacts).

### Illegal memory accesses

An unmasked lane, a wrapped offset, or an invalid gathered index produces an address outside any allocation. PyTorch then usually reports `CUDA error: an illegal memory access was encountered`, often from a later call, and the context is unusable. If the address falls inside another live tensor, there is no error at all, only corruption elsewhere. That is why a missing mask can look nondeterministic: whether it crashes depends on what the caching allocator placed next door.

### Silent wrong results

The most expensive family produces no message: a stride bug seen only on views, a padding value that is not the reduction's identity ([chapter 16](./16_triton_memory_and_reductions.md#reductions-need-algebraic-identities)), a race that appears only under load. Only differential tests over an adversarial input matrix find these, and the worked example shows such a test built to *explain* a failure, not just detect it.

## Worked example: diagnosing three planted bugs

The operation is a strided row scale, `out[r, c] = x[r, c] * scale[r]`. The input may have any strides; the output has unit column stride and may be a slice of a larger buffer. Each program owns one (row, column block) pair, and the pairs are numbered row-major on grid axis 0, so a single wide row cannot exceed the 65,535 limit that CUDA places on grid axes 1 and 2.

A unit column stride does not prove that rows own disjoint memory. `torch.empty(cols).expand(rows, cols)` has strides `(0, 1)`, so every row would write the same addresses, and an output carved from the same buffer as `scale` would overwrite scales other programs have not loaded yet. The wrapper therefore requires `out.stride(0) >= cols` for multiple rows and rejects outputs that share storage with `x` or `scale`; the `__main__` block tests both rejections and the grid-size check.

The buggy kernel contains three realistic defects:

1. **Missing masks** on both the load and the store; the author tested only multiples of `BLOCK`.
2. **Ignored column stride:** the load uses `cols` instead of `cols * stride_xc`, which every contiguous test forgives.
3. **32-bit offsets:** `tl.program_id(0)` is 32-bit, so `row * stride_xr` wraps once the offset reaches `2**31` elements (8 GiB of FP32).

The harness differs from earlier chapters' tests in three ways. Index-encoded inputs make every wrong output reveal its source element. A *guard band* of canary values inside the output allocation makes stray writes visible instead of corrupting a neighbor. And spare input columns give every unmasked lane allocated memory to read, so the buggy kernel is safe in the interpreter and on a GPU. Products of these small integers are exact in FP32, so the comparison can be exact. The third bug would need tensors over 8 GiB, so a tiny probe kernel performs the same address arithmetic on scalars instead.

This standalone example runs on a supported GPU, or on the CPU with `TRITON_INTERPRET=1 python debug_row_scale.py`.

```python
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
ENCODE = 1000  # input value = row * ENCODE + physical column
CANARY = -12345.0  # guard-band value no correct output can produce here
MAX_PROGRAMS = 2**31 - 1  # CUDA's limit for grid axis 0 (axes 1-2: 65,535)


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _scale_rows_buggy(
    X, S, Y, n_cols, stride_xr, stride_xc, stride_yr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    col_blocks = tl.cdiv(n_cols, BLOCK)
    row = pid // col_blocks  # bug 3: 32-bit row index in address arithmetic
    cols = (pid % col_blocks) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * stride_xr + cols)  # bug 1: no mask; bug 2: no stride_xc
    scale = tl.load(S + row)
    tl.store(Y + row * stride_yr + cols, x * scale)  # bug 1: no mask


@triton.jit
def _scale_rows_fixed(
    X, S, Y, n_cols, stride_xr, stride_xc, stride_yr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    col_blocks = tl.cdiv(n_cols, BLOCK)
    row = pid // col_blocks
    cols = (pid % col_blocks) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < n_cols
    x = tl.load(X + row * stride_xr + cols * stride_xc, mask=valid, other=0.0)
    scale = tl.load(S + row)
    tl.store(Y + row * stride_yr + cols, x * scale, mask=valid)


def launch_grid(rows, cols, block):
    """Row-major (row, column block) programs, flattened onto grid axis 0."""
    programs = rows * triton.cdiv(cols, block)
    if programs > MAX_PROGRAMS:
        raise ValueError(f"{programs} programs exceed the grid limit.")
    return (programs,)


def scale_rows(x, scale, out=None, *, block=16, kernel=_scale_rows_fixed):
    """out[r, c] = x[r, c] * scale[r] for float32 x of any strides."""
    if x.ndim != 2 or scale.ndim != 1 or scale.shape[0] != x.shape[0]:
        raise ValueError("Expected x with shape (R, C) and scale with shape (R,).")
    if x.dtype != torch.float32 or scale.dtype != torch.float32:
        raise TypeError("This example supports float32 only.")
    if x.device.type != DEVICE.type or scale.device != x.device:
        raise ValueError(f"x and scale must share one {DEVICE.type} device.")
    if not scale.is_contiguous():
        raise ValueError("scale must be contiguous.")
    if x.requires_grad or scale.requires_grad:
        raise ValueError("This example is forward-only.")
    if block < 1 or block & (block - 1):
        raise ValueError("block must be a power of two.")
    rows, cols = x.shape
    if out is None:
        out = torch.empty((rows, cols), device=x.device, dtype=x.dtype)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must match x in shape, dtype, and device.")
    if out.stride(1) != 1:
        raise ValueError("out must have unit column stride.")
    if rows == 0 or cols == 0:
        return out
    if rows > 1 and out.stride(0) < cols:
        raise ValueError("out rows overlap; programs would race on them.")
    inputs = {t.untyped_storage().data_ptr() for t in (x, scale)}
    if out.untyped_storage().data_ptr() in inputs:
        raise ValueError("out must not share storage with x or scale.")
    grid = launch_grid(rows, cols, block)
    with _device_guard(x):
        kernel[grid](
            x, scale, out, cols, x.stride(0), x.stride(1), out.stride(0),
            BLOCK=block, num_warps=4,
        )
    return out


def encoded_input(rows, cols, col_step, guard):
    """A (rows, cols) view of an index-encoded buffer with spare columns."""
    width = cols * col_step + guard
    r = torch.arange(rows, dtype=torch.float32)[:, None]
    j = torch.arange(width, dtype=torch.float32)[None, :]
    base = (r * ENCODE + j).to(DEVICE)
    return base[:, : cols * col_step : col_step]


def guarded_output(rows, cols, guard):
    base = torch.full((rows, cols + guard), CANARY, device=DEVICE)
    return base[:, :cols], base[:, cols:]


def spans(values):
    """Compress integers into 'a-b' ranges for compact reports."""
    parts = []
    for v in sorted(set(values)):
        if parts and v == parts[-1][1] + 1:
            parts[-1][1] = v
        else:
            parts.append([v, v])
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in parts) or "none"


def diagnose(label, kernel, rows, cols, col_step, block=16):
    guard = block  # keeps every unmasked lane inside an allocation
    x = encoded_input(rows, cols, col_step, guard)
    scale = torch.arange(1, rows + 1, dtype=torch.float32, device=DEVICE)
    out, guard_band = guarded_output(rows, cols, guard)
    scale_rows(x, scale, out, block=block, kernel=kernel)

    s64 = scale.cpu().double()[:, None]
    expected = x.cpu().double() * s64
    actual = out.cpu().double()
    wrong = (actual != expected).nonzero().tolist()
    leaked = (guard_band.cpu() != CANARY).nonzero().tolist()

    print(f"[{label}] shape=({rows}, {cols}) column step={col_step} BLOCK={block}")
    print(f"  wrong values: {len(wrong)} of {rows * cols}")
    if wrong:
        print(f"  rows with errors: {spans(r for r, _ in wrong)}")
        print(f"  columns with errors: {spans(c for _, c in wrong)}")
        source = (actual / s64).round().long()
        for r, c in wrong[:3]:
            got_row, got_col = divmod(int(source[r, c]), ENCODE)
            print(
                f"    ({r}, {c}) came from input ({got_row}, phys col {got_col});"
                f" expected phys col {c * col_step}"
            )
    if leaked:
        print(f"  guard-band writes: {len(leaked)} at columns "
              f"{spans(cols + c for _, c in leaked)} (logical width {cols})")
        band = guard_band.cpu().double() / s64
        read_cols = [int(band[r, c].round()) % ENCODE for r, c in leaked]
        print(f"  those lanes loaded input phys cols {spans(read_cols)}")
    return len(wrong), len(leaked)


@triton.jit
def _row_offset_probe(OUT32, OUT64, first_row, stride_r, BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    rows = first_row + lanes
    tl.store(OUT32 + lanes, rows * stride_r)  # 32-bit multiply, as in bug 3
    tl.store(OUT64 + lanes, rows.to(tl.int64) * stride_r)


def probe_offsets(first_row, stride_r, block=4):
    out32 = torch.zeros(block, dtype=torch.int64, device=DEVICE)
    out64 = torch.zeros_like(out32)
    with _device_guard(out32):
        _row_offset_probe[(1,)](out32, out64, first_row, stride_r, BLOCK=block)
    print(f"[offset probe] stride_r={stride_r}")
    for i in range(block):
        row = first_row + i
        print(f"  row {row}: exact {row * stride_r}, "
              f"int32 math {int(out32[i])}, int64 math {int(out64[i])}")
    return out32.cpu().tolist(), out64.cpu().tolist()


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
            "for a CPU logic check."
        )
    torch.manual_seed(19)

    print("--- buggy kernel ---")
    assert diagnose("contiguous", _scale_rows_buggy, 3, 37, 1) == (0, 33)
    wrong, _ = diagnose("every-other-column view", _scale_rows_buggy, 3, 37, 2)
    assert wrong == 3 * 36
    first_row, stride_r = 2**19 - 2, 4096
    out32, out64 = probe_offsets(first_row, stride_r)
    exact = [(first_row + i) * stride_r for i in range(4)]
    assert out64 == exact and out32[:2] == exact[:2] and out32[2] < 0

    print("--- fixed kernel ---")
    for rows, cols, step in ((1, 1, 1), (3, 16, 1), (3, 37, 1), (3, 37, 2), (2, 5, 3)):
        assert diagnose("fixed", _scale_rows_fixed, rows, cols, step) == (0, 0)
    for shape in ((0, 7), (4, 0)):
        x = torch.randn(shape, device=DEVICE)
        assert scale_rows(x, torch.ones(shape[0], device=DEVICE)).shape == shape
    x = torch.randn((33, 7), device=DEVICE).T
    s = torch.randn(7, device=DEVICE)
    torch.testing.assert_close(
        scale_rows(x, s).cpu().double(), x.cpu().double() * s.cpu().double()[:, None],
        rtol=1e-6, atol=1e-6,
    )
    x = torch.randn((4, 8), device=DEVICE)
    storage = torch.randn(4 + 32, device=DEVICE)
    scale, aliases_scale = storage[:4], storage[4:].view(4, 8)
    shared_row = torch.empty(8, device=DEVICE).expand(4, 8)
    for unsafe_out in (shared_row, aliases_scale, x):
        try:
            scale_rows(x, scale, unsafe_out)
        except ValueError:
            continue
        raise AssertionError("an output that races or aliases was accepted")
    assert launch_grid(1, 2**20, 16) == (65536,)
    try:
        launch_grid(2**16, 2**16, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("an oversized grid was accepted")
    print("Diagnosis reproduced; fixed kernel checks passed.")
```

Under `TRITON_INTERPRET=1` with Triton 3.9.0, the buggy half of the run printed:

```text
--- buggy kernel ---
[contiguous] shape=(3, 37) column step=1 BLOCK=16
  wrong values: 0 of 111
  guard-band writes: 33 at columns 37-47 (logical width 37)
  those lanes loaded input phys cols 37-47
[every-other-column view] shape=(3, 37) column step=2 BLOCK=16
  wrong values: 108 of 111
  rows with errors: 0-2
  columns with errors: 1-36
    (0, 1) came from input (0, phys col 1); expected phys col 2
    (0, 2) came from input (0, phys col 2); expected phys col 4
    (0, 3) came from input (0, phys col 3); expected phys col 6
  guard-band writes: 33 at columns 37-47 (logical width 37)
  those lanes loaded input phys cols 37-47
[offset probe] stride_r=4096
  row 524286: exact 2147475456, int32 math 2147475456, int64 math 2147475456
  row 524287: exact 2147479552, int32 math 2147479552, int64 math 2147479552
  row 524288: exact 2147483648, int32 math -2147483648, int64 math 2147483648
  row 524289: exact 2147487744, int32 math -2147479552, int64 math 2147487744
```

### Reading the report

Read the value comparison and the **guard band** (extra storage initialized to a sentinel value around the output) as separate tests. In the first case, ask whether returning the expected tensor rules out a memory bug. It doesn't: the tensor can be correct while the neighboring storage is not. Inspect the guard before moving on to the indexing error.

**Missing masks.** The contiguous case has *no* wrong values, so `assert_close` would pass; only the guard band shows the bug. The last column block covers columns 32-47 of a 37-wide row, so 11 lanes per row wrote past it (`3 * 11 = 33`), and the decoded values show they also *loaded* physical columns 37-47. Here those accesses hit guard memory. With an ordinary contiguous output, row `r`'s tail would overwrite the first 11 columns of row `r+1`, and the survivor would depend on which program ran last. The interpreter always runs row `r` first, so it would *repair* the damage every time, while a GPU would be right on some runs and wrong on others. The last row's tail would leave the allocation: an illegal access, or silent corruption of a neighbor. This is how a masking bug masquerades as a race.

**Ignored stride.** Output column `c` holds physical column `c` instead of `2c`; column 0 is correct only because `0 = 2 * 0`. The encoded values turn "108 wrong numbers", which is all a random-valued test would report, into one sentence: the kernel ignored `stride_xc`.

**32-bit offsets.** At row 524,288 the offset `2**31` wraps to `-2**31`, so a GPU load would address 8 GiB *before* the tensor: an illegal access if you are lucky, someone else's data if not. Under `TRITON_DEBUG=1` on a GPU the multiply fails the overflow check instead, a cheap way to search a large run for this bug.

The corrected kernel converts the program ID to 64 bits before deriving the row and multiplying, multiplies `cols` by `stride_xc`, and masks both memory operations. All five fixed-kernel shapes, including a stride-3 view and a transposed input, report zero wrong values and zero guard-band writes.

## Inspecting compiled artifacts

Once the logic is right, compiled artifacts show *what the compiler produced*: whether one load instruction moves several values, how tile elements map to lanes, whether specialized matrix instructions appear, and whether values that would normally live in registers had to be moved out to memory (a **spill**). Ask a concrete question before opening a dump: for example, did the contiguous layout enable wider loads than the sliced layout?

### From a launch handle

In Triton 3.9, a launch returns the compiled-kernel object, and `kernel.warmup(..., grid=grid)` returns it without launching. This GPU-only integration fragment assumes the worked example's definitions are loaded on a CUDA or ROCm machine.

```python
x = torch.randn((4096, 4096), device="cuda")
scale = torch.randn(4096, device="cuda")
out = torch.empty_like(x)
grid = launch_grid(*x.shape, 1024)
compiled = _scale_rows_fixed[grid](
    x, scale, out, x.shape[1], x.stride(0), x.stride(1), out.stride(0),
    BLOCK=1024, num_warps=4,
)
print(compiled.name, sorted(compiled.asm))
print("warps", compiled.metadata.num_warps, "stages", compiled.metadata.num_stages,
      "shared bytes", compiled.metadata.shared)
print("registers/thread", compiled.n_regs, "local memory / 4", compiled.n_spills)
machine = compiled.asm["ptx"] if "ptx" in compiled.asm else compiled.asm["amdgcn"]
print([line.strip() for line in machine.splitlines() if "global" in line][:4])
```

`compiled.asm` maps stage names to text or binary: `ttir`, `ttgir`, `llir`, `ptx`, `cubin` on NVIDIA and `ttir`, `ttgir`, `llir`, `amdgcn`, `hsaco` on AMD, plus a `source` entry with the initial IR in Triton 3.9. On NVIDIA, `compiled.asm["sass"]` disassembles the cubin on demand. `metadata` is a named tuple of options and results (`shared` is in bytes). `n_regs` and `n_spills` are filled in when the binary is loaded onto the device, so they exist after the first launch, not after `warmup`. Despite its name, `n_spills` is the function's per-thread local-memory size in bytes divided by four (on both NVIDIA and AMD in 3.9). It indicates spilling, but it is not an exact count of spilled values.

### Without a GPU: compile for a target and read the result

Code generation does not need a GPU. `triton.compile` accepts an explicit target, so any Linux machine with Triton can show what it would emit for an H100 (`sm_90`) or an MI300 (`gfx942`). This standalone script uses the lower-level `ASTSource` interface that the JIT normally drives; it is version-sensitive and was verified with Triton 3.9.0. It skips itself under the interpreter, which bypasses the compiler.

```python
import os
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DIV16 = [["tt.divisibility", 16]]  # "this argument is a multiple of 16"
MEMORY_OP = r"(?:ld|st)\.global[.\w]*|global_(?:load|store)_\w+"


@triton.jit
def _scale_rows_fixed(
    X, S, Y, n_cols, stride_xr, stride_xc, stride_yr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    col_blocks = tl.cdiv(n_cols, BLOCK)
    row = pid // col_blocks
    cols = (pid % col_blocks) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < n_cols
    x = tl.load(X + row * stride_xr + cols * stride_xc, mask=valid, other=0.0)
    scale = tl.load(S + row)
    tl.store(Y + row * stride_yr + cols, x * scale, mask=valid)


def inspect(target, unit_stride, divisible_width):
    signature = {
        "X": "*fp32", "S": "*fp32", "Y": "*fp32", "n_cols": "i32",
        "stride_xr": "i32", "stride_xc": "i32", "stride_yr": "i32",
        "BLOCK": "constexpr",
    }
    constants = {"BLOCK": 1024}
    if unit_stride:  # the JIT does this itself when stride_xc == 1
        signature["stride_xc"] = "constexpr"
        constants["stride_xc"] = 1
    hinted = (0, 1, 2, 4, 6) + ((3,) if divisible_width else ())
    source = ASTSource(
        _scale_rows_fixed, signature, constants, {(i,): DIV16 for i in hinted}
    )
    kernel = triton.compile(source, target=target, options={"num_warps": 4})
    machine = kernel.asm["ptx" if target.backend == "cuda" else "amdgcn"]
    per_thread = re.search(r"sizePerThread = \[(\d+)\]", kernel.asm["ttgir"])
    return {
        "stages": sorted(kernel.asm),
        "shared": kernel.metadata.shared,
        "per_thread": int(per_thread.group(1)),
        "memory_ops": sorted(set(re.findall(MEMORY_OP, machine))),
    }


if __name__ == "__main__":
    if INTERPRET:
        print("Skipping: TRITON_INTERPRET=1 bypasses the compiler being inspected.")
        raise SystemExit(0)
    cases = (
        ("strided input", False, True),
        ("unit stride, width % 16 != 0", True, False),
        ("unit stride, width % 16 == 0", True, True),
    )
    for target in (GPUTarget("cuda", 90, 32), GPUTarget("hip", "gfx942", 64)):
        for label, unit_stride, divisible in cases:
            info = inspect(target, unit_stride, divisible)
            if label == cases[0][0]:
                print(f"{target.backend} {target.arch}: stages {info['stages']}, "
                      f"shared memory {info['shared']} bytes")
            print(f"  {label:30} sizePerThread={info['per_thread']} "
                  f"{' '.join(info['memory_ops'])}")
            wide_load = any(
                op.startswith("ld.global.v4") or op == "global_load_dwordx4"
                for op in info["memory_ops"]
            )
            assert wide_load == (unit_stride and divisible)
    print("Codegen inspection finished without a GPU.")
```

The divisibility hints imitate the JIT, which marks 16-byte-aligned pointers and integer arguments divisible by 16, and turns an integer argument equal to 1 into a constant. On a CPU-only machine with Triton 3.9.0, the script printed:

```text
cuda 90: stages ['cubin', 'llir', 'ptx', 'source', 'ttgir', 'ttir'], shared memory 0 bytes
  strided input                  sizePerThread=4 ld.global.b32 st.global.v4.b32
  unit stride, width % 16 != 0   sizePerThread=4 ld.global.b32 st.global.b32
  unit stride, width % 16 == 0   sizePerThread=4 ld.global.b32 ld.global.v4.b32 st.global.v4.b32
hip gfx942: stages ['amdgcn', 'hsaco', 'llir', 'source', 'ttgir', 'ttir'], shared memory 0 bytes
  strided input                  sizePerThread=4 global_load_dword global_store_dwordx4
  unit stride, width % 16 != 0   sizePerThread=4 global_load_dword global_store_dword
  unit stride, width % 16 == 0   sizePerThread=4 global_load_dwordx4 global_store_dwordx4
```

The TTGIR layout gives each thread four contiguous elements in every case, but the *instructions* differ. The 128-bit `ld.global.v4.b32` and `global_load_dwordx4` appear only when the stride is known to be 1 *and* the width a multiple of 16. With an unknown stride, adjacent lanes need not be adjacent in memory; with a width like 37, the compiler cannot prove that each group of four lanes is all valid or all masked, so it issues scalar, individually predicated accesses. (The lone `ld.global.b32` in the vectorized case is the `scale` load.) The same source therefore produces different machine code for 4,096 and 4,093 columns, a concrete mechanism behind [chapter 16's advice](./16_triton_memory_and_reductions.md#resource-trade-offs-you-can-predict) to benchmark boundary-adjacent widths.

### What to look for

| Question | Where to look | Signals |
| --- | --- | --- |
| Are global accesses vectorized? | PTX / AMDGCN | `ld.global.v4`, `st.global.v4`; `global_load_dwordx4` |
| Which layout does a tile use? | TTGIR | `#ttg.blocked<{sizePerThread, threadsPerWarp, warpsPerCTA, order}>` |
| Is data staged through shared memory? | TTGIR, PTX | `ttg.local_alloc`, `ttg.convert_layout`; `cp.async` for pipelined loads |
| Do matrix instructions appear? | TTGIR, PTX / AMDGCN | `#ttg.nvidia_mma` or `#ttg.amd_mfma` layouts; `mma.sync` (sm_80), `wgmma.mma_async` (sm_90), `v_mfma_*` (gfx942) |
| Did registers spill? | ptxas log, SASS, `n_spills`, Nsight Compute | `TRITON_DUMP_PTXAS_LOG=1` prints "bytes spill stores/loads"; `LDL` / `STL` in `asm["sass"]`; nonzero `n_spills`; local-memory traffic |

The matrix-instruction row was checked the same way: cross-compiling a 128x128x64 FP16 `tl.dot` loop with `num_stages=3` produced `mma.sync` for `sm_80`, `wgmma.mma_async` and 98,304 bytes of shared memory for `sm_90`, and `v_mfma_f32_32x32x8_f16` for `gfx942`.

Do not look for spills in PTX. PTX uses virtual registers; `ptxas` allocates physical registers afterwards and inserts the spill code itself. Cross-compiling a 128x128x32, two-stage version of that loop for `sm_80` with the `maxnreg=64` option, `ptxas` reported 2,872 bytes of spill stores and the SASS held 1,109 `LDL`/`STL` instructions, while the PTX contained no `ld.local` or `st.local` at all. Triton always runs `ptxas -v`; `TRITON_DUMP_PTXAS_LOG=1` prints that report. On a GPU, Nsight Compute's local-memory traffic in `MemoryWorkloadAnalysis` shows what the spills cost.

Read such signals against a hypothesis. If a [chapter 18](./18_triton_matmul_and_tuning.md) matmul is far from its roofline, missing `wgmma` on a Hopper GPU or spills that appeared when you raised `BM` are leads; an extra `ttg.convert_layout` in a [chapter 17](./17_triton_fusion_and_normalization.md) fused kernel can explain unexpected shared-memory traffic.

### Dump and cache controls

These environment variables exist in Triton 3.9 (see `knobs.py` and the repository README):

| Variable | Effect |
| --- | --- |
| `TRITON_CACHE_DIR` | Location of compiled kernels (default `~/.triton/cache`; `TRITON_HOME` moves the whole `.triton` directory) |
| `TRITON_ALWAYS_COMPILE=1` | Recompile even on a cache hit, so dumps and compile-time prints appear again |
| `TRITON_KERNEL_DUMP=1`, `TRITON_DUMP_DIR` | Write every stage's IR and the final PTX/AMDGCN (plus SASS on NVIDIA) to a dump directory |
| `MLIR_ENABLE_DUMP=1` or `=kernelName` | Dump the IR before every MLIR pass; `MLIR_DUMP_PATH` redirects it from stderr |
| `LLVM_IR_ENABLE_DUMP=1` | Dump LLVM IR before every LLVM pass |
| `TRITON_KERNEL_OVERRIDE=1`, `TRITON_OVERRIDE_DIR` | Replace a stage with a hand-edited file, for experiments |
| `TRITON_STORE_BINARY_ONLY=1` | Cache only binaries and metadata, so text IR is no longer available from `asm` |
| `TRITON_PRINT_AUTOTUNING=1` | Print the chosen autotuning configuration and tuning time |
| `TRITON_DUMP_PTXAS_LOG=1` | Print `ptxas`'s verbose report: registers, stack frame, spill stores and loads (NVIDIA) |
| `TRITON_DEBUG=1`, `TRITON_INTERPRET=1`, `TRITON_FRONT_END_DEBUGGING=1` | Debug mode, interpreter, unwrapped frontend errors (described above) |

A cache hit skips compilation, which is the usual reason a dump "does nothing": combine dump variables with `TRITON_ALWAYS_COMPILE=1`, or point `TRITON_CACHE_DIR` at an empty directory.

## Profiling: from timers to hardware counters

Time a correct kernel before requesting hardware counters (measurements such as bytes moved or instructions executed). Suppose two versions each take 12 μs on the device, but one call takes 50 μs from Python and the other 20 μs. **Predict:** Do the kernel times support a claim that the second version moves data faster? **Check:** No. Inspect the host/device timeline for launches, waits, or surrounding work; ask for bandwidth counters only if the kernel's own time still needs explaining.

### Timing with `triton.testing`

`triton.testing.do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean")` is the workhorse, and its semantics matter:

- `warmup` and `rep` are *time budgets in milliseconds*. It runs `fn` once, estimates its duration from five calls, and derives iteration counts.
- Before every timed call it overwrites a buffer to evict the L2 cache and records a separate pair of device events, so it reports cold-L2 time, which can be pessimistic for inputs that stay cache-resident in a model.
- It returns milliseconds: `return_mode` is `"mean"`, `"median"`, `"min"`, `"max"`, or `"all"`, and `quantiles` such as `[0.2, 0.5, 0.8]` overrides it.

For tiny kernels, the host may not launch work fast enough, and launch overhead leaks into event timings. `do_bench_cudagraph(fn, rep=20, ...)` replays many calls captured in a `torch.cuda.CUDAGraph`, removing most host overhead; it does not flush the cache, and `fn` must be capturable ([chapter 11](./11_transfers_streams_and_graphs.md)). Triton 3.9 also has `do_bench_proton`, which times only the kernels `fn` launches.

`triton.testing.perf_report` turns a benchmark function into a sweep: the decorated function receives one value per `x_names` entry plus the `line_arg`, and returns a number or a `(value, min, max)` triple. It needs pandas and matplotlib. This integration fragment, appended to `debug_row_scale.py`, checks correctness first, compares the Triton wrapper with the equivalent PyTorch expression, and skips itself under the interpreter.

```python
import triton.testing


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["cols"], x_vals=[4093, 4096, 8192],
        line_arg="provider", line_vals=["triton", "torch"],
        line_names=["Triton", "PyTorch"], ylabel="nominal GB/s",
        plot_name="scale-rows", args={"rows": 4096},
    )
)
def bench_scale_rows(rows, cols, provider):
    x = torch.randn((rows, cols), device=DEVICE)
    scale = torch.randn(rows, device=DEVICE)
    out = torch.empty_like(x)
    torch.testing.assert_close(scale_rows(x, scale, out, block=1024), x * scale[:, None])
    if provider == "triton":
        fn = lambda: scale_rows(x, scale, out, block=1024)
    else:
        fn = lambda: torch.mul(x, scale[:, None], out=out)
    p20, p50, p80 = triton.testing.do_bench(fn, quantiles=[0.2, 0.5, 0.8])
    gbps = lambda ms: (2 * rows * cols + rows) * 4 / (ms * 1e-3) / 1e9
    return gbps(p50), gbps(p80), gbps(p20)


if INTERPRET:
    print("Skipping timing: interpreter timings say nothing about GPU speed.")
else:
    bench_scale_rows.run(print_data=True)
```

The Triton timing includes the wrapper's validation, which callers pay. "Nominal GB/s" counts the bytes the operation must move; it is not a counter reading. Width 4,093 sits next to 4,096 deliberately: the previous section predicts scalar loads there.

### Proton: Triton's own profiler

Proton (`import triton.profiler as proton`) records kernel times and user-defined scopes with low overhead, through CUPTI on NVIDIA and ROCm's profiling libraries on AMD. In this GPU-only integration fragment, scope metrics accumulate alongside time, so the viewer can derive bandwidth.

```python
import triton.profiler as proton

session = proton.start("scale_rows", context="shadow")
for cols in (4093, 4096):
    x = torch.randn((4096, cols), device=DEVICE)
    scale = torch.randn(4096, device=DEVICE)
    out = torch.empty_like(x)
    scale_rows(x, scale, out, block=1024)  # compile outside the measured scopes
    for _ in range(20):
        with proton.scope(f"cols={cols}", {"bytes": (2 * 4096 * cols + 4096) * 4}):
            scale_rows(x, scale, out, block=1024)
proton.finalize(session)
```

`proton-viewer -m time/ms,gbyte/s scale_rows.hatchet` then prints time and bandwidth per scope (install `llnl-hatchet`, not the unrelated `hatchet`). `proton -n name script.py` profiles an unmodified script, `data="trace"` writes a Chrome trace, and `@triton.jit(launch_metadata=fn)` with `proton.start(..., hook="triton")` attaches `bytes` and `flops` to every launch of a kernel.

### Nsight Systems, Nsight Compute, and rocprofv3

Hardware profilers need a representative workload, not the tiny correctness shapes in `debug_row_scale.py`. This integration script, saved next to `debug_row_scale.py`, fixes one realistic shape and configuration, checks the result, warms up, and wraps exactly one measured launch in an NVTX range. It exits with an explanation under the interpreter or without a GPU.

```python
import torch

from debug_row_scale import DEVICE, INTERPRET, scale_rows

ROWS, COLS, BLOCK, WARMUP = 8192, 8192, 1024, 5


if __name__ == "__main__":
    if INTERPRET or not torch.cuda.is_available():
        print("Skipping: profiling needs a GPU; interpreter timings are meaningless.")
        raise SystemExit(0)
    x = torch.randn((ROWS, COLS), device=DEVICE)
    scale = torch.randn(ROWS, device=DEVICE)
    out = torch.empty_like(x)
    scale_rows(x, scale, out, block=BLOCK)  # compile, then check once
    torch.testing.assert_close(out, x * scale[:, None])
    for _ in range(WARMUP):
        scale_rows(x, scale, out, block=BLOCK)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("scale_rows_measured"):
        scale_rows(x, scale, out, block=BLOCK)
    torch.cuda.synchronize()
    print(f"Profiled one {ROWS}x{COLS} launch with BLOCK={BLOCK}.")
```

For "where does the time go?", use a timeline. `torch.cuda.nvtx.range` marks regions in it:

```bash
nsys profile -t cuda,nvtx -o scale_rows python profile_scale_rows.py
nsys stats --report cuda_gpu_kern_sum scale_rows.nsys-rep
```

The timeline exposes gaps, synchronizations, and copies, the problems of chapters [4](./04_profiling_and_diagnosis.md) and [11](./11_transfers_streams_and_graphs.md). In a larger application, `--capture-range=cudaProfilerApi` with `torch.cuda.profiler.start()` and `stop()` limits capture to a steady-state window.

For "why is *this kernel* slow?", use Nsight Compute on the measured launch only:

```bash
ncu --nvtx --nvtx-include "scale_rows_measured/" \
    --kernel-name-base function -k regex:_scale_rows_fixed -c 1 \
    --set full -o scale_rows_ncu python profile_scale_rows.py
ncu --import scale_rows_ncu.ncu-rep
```

`--nvtx --nvtx-include "scale_rows_measured/"` keeps only kernels launched inside that push/pop range, which excludes compilation, the correctness check, and warm-up by construction rather than by counting launches. `-k regex:` additionally filters by kernel name (a Triton kernel is named after its Python function), and `-c 1` stops after one profiled launch. `--set full` collects every section; the most useful for Triton work are:

- `SpeedOfLight`: memory and compute throughput as percentages of peak; for a memory-bound kernel, DRAM is the headline.
- `MemoryWorkloadAnalysis`: traffic per memory level; sectors per request reveal uncoalesced or overfetched accesses.
- `Occupancy` and `LaunchStats`: theoretical versus achieved occupancy, registers per thread (`launch__registers_per_thread`), shared memory per block.
- `WarpStateStats`: stall reasons; "long scoreboard" stalls wait on L1TEX operations such as global loads.
- `SpeedOfLight_RooflineChart`: the kernel plotted against the device roofline.

Nsight Compute replays kernels and, by default, flushes caches before each replay pass and locks GPU clocks (to boost values in current releases); `--cache-control` and `--clock-control` change this. Its durations will not match `do_bench`, so use it for *ratios and causes*, not headline timings. `ncu --query-metrics` lists metric names for your GPU. On AMD GPUs, `rocprofv3 --kernel-trace -S -- python profile_scale_rows.py` traces kernel dispatches and prints a summary, and `--pmc` collects hardware counters.

### Connect measurements to the roofline

[Chapter 2's roofline](./02_hardware_and_cost_models.md#arithmetic-intensity-and-the-roofline) says which counter to read first. The row scale does one multiply per eight bytes moved, about 0.125 FLOP/byte: memory-bound on any current GPU. The question is what fraction of peak DRAM bandwidth it reaches; compute throughput is irrelevant. The numbers below are **hypothetical**.

<!-- book-test: stdlib -->
```python
rows, cols, element_bytes = 8192, 8192, 4
flops = rows * cols
traffic = (2 * rows * cols + rows) * element_bytes
intensity = flops / traffic
median_ms = 0.40  # hypothetical do_bench median
peak_bytes_per_s = 2.0e12  # hypothetical DRAM bandwidth
achieved = traffic / (median_ms * 1e-3)
assert abs(intensity - 0.125) < 1e-3
print(f"intensity {intensity:.3f} FLOP/byte")
print(f"nominal {achieved / 1e9:.0f} GB/s = {achieved / peak_bytes_per_s:.0%} of peak")
```

At 67% of a hypothetical peak, let the counters choose the next question. DRAM throughput well *above* the nominal figure means extra bytes: overfetch from a strided view, or re-reads. Low DRAM throughput with memory-dominated stalls and low achieved occupancy suggests more loads in flight (larger `BLOCK`, more programs). A grid smaller than the number of multiprocessors simply lacks parallel work ([chapter 2](./02_hardware_and_cost_models.md#coalescing-parallelism-and-occupancy)). For a compute-bound matmul, read compute and tensor-core throughput and spills instead.

## Reading Inductor-generated Triton

`torch.compile` is both the baseline a custom kernel must beat and a free source of examples: on CUDA and ROCm devices, Inductor writes Triton for most pointwise and reduction work. [Chapter 8](./08_torch_compile.md#87-ask-logs-a-specific-question) introduced the logs; here is how to read their output. Three views, in increasing scope:

- `TORCH_LOGS="output_code"` prints each generated module and the path it was written to; `TORCH_LOGS="kernel_code"` prints per-kernel code.
- `TORCH_COMPILE_DEBUG=1` writes `torch_compile_debug/run_<timestamp>-pid_<pid>/` in the current directory, with a `torchinductor/model__<n>_inference_<n>.<n>/` folder per graph (`forward`/`backward` when training) holding `fx_graph_readable.py`, `fx_graph_runnable.py`, `ir_pre_fusion.txt`, `ir_post_fusion.txt`, and `output_code.py`.
- `TORCH_TRACE=<dir> python train.py`, then `pip install tlparse` and `tlparse <dir>`, produces a browsable report of compiled frames, graph breaks, recompilations, and artifacts. The trace contains your model code; treat it as sensitive.

For CPU tensors, Inductor generates C++ (vectorized with ATen's `at::vec`, and parallelized with OpenMP for large loops), not Triton. This standalone script therefore shows only the CPU side of the story.

```python
import torch


def scale_rows_reference(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.relu(x * scale[:, None])


def row_mean_reference(x: torch.Tensor) -> torch.Tensor:
    return (x * 2.0).mean(dim=1)


if __name__ == "__main__":
    torch.manual_seed(19)
    x = torch.randn((64, 37))
    scale = torch.randn(64)
    for fn, args in ((scale_rows_reference, (x, scale)), (row_mean_reference, (x,))):
        compiled = torch.compile(fn)
        torch.testing.assert_close(compiled(*args), fn(*args))
    print(f"Compiled and checked on device type {x.device.type}.")
```

Run as `TORCH_LOGS="output_code" python inductor_cpu_peek.py` with PyTorch 2.15 on a CPU, the log showed `cpp_fused_mul_relu_unsqueeze_0` and `cpp_fused_mean_mul_0`: C++ functions whose main loop processes whole SIMD vectors and whose `C10_UNLIKELY` branch handles the leftover column (with the 4-wide vectors of the ARM test machine), the CPU analog of a mask. Each module ends in a `call` entry point, a `benchmark_compiled_module` function, and a `__main__` block, so `python output_code.py` times the compiled graph by itself. This teaches C++ code generation, not Triton.

On a GPU, the same logs show Triton, with these PyTorch 2.15 conventions (naming is version-dependent):

- Kernel names start with `triton_poi_` (pointwise), `triton_red_` (looped reduction), or `triton_per_` (persistent reduction: the whole reduced dimension fits in one block), then `fused_` and the fused operator names. Decorators `@triton_heuristics.pointwise`, `.reduction`, and `.persistent_reduction` mark the category; templates and foreach kernels also exist.
- Arguments are `in_ptr0`, `out_ptr0`, `in_out_ptr0` (updated in place), sizes `xnumel` and `r0_numel`, and block sizes `XBLOCK` and `R0_BLOCK`. Older releases used `rnumel` and `RBLOCK`.
- The body is [chapter 15's ownership pattern](./15_triton_programming_model.md#prove-ownership-before-writing-a-kernel): `xoffset = tl.program_id(0) * XBLOCK`, `xindex = xoffset + tl.arange(0, XBLOCK)[:]`, `xmask = xindex < xnumel`. Reductions add `r0_index`, `r0_mask`, and, unless persistent, a `for r0_offset in range(0, r0_numel, R0_BLOCK)` loop. When sizes may exceed 32 bits, indices use `.to(tl.int64)`: Inductor avoids the third planted bug for you.

On a GPU machine, `python output_code.py` accepts flags from `torch._inductor.wrapper_benchmark.compiled_module_main`: `-p`/`--profile` for a profiler table grouped by kernel category, `--ncu` (with optional `--ncu-kernel-regex`) for Nsight Compute, and `-k`/`--benchmark-kernels` for per-kernel time, registers, spills, shared memory, and GB/s. The last requires `TORCHINDUCTOR_BENCHMARK_KERNEL=1` at compile time.

Use generated kernels in two ways. As a **baseline**: a hand-written kernel must beat `torch.compile` of the reference expression at the same shapes, dtypes, and layouts, not merely eager PyTorch. As **learning material**: they show what Inductor fused, how it chose `XBLOCK`, where it used 64-bit indices, and how it masked tails. To work on a generated bottleneck, copy it into a standalone file and apply this chapter's workflow. If you replace it, [chapter 20](./20_triton_backward_and_custom_ops.md) shows how to register your kernel so `torch.compile` can call it.

## Test matrix and differential testing

Every bug in this chapter survived a reasonable-looking test. Build the matrix adversarially, following [appendix B](../appendices/b_correctness_and_benchmark_recipes.md#2-build-an-adversarial-but-focused-input-matrix) and its [tolerance rule](../appendices/b_correctness_and_benchmark_recipes.md#3-understand-the-tolerance-rule), and add Triton's own axes: sizes at `BLOCK-1`, `BLOCK`, `BLOCK+1` and non-multiples of 16; strided, transposed, and offset views checked with index-encoded values; guard bands and NaN-filled outputs; rejection tests for outputs that overlap themselves or alias an input; grid sizes near the target's launch limits; an offset probe or a `TRITON_DEBUG=1` run for 32-bit overflow; every `num_warps`, `num_stages`, and autotuning configuration you ship; and repeated GPU runs, since the interpreter cannot exhibit races. Keep the interpreter run in CI for logic, run the GPU suite before trusting performance numbers, and apply [appendix B's pre-approval checklist](../appendices/b_correctness_and_benchmark_recipes.md#7-a-pre-approval-checklist) unchanged.

## Exercises

1. A row kernel with `BLOCK=64` passes at widths 64, 128, and 256 but fails at 100: columns 64-99 of every row are wrong, and the output came from `torch.empty`. Name the two most likely causes and one test that distinguishes them.
2. Why did the worked example's buggy kernel produce zero wrong values for the contiguous input, and what would a GPU do with an ordinary contiguous output instead of a guarded one?
3. A colleague adds `tl.device_assert(offsets >= 0, "negative offset")`, runs with `TRITON_INTERPRET=1 TRITON_DEBUG=1`, sees no failure, and concludes that offsets are non-negative. What is wrong, and how would you check properly?
4. A `4096 x 8192` FP32 row scale has a `do_bench` median of 0.25 ms on a hypothetical device with 1.5 TB/s of DRAM bandwidth. Compute the nominal bandwidth and its fraction of peak. Nsight Compute then reports a much higher DRAM throughput percentage; give two explanations.
5. A generated kernel `triton_per_fused__softmax_0` has `r0_numel = 1000`, `R0_BLOCK: tl.constexpr = 1024`, and no `r0_offset` loop. What does that tell you, and how does it relate to chapter 17's softmax?
6. Raising `BM` and `BN` in chapter 18's matmul makes `n_spills` go from 0 to 96 and the kernel slower. What do you inspect, and what do you try first?

### Solutions

1. Either floor division in the grid or loop bound means the partial tile never runs, or it runs with a wrong mask, offset, or `other`. Allocate the output with NaN and rerun at width 100: NaN in columns 64-99 means no program wrote them (coverage); wrong finite values mean the tile ran incorrectly. Then confirm at widths 63, 64, and 65.
2. Every out-of-range lane read and wrote *spare* columns, so each logical output came from the right input and only the guard band changed. With a contiguous output, row `r`'s 11 tail lanes would write `x[r+1, 0:11] * scale[r]` over the start of row `r+1`. Whether the program for row `r`'s last block runs after the one for row `r+1`'s first block is undefined on a GPU, so corruption would be intermittent, and the last row's tail would leave the allocation: an illegal access or silent damage to a neighbor.
3. The 3.9 interpreter runs with debug mode off, so `tl.device_assert` is skipped whatever `TRITON_DEBUG` says; nothing was checked. In the interpreter, print the offsets or assert a scalar such as `tl.min(tl.where(valid, offsets, 0), axis=0) >= 0`. On a GPU, enable debug mode before importing Triton (or pass `debug=True`) and run a shape that could overflow, or use an offset probe like the worked example's.
4. Traffic is `(2 * 4096 * 8192 + 4096) * 4 = 268,451,840` bytes, so the rate is about `1.07e12` B/s, roughly 72% of peak. A higher counter reading means either more bytes than the nominal count (overfetch from a strided or misaligned layout, or re-reads the cache could not absorb), or different measurement conditions: Nsight Compute replays the kernel with flushed caches and locked clocks, so its duration and throughput differ from `do_bench`'s.
5. It is a persistent reduction: each program loads a whole 1,000-element row into one masked 1,024-wide block and reduces without a loop. That is chapter 17's one-row-per-program softmax structure (pad to a power of two, mask with the identity, reduce twice), and a strong baseline for a hand-written version at this width.
6. Check the `ptxas` report (`TRITON_DUMP_PTXAS_LOG=1`) for spill stores and loads, `LDL`/`STL` in the SASS, `n_regs` and `n_spills` from the launch handle, and the accumulator and dot-operand layouts in TTGIR; PTX will not show the spills, because `ptxas` creates them; in Nsight Compute, check `LaunchStats`, `Occupancy`, and local-memory traffic in `MemoryWorkloadAnalysis`. First return to the previous tile shape, then trade tile size against `num_warps` and `num_stages` one change at a time, re-measuring spills and time after each.

## Summary

Debug by experiment: shrink to the smallest failing shape, compare against a high-precision reference, and let the *pattern* of wrong elements choose the hypothesis. Index-encoded inputs and guard bands make invisible bugs readable. The interpreter is excellent for indexing and arithmetic but is sequential, unchecked, and blind to device assertions and performance. Static checks and debug mode enforce contracts, sanitizers catch memory errors that values cannot reveal, compiled artifacts show whether the compiler produced the code your model of performance assumed, and profilers read against the roofline show whether the hardware agrees. Inductor's generated kernels are both the baseline to beat and a free textbook.

## Official reading

- [Triton debugging guide (v3.9.0 source)](https://github.com/triton-lang/triton/blob/v3.9.0/docs/programming-guide/chapter-3/debugging.rst)
- [Triton repository README: tips for hacking and environment variables (v3.9.0)](https://github.com/triton-lang/triton/blob/v3.9.0/README.md)
- [Triton configuration knobs, `knobs.py` (v3.9.0)](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/knobs.py)
- [Triton benchmarking utilities, `testing.py` (v3.9.0)](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/testing.py)
- [Proton profiler documentation (v3.9.0)](https://github.com/triton-lang/triton/tree/v3.9.0/third_party/proton)
- [PyTorch `torch.compile` troubleshooting: tlparse and TORCH_LOGS (v2.15.0 source)](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/user_guide/torch_compiler/torch.compiler_troubleshooting.md)
- [PyTorch `torch._logging` documentation](https://docs.pytorch.org/docs/stable/logging.html)
- [PyTorch CUDA semantics: asynchronous execution and the caching allocator](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
- [NVIDIA Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) and [Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [AMD rocprofv3](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html)
