# Triton GPU Programming: An Intermediate Study Guide

[Book contents](../README.md) | [Triton foundations](../chapters/15_triton_programming_model.md) | [Fusion chapter](../chapters/17_triton_fusion_and_normalization.md)

**Audience:** Comfortable with Python, PyTorch tensors, and basic ML.
**Focus:** The Triton language/compiler for custom GPU kernels, not NVIDIA Triton Inference Server.
**Suggested pace:** Six sessions of 60-90 minutes, plus an optional project.

By the end, you should be able to:

- Explain how programs, tiles, launch grids, and GPU threads relate.
- Write masked memory operations and reason about tensor strides.
- Implement and check vector addition and a stable row-wise softmax.
- Explain when fusion, tiling, and reductions can improve performance.
- Benchmark fairly and identify when a custom kernel is not worth maintaining.

**Execution status:** The environment smoke check, the vector-add and softmax scripts, and the vector-add script with the benchmark function pasted in were executed with `TRITON_INTERPRET=1` on CPU (Linux AArch64 VM, Python 3.14, Triton 3.9.0, CPU-only PyTorch 2.15.0) and passed their numerical checks; the benchmark correctly skipped itself. That validates indexing, masking, reduction arithmetic, and host contracts on the tested shapes. It does **not** validate GPU compilation, target resource limits, concurrent execution, or performance: no example has been compiled or timed on a GPU for this book. Run the same scripts on a supported GPU before relying on them. They are forward-only teaching implementations, not production operators or promised speedups.

## Contents

1. [Learning route](#1-learning-route)
2. [Where Triton fits](#2-where-triton-fits)
3. [Prepare a suitable environment](#3-prepare-a-suitable-environment)
4. [The programming model](#4-the-programming-model)
5. [Lab 1: Vector addition](#5-lab-1-vector-addition)
6. [Pointers, shapes, and reductions](#6-pointers-shapes-and-reductions)
7. [Lab 2: Stable row-wise softmax](#7-lab-2-stable-row-wise-softmax)
8. [How matrix multiplication builds on this](#8-how-matrix-multiplication-builds-on-this)
9. [Performance and a fair benchmark](#9-performance-and-a-fair-benchmark)
10. [Debugging checklist](#10-debugging-checklist)
11. [Exercises and retrieval project](#11-exercises-and-retrieval-project)
12. [Review questions and answers](#12-review-questions-and-answers)
13. [Quick-reference sheet](#13-quick-reference-sheet)
14. [Official references](#14-official-references)

## 1. Learning route

| Session | Study | Finish when you can... |
| --- | --- | --- |
| 1 | Sections 2-4 | Draw which elements each program owns without confusing a tile with a thread. |
| 2 | Section 5 | Rebuild vector addition and explain every mask. |
| 3 | Section 6 and exercises 1-3 | Derive addresses for contiguous and strided inputs. |
| 4 | Section 7 | Explain padding, stable softmax, and reduction axes. |
| 5 | Sections 8-10 | Measure steady-state latency without counting compilation or allocation accidentally. |
| 6 | Sections 11-13 | Complete a reduction exercise and answer the review questions without looking. |

For each lab: predict the indexing, run its checks, explain the result, then change one assumption. Do not start by tuning block sizes.

## 2. Where Triton fits

A **GPU kernel** is a function executed by many GPU workers over parts of a larger computation.

Triton lets you describe that computation using Python syntax and operations on blocks of values. Its compiler maps those operations to the GPU. It is not a way to run arbitrary Python, pandas, or file I/O on the GPU.

| Tool | What you usually express |
| --- | --- |
| PyTorch eager operations | Tensor operations; libraries/runtime choose implementations. |
| Triton | Which tiles each program processes, their addresses, and operations within each tile. |
| CUDA C++ | More explicit thread-level indexing, coordination, and hardware behavior. |
| NVIDIA Triton Inference Server | Model serving, requests, batching, and deployment; a different project. |

### A useful motivation: fusion

Suppose a workload computes a multiply, an addition, and a ReLU in separate kernels:

```text
input -> multiply -> temporary -> add -> temporary -> ReLU -> output
```

A fused kernel can keep intermediate values on-chip instead of writing and reloading full temporary tensors. That can reduce memory traffic and kernel launches.

This is an opportunity, not a guarantee:

- PyTorch compilation may already generate fused Triton kernels for suitable operations.
- Vendor matrix multiplication libraries are highly optimized.
- Larger fused kernels can increase register pressure or spill values to memory.
- A fast isolated kernel might have little effect on total application latency.

**Rule:** Profile a real workload before replacing an existing operator.

## 3. Prepare a suitable environment

### Hardware and software

The official repository's compatibility section currently lists Linux, NVIDIA GPUs with compute capability 8.0+, and AMD GPUs with ROCm 6.2+. Check the exact GPU, driver, Python, and package requirements for the release you install; the `main` branch is rolling documentation. See [R1](#14-official-references).

On macOS, use a remote Linux GPU machine for GPU runs. PyTorch's Apple `mps` device is not a supported GPU target for these examples. An ordinary local container also does not give a Mac a supported NVIDIA/AMD GPU.

**No GPU yet?** Every lab script also runs under Triton's CPU interpreter: set `TRITON_INTERPRET=1` and the scripts create CPU tensors instead of GPU tensors. You still need a Triton installation, and Triton 3.9 publishes Linux wheels only (x86-64 and AArch64), so on a Mac use a Linux VM or container with CPU-only PyTorch and the matching `triton` package. Treat an interpreter pass as a logic check of indexing, masks, and arithmetic; it says nothing about GPU compilation or speed (see [section 10](#10-debugging-checklist) and [chapter 19](../chapters/19_triton_debugging_and_profiling.md)).

1. Create an isolated environment on the GPU machine.
2. Install a GPU-enabled PyTorch build following the [official PyTorch instructions](https://pytorch.org/get-started/locally/) for that machine's CUDA or ROCm stack.
3. Keep the Triton version required by your PyTorch installation. Do not independently upgrade Triton without checking compatibility.
4. If Triton is missing, consult the [official installation instructions](https://triton-lang.org/main/getting-started/installation.html) for a compatible installation.
5. Inspect the resulting environment:

```bash
python -m pip show torch triton
python -m pip check
```

Run this smoke check in that environment:

```python
import os

import torch
import triton

print("PyTorch:", torch.__version__)
print("Triton:", triton.__version__)
if os.environ.get("TRITON_INTERPRET") == "1":
    print("Mode: Triton CPU interpreter (logic checks only; no GPU timing).")
elif torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(torch.cuda.current_device()))
else:
    raise RuntimeError(
        "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 for a CPU logic check."
    )
```

ROCm PyTorch also uses the `torch.cuda` API namespace; its presence does not imply NVIDIA hardware.

Record package versions, GPU model, driver/runtime versions, shapes, and dtypes with your benchmark results. Do not mix measurements from different environments.

## 4. The programming model

### Host code and device code have different jobs

```text
Python host wrapper
  -> validate inputs and allocate output
  -> choose a launch grid and compile-time parameters
  -> JIT compile a specialization, or reuse a cached one
  -> enqueue GPU execution

GPU program instances
  -> identify their tiles
  -> construct addresses
  -> load, compute, and store
```

Launching is normally asynchronous. Returning a PyTorch tensor does not mean GPU execution has finished. Later work on the same stream is ordered, but host-side timing needs an appropriate synchronization/timing method.

### The core vocabulary

| Concept | Meaning |
| --- | --- |
| Kernel | A function decorated with `@triton.jit`. |
| Program instance | One execution of the kernel for a tile; generally maps to a GPU thread block/workgroup. |
| Launch grid | Number of program instances along each grid axis. |
| `tl.program_id(0)` | This program's index along grid axis 0, not its thread index. |
| Tile/block of values | A logical tensor of values handled by a program. |
| `num_warps` | A launch/compiler setting affecting workers within a program, not the number of programs. |
| `tl.constexpr` | A parameter whose value is known at compilation, useful for tile shapes. |

The compiler distributes a logical tile across GPU threads and registers, potentially using shared memory and other resources. A tile with 256 elements does **not** mean you explicitly launched 256 threads or that each thread handles exactly one element.

### Example ownership map

For a vector of length `N = 10` and tile width `BLOCK = 4`:

| Program ID | Logical offsets | Valid lanes |
| --- | --- | --- |
| 0 | 0, 1, 2, 3 | all |
| 1 | 4, 5, 6, 7 | all |
| 2 | 8, 9, 10, 11 | only 8 and 9 |

The grid has `ceil(10 / 4) = 3` programs. The final tile is full-sized logically, but its memory operations must exclude invalid lanes.

Programs can run in any order. Do not assume one program finishes before another, or use ordinary loads/stores as a grid-wide synchronization mechanism.

## 5. Lab 1: Vector addition

We want `out[i] = a[i] + b[i]`.

**Contract:** Two same-shaped, contiguous, one-dimensional FP32 tensors on the same device: a GPU normally, or the CPU when `TRITON_INTERPRET=1`. Empty vectors are valid. Broadcasting, strided inputs, and autograd are deliberately excluded.

Save this standalone example as `vector_add_lab.py`. Run it with `python vector_add_lab.py` on your GPU machine, or with `TRITON_INTERPRET=1 python vector_add_lab.py` for a CPU logic check.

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
def _add_tiles(A, B, Out, n_elements, BLOCK: tl.constexpr):
    start = tl.program_id(0).to(tl.int64) * BLOCK
    indices = start + tl.arange(0, BLOCK)
    valid = indices < n_elements
    a = tl.load(A + indices, mask=valid, other=0.0)
    b = tl.load(B + indices, mask=valid, other=0.0)
    tl.store(Out + indices, a + b, mask=valid)


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("Expected same-shaped 1D tensors.")
    if a.device.type != DEVICE.type or a.device != b.device:
        raise ValueError(f"Inputs must share one {DEVICE.type} device.")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise TypeError("This example supports float32 only.")
    if not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("This example requires contiguous inputs.")
    if a.requires_grad or b.requires_grad:
        raise ValueError("This example is forward-only.")

    out = torch.empty_like(a)
    n = a.numel()
    if n > 0:
        block = 256
        grid = (triton.cdiv(n, block),)
        with _device_guard(a):
            _add_tiles[grid](a, b, out, n, BLOCK=block)
    return out


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
            "for a CPU logic check."
        )
    torch.manual_seed(7)
    for n in (0, 1, 255, 256, 257, 100_003):
        a = torch.randn(n, device=DEVICE, dtype=torch.float32)
        b = torch.randn_like(a)
        actual = vector_add(a, b)
        torch.testing.assert_close(actual, a + b, rtol=1e-6, atol=1e-6)
    mode = "Triton interpreter on CPU" if INTERPRET else "GPU"
    print(f"Vector-add numerical checks passed ({mode}).")
```

### Read the kernel line by line

1. `tl.arange(0, BLOCK)` creates logical lane indices within one tile. For this pattern, choose a power-of-two `BLOCK`.
2. Multiplying the program ID by `BLOCK` gives the tile's starting position. The ID is widened to 64 bits first: `tl.program_id` and `tl.arange` produce 32-bit integers, and `pid * BLOCK` could otherwise overflow for vectors near `2**31` elements.
3. Adding offsets to tensor pointers constructs element addresses; it does not load data yet.
4. `tl.load` reads only lanes selected by `mask`. Other lanes receive `other`.
5. Arithmetic operates on the whole logical tile.
6. The masked store writes only valid output positions.

The host computes the grid with ceiling division, so every input element has an owner. For an empty vector, it returns an empty output without launching a zero-sized grid.

The first lines of the file are the book's interpreter convention. `INTERPRET` selects CPU tensors when `TRITON_INTERPRET=1`; `_device_guard` makes the launch use the input's GPU when there is one and does nothing for CPU tensors. The wrapper checks the device *type* strictly instead of silently moving data. Under the interpreter, `num_warps`-style launch options are accepted and ignored.

`BLOCK` is compile-time because it determines the shape passed to `tl.arange`. `n_elements` is not declared `constexpr`; it supplies the boundary for the mask. JIT specialization can also depend on types and other argument properties (for example, whether `n_elements` equals 1 or is divisible by 16; see [chapter 15](../chapters/15_triton_programming_model.md#specialization-is-a-performance-and-operational-trade-off)), so changing only `constexpr` parameters is not the sole possible cause of compilation.

### Two easy mistakes

- **Masking the store but not the loads:** You can still read past the allocation.
- **Using `tl.where` to guard an unsafe load:** Both value expressions can be evaluated. Put the mask on `tl.load` itself.

The zero fill here makes inactive values defined. It becomes mathematically essential once inactive lanes participate in a reduction.

## 6. Pointers, shapes, and reductions

### Address arithmetic uses strides

For a two-dimensional tensor:

```text
address(row, col) = base + row * stride_0 + col * stride_1
```

Strides and typed-pointer offsets are in **elements**, not bytes. Do not multiply a PyTorch stride by `element_size()` when adding it to a typed Triton pointer.

For a contiguous row-major matrix with `C` columns, the strides are usually `(C, 1)`. A transpose or a slice such as `x[:, ::2]` changes them. Correct shapes alone do not prove an indexing formula is valid.

For a 2D tile, expand a row vector to shape `(BLOCK_M, 1)` and a column vector to `(1, BLOCK_N)`. Broadcasting their address contributions creates a `(BLOCK_M, BLOCK_N)` pointer tensor.

### Reduction axes describe logical tensor dimensions

If a loaded tile has shape `(BLOCK_M, BLOCK_N)`:

- `tl.sum(tile, axis=1)` reduces columns, leaving one result per row.
- `tl.sum(tile, axis=0)` reduces rows, leaving one result per column.
- For a 1D tile, reducing `axis=0` produces one scalar result per program.

These are reductions **within one program's values**, not automatic reductions over the entire launch grid.

### Choose the right value for masked lanes

| Operation | Typical padding value | Reason |
| --- | --- | --- |
| Sum | `0` | Does not change the sum. |
| Product | `1` | Does not change the product. |
| Maximum | Negative infinity | Cannot increase a finite maximum. |
| Minimum | Positive infinity | Cannot decrease a finite minimum. |
| Softmax input | Negative infinity | Its exponential contributes zero. |

A mean also needs the **true number of valid elements** as its denominator, not the padded tile width.

### Numerical precision is part of the design

- Convert FP16 inputs to FP32 before sensitive reductions when appropriate.
- A different reduction order can change floating-point results.
- `tl.exp` is approximate; do not require bitwise agreement with a different implementation.
- Use explicit `rtol` and `atol` when checking numerical results.
- Define behavior for NaNs, infinities, zero denominators, and fully masked rows before supporting them.

## 7. Lab 2: Stable row-wise softmax

For row `r`, compute:

```text
m_r     = max_j x[r, j]
e[r, j] = exp(x[r, j] - m_r)
y[r, j] = e[r, j] / sum_k e[r, k]
```

Subtracting the row maximum avoids overflow from exponentiating large positive finite inputs. It does not fix every possible non-finite-input case.

**Contract:** A 2D FP16 or FP32 tensor on the script's device (GPU, or CPU under `TRITON_INTERPRET=1`), finite inputs, and 1-4,096 columns. Row and column strides are supported. Zero rows are valid; zero columns are rejected. The output is contiguous and has the input dtype. This is forward-only.

The width limit is a deliberate teaching constraint, **not Triton's universal softmax limit**. Wider rows can require a different algorithm or tuning. Attention masks and all-masked rows need a separately specified policy.

Save this standalone example as `row_softmax_lab.py` and run it with `python row_softmax_lab.py` on a GPU, or `TRITON_INTERPRET=1 python row_softmax_lab.py` for a CPU logic check.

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
def _normalize_rows(
    X, Y, stride_row, stride_col, stride_out, n_cols, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK).to(tl.int64)
    valid = cols < n_cols
    values = tl.load(
        X + row * stride_row + cols * stride_col,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    shifted = values - tl.max(values, axis=0)
    numerator = tl.exp(shifted)
    denominator = tl.sum(numerator, axis=0)
    tl.store(Y + row * stride_out + cols, numerator / denominator, mask=valid)


def row_softmax(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError("Expected a 2D tensor.")
    if x.device.type != DEVICE.type:
        raise ValueError(f"Expected a {DEVICE.type} tensor.")
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError("This example supports float16 and float32.")
    if x.requires_grad:
        raise ValueError("This example is forward-only.")
    rows, cols = x.shape
    if not 1 <= cols <= 4096:
        raise ValueError("This teaching implementation requires 1-4096 columns.")

    out = torch.empty((rows, cols), dtype=x.dtype, device=x.device)
    if rows > 0:
        with _device_guard(x):
            _normalize_rows[(rows,)](
                x, out, x.stride(0), x.stride(1), out.stride(0), cols,
                BLOCK=triton.next_power_of_2(cols),
                num_warps=4,
            )
    return out


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
            "for a CPU logic check."
        )
    torch.manual_seed(11)
    for dtype in (torch.float16, torch.float32):
        rtol, atol = (2e-3, 2e-3) if dtype == torch.float16 else (1e-4, 1e-6)
        sum_atol = 2e-3 if dtype == torch.float16 else 1e-5
        for rows, cols in ((0, 33), (1, 1), (7, 33), (11, 1000), (3, 4093)):
            base = torch.randn((rows, 2 * cols), device=DEVICE, dtype=dtype)
            x = base[:, ::2]
            actual = row_softmax(x)
            expected = torch.softmax(x.double(), dim=1).to(dtype)
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            torch.testing.assert_close(
                actual.float().sum(dim=1),
                torch.ones(rows, device=x.device),
                rtol=0.0,
                atol=sum_atol,
            )
            shifted = x + 1000
            torch.testing.assert_close(
                row_softmax(shifted),
                torch.softmax(shifted.double(), dim=1).to(dtype),
                rtol=rtol, atol=atol,
            )
    mode = "Triton interpreter on CPU" if INTERPRET else "GPU"
    print(f"Row-softmax numerical checks passed ({mode}).")
```

### Why the implementation works

- One program owns one row, so no two programs write the same output elements.
- The grid contains exactly `rows` programs, so a separate row mask is unnecessary.
- The row tile is padded to the next power of two, but memory accesses use the true column count.
- Negative-infinity padding does not affect a finite row's maximum and contributes zero after exponentiation.
- Both reductions operate on a 1D row tile, so their axis is `0`, even though the original PyTorch tensor is 2D.
- Passing both input strides supports sliced and transposed layouts. Correctness for strided inputs does not guarantee efficient/coalesced accesses.
- Row and column indices are widened to 64 bits before multiplying by strides, so `row * stride_row` cannot overflow 32-bit arithmetic on very tall or transposed inputs.
- The examples use FP32 intermediate values before storing back to the output dtype. The test reference is computed in FP64 and rounded to the input dtype, so it does not depend on how a particular PyTorch build implements low-precision softmax.

This fuses the maximum, subtraction, exponential, sum, and division. Ideally, each input element is read once and each output element written once. Actual traffic depends on compilation, cache behavior, and spills.

The official softmax tutorial additionally explores persistent programs and resource-based scheduling. Study those after understanding this simpler one-row-per-program version; [chapter 21](../chapters/21_triton_advanced_patterns.md) covers persistent kernels, and [lab 02](./02_triton_reductions_and_layernorm.md) extends this row-reduction pattern to layer normalization.

**Checkpoint:** Why would filling padded lanes with zero be wrong for a row of entirely negative values?

## 8. How matrix multiplication builds on this

For `A` of shape `(M, K)` and `B` of shape `(K, N)`, the result has shape `(M, N)`.

Instead of assigning one scalar dot product to each program, assign a result tile:

```text
One program owns C[row_start : row_start + BM, col_start : col_start + BN].

Initialize an FP32 accumulator with shape (BM, BN).
For successive chunks of the K dimension:
    load an A tile with shape (BM, BK)
    load a B tile with shape (BK, BN)
    accumulate their matrix product
Store the valid part of the C tile.
```

`tl.dot` expresses the tile multiplication; supported shapes, dtypes, precision options, and efficient hardware paths depend on the target.

What is new compared with vector addition?

1. **Reuse:** Values from each input tile contribute to multiple output values.
2. **Multiple masks:** Handle partial tiles along M, N, and K. Padding invalid K contributions with zero preserves the sum.
3. **More strides:** Derive addresses from the actual layout of both matrices.
4. **Resource trade-offs:** Tile sizes affect registers, shared memory, occupancy, and reuse.
5. **Precision choices:** FP32 accumulation does not by itself guarantee full IEEE FP32 input multiplication; inspect `tl.dot` precision settings.
6. **Scheduling/locality:** Ordering tiles can affect cache reuse, without guaranteeing a particular physical execution order.

Start with the [official matrix multiplication tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/03-matrix-multiplication.py), not an assumption that a short teaching kernel will beat `torch.matmul`. In this book, [chapter 18](../chapters/18_triton_matmul_and_tuning.md) builds a complete teaching matmul and [lab 03](./03_triton_matmul_and_benchmarking.md) benchmarks it.

## 9. Performance and a fair benchmark

### Ask what limits the operation

**Arithmetic intensity** is approximately useful floating-point operations divided by bytes moved.

For FP32 vector addition:

- One addition per output.
- Two 4-byte reads and one 4-byte write per output.
- Nominal intensity: `1 / 12` FLOP per byte.

That is usually a bandwidth-oriented workload at sufficiently large sizes. At small sizes, launch overhead can dominate.

A rough roofline bound is:

```text
attainable FLOP/s <= min(peak compute FLOP/s,
                        memory bandwidth bytes/s * arithmetic intensity)
```

This is a reasoning model, not an exact runtime predictor.

### Benchmark without allocating inside the callback

Paste the following integration fragment into `vector_add_lab.py` above its `if __name__ == "__main__":` block, then add `benchmark_vector_add()` as the last line of that block. It uses `INTERPRET`, `DEVICE`, `_device_guard`, and `_add_tiles` from the lab, and compares against PyTorch with a preallocated output on the same GPU. Under the interpreter it prints why it is skipped: interpreter timings measure NumPy on a CPU, not GPU execution.

```python
import triton.testing


def benchmark_vector_add(n: int = 1 << 22, block: int = 256) -> None:
    if INTERPRET:
        print("Benchmark skipped: interpreter timings say nothing about GPU speed.")
        return
    grid = (triton.cdiv(n, block),)
    x = torch.randn(n, device=DEVICE, dtype=torch.float32)
    y = torch.randn_like(x)
    out = torch.empty_like(x)

    def launch_add() -> None:
        _add_tiles[grid](x, y, out, n, BLOCK=block)

    with _device_guard(x):
        launch_add()
        torch.testing.assert_close(out, x + y, rtol=1e-6, atol=1e-6)

        operations = (
            ("triton", launch_add),
            ("torch", lambda: torch.add(x, y, out=out)),
        )
        for _, operation in operations:
            operation()
        torch.cuda.synchronize()

        for label, operation in operations:
            ms = triton.testing.do_bench(operation, return_mode="median")
            nominal_bytes = 3 * n * x.element_size()
            gb_per_second = nominal_bytes / (ms * 1e-3) / 1e9
            print(f"{label}: {ms:.4f} ms, {gb_per_second:.1f} nominal GB/s")
```

`do_bench` returns milliseconds. In Triton 3.9 it calls the function once, estimates its duration, runs warm-up calls for about `warmup=25` ms, then times about `rep=100` ms of calls individually with device events. Before each timed call it zeroes a large scratch buffer to evict the L2 cache, so samples approximate cold-cache per-call latency; `return_mode="median"` summarizes them. Consult the installed version's source or [R6](#14-official-references), because these defaults are part of your measurement method.

The GB/s value is based on nominal useful traffic, **not a hardware-counter measurement of DRAM bandwidth**.

### Fair-comparison checklist

- Confirm numerical correctness before measuring.
- Exclude first-time JIT compilation and autotuning from steady-state measurements; measure cold-start latency separately if it matters.
- Match shape, dtype, device, layout, output allocation policy, and mathematical semantics.
- Keep input generation, host-device copies, and printing outside the timed callback.
- Do not use a plain host timer around an asynchronous launch without synchronization.
- Measure multiple representative shapes and repeat runs; note other GPU users and contention.
- Compare against the actual production path, including compiled PyTorch if used.
- Measure end-to-end application latency as well as operator latency.

### What to tune, and why not blindly

| Knob | Potential benefit | Potential cost |
| --- | --- | --- |
| Tile size | Reuse, fewer programs | More live values, lower occupancy, spills |
| `num_warps` | More workers within a program | More resources/coordination; not always faster |
| `num_stages` where applicable | Overlap loads and compute | Greater resource usage; workload/backend dependent |
| Fusion | Fewer launches and intermediate memory transfers | Larger kernels and longer live ranges |
| Autotuning | Select among measured configurations | Compilation/tuning cost and a bigger test matrix |

When changing a tile width, update the grid calculation consistently. Use representative tuning keys, and remember that autotuning executes candidate kernels repeatedly; kernels that mutate accumulated state need a reset/restore strategy.

For perspective, if an operator is 20% of runtime and becomes twice as fast, total speedup is only `1 / (0.8 + 0.2 / 2)`, approximately **1.11x**.

## 10. Debugging checklist

Work in this order: contract, indexing, masks, reduction mathematics, numerical precision, then performance.

| Symptom | First checks |
| --- | --- |
| Compile error around a tile shape | Are shape parameters compile-time, and is the `tl.arange` extent supported? |
| Wrong results only near the end | Ceiling division and masks on every relevant load/store |
| Contiguous tests pass, slices fail | Missing or incorrect strides |
| NaNs in a reduction | Padding values, input domain, denominator, accumulation dtype |
| Results vary between runs | Overlapping writes, reads before writes, unintended cross-program dependencies |
| Illegal memory access | Pointer arithmetic and masks; test the smallest reproducing shape |
| No speedup | Bottleneck, baseline fusion, compilation in timing, resource usage, allocation overhead |

Useful tools documented in [R5](#14-official-references):

- `tl.static_assert` / `tl.static_print`: Compile-time checks and inspection.
- `tl.device_assert` / `tl.device_print`: Device-side inspection; device assertions require `TRITON_DEBUG=1`.
- `TRITON_INTERPRET=1`: Runs each program instance sequentially on the CPU, simulating Triton operations with NumPy, so you can `print` tensors or use `pdb` inside a kernel. It is not a test of GPU races, compilation, or performance, and has documented limitations (for example, no `bfloat16` arithmetic and no loads through pointers that were themselves loaded).
- NVIDIA Compute Sanitizer: Check memory accesses on supported NVIDIA systems, for example:

```bash
compute-sanitizer --tool memcheck python vector_add_lab.py
```

Both lab scripts follow the book's interpreter convention, so the CPU check is one command:

```bash
TRITON_INTERPRET=1 python vector_add_lab.py
TRITON_INTERPRET=1 python row_softmax_lab.py
```

A pass establishes that ownership, index arithmetic, masks, padding identities, and reduction numerics agree with the PyTorch reference on the tested shapes. It does not establish that the kernel compiles for your GPU, fits its register/shared-memory limits, is free of races under true concurrency, or is fast. An unmasked out-of-bounds access is also not reliably reported, so keep Compute Sanitizer in the GPU workflow. [Chapter 19](../chapters/19_triton_debugging_and_profiling.md) covers the interpreter, compiler artifacts, and profilers in depth.

For your test matrix, include empty inputs where supported, one element, exact tile boundaries, one-past-boundary sizes, irregular widths, supported dtypes, and documented layouts. Test rejected inputs too; do not silently make them contiguous or move them to another device unless that is part of the API contract.

## 11. Exercises and retrieval project

Exercises 1-4 and the project's correctness checks can be validated under `TRITON_INTERPRET=1` if you copy the lab's interpreter convention. Exercise 5 and any benchmark need a GPU. [Lab 02](./02_triton_reductions_and_layernorm.md) continues with reductions and layer normalization.

### Exercise 1: Trace the tail

For `N = 1,031` and `BLOCK = 256`, determine:

1. Number of programs.
2. Final program ID and its first logical offset.
3. Number of valid lanes in the final program.

**Acceptance:** Every index in `[0, 1031)` has exactly one owner; no invalid lane loads or stores.

<details markdown="1">
<summary>Answer</summary>

Five programs; final program ID 4; first offset 1,024; seven valid lanes, covering offsets 1,024 through 1,030.

</details>

### Exercise 2: Fuse an affine transform and ReLU

Starting from vector addition, implement `out = max(alpha * x + bias, 0)`, where `bias` is a same-shaped vector and `alpha` is a scalar.

**Acceptance:** Compare against `torch.relu(alpha * x + bias)` for lengths `0, 1, 255, 256, 257, 100003`, positive and negative `alpha`, and mixed-sign inputs. State your FP32 tolerances. Preserve the original layout/device/forward-only contract.

**Hint:** Load both vectors once, compute the expression, and use `tl.maximum` before the masked store. Floating-point fusion can change rounding, so do not insist on bitwise equality.

### Exercise 3: Support strided vectors explicitly

Extend vector addition by passing a separate element stride for each input.

**Acceptance:** Handle same-length views such as `a_base[::2]` and `b_base[1::2]`, return a contiguous result, and still reject unsupported shapes, dtypes, devices, and autograd inputs. Compare against PyTorch for irregular lengths.

**Hint:** The logical index still selects the output position. Each input address additionally multiplies that index by its own stride.

### Exercise 4: Row means

Write one program per row to compute an FP32 row mean for a 2D FP32 tensor with 1-4,096 columns.

**Acceptance:** Match `x.mean(dim=1)` within `rtol=1e-4, atol=1e-5` on zeros, mixed-sign values, widths `1, 33, 257, 1000`, and sliced inputs. Support zero rows and reject zero columns.

**Hint:** Load invalid lanes as zero and divide by the real column count, not the padded width.

### Exercise 5: Run a controlled tuning experiment

Try `num_warps` values `2, 4, 8` for the softmax kernel on representative matrices with widths `33, 257, 1000, 4093`.

**Acceptance:** For every supported configuration, run numerical checks first, then record median latency, shape, dtype, GPU, and package versions. Report configuration failures explicitly. There is no required speedup: explaining a lack of improvement is a valid result.

### Optional project: Paired row-wise cosine similarity

The [retrieval case study](../chapters/26_retrieval_case_study.md) provides a relevant use case for studying embedding computations. The following is a standalone exercise, **not a claim that profiling has identified a bottleneck in a repository workload**.

For two finite FP32 matrices `a` and `b` of shape `(R, D)`, compute one cosine score for each corresponding row:

```text
dot_r = sum_d a[r, d] * b[r, d]
na_r  = sqrt(sum_d a[r, d]^2)
nb_r  = sqrt(sum_d b[r, d]^2)
out_r = dot_r / (max(na_r, eps) * max(nb_r, eps))
```

Use `eps = 1e-8`, and match `torch.nn.functional.cosine_similarity(a, b, dim=1, eps=1e-8)`. Clamp the two norms separately; clamping their product is a different definition.

Suggested implementation plan:

1. Limit the first version to contiguous inputs, 1-4,096 columns, no autograd, and ordinary finite embedding magnitudes.
2. Assign one program to each row.
3. Load both row tiles with zero padding.
4. Reduce their elementwise product and their squared magnitudes in FP32.
5. Normalize using the specified epsilon semantics and store one output per row.

**Acceptance checks:**

- Output shape `(R,)`, dtype FP32, on the input device.
- Match the reference with `rtol=1e-4, atol=1e-5`.
- Include `R = 0, 1, 17` and `D = 1, 33, 257, 1000`.
- Include identical, opposite, orthogonal where possible, and zero vectors.
- Validate the input contract rather than silently copying or changing layouts.
- Benchmark against the relevant PyTorch path and profile before considering notebook integration.

This teaches fusion of loads and reductions. It does not replace model execution, candidate generation, CPU preprocessing, or data loading.

## 12. Review questions and answers

Try answering before expanding the solutions.

<details markdown="1">
<summary>1. Is a Triton program one GPU thread?</summary>

No. A program operates on a tile that the compiler distributes across a block/workgroup of GPU workers. Logical element count and thread count are different concepts.

</details>

<details markdown="1">
<summary>2. How do the launch grid, BLOCK, and num_warps differ?</summary>

The grid chooses how many programs execute. `BLOCK` in these examples chooses the number of logical elements per program. `num_warps` affects workers/resources inside each program.

</details>

<details markdown="1">
<summary>3. Why are the loads and store all masked in vector addition?</summary>

The final tile may extend beyond the allocation. Masking the store alone does not prevent invalid reads.

</details>

<details markdown="1">
<summary>4. Why use tl.constexpr for BLOCK?</summary>

The compiler needs its value to form the logical tile shape used by `tl.arange`. Different values can produce different compiled specializations.

</details>

<details markdown="1">
<summary>5. Why does softmax pad with negative infinity instead of zero?</summary>

Zero can incorrectly change the maximum for a negative-valued row, and its exponential adds a nonzero contribution to the denominator. Negative infinity does neither for finite rows.

</details>

<details markdown="1">
<summary>6. Why does the softmax kernel reduce axis 0 instead of axis 1?</summary>

Each program loaded one row as a one-dimensional tile. Reduction axes refer to that tile, not the dimensions of the original host tensor.

</details>

<details markdown="1">
<summary>7. What changes when an input is transposed or sliced?</summary>

Its shape and/or strides can change. Addresses must use the actual strides unless the wrapper explicitly rejects that layout.

</details>

<details markdown="1">
<summary>8. Does a masked load synchronize programs?</summary>

No. It controls which memory accesses occur for that instruction. It does not coordinate program execution.

</details>

<details markdown="1">
<summary>9. Why can a larger tile or more warps be slower?</summary>

It can consume more registers/shared memory, reduce resident programs, add overhead, or cause spills. The useful trade-off depends on the workload and target.

</details>

<details markdown="1">
<summary>10. Why is the first call not a steady-state benchmark?</summary>

It can include compilation, module loading, initialization, and autotuning. Measure cold-start costs separately when relevant.

</details>

<details markdown="1">
<summary>11. Will a custom Triton function automatically work with autograd?</summary>

Not these wrappers. A training operator needs a correct backward implementation and suitable PyTorch integration. These examples explicitly reject tensors requiring gradients.

</details>

<details markdown="1">
<summary>12. Does passing the interpreter prove the GPU kernel is correct and fast?</summary>

No. It can help inspect indexing and arithmetic, but it does not validate GPU code generation, concurrent execution, hardware-specific behavior, or performance.

</details>

## 13. Quick-reference sheet

| Need | Common tool or pattern |
| --- | --- |
| Define a kernel | `@triton.jit` |
| Launch it | `kernel[grid](...)` |
| Ceiling division on host | `triton.cdiv(n, block)` |
| Identify a tile | `tl.program_id(axis)` |
| Construct lane offsets | `tl.arange(0, BLOCK)` |
| Compile-time parameter | `BLOCK: tl.constexpr` |
| Masked read | `tl.load(ptrs, mask=valid, other=neutral)` |
| Masked write | `tl.store(ptrs, values, mask=valid)` |
| Convert intermediate precision | `values.to(tl.float32)` |
| Reduce within a program | `tl.sum`, `tl.max`, `tl.min` |
| Elementwise selection/clamp | `tl.where`, `tl.maximum`, `tl.minimum` |
| Matrix tile multiplication | `tl.dot`, with supported shapes/dtypes/precision |
| Round width up to a power of two | `triton.next_power_of_2(width)` |
| Numerical reference check | `torch.testing.assert_close` |
| Repeated GPU timing | `triton.testing.do_bench` |

Before calling a kernel done, explain its **input contract, ownership map, address formula, masks, reduction identities, precision, and benchmark method**.

## 14. Official references

Read these in order. The examples above are teaching implementations organized around the documented concepts, not copies of the complete tutorial implementations.

| Reference | Resource | Use it for |
| --- | --- | --- |
| R1 | [Triton repository and compatibility](https://github.com/triton-lang/triton#compatibility) | Installation context, supported platforms/hardware |
| R2 | [Official vector addition tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/01-vector-add.py) | Programs, masks, launch grids, baseline testing |
| R3 | [Official fused softmax tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/02-fused-softmax.py) | Fusion, reductions, resource-aware scheduling |
| R4 | [Official matrix multiplication tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/03-matrix-multiplication.py) | Tiling, pointer broadcasting, reuse, autotuning |
| R5 | [Official debugging guide source](https://github.com/triton-lang/triton/blob/main/docs/programming-guide/chapter-3/debugging.rst) | Assertions, interpreter limitations, sanitizers |
| R6 | [Official benchmarking utilities source](https://github.com/triton-lang/triton/blob/main/python/triton/testing.py) | Timing units, statistics, benchmark behavior |

Sources checked on 2026-12-01 against the official repository's `main` branch and the `release/3.9.x` source for interpreter, `do_bench`, and specialization details. APIs and compatibility can change; consult the documentation/source matching your installed release.
