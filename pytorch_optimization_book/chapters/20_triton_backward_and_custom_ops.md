---
title: "20 - Backward Kernels, Autograd, and Custom Operators"
tags: [triton, autograd, custom-operators, torch-library, layer-norm, amp]
---

# 20. Backward kernels, autograd, and custom operators

[Contents](../README.md) | [Previous](./19_triton_debugging_and_profiling.md) | [Next](./21_triton_advanced_patterns.md)

[Chapter 17](./17_triton_fusion_and_normalization.md#what-training-would-additionally-require) ended with a forward-only layer-normalization kernel. Its wrapper rejected any tensor that required gradients and listed the unfinished training work: a backward formula, a reduction across rows for the affine gradients, saved state, autograd and compiler integration, stream and aliasing semantics, and tests. This chapter does that work and turns the kernel into a training operator.

Start with what the rest of the model is asking for. The forward answers “what is the output?” The backward receives one loss sensitivity per output and answers “what is the loss sensitivity of each input?” For `y = 3x`, an incoming gradient of `2` gives an input gradient of `6`. With many outputs, each input receives the sum of all the paths from those outputs. This multiplication of the incoming gradient vector by the matrix of local derivatives (the **Jacobian**) is the **vector-Jacobian product**. We calculate the product directly, not the whole matrix.

Keep three questions separate as you work through layer normalization: What are the gradients? Which Triton program writes each of them? What must PyTorch know to differentiate and compile the call? Solving them in that order gives you a reference for each layer before you add the next.

APIs were checked against PyTorch 2.15 and Triton 3.9.0, the versions installed in this book's validation environment, and against the official documentation. Several of the APIs are recent:

| API | Available since | Notes |
| --- | --- | --- |
| `torch.autograd.Function` with a separate `setup_context` | PyTorch 2.0 | Needed for `torch.func` transforms |
| User-defined Triton kernels called inside `torch.compile` | PyTorch 2.3 | According to the official recipe |
| `torch.library.custom_op`, `register_fake`, `register_autograd`, `opcheck` | PyTorch 2.4 | `register_fake` replaced the older `impl_abstract` name |
| `torch.amp.custom_fwd` / `custom_bwd` with `device_type` | PyTorch 2.4 | Replace the deprecated `torch.cuda.amp` decorators |
| `torch.library.triton_op`, `torch.library.wrap_triton` | PyTorch 2.6 | |
| `torch.library.register_autocast` | PyTorch 2.7 (first versioned docs that list it) | |

## What "training-ready" means

A kernel that computes correct forward values is a component, not yet a training operator. An operator's **contract** is what callers can rely on, not what happened to work in one test. For instance, accepting a noncontiguous incoming gradient is a different promise from returning a contiguous output; neither follows from the other. Training-ready means every item below has an explicit answer and a test. Here **aliasing** means two tensors share storage, **mutation** means writing into existing storage, and a device **stream** orders queued work. An **automatic mixed precision (AMP)** policy specifies where the operator can use lower precision and where it needs higher precision.

| Obligation | Question it answers | In this chapter |
| --- | --- | --- |
| Forward contract | Which shapes, dtypes, layouts, and `eps` values are accepted? Is the output fresh and contiguous? | `check_inputs` and the contract paragraph |
| Backward | Is there a correct vector-Jacobian product for every differentiable input? | The derivation and three backward kernels |
| Saved state | What survives from forward to backward, and is in-place modification detected? | `save_for_backward(x, weight, mean, rstd)` |
| Autograd integration | Are unneeded gradients skipped? Is any `grad_output` layout handled? Is double backward supported or rejected? | `TritonLayerNorm` |
| `torch.compile` | Can the compiler learn output metadata without running the kernel? Is the graph captured without breaks? | Fake kernels and `fullgraph=True` |
| AMP policy | Which dtype does the kernel compute in, which dtype does it return, and how precise are the statistics? | `custom_fwd`/`custom_bwd` and the dtype table |
| Device and stream | Which device runs the kernel, and on which stream is it ordered? | `_device_guard` and the current-stream rule |
| Aliasing and mutation | Does the operator mutate inputs or return aliases? | `mutates_args=()` with fresh outputs |
| Tests | Which evidence supports each claim above? | The test checklist |

Device and stream semantics need a word before the code. When PyTorch is imported, Triton's GPU driver launches onto PyTorch's current stream for the current device. The `_device_guard` helper makes the tensor's device current, so a tensor on `cuda:1` is not processed by a launch on `cuda:0`. During backward, PyTorch runs each backward op on the stream used by its forward op (see "Stream semantics of backward passes" in the CUDA notes). A Triton launch inside `backward` therefore inherits the correct ordering. Workspaces allocated there with `torch.empty` come from the caching allocator for that same stream. Launching on a side stream would make synchronization and `record_stream` your responsibility.

## Deriving the layer-normalization backward

Use chapter 17's notation for one row of width `D`: mean `mu`, biased variance `v`, and

$$
r=(v+\epsilon)^{-1/2},\qquad
\hat{x}_i=(x_i-\mu)\,r,\qquad
y_i=\hat{x}_i\gamma_i+\beta_i .
$$

The kernels call `r` `rstd`. Let `dy` be the incoming gradient and define `g_i = dy_i * gamma_i`, the gradient with respect to `xhat_i`. **Predict:** Can there be a nonzero gradient at input feature 1 if only output feature 0 has a nonzero `dy`? **Check:** Yes. Both input features affect the row mean and variance, so changing input 1 can change output 0. Account for those indirect paths as well as the direct path from `x_i` to `xhat_i`.

Three partial derivatives follow from the definitions, using `sum_k (x_k - mu) = 0` for the variance:

$$
\frac{\partial\mu}{\partial x_j}=\frac{1}{D},\qquad
\frac{\partial v}{\partial x_j}=\frac{2}{D}(x_j-\mu),\qquad
\frac{\partial r}{\partial x_j}=-\frac{r^3}{D}(x_j-\mu)=-\frac{r^2}{D}\hat{x}_j .
$$

The product rule then gives the Jacobian of the normalized row:

$$
\frac{\partial\hat{x}_i}{\partial x_j}
=r\left(\delta_{ij}-\frac{1}{D}-\frac{\hat{x}_i\hat{x}_j}{D}\right).
$$

Contracting with `g` gives the input gradient:

$$
dx_j=\sum_i g_i\frac{\partial\hat{x}_i}{\partial x_j}
=r\left(g_j-\frac{1}{D}\sum_i g_i-\hat{x}_j\,\frac{1}{D}\sum_i g_i\hat{x}_i\right).
$$

This is chapter 17's formula, with `c2 = mean(g)` and `c1 = mean(g * xhat)`. Epsilon enters only through `r`, so the formula is exact for any positive epsilon and needs no small-epsilon approximation. The affine gradients sum over all rows of the batch:

$$
d\gamma_i=\sum_{\text{rows}} dy_{\text{row},i}\,\hat{x}_{\text{row},i},\qquad
d\beta_i=\sum_{\text{rows}} dy_{\text{row},i}.
$$

Three paper checks catch derivation mistakes early:

- **Each row of `dx` sums to zero.** Summing `dx_j` over `j` gives `r * (sum g - sum g - c1 * sum xhat)`, and `sum xhat = 0`. This makes sense because layer normalization ignores a constant added to its row.
- **Width one gives `dx = 0`.** Then `xhat = 0` and `g - mean(g) = 0`.
- **A constant row gives a large but correct gradient.** Then `xhat = 0` and `r = eps^(-1/2)`, about 316 for `eps = 1e-5`, so `dx = r * (g - mean(g))`. Tolerances for constant-row tests must suit that magnitude.

The script tests width 1 and constant rows. Each `dx` row needs two row reductions, as the forward pass does, and one program per row owns its whole `dx` row. Computing `dx` therefore raises no ownership problem.

### Save the statistics or recompute them?

The forward kernel already computes `mean` and `rstd`, and saving them costs two scalars per row. For a hypothetical BF16 activation of 8,192 rows by 4,096 features, `x` is 64 MiB and the FP32 statistics are 64 KiB, about 0.1% as much. Backward must keep `x` (or an equivalent) anyway.

Recomputing them has three costs:

- **Arithmetic.** A `dx` program that holds a whole row can recompute both statistics without extra traffic, but it repeats two reductions.
- **Decomposition.** The affine-gradient kernel below tiles across the *columns* of many rows and never sees a whole row. It needs saved per-row statistics or a separate pass.
- **Consistency.** A recomputation with a different reduction order yields slightly different statistics. Backward then differentiates a slightly different function from the one forward evaluated. The difference is within rounding, but bitwise comparisons between variants stop matching.

Recomputation pays when forward would need an extra output only for training, or inside a whole-layer recompute strategy such as activation checkpointing ([chapter 09](./09_memory_and_checkpointing.md)). Here saving is the clear default. A further optimization would skip writing the statistics when no input requires gradients.

## Who owns `dgamma` and `dbeta`?

Every row contributes to every element of `dgamma` and `dbeta`, the gradients of the learned scale and shift. Picture two rows with incoming gradients `[2, -1]` and `[5, 4]`. **Predict:** If each row program writes its own `dbeta` directly to the final two slots, will those slots contain `[7, 3]`? **Check:** No. A plain store replaces an earlier contribution; it doesn't add. A **reduction** needs either separate slots for partial values and a later sum or a mechanism that adds safely when writers share a slot. Three strategies are common:

| Strategy | Mechanism | Deterministic bits? | Extra memory | Extra launches |
| --- | --- | --- | --- | --- |
| (a) Atomics | Each row program performs `tl.atomic_add` into a zero-initialized `dgamma`/`dbeta` | No: the order of floating-point additions depends on scheduling | None beyond a zeroed output | Zero-fill; possibly a final cast |
| (b) Two-stage reduction | Stage 1 writes uniquely owned partial sums into a `[G, D]` workspace; stage 2 reduces the `G` partials in a fixed order | Yes, for a fixed shape, configuration, compiler, and GPU | `2 * G * D` accumulator values | One |
| (c) Lock-based grouped accumulation (official tutorial) | Each row program spins on one of `GROUP_SIZE_M` locks, adds into that group's buffer, and releases the lock; a second kernel reduces the buffers | No: the order in which programs acquire a lock varies | `2 * GROUP_SIZE_M * D` values plus locks and counters | One |

**Atomics** are the shortest code. They need a correctly initialized destination, and they can contend heavily when thousands of rows target the same `D` addresses. Floating-point addition is not associative, so each run can produce different low-order bits. `torch.autograd.gradcheck` runs backward twice on the same inputs and, by default (`nondet_tol=0.0`), requires bitwise-identical results. An atomics-based backward can therefore fail that check while being numerically fine.

**The official Triton tutorial** fuses the affine partial sums into its `dx` kernel, so each row program reads `x` and `dy` only once. It then accumulates `dy * xhat` into buffer `row % GROUP_SIZE_M` while holding a spin lock built with `tl.atomic_cas` and `tl.atomic_xchg`. This spreads contention over many buffers and saves traffic, but the acquisition order still varies between runs. The tutorial allocates its partial buffers in the input dtype, so FP16 inputs accumulate FP16 partials. Its backward also passes a single row stride for `X`, `DY`, and `DX`, so all three must share a layout. Read it as a schedule to learn from, not a drop-in training operator.

**The two-stage reduction** is the one implemented below. It also follows chapter 16's [hierarchical-reduction recipe](./16_triton_memory_and_reductions.md#reducing-beyond-one-convenient-tile):

```mermaid
flowchart LR
    subgraph S1["Stage 1: _ln_bwd_partial, grid (G, ceil(D/128))"]
        R0["rows 0..R-1"] --> P0["P[0, :]"]
        R1["rows R..2R-1"] --> P1["P[1, :]"]
        RG["last row block"] --> PG["P[G-1, :]"]
    end
    subgraph S2["Stage 2: _ln_bwd_final, grid (ceil(D/128),)"]
        P0 --> F["dgamma, dbeta"]
        P1 --> F
        PG --> F
    end
```

Each stage-1 program owns one row block and one column block. It walks its rows in a fixed order, accumulates FP32 (or FP64) sums in registers, and writes its own cells of the `[G, D]` workspace. Every workspace cell that stage 2 reads was written by exactly one program, so the workspace can come from `torch.empty`. It needs no zero-fill and no atomics. The launch boundary between the stages is the dependency barrier.

The number of groups `G` is computed from the row count and fixed constants, never from the GPU's multiprocessor count. The grouping, and therefore the order of additions, does not change between runs or between GPUs with different SM counts. This does not promise identical bits across GPU architectures or Triton versions: the compiler still chooses the reduction tree inside a tile, and its choices can change. The workspace is small: with the hypothetical `G = 64` and `D = 4096`, the two FP32 buffers total 2 MiB.

The order dependence is easy to show without a GPU. This standard-library script simulates one "atomic add" per row arriving in different orders:

<!-- book-test: stdlib -->
```python
import random


def accumulate(contributions, order):
    total = 0.0
    for index in order:
        total += contributions[index]
    return total


rng = random.Random(0)
contributions = [
    rng.uniform(-1.0, 1.0) * 10.0 ** rng.randint(-8, 8) for _ in range(1000)
]
fixed = list(range(len(contributions)))
results = set()
for _ in range(20):
    order = fixed[:]
    rng.shuffle(order)
    results.add(accumulate(contributions, order))

assert accumulate(contributions, fixed) == accumulate(contributions, fixed)
assert len(results) > 1
print(f"{len(results)} distinct sums from 20 arrival orders")
```

A fixed order always reproduces its result, and arbitrary arrival orders do not. The two-stage design keeps the order fixed. Atomics and locks let the hardware choose it.

## A complete training-ready layer-normalization script

**Standalone example.** It runs on a supported CUDA/ROCm GPU, or under `TRITON_INTERPRET=1` on CPU. Save it as `triton_layer_norm.py`; the registration example later imports it.

The contract:

- **Input.** `x` has shape `(..., D)` with `1 <= D <= 4096` and arbitrary strides. Leading dimensions are flattened with `reshape`, which copies only when no view exists. The dtype is FP16, BF16, FP32, or FP64.
- **Parameters.** `weight` and `bias` are contiguous `(D,)` tensors that share one dtype, either `x.dtype` or FP32. Epsilon must be a positive *normal* number in the accumulation dtype, so it can neither round to zero nor fall into the subnormal range that GPU arithmetic may flush to zero.
- **Output.** A fresh, contiguous `y` with the shape and dtype of `x`.
- **Accumulation.** Statistics and all accumulation use FP32, or FP64 for FP64 inputs.
- **Gradients.** First-order gradients for `x`, `weight`, and `bias`. Double backward is rejected with an error.

```python
import os
from contextlib import nullcontext

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cpu" if INTERPRET else "cuda")
MAX_WIDTH = 4096
ROW_TILE = 16
COL_TILE = 128
GROUP_TILE = 32
MAX_GROUPS = 64
INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _device_guard(tensor: torch.Tensor):
    return torch.cuda.device(tensor.device) if tensor.is_cuda else nullcontext()


@triton.jit
def _ln_fwd(
    X, W, B, Y, Mean, Rstd, stride_r, stride_c, width,
    EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    acc_t = Mean.dtype.element_ty
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK).to(tl.int64)
    valid = col < width
    x = tl.load(
        X + row * stride_r + col * stride_c, mask=valid, other=0.0
    ).to(acc_t)
    mean = tl.sum(x, axis=0) / width
    centered = tl.where(valid, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / width
    rstd = 1.0 / tl.sqrt(variance + tl.full((), EPS, acc_t))
    w = tl.load(W + col, mask=valid, other=0.0).to(acc_t)
    b = tl.load(B + col, mask=valid, other=0.0).to(acc_t)
    y = centered * rstd * w + b
    tl.store(Y + row * width + col, y.to(Y.dtype.element_ty), mask=valid)
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)


@triton.jit
def _ln_bwd_dx(
    DY, X, W, Mean, Rstd, DX, stride_r, stride_c, width,
    BLOCK: tl.constexpr,
):
    acc_t = Mean.dtype.element_ty
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK).to(tl.int64)
    valid = col < width
    x = tl.load(
        X + row * stride_r + col * stride_c, mask=valid, other=0.0
    ).to(acc_t)
    dy = tl.load(DY + row * width + col, mask=valid, other=0.0).to(acc_t)
    w = tl.load(W + col, mask=valid, other=0.0).to(acc_t)
    mean = tl.load(Mean + row)
    rstd = tl.load(Rstd + row)
    xhat = tl.where(valid, (x - mean) * rstd, 0.0)
    g = dy * w
    c1 = tl.sum(xhat * g, axis=0) / width
    c2 = tl.sum(g, axis=0) / width
    dx = (g - c2 - xhat * c1) * rstd
    tl.store(DX + row * width + col, dx.to(DX.dtype.element_ty), mask=valid)


@triton.jit
def _ln_bwd_partial(
    DY, X, Mean, Rstd, PDW, PDB, stride_r, stride_c,
    rows, width, rows_per_group,
    BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
):
    acc_t = PDW.dtype.element_ty
    group = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK_D
    col = col + tl.arange(0, BLOCK_D).to(tl.int64)
    col_ok = col < width
    acc_dw = tl.zeros((BLOCK_D,), dtype=acc_t)
    acc_db = tl.zeros((BLOCK_D,), dtype=acc_t)
    first = group * rows_per_group
    for start in range(0, rows_per_group, BLOCK_R):
        row = first + start + tl.arange(0, BLOCK_R).to(tl.int64)
        row_ok = row < rows
        ok = row_ok[:, None] & col_ok[None, :]
        x = tl.load(
            X + row[:, None] * stride_r + col[None, :] * stride_c,
            mask=ok, other=0.0,
        ).to(acc_t)
        dy = tl.load(
            DY + row[:, None] * width + col[None, :], mask=ok, other=0.0
        ).to(acc_t)
        mean = tl.load(Mean + row, mask=row_ok, other=0.0)
        rstd = tl.load(Rstd + row, mask=row_ok, other=0.0)
        xhat = (x - mean[:, None]) * rstd[:, None]
        acc_dw += tl.sum(dy * xhat, axis=0)
        acc_db += tl.sum(dy, axis=0)
    tl.store(PDW + group * width + col, acc_dw, mask=col_ok)
    tl.store(PDB + group * width + col, acc_db, mask=col_ok)


@triton.jit
def _ln_bwd_final(
    PDW, PDB, DW, DB, groups, width,
    BLOCK_G: tl.constexpr, BLOCK_D: tl.constexpr,
):
    acc_t = PDW.dtype.element_ty
    col = tl.program_id(0).to(tl.int64) * BLOCK_D
    col = col + tl.arange(0, BLOCK_D).to(tl.int64)
    col_ok = col < width
    acc_dw = tl.zeros((BLOCK_D,), dtype=acc_t)
    acc_db = tl.zeros((BLOCK_D,), dtype=acc_t)
    for start in range(0, groups, BLOCK_G):
        group = start + tl.arange(0, BLOCK_G).to(tl.int64)
        ok = (group < groups)[:, None] & col_ok[None, :]
        offsets = group[:, None] * width + col[None, :]
        acc_dw += tl.sum(tl.load(PDW + offsets, mask=ok, other=0.0), axis=0)
        acc_db += tl.sum(tl.load(PDB + offsets, mask=ok, other=0.0), axis=0)
    tl.store(DW + col, acc_dw.to(DW.dtype.element_ty), mask=col_ok)
    tl.store(DB + col, acc_db.to(DB.dtype.element_ty), mask=col_ok)


def stat_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _warps(block: int) -> int:
    return min(max(block // 256, 1), 8)


def check_inputs(x, weight, bias, eps) -> None:
    tensors = (x, weight, bias)
    if any(t.device.type != DEVICE.type for t in tensors):
        raise ValueError(f"Expected {DEVICE.type} tensors.")
    if any(t.device != x.device for t in tensors):
        raise ValueError("All tensors must share one device.")
    if x.ndim < 1 or not 1 <= x.shape[-1] <= MAX_WIDTH:
        raise ValueError(f"Expected a last dimension of 1-{MAX_WIDTH}.")
    if x.dtype not in INPUT_DTYPES:
        raise TypeError("x must be float16, bfloat16, float32, or float64.")
    width = x.shape[-1]
    if weight.shape != (width,) or bias.shape != (width,):
        raise ValueError("weight and bias must have shape (x.shape[-1],).")
    if weight.dtype != bias.dtype or weight.dtype not in (
        x.dtype, torch.float32
    ):
        raise TypeError("weight/bias must share x.dtype or float32.")
    if not weight.is_contiguous() or not bias.is_contiguous():
        raise ValueError("weight and bias must be contiguous.")
    limits = torch.finfo(stat_dtype(x.dtype))
    if not limits.tiny <= eps <= limits.max:
        raise ValueError("eps must be a positive normal accumulation value.")


def forward_2d(x2d, weight, bias, eps):
    rows, width = x2d.shape
    y = torch.empty((rows, width), device=x2d.device, dtype=x2d.dtype)
    mean = torch.empty(
        rows, device=x2d.device, dtype=stat_dtype(x2d.dtype)
    )
    rstd = torch.empty_like(mean)
    if rows > 0:
        block = triton.next_power_of_2(width)
        with _device_guard(x2d):
            _ln_fwd[(rows,)](
                x2d, weight, bias, y, mean, rstd,
                x2d.stride(0), x2d.stride(1), width,
                EPS=eps, BLOCK=block, num_warps=_warps(block),
            )
    return y, mean, rstd


def backward_input_2d(dy2d, x2d, weight, mean, rstd):
    rows, width = x2d.shape
    dx = torch.empty((rows, width), device=x2d.device, dtype=x2d.dtype)
    if rows > 0:
        block = triton.next_power_of_2(width)
        with _device_guard(x2d):
            _ln_bwd_dx[(rows,)](
                dy2d, x2d, weight, mean, rstd, dx,
                x2d.stride(0), x2d.stride(1), width,
                BLOCK=block, num_warps=_warps(block),
            )
    return dx


def backward_affine_2d(dy2d, x2d, mean, rstd, param_dtype):
    rows, width = x2d.shape
    dw = torch.empty(width, device=x2d.device, dtype=param_dtype)
    db = torch.empty_like(dw)
    if rows == 0:
        return dw.zero_(), db.zero_()
    tiles = triton.cdiv(rows, ROW_TILE)
    rows_per_group = triton.cdiv(tiles, min(tiles, MAX_GROUPS)) * ROW_TILE
    groups = triton.cdiv(rows, rows_per_group)
    pdw = torch.empty((groups, width), device=x2d.device, dtype=mean.dtype)
    pdb = torch.empty_like(pdw)
    col_blocks = triton.cdiv(width, COL_TILE)
    with _device_guard(x2d):
        _ln_bwd_partial[(groups, col_blocks)](
            dy2d, x2d, mean, rstd, pdw, pdb,
            x2d.stride(0), x2d.stride(1), rows, width, rows_per_group,
            BLOCK_R=ROW_TILE, BLOCK_D=COL_TILE, num_warps=4,
        )
        _ln_bwd_final[(col_blocks,)](
            pdw, pdb, dw, db, groups, width,
            BLOCK_G=GROUP_TILE, BLOCK_D=COL_TILE, num_warps=4,
        )
    return dw, db


class TritonLayerNorm(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type=DEVICE.type)
    def forward(ctx, x, weight, bias, eps):
        check_inputs(x, weight, bias, eps)
        x2d = x.reshape(-1, x.shape[-1])
        y, mean, rstd = forward_2d(x2d, weight, bias, eps)
        ctx.save_for_backward(x, weight, mean, rstd)
        return y.view(x.shape)

    @staticmethod
    @torch.amp.custom_bwd(device_type=DEVICE.type)
    @once_differentiable
    def backward(ctx, dy):
        x, weight, mean, rstd = ctx.saved_tensors
        x2d = x.reshape(-1, x.shape[-1])
        dy2d = dy.reshape(x2d.shape).contiguous()
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = backward_input_2d(dy2d, x2d, weight, mean, rstd)
            dx = dx.view(x.shape)
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dw, db = backward_affine_2d(dy2d, x2d, mean, rstd, weight.dtype)
            dw = dw if ctx.needs_input_grad[1] else None
            db = db if ctx.needs_input_grad[2] else None
        return dx, dw, db, None


def layer_norm(x, weight, bias, eps: float = 1e-5):
    return TritonLayerNorm.apply(x, weight, bias, eps)


def _reference(x, weight, bias, dy, eps):
    leaves = [
        t.detach().cpu().double().requires_grad_() for t in (x, weight, bias)
    ]
    y = F.layer_norm(leaves[0], (x.shape[-1],), leaves[1], leaves[2], eps)
    y.backward(dy.detach().cpu().double())
    return [y.detach()] + [t.grad for t in leaves]


def _check(x, weight, bias, dy, eps=1e-5, rtol=1e-4, atol=1e-4):
    x = x.detach().requires_grad_()
    weight = weight.detach().requires_grad_()
    bias = bias.detach().requires_grad_()
    y = layer_norm(x, weight, bias, eps)
    assert y.dtype == x.dtype and y.shape == x.shape
    y.backward(dy)
    actual = (y, x.grad, weight.grad, bias.grad)
    assert [t.dtype for t in actual[1:]] == [x.dtype, weight.dtype, bias.dtype]
    for got, want in zip(actual, _reference(x, weight, bias, dy, eps)):
        torch.testing.assert_close(
            got.detach().cpu().double(), want, rtol=rtol, atol=atol
        )


def _params(width, dtype=torch.float32):
    weight = torch.randn(width, device=DEVICE, dtype=dtype)
    bias = torch.randn(width, device=DEVICE, dtype=dtype)
    return weight, bias


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
            "for a CPU logic check."
        )
    torch.manual_seed(20)

    # Outputs and all three gradients across boundary widths and layouts.
    for width in (1, 7, 33, 128, 257, 1000):
        weight, bias = _params(width)
        base = torch.randn((9, 2 * width), device=DEVICE)
        strided = base[:, ::2]
        transposed = torch.randn((width, 9), device=DEVICE).T
        batched = torch.randn((2, 3, width), device=DEVICE)
        constant = torch.full((5, width), 3.0, device=DEVICE)
        for x in (strided, transposed, batched, constant):
            _check(x, weight, bias, torch.randn_like(x))

    # Enough rows for several reduction groups, plus non-contiguous dy.
    weight, bias = _params(33)
    x = torch.randn((1100, 33), device=DEVICE)
    dy = torch.randn((33, 1100), device=DEVICE).T
    _check(x, weight, bias, dy)

    # The gradient of y.sum() is an expanded, zero-stride grad_output.
    weight, bias = _params(40)
    ones = torch.ones((), device=DEVICE).expand(6, 40)
    _check(torch.randn((6, 40), device=DEVICE), weight, bias, ones)

    # Partial requires_grad: only the requested gradients are produced.
    x = torch.randn((4, 65), device=DEVICE)
    weight, bias = _params(65)
    weight.requires_grad_()
    layer_norm(x, weight, bias).square().sum().backward()
    assert weight.grad is not None and bias.grad is None and x.grad is None
    with torch.no_grad():
        assert layer_norm(x, weight, bias).grad_fn is None

    # Empty batch: no launch, empty dx, zero affine gradients.
    x = torch.empty((0, 17), device=DEVICE, requires_grad=True)
    weight, bias = _params(17)
    weight.requires_grad_()
    layer_norm(x, weight, bias).sum().backward()
    assert x.grad.shape == (0, 17) and torch.count_nonzero(weight.grad) == 0

    # Determinism of the two-stage affine reduction for a fixed shape.
    x = torch.randn((700, 96), device=DEVICE, requires_grad=True)
    weight, bias = _params(96)
    weight.requires_grad_()
    dy = torch.randn((700, 96), device=DEVICE)
    grads = []
    for _ in range(2):
        weight.grad = None
        layer_norm(x, weight, bias).backward(dy)
        grads.append(weight.grad.clone())
    assert torch.equal(grads[0], grads[1])

    # FP64 kernels: gradcheck on small shapes, including a strided input.
    for shape, stride_step in (((3, 5), 1), ((2, 3, 4), 1), ((4, 7), 2)):
        full = shape[:-1] + (shape[-1] * stride_step,)
        x = torch.randn(full, device=DEVICE, dtype=torch.float64)
        x = x[..., ::stride_step].requires_grad_()
        weight, bias = _params(shape[-1], torch.float64)
        weight.requires_grad_()
        bias.requires_grad_()
        assert torch.autograd.gradcheck(layer_norm, (x, weight, bias))

    # Tiny eps must stay FP64 on the FP64 path and be rejected for FP32.
    x = torch.full((2, 8), 3.0, device=DEVICE, dtype=torch.float64,
                   requires_grad=True)
    weight, bias = _params(8, torch.float64)
    dy = torch.randn_like(x)
    y = layer_norm(x, weight, bias, 1e-50)
    y.backward(dy)
    g = dy * weight
    torch.testing.assert_close(y.detach(), bias.expand_as(y), rtol=0, atol=0)
    torch.testing.assert_close(
        x.grad / 1e25, g - g.mean(dim=1, keepdim=True), rtol=1e-10, atol=1e-12
    )
    try:
        layer_norm(x.detach().float(), weight.float(), bias.float(), 1e-50)
    except ValueError:
        pass
    else:
        raise AssertionError("eps that underflows FP32 should be rejected")

    # Explicit double-backward policy: a clear error, not a wrong answer.
    x = torch.randn((3, 8), device=DEVICE, dtype=torch.float64,
                    requires_grad=True)
    weight, bias = _params(8, torch.float64)
    (gx,) = torch.autograd.grad(
        layer_norm(x, weight, bias).square().sum(), x, create_graph=True
    )
    try:
        gx.sum().backward()
    except RuntimeError as error:
        assert "differentiate twice" in str(error)
    else:
        raise AssertionError("double backward should be rejected")

    # Saved tensors are version-checked: mutating x before backward fails.
    x = torch.randn((3, 8), device=DEVICE, requires_grad=True).clone()
    weight, bias = _params(8)
    y = layer_norm(x, weight, bias)
    x.add_(1.0)
    try:
        y.sum().backward()
    except RuntimeError as error:
        assert "modified by an inplace operation" in str(error)
    else:
        raise AssertionError("stale saved input should be detected")

    # Low-precision activations with FP32 parameters and FP32 statistics.
    for dtype in (torch.float16, torch.bfloat16):
        weight, bias = _params(257)
        x = torch.randn((5, 257), device=DEVICE).to(dtype)
        _check(x, weight, bias, torch.randn_like(x), rtol=2e-2, atol=5e-2)

    # Under autocast, output keeps the activation dtype; params stay FP32.
    amp_dtype = torch.bfloat16 if DEVICE.type == "cpu" else torch.float16
    linear = torch.nn.Linear(64, 64, device=DEVICE)
    weight, bias = _params(64)
    weight.requires_grad_()
    with torch.autocast(DEVICE.type, dtype=amp_dtype):
        h = linear(torch.randn((8, 64), device=DEVICE))
        out = layer_norm(h, weight, bias)
    assert h.dtype == amp_dtype and out.dtype == amp_dtype
    out.float().square().mean().backward()
    assert weight.grad.dtype == torch.float32
    assert linear.weight.grad.dtype == torch.float32

    print("Triton LayerNorm forward/backward checks passed.")
    if INTERPRET:
        print("Benchmarks skipped: interpreter timing is not meaningful.")
```

### How the kernels divide the work

`_ln_fwd` is chapter 17's kernel plus two stores: `Mean` and `Rstd`. It reads its accumulation type from the statistics pointer, `Mean.dtype.element_ty`. The host allocates FP32 statistics for FP16, BF16, and FP32 inputs and FP64 statistics for FP64 inputs, so the same kernel source compiles to an FP32 or FP64 accumulation path. That FP64 path is what makes `gradcheck` meaningful here. The output is converted to `Y.dtype.element_ty` only at the store.

Epsilon needs the same care. The GPU JIT types an unannotated Python `float` argument as an FP32 scalar: in Triton 3.9, `triton.runtime.jit.mangle_type(1e-50)` returns `'fp32'`. The interpreter, by contrast, passes Python floats through unconverted. An FP64 test with `eps=1e-50` therefore passes under `TRITON_INTERPRET=1`, but on a GPU `eps` underflows to zero and constant rows produce an infinite `rstd` and NaN outputs. The kernel instead takes `EPS` as a `tl.constexpr` and materializes it with `tl.full((), EPS, acc_t)`, so it is exact on the FP64 path and rounded once to FP32 otherwise. `check_inputs` rejects values that would not be positive normal numbers in that dtype. The cost is one compiled variant per distinct `eps` value, which is usually a model constant. A test covers a constant FP64 row with `eps=1e-50` and the FP32 rejection.

`_ln_bwd_dx` is one program per row and implements the `dx` formula directly. It loads `dy` with a contiguous row-major formula, so the host must pass a contiguous gradient (see below). As in the forward pass, `xhat` is masked back to zero on padded lanes. `g` is already zero there because `dy` and `w` were loaded as zero.

`_ln_bwd_partial` uses a `(G, ceil(D/COL_TILE))` grid. Each program walks `rows_per_group` rows, which is a multiple of `ROW_TILE`, in tiles of 16 rows. It sums `dy * xhat` and `dy` down each column of the tile. Invalid rows load `mean = rstd = 0` and `dy = 0`, so they contribute exactly zero. `_ln_bwd_final` then sums the `G` partial rows for each column block in a fixed order and casts to the parameter dtype.

For `rows = 1100`, the host computes 69 row tiles, 2 tiles (32 rows) per group, and therefore `G = 35`. The test exercises this multi-group path deliberately.

### Why the `ctx`-style `autograd.Function`

PyTorch supports two styles. The older style has `forward(ctx, *args)`. The newer style has a context-free `forward(*args)` plus `setup_context(ctx, inputs, output)`. This script uses the `ctx` style for two reasons:

1. **The AMP decorators require it.** `torch.amp.custom_fwd` stores the autocast state as attributes on `forward`'s first argument, and `custom_bwd` reads it back from `backward`'s `ctx`. In the validation VM, a `setup_context`-style function with these decorators failed in backward with an `AttributeError` for `_fwd_used_autocast`. The official AMP examples use `ctx`-style functions only.
2. **Intermediates can be saved directly.** `mean` and `rstd` are created inside `forward`. With `setup_context`, intermediates must be returned as extra outputs and marked non-differentiable before they can be saved. That changes the public return value unless another wrapper hides it.

The cost is that this function does not support `torch.func` transforms such as `vmap` or `grad`. Those require the `setup_context` style and a vmap rule. The registered operator in the next section uses the `setup_context` shape, because that is how `register_autograd` is defined.

Five autograd details matter:

- **`save_for_backward` instead of `ctx` attributes for tensors.** Saved tensors carry version counters. The test mutates `x` in place after the forward and confirms that backward raises the standard "modified by an inplace operation" error instead of differentiating stale data. The function saves the caller's `x` rather than the 2D view made inside `forward`. A first draft that saved the view failed with a less helpful error about a view created in no-grad mode. Re-running `reshape` in backward costs nothing for layouts that can be viewed.
- **`ctx.needs_input_grad`.** Backward skips the `dx` kernel when `x` does not require gradients and skips both reduction kernels when neither `weight` nor `bias` does. It returns `None` for any gradient that was not requested, and always for `eps`. When only one affine gradient is needed, the kernels still compute both. Exercise 5 improves this.
- **Contiguous `grad_output`.** Autograd does not promise that a gradient arrives with your output's strides. The gradient of `y.sum()` is an *expanded* tensor whose strides are zero. The `register_autograd` documentation warns that backward formulas receive gradients with undefined strides. A raw kernel that assumes row-major `dy` must call `.contiguous()`. The test covers expanded and transposed `dy`.
- **Explicit double-backward policy.** `once_differentiable` runs `backward` without recording a graph. If someone differentiates the result again, PyTorch raises "trying to differentiate twice a function that was marked with @once_differentiable". An explicit error is the honest policy for a backward made of raw kernels. Without the decorator, the gradients could flow into a graph that silently treats the kernel outputs as constants.
- **Device guard in backward.** Backward uses the same `_device_guard`, and it runs on the forward's stream, as described above.

### What the interpreter run establishes

Under `TRITON_INTERPRET=1` in the validation VM, the script passed every assertion in its `__main__` block, including FP64 `gradcheck` and the BF16 autocast case. The interpreter establishes indexing, masking, the gradient formulas, the reduction structure, and the autograd wiring. It does not establish GPU code generation, how the GPU JIT types scalar arguments (the `eps` case above), register or shared-memory limits, the FP64 or BF16 paths on a specific GPU, or performance. The bitwise determinism check also proves nothing about the GPU in this setting, because the interpreter runs programs sequentially. On a GPU, the same assertion is a real test of the two-stage design.

## Registering the operator with `torch.library`

`TritonLayerNorm.apply` works in eager mode, and `torch.compile` can often trace an `autograd.Function`. Registration declares an operator to PyTorch, separately from the code that launches its kernel. Imagine tracing a call with an input of shape `(3, 5)`. The compiler can plan for a fresh `(3, 5)` output without seeing any of the fifteen values. A **FakeTensor** carries metadata such as shape, stride, dtype, and device for this purpose; it cannot tell you whether the normalized numbers are correct. A registered operator gives three more things:

- **An identity.** The operator appears as `torch.ops.book_ln.forward` in graphs and exported programs.
- **A metadata contract.** Compilers trace with FakeTensors and never run your kernel while tracing.
- **A test tool.** `opcheck` verifies that the registration is internally consistent.

The official operator tutorials recommend `register_autograd` over wrapping operators in `torch.autograd.Function`, because some combinations of the two have produced silent incorrectness under `torch.compile`.

There are two Python registration APIs:

| | `torch.library.custom_op` (2.4+) | `torch.library.triton_op` + `wrap_triton` (2.6+) |
| --- | --- | --- |
| Implementation may contain | Anything: Triton, C++ bindings, NumPy, library calls | Only PyTorch operators and Triton kernels launched through `wrap_triton(kernel)[grid](...)` |
| What `torch.compile` sees | An opaque call; tracing never enters it | The implementation; Inductor can see and schedule the Triton kernels |
| Fake kernel | You write one with `register_fake` | The function itself is used; `wrap_triton` launches do nothing on FakeTensors |
| AOTInductor (Python-less deployment) | Not supported for Python `custom_op` | Supported, per the official recipe |
| Autograd | `register_autograd` | `register_autograd`; backward must call PyTorch operators or other registered ops |

**Fake kernels** are central to both. During `torch.compile`, Dynamo and AOTAutograd run the program on FakeTensors. These tensors have a shape, dtype, device, and strides, but no storage. Your Triton kernel cannot run on them. The fake kernel must therefore compute every output's metadata using only PyTorch operations and without reading data: shape, dtype, device, strides, and storage offset where relevant. If the fake kernel returns `empty_like(x)` for a strided `x` while the real kernel returns a contiguous `y`, the compiled graph is reasoning about the wrong layout. `opcheck`'s `test_faketensor` compares real and fake metadata to catch exactly this mistake. Operators whose output shape depends on data use `torch.library.get_ctx().new_dynamic_size()`.

**`mutates_args`** must be accurate; the documentation calls any inaccuracy undefined behavior. Our operators are *functional*: `mutates_args=()`, with fresh outputs that do not alias inputs or each other. Allocating and writing internal workspaces is not mutation of an argument. An in-place or `out=` variant would need the mutated argument names, and the 2.15 documentation's `torch.Tag.inplace` or `torch.Tag.out` conventions. `custom_op` intentionally rejects arbitrary output aliasing.

**`register_autograd`** takes `setup_context(ctx, inputs, output)` and `backward(ctx, *grads)`. Both must be traceable. A kernel launched from `backward` is therefore itself a registered operator, which the documentation states explicitly. Here, `book_ln::backward_input` and `book_ln::backward_affine` are those operators. Splitting them preserves the `needs_input_grad` savings, because a registered op cannot return `None` in place of a tensor.

**`torch.library.opcheck`** runs four tests by default: `test_schema`, `test_autograd_registration`, `test_faketensor`, and `test_aot_dispatch_dynamic`. The last is an end-to-end check that eager and compiled results and gradients agree, using dynamic shapes. `opcheck` validates the *registration*, not the mathematics. Use `gradcheck` for the mathematics.

**Standalone example (requires `triton_layer_norm.py` from the previous section in the same directory).** Run it under `TRITON_INTERPRET=1` on CPU or directly on a GPU.

```python
import math

import torch
import torch.nn.functional as F
from torch import Tensor

from triton_layer_norm import (
    DEVICE, INTERPRET, backward_affine_2d, backward_input_2d, check_inputs,
    forward_2d, stat_dtype,
)


@torch.library.custom_op("book_ln::forward", mutates_args=())
def ln_forward(
    x: Tensor, weight: Tensor, bias: Tensor, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    check_inputs(x, weight, bias, eps)
    y, mean, rstd = forward_2d(x.reshape(-1, x.shape[-1]), weight, bias, eps)
    return y.view(x.shape), mean, rstd


@ln_forward.register_fake
def _(x, weight, bias, eps):
    check_inputs(x, weight, bias, eps)
    stats = x.new_empty(math.prod(x.shape[:-1]), dtype=stat_dtype(x.dtype))
    return x.new_empty(x.shape), stats, torch.empty_like(stats)


@torch.library.custom_op("book_ln::backward_input", mutates_args=())
def ln_backward_input(
    dy: Tensor, x: Tensor, weight: Tensor, mean: Tensor, rstd: Tensor
) -> Tensor:
    x2d = x.reshape(-1, x.shape[-1])
    dy2d = dy.reshape(x2d.shape).contiguous()
    return backward_input_2d(dy2d, x2d, weight, mean, rstd).view(x.shape)


@ln_backward_input.register_fake
def _(dy, x, weight, mean, rstd):
    return x.new_empty(x.shape)


@torch.library.custom_op("book_ln::backward_affine", mutates_args=())
def ln_backward_affine(
    dy: Tensor, x: Tensor, weight: Tensor, mean: Tensor, rstd: Tensor
) -> tuple[Tensor, Tensor]:
    x2d = x.reshape(-1, x.shape[-1])
    dy2d = dy.reshape(x2d.shape).contiguous()
    return backward_affine_2d(dy2d, x2d, mean, rstd, weight.dtype)


@ln_backward_affine.register_fake
def _(dy, x, weight, mean, rstd):
    return torch.empty_like(weight), torch.empty_like(weight)


def _setup_context(ctx, inputs, output):
    x, weight, _bias, _eps = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(x, weight, mean, rstd)
    ctx.mark_non_differentiable(mean, rstd)


def _backward(ctx, dy, _dmean, _drstd):
    x, weight, mean, rstd = ctx.saved_tensors
    dx = dw = db = None
    if ctx.needs_input_grad[0]:
        dx = ln_backward_input(dy, x, weight, mean, rstd)
    if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
        dw, db = ln_backward_affine(dy, x, weight, mean, rstd)
        dw = dw if ctx.needs_input_grad[1] else None
        db = db if ctx.needs_input_grad[2] else None
    return dx, dw, db, None


ln_forward.register_autograd(_backward, setup_context=_setup_context)


def layer_norm_op(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5):
    return ln_forward(x, weight, bias, eps)[0]


def _leaves(*tensors):
    return [t.detach().clone().requires_grad_() for t in tensors]


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
            "for a CPU logic check."
        )
    torch.manual_seed(20)
    width = 33
    x = torch.randn((2, 5, 2 * width), device=DEVICE)[..., ::2]
    weight = torch.randn(width, device=DEVICE)
    bias = torch.randn(width, device=DEVICE)
    dy = torch.randn((2, 5, width), device=DEVICE)

    # 1. Eager autograd through the registered operator.
    xa, wa, ba = _leaves(x, weight, bias)
    xr, wr, br = _leaves(x, weight, bias)
    layer_norm_op(xa, wa, ba).backward(dy)
    F.layer_norm(xr, (width,), wr, br, 1e-5).backward(dy)
    for got, want in ((xa.grad, xr.grad), (wa.grad, wr.grad), (ba.grad, br.grad)):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

    # 2. Registration checks: schema, autograd, fake kernel, AOT dispatch.
    examples = [
        (*_leaves(x, weight, bias), 1e-5),
        (x, weight, bias, 1e-5),
        (torch.empty((0, width), device=DEVICE), weight, bias, 1e-5),
        (*_leaves(x.double(), weight.double(), bias.double()), 1e-5),
        (x.to(torch.bfloat16), weight, bias, 1e-5),
    ]
    for args in examples:
        torch.library.opcheck(ln_forward, args)
    _, mean, rstd = ln_forward(x, weight, bias, 1e-5)
    for op in (ln_backward_input, ln_backward_affine):
        torch.library.opcheck(op, (dy, x, weight, mean, rstd))

    # 3. Mathematical correctness is a separate test from opcheck.
    xd, wd, bd = _leaves(x.double(), weight.double(), bias.double())
    assert torch.autograd.gradcheck(layer_norm_op, (xd, wd, bd))

    # 4. Double backward fails loudly: the backward ops have no autograd.
    (gx,) = torch.autograd.grad(
        layer_norm_op(xd, wd, bd).square().sum(), xd, create_graph=True
    )
    try:
        gx.sum().backward()
    except RuntimeError as error:
        assert "no autograd formula was registered" in str(error)
    else:
        raise AssertionError("double backward should be rejected")

    # 5. torch.compile with fullgraph=True: no graph breaks allowed.
    @torch.compile(fullgraph=True)
    def block(inp, w, b):
        return F.gelu(layer_norm_op(inp, w, b)) * 2.0

    xa, wa, ba = _leaves(x, weight, bias)
    xr, wr, br = _leaves(x, weight, bias)
    block(xa, wa, ba).backward(dy)
    (F.gelu(F.layer_norm(xr, (width,), wr, br, 1e-5)) * 2.0).backward(dy)
    for got, want in ((xa.grad, xr.grad), (wa.grad, wr.grad), (ba.grad, br.grad)):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    print("Registered-operator checks passed.")
```

Read the fake kernels as a specification. `ln_forward` returns a contiguous `y` with `x`'s shape and dtype, plus two one-dimensional statistics tensors. Those have one element per row and dtype FP32 (FP64 for FP64 inputs). The fake kernel also calls `check_inputs`, so a dtype or width error appears while the compiler traces, not later in a compiled graph. `mean` and `rstd` are outputs only so autograd can save them. `mark_non_differentiable` declares that they have no gradient, and `_backward` correctly ignores the zero-filled gradients that autograd passes for them (confirmed in the VM).

**What was executed.** Under `TRITON_INTERPRET=1` in the VM, this script ran in full:

- **Eager autograd.** The registered operator matched the `F.layer_norm` gradients.
- **`opcheck`.** All four default tests passed on five forward examples (with and without `requires_grad`, empty, FP64, and BF16 with FP32 parameters) and on both backward operators.
- **Gradient checks.** FP64 `gradcheck` passed. Differentiating twice raised "no autograd formula was registered" for `book_ln.backward_input`, which is this operator's explicit double-backward policy.
- **Compilation.** `torch.compile(fullgraph=True)` with the default Inductor backend captured forward and backward without a graph break, and its gradients matched eager ones.

On CPU, Inductor generated C++ for the surrounding `gelu` and scaling and called each `custom_op` as an opaque external kernel. CPU Inductor needs a C++ compiler; without one, `backend="aot_eager"` still exercises Dynamo capture, the fake kernels, and AOTAutograd. The GPU path, where Inductor emits Triton code around the opaque calls, was not executed here.

### The `triton_op` variant (GPU integration fragment)

**Integration fragment.** It assumes a CUDA/ROCm GPU, PyTorch 2.6 or newer, and the definitions from `triton_layer_norm.py`. It replaces only the forward operator. The backward operators convert the same way, and `register_autograd` is unchanged.

```python
import torch
import triton
from torch import Tensor
from torch.library import triton_op, wrap_triton

from triton_layer_norm import (
    _device_guard, _ln_fwd, _warps, check_inputs, stat_dtype,
)


@triton_op("book_ln_gpu::forward", mutates_args=())
def ln_forward_traceable(
    x: Tensor, weight: Tensor, bias: Tensor, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    check_inputs(x, weight, bias, eps)
    x2d = x.reshape(-1, x.shape[-1])
    rows, width = x2d.shape
    y = torch.empty((rows, width), device=x.device, dtype=x.dtype)
    mean = torch.empty(rows, device=x.device, dtype=stat_dtype(x.dtype))
    rstd = torch.empty_like(mean)
    block = triton.next_power_of_2(width)
    if rows > 0:
        with _device_guard(x2d):
            wrap_triton(_ln_fwd)[(rows,)](
                x2d, weight, bias, y, mean, rstd,
                x2d.stride(0), x2d.stride(1), width,
                EPS=eps, BLOCK=block, num_warps=_warps(block),
            )
    return y.view(x.shape), mean, rstd
```

No `register_fake` call appears. `triton_op` registers the function itself as the fake implementation, and the `wrap_triton` launch is a no-op on FakeTensors. Under `torch.compile`, AOTAutograd decomposes the operator into its PyTorch operations and a functional Triton-kernel node, which Inductor compiles alongside its own kernels. In the VM, under `TRITON_INTERPRET=1`, an eager call to this operator matched `F.layer_norm`, and `opcheck`'s `test_schema` and `test_autograd_registration` passed. `test_faketensor`, `test_aot_dispatch_dynamic`, and `torch.compile` failed. In interpreter mode, `wrap_triton` returns the interpreted kernel unchanged, and that kernel tries to read FakeTensor storage. The fake-tensor and compiled paths of `triton_op` therefore need a GPU, and they were not executed here.

## Triton kernels inside `torch.compile`: direct calls or registered operators

Since PyTorch 2.3, `torch.compile` can capture a `@triton.jit` or `@triton.autotune` kernel called directly inside a compiled function. Dynamo records the launch as a higher-order operator. Functionalization turns it into a functional form, and Inductor emits the launch in its generated code. To do this, the compiler must know which pointer arguments the kernel writes. Inductor analyzes the kernel's Triton IR for stores. If that analysis fails, it conservatively treats every tensor argument as mutated, which is correct but can cost extra copies. The official recipe also lists Triton features with restrictions. For example, `torch.compile` supports only the `configs`, `key`, `restore_value`, and `reset_to_zero` arguments of `triton.autotune`, and `triton.heuristics` must be applied before `triton.autotune`, not after it.

The official recipe summarizes the trade-offs; this table restates it, current as of PyTorch 2.15:

| | Direct Triton call | `triton_op` | `custom_op` |
| --- | --- | --- | --- |
| Inference / training | Yes / in the majority of cases | Yes / yes | Yes / yes |
| `torch.compile(fullgraph=True)` | In the majority of cases | In the majority of cases | In all cases |
| Compiler traces into the implementation | Yes | Yes | No |
| AOTInductor | Yes | Yes | No |
| `FlopCounterMode`, CPU fallback via `register_kernel`, tensor subclasses | No | Yes | Yes |

Choose a direct call when only eager mode and `torch.compile` matter. It is simple, and the `triton_op` docstring itself says to prefer plain kernels when no operator behavior is needed. Choose `triton_op` when the kernel needs an operator identity: export graphs, subsystem composition, a CPU fallback, or a FLOP formula. Choose `custom_op` when the implementation is not pure PyTorch-plus-Triton, or when you want a guaranteed opaque boundary that the compiler cannot misanalyze. For training with direct calls, the autograd structure still has to come from somewhere. That means an `autograd.Function` around the launches, with the composability caveats above, or registered operators.

In interpreter mode none of this compiler integration is meaningful. Under `TRITON_INTERPRET=1`, `@triton.jit` produces an interpreted function rather than a compiled JIT function. In the VM, compiling a function that launches `_ln_fwd` directly with `fullgraph=True` failed because Dynamo cannot trace the interpreter's access to a storage data pointer. Validate direct-call compilation only on a GPU.

## AMP: precision policy at the operator boundary

Autocast ([chapter 07](./07_precision_and_amp.md)) chooses dtypes for *eligible PyTorch operators*. It does not look inside a Triton kernel. A custom operator must therefore state its own policy.

For an `autograd.Function`, PyTorch 2.4 introduced `torch.amp.custom_fwd(device_type=...)` and `torch.amp.custom_bwd(device_type=...)`, replacing the deprecated `torch.cuda.amp` versions. Without `cast_inputs`, `custom_fwd` runs `forward` under the surrounding autocast state and records that state. `custom_bwd` restores it for `backward`, so any autocast-eligible PyTorch operations in backward behave as they did in forward. With `cast_inputs=torch.float32`, floating-point inputs are cast to FP32 when autocast is active, and `forward` runs with autocast disabled. Outside an autocast region, both decorators do nothing.

This chapter's operator chooses an explicit mixed policy:

| Input `x` | `weight`/`bias` | Statistics and accumulation | `y` | `dx` | `dgamma`/`dbeta` |
| --- | --- | --- | --- | --- | --- |
| FP16 or BF16 | FP32 or same as `x` | FP32 | `x.dtype` | `x.dtype` | parameter dtype |
| FP32 | FP32 | FP32 | FP32 | FP32 | FP32 |
| FP64 | FP64 or FP32 | FP64 | FP64 | FP64 | parameter dtype |

The design goal is to read low-precision activations without first materializing an FP32 copy, keep the numerically sensitive reductions in FP32, and keep FP32 master parameters in FP32. The test runs a `Linear` layer under autocast (BF16 on CPU, FP16 on GPU) and passes its low-precision output to the Triton layer norm with FP32 parameters. It checks the output dtype and the FP32 parameter gradients.

This is not PyTorch's built-in policy. The CUDA autocast reference lists `layer_norm` among the operators that autocast to FP32, so native layer normalization in a CUDA autocast region returns FP32. If downstream code depends on that, use `custom_fwd(device_type="cuda", cast_inputs=torch.float32)` instead. That choice costs extra cast traffic and an FP32 output. Whichever policy you choose, document it and test it, because a residual stream that silently changes from FP32 to BF16 changes the model's numerics.

The `custom_fwd`/`custom_bwd` decorators do not apply to registered operators. A `custom_op` with no autocast registration receives whatever dtypes arrive. In the VM, a probe `custom_op` with no autocast registration received an FP32 input unchanged inside a CPU BF16 autocast region. That suits this chapter's mixed policy, and the BF16 `opcheck` example above exercises it. For cast-to-dtype behavior, PyTorch 2.7 and later provide `torch.library.register_autocast(op, device_type, cast_inputs)`.

## When a C++/CUDA extension is the better tool

Triton is not the only way to add a kernel. `torch.utils.cpp_extension` builds C++ and CUDA sources ahead of time with `CppExtension`/`CUDAExtension` and `BuildExtension`, or just in time with `load`/`load_inline`. `TORCH_LIBRARY` declares the operator schema, and `TORCH_LIBRARY_IMPL` binds per-backend kernels. The C++ operator then uses the same contract as this chapter: it needs a fake (Meta) implementation, often registered from Python with `torch.library.register_fake("ns::op")`, plus `register_autograd` and `opcheck`.

This sketch follows the official C++ operator tutorial. It is not compiled in this chapter's validation:

```cpp
TORCH_LIBRARY(book_ln, m) {
  m.def("forward(Tensor x, Tensor weight, Tensor bias, float eps)"
        " -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(book_ln, CUDA, m) {
  m.impl("forward", &layer_norm_forward_cuda);
}
```

Choose a C++/CUDA extension in these cases:

- **The code already exists.** You are calling CUDA, CUTLASS, or vendor-library code.
- **Triton lacks the feature.** You need a hardware feature or synchronization pattern that Triton does not expose on your target.
- **You deploy without Python.** You need Python-less deployment through AOTInductor and are not using `triton_op`.
- **You distribute binaries.** You ship them across PyTorch releases. Since PyTorch 2.10, the LibTorch stable ABI can let one wheel serve several releases.

The costs are a compiler toolchain, per-architecture builds, binary and ABI management, and slower iteration. For a fused normalization or elementwise-reduction kernel like this one, Triton is usually the cheaper experiment.

## A testing checklist for custom training operators

Use this list with the input matrix in [appendix B](../appendices/b_correctness_and_benchmark_recipes.md#2-build-an-adversarial-but-focused-input-matrix) and its [forward-and-gradient comparison pattern](../appendices/b_correctness_and_benchmark_recipes.md#4-a-complete-forward-and-gradient-comparison-pattern):

1. **Forward values** against a higher-precision reference, at tile boundaries (minus, at, plus one), width 1, constant rows, and strided, transposed, and batched layouts.
2. **Every gradient** against the same reference, never only `dx`.
3. **`gradcheck` in FP64** on small shapes, if the kernels support FP64. For second-order support, run `gradgradcheck`. Otherwise assert the explicit error that `once_differentiable` or an unregistered backward op produces.
4. **Non-contiguous `grad_output`**: expanded zero-stride, transposed, and sliced.
5. **Empty inputs**, with the defined gradient (empty `dx`, zero affine gradients).
6. **Partial `requires_grad`**: every combination you support, checking that unneeded gradients are `None` and that no kernel runs for them. Also test `no_grad` and `inference_mode`.
7. **Saved-state safety**: an in-place modification after forward must raise, not return stale gradients.
8. **Determinism**: repeat backward and compare bits when the design promises them. Remember that `gradcheck` already checks reentrancy with `nondet_tol=0.0`.
9. **Precision policy**: each supported dtype, mixed parameter dtypes, scalar arguments such as `eps` at the edges of the accumulation dtype, and an autocast region. Assert output and gradient dtypes as well as values.
10. **Registration**: `opcheck` on representative inputs, with and without `requires_grad`, for each supported device and dtype.
11. **Compilation**: `torch.compile(fullgraph=True)`, comparing forward values and gradients with eager. Add dynamic shapes if callers vary them.
12. **Device and stream**: on multi-GPU hosts, inputs on a non-default device. On a GPU, a run on a non-default stream compared against the default stream.
13. **Error contract**: wrong dtype, width, device, and shape fail with clear messages before any launch.

In the interpreter, items 1-9 and 13 can be checked for any design, and items 10-11 only for an opaque `custom_op`. Item 12, `opcheck` and compilation of `triton_op` or direct calls, and every performance claim need a GPU.

## Exercises

1. Derive the backward pass of RMS normalization, `y_i = x_i * r * gamma_i` with `r = (mean(x^2) + eps)^(-1/2)`. Which statistic should forward save, and which kernel changes?
2. Explain why atomic accumulation of `dgamma` breaks bitwise reproducibility. Does the two-stage reduction guarantee identical bits on two different GPU models?
3. For `ln_forward`, what must the fake kernel return for an input created as `torch.randn(128, 8, 768, dtype=torch.bfloat16).transpose(0, 1)`, with FP32 parameters? What goes wrong if it returns `torch.empty_like(x)` for `y`?
4. Using hypothetical sizes of 8,192 rows, `D = 4096`, BF16 `x`/`dy`/`dx`, FP32 workspace, and `G = 64`, estimate the bytes moved by the three-kernel backward. Ignore the weight and statistics. How much would fusing the `dx` and partial kernels save, and what would the fusion cost?
5. Only `bias` requires gradients. Trace what `TritonLayerNorm` computes and saves, and propose two improvements.
6. Why does `_setup_context` mark `mean` and `rstd` non-differentiable, and what would go wrong without it?

### Solutions

1. Let `xhat = x * r` and `g = dy * gamma`. From `dr/dx_j = -r^3 * x_j / D` you get `dxhat_i/dx_j = r * (delta_ij - xhat_i * xhat_j / D)`. Therefore `dx_j = r * (g_j - xhat_j * mean(g * xhat))`, `dgamma_i = sum over rows of dy * xhat`, and there is no `dbeta` unless the model adds a bias. Forward saves only `rstd`. In the `dx` kernel, the mean subtraction and the `c2 = mean(g)` term disappear. The two-stage affine reduction is unchanged except for the missing bias accumulator. The derivation follows the RMSNorm paper's definition. Do not substitute RMSNorm for LayerNorm in a model trained with the latter.
2. Floating-point addition is not associative, so the sum depends on its grouping. With atomics, the order in which row programs reach each address depends on scheduling, which varies from run to run. The standard-library example shows how much the order matters. The two-stage design fixes the grouping from the shape and constants alone, so runs on the same GPU, software stack, and configuration produce identical bits. On a different GPU model or compiler version, the compiler may build a different reduction tree inside a tile or contract operations differently. Cross-platform bitwise equality is therefore not promised. Close numerical agreement is still expected.
3. The function should return:

   - `y` with shape `(8, 128, 768)`, dtype BF16, and contiguous strides `(98304, 768, 1)`, on `x`'s device.
   - `mean` and `rstd`, each with shape `(1024,)`, dtype FP32, and stride `(1,)`.

   The fake kernel must not read values or create shapes that depend on values. `empty_like(x)` would preserve the transposed strides `(768, 6144, 1)` and disagree with the real contiguous output. `opcheck`'s `test_faketensor` fails. In a compiled graph, later operations could be planned for the wrong layout.
4. Each BF16 tensor of `8192 * 4096` elements is 64 MiB. The `dx` kernel reads `x` and `dy` and writes `dx`, moving 192 MiB. The partial kernel reads `x` and `dy` again (128 MiB) and writes two `64 * 4096` FP32 buffers (2 MiB). The final kernel reads 2 MiB and writes 32 KiB. The total is about 324 MiB, about 452 MiB if `dy` must first be made contiguous. Fusing the partial sums into a row-block `dx` kernel removes the second 128 MiB read, about 40% of the bytes. This is an illustrative model, not a speedup prediction. The cost is that each fused program must own a block of whole rows and keep `D`-wide FP32 accumulators for both affine gradients live while it processes them. That raises register pressure, and for large `D` it forces an inner column loop or a different tiling.
5. Forward runs the full kernel and saves `x`, `weight`, `mean`, and `rstd`. Backward skips the `dx` kernel and runs both reduction kernels, which compute `dgamma` and then discard it. Improvement one: pass `constexpr` flags so the partial kernel skips loading `x`, `mean`, and `rstd` and skips the `dgamma` sum when only `dbeta` is needed. Improvement two: in the `ctx` style, `ctx.needs_input_grad` is already available inside `forward`. Saving `x` is unnecessary when neither `x` nor `weight` needs a gradient, because `dbeta` is just a column sum of `dy`. Skipping it can release a large activation earlier.
6. `_backward` ignores the incoming gradients for `mean` and `rstd`. If they were differentiable outputs and a caller used them in a loss, their contribution would silently disappear from `dx`. Marking them non-differentiable makes the contract explicit: they do not require gradients, and autograd never routes gradient through them. The alternative is to implement their real vector-Jacobian products.

## Summary

A training operator is a forward kernel plus a set of explicit contracts. Here those contracts were:

- **Derived gradients.** The layer-norm backward was derived and tested against FP64 references and `gradcheck`.
- **Saved state.** Saving per-row statistics is cheap, and it keeps backward consistent with forward.
- **Ownership.** Affine gradients need a cross-row reduction. A two-stage reduction with uniquely owned partial sums is deterministic for a fixed configuration. Atomics and lock-based accumulation trade that determinism for less code or less traffic.
- **Autograd details.** The `autograd.Function` handles `needs_input_grad`, contiguous gradients, version-checked saved tensors, and an explicit double-backward error.
- **Registration.** `torch.library` gives the operator a compiler-visible metadata contract: fake kernels, accurate `mutates_args`, `register_autograd`, and `opcheck`.
- **Integration choices.** `triton_op` lets Inductor see the Triton kernels, and `custom_op` keeps the implementation opaque.
- **Precision.** AMP is a stated policy at the operator boundary, not something autocast infers.

## Official reading

- [Triton layer-normalization tutorial (forward and backward)](https://github.com/triton-lang/triton/blob/main/python/tutorials/05-layer-norm.py)
- [PyTorch custom operators landing page](https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html) and [Python custom operators tutorial](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html)
- [`torch.library` API: `custom_op`, `triton_op`, `wrap_triton`, `register_fake`, `register_autograd`, `register_autocast`, `opcheck`](https://docs.pytorch.org/docs/stable/library.html)
- [The Custom Operators Manual](https://docs.pytorch.org/docs/main/notes/custom_operators.html)
- [Using user-defined Triton kernels with `torch.compile`](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html)
- [Extending PyTorch: custom `autograd.Function`](https://docs.pytorch.org/docs/stable/notes/extending.html) and [extending `torch.func` with `autograd.Function`](https://docs.pytorch.org/docs/stable/notes/extending.func.html)
- [Gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)
- [Autocast and custom autograd functions](https://docs.pytorch.org/docs/stable/notes/amp_examples.html#autocast-and-custom-autograd-functions) and the [AMP autocast op reference](https://docs.pytorch.org/docs/stable/amp.html)
- [CUDA semantics: stream semantics of backward passes](https://docs.pytorch.org/docs/stable/notes/cuda.html#stream-semantics-of-backward-passes)
- [Custom C++ and CUDA operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)
- Ba, Kiros, and Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450); Zhang and Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
