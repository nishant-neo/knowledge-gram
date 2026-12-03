---
title: "17 - Fusion, Softmax, and Normalization"
tags: [triton, fusion, softmax, normalization]
---

# 17. Fusion, softmax, and normalization

[Contents](../README.md) | [Previous](./16_triton_memory_and_reductions.md) | [Next](./18_triton_matmul_and_tuning.md)

In [chapter 16](./16_triton_memory_and_reductions.md), every row reduced to one sum. Now the row statistic is an intermediate: use it to transform every original value and write a full row back. Start by tracing what the GPU would otherwise store between operations. Then work through softmax by hand, reuse the same reasoning for layer normalization, and check what changes when the row no longer fits in one tile.

## Fusion is a liveness transformation

**Fusion** combines work that might otherwise run in separate kernels. **Liveness** describes how long a value must remain available for later work. Suppose finishing an operation requires `y = (x + 2) * 3`. Separate kernels can store `u = x + 2` to device memory and read `u` back for the multiplication. A fused kernel can compute `u`, multiply it, and write only `y`; `u` no longer has to survive between launches.

An unfused expression can write an intermediate to device memory and read it again in the next kernel. A fused implementation may keep it in registers or other on-chip resources. It can eliminate a launch and two full-tensor transfers for that intermediate.

The trade-off is that more values can be live at once. **Register pressure** is the demand for the fast storage used by threads to hold live values; when it is too high, the compiler may move some values into slower memory (a **spill**). High register or shared-memory use can also limit how many groups of threads run at once. A fused kernel that spills intermediates back to memory can lose the benefit you expected.

Before fusing, identify:

1. The input/output traffic that is unavoidable.
2. The intermediate traffic that might disappear.
3. The reductions or dependencies that constrain the schedule.
4. The extra values that must remain live.
5. Whether the production baseline already performs comparable fusion.

## Stable softmax: derive before implementing

**Softmax** turns a row of scores into weights that sum to one. Exponentiate each score to make the weight positive, then divide each exponential by their sum. To keep the exponentials from overflowing, subtract the largest score before taking them:

$$
m=\max_i x_i,\qquad
e_i=\exp(x_i-m),\qquad
y_i=\frac{e_i}{\sum_j e_j}.
$$

For `[1000, 1000, 999]`, exponentiating directly would overflow common floating-point formats. Subtracting $1000$ gives `[0, 0, -1]`: the exponentials are $[1, 1, e^{-1}]$, so the weights are approximately `[0.422, 0.422, 0.155]`. Subtracting the same value from each input contributes the same factor to numerator and denominator, which cancels. The largest shifted exponent is zero, so its exponential is exactly one.

Read the complete [softmax lab](../labs/01_triton_vector_add_softmax.md). Its implementation loads one row into a padded tile, reduces to a maximum, computes exponentials, reduces to a denominator, and writes normalized values.

The masked load uses negative infinity. This is correct for finite valid inputs because invalid lanes cannot change the maximum and their exponentials contribute zero. A fully masked or non-finite row requires a separate policy: `-inf - -inf` produces NaN, not a meaningful distribution.

For a naive sequence of framework operations on an `(M, N)` matrix, the official tutorial estimates roughly `8MN + 4M` element transfers across reads and writes. An ideal fused forward pass can approach `2MN` useful transfers: read the input and write the output.

That traffic ratio is not a promised speedup against `torch.softmax`. The latter is already an optimized operator, and arithmetic, launch costs, cache behavior, and resource limits remain.

## Layer normalization: a second reduction pattern

**Layer normalization** centers a row around its mean, scales it using its variance, then applies a learned per-feature multiplier $\gamma_i$ and bias $\beta_i$. A small positive $\epsilon$ prevents division by zero for a constant row. For a row with `D` features:

$$
\mu=\frac{1}{D}\sum_i x_i,\qquad
v=\frac{1}{D}\sum_i(x_i-\mu)^2,
$$

$$
y_i=(x_i-\mu)(v+\epsilon)^{-1/2}\gamma_i+\beta_i.
$$

The variance denominator is `D`, not `D-1`, matching the usual layer-normalization definition.

The two-pass centered formula is preferable to blindly using `mean(x*x) - mean(x)^2`, which can lose accuracy through cancellation. There are also numerically robust parallel algorithms such as Welford's method; their implementation and performance depend on the target.

Padding needs special care. Loading invalid lanes as zero makes the first sum correct, but after subtracting the mean those lanes become `-mu`. Mask them back to zero before the sum of squares.

**Predict.** For the row `[2, 2, 2]` in a four-lane tile, what variance would you get if you divide by the real width but forget to remask after centering?

<details markdown="1">
<summary>Check what survives the subtraction</summary>

The mean is two. Subtracting it leaves `[0, 0, 0, -2]`, so the sum of squares incorrectly gives four and the variance becomes $4/3$. With the last lane masked back to zero, the variance is zero and the result is just the learned bias. The script's constant rows test this exact failure mode.

</details>

## Complete forward-only layer-normalization example

This standalone script needs PyTorch and Triton, plus a supported GPU for real execution; with `TRITON_INTERPRET=1` it runs on the CPU as a logic check of indexing, padding, and numerics, not of GPU compilation or performance. Its contract is FP32 input/weights/bias, finite ordinary-magnitude values, 1-4,096 columns, arbitrary input strides, contiguous one-dimensional affine parameters, positive finite epsilon, and no gradients. It returns a distinct contiguous FP32 tensor.

The width cap and launch settings are teaching choices. This implementation is not a replacement for a general production normalization operator.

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
def _norm_rows(
    X, W, B, Y, stride_r, stride_c, width, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK).to(tl.int64)
    valid = col < width
    x = tl.load(
        X + row * stride_r + col * stride_c, mask=valid, other=0.0
    ).to(tl.float32)
    mean = tl.sum(x, axis=0) / width
    centered = tl.where(valid, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / width
    inv_std = tl.rsqrt(variance + eps)
    weight = tl.load(W + col, mask=valid, other=1.0)
    bias = tl.load(B + col, mask=valid, other=0.0)
    result = centered * inv_std * weight + bias
    tl.store(Y + row * width + col, result, mask=valid)


def layer_norm_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    if x.ndim != 2 or x.device.type != DEVICE.type:
        raise ValueError(f"Expected a 2D {DEVICE.type} input.")
    rows, width = x.shape
    if not 1 <= width <= 4096:
        raise ValueError("Expected 1-4096 columns.")
    tensors = (x, weight, bias)
    if any(t.dtype != torch.float32 for t in tensors):
        raise TypeError("All tensors must have dtype float32.")
    if any(t.device != x.device for t in tensors):
        raise ValueError("All tensors must share a device.")
    if weight.shape != (width,) or bias.shape != (width,):
        raise ValueError("Affine parameters must match the feature width.")
    if not weight.is_contiguous() or not bias.is_contiguous():
        raise ValueError("Affine parameters must be contiguous.")
    if any(t.requires_grad for t in tensors):
        raise ValueError("This example implements forward only.")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")
    out = torch.empty((rows, width), device=x.device, dtype=torch.float32)
    if rows > 0:
        with _device_guard(x):
            _norm_rows[(rows,)](
                x, weight, bias, out, x.stride(0), x.stride(1), width, eps,
                BLOCK=triton.next_power_of_2(width),
                num_warps=4,
            )
    return out


if __name__ == "__main__":
    if not INTERPRET and not torch.cuda.is_available():
        raise RuntimeError(
            "Run on a supported CUDA/ROCm GPU, or set TRITON_INTERPRET=1 "
            "for a CPU logic check."
        )
    torch.manual_seed(17)
    for width in (1, 33, 257, 1000):
        weight = torch.randn(width, device=DEVICE)
        bias = torch.randn(width, device=DEVICE)
        random_input = torch.randn((7, 2 * width), device=DEVICE)[:, ::2]
        constant_input = torch.full((7, width), 3.0, device=DEVICE)
        for x in (random_input, constant_input):
            expected = torch.nn.functional.layer_norm(
                x, (width,), weight, bias, eps=1e-5
            )
            actual = layer_norm_forward(x, weight, bias)
            torch.testing.assert_close(
                actual, expected, rtol=1e-4, atol=1e-5
            )
    mode = "Triton interpreter on CPU" if INTERPRET else "GPU"
    print(f"Layer-normalization forward checks passed ({mode}).")
```

The constant-row case tests the epsilon path and the absence of spurious variance from padding. The sliced input tests that the address formula uses both strides.

## What training would additionally require

Forward correctness is not backward correctness. If `g_i = dy_i * gamma_i` and `xhat_i = (x_i-mu)*inv_std`, an input-gradient formula is:

$$
dx_i=\mathrm{inv\_std}\left(
g_i-\operatorname{mean}(g)-\hat{x}_i\operatorname{mean}(g\hat{x})
\right).
$$

The affine gradients sum across rows:

$$
d\gamma_i=\sum_r dy_{r,i}\hat{x}_{r,i},
\qquad d\beta_i=\sum_r dy_{r,i}.
$$

That changes the ownership problem. One program per row can compute its input gradient, but many rows contribute to each affine parameter gradient. A second-stage reduction or a carefully designed atomic strategy is needed.

You must also decide whether to save mean/inverse-standard-deviation or recompute them, integrate correctly with autograd/operator registration, preserve stream and aliasing semantics, and validate gradients against a suitable reference. Supporting compilation may require additional registration/metadata behavior.

The wrapper above rejects tensors requiring gradients rather than silently returning an untracked training result. [Chapter 20](./20_triton_backward_and_custom_ops.md) completes this path for layer normalization: backward kernels for these formulas, a two-stage affine-gradient reduction, `torch.autograd.Function` integration, custom-operator registration for `torch.compile`, and gradient checks. [Lab 02](../labs/02_triton_reductions_and_layernorm.md) gives guided practice with the same normalization reductions.

## Online softmax and attention: a route beyond whole-row tiles

**Online softmax** builds the row statistics incrementally, as each block arrives. Suppose two singleton blocks contain `2` and `5`. Each has a local exponential sum of one because each subtracts its *own* maximum. Adding the two ones would put their exponentials on the wrong scale: relative to the global maximum of five, the first contributes $e^{-3}$, not one. For two nonempty finite blocks with maxima `m_a, m_b` and local exponential sums `l_a, l_b`, combine their statistics:

$$
m=\max(m_a,m_b),\qquad
l=e^{m_a-m}l_a+e^{m_b-m}l_b.
$$

This lets normalization statistics be built from chunks without keeping an entire long row live. To produce ordinary softmax outputs, a second pass over inputs can use the completed statistics.

Attention can go further: maintain a similarly rescaled weighted-value accumulator while streaming score blocks. This is a key idea behind avoiding full materialization of the quadratic score/probability matrices.

The formula alone is not a complete attention kernel. Masks, numerical policy, dropout, causal boundaries, value accumulation, scheduling, and backward all matter. Use the supported SDPA path described in [chapter 12](./12_inference_attention_and_quantization.md) before attempting a custom attention implementation. [Chapter 22](./22_triton_fused_attention.md) develops this online-softmax recurrence into a fused-attention kernel and tests it against SDPA.

RMS normalization is another related operation, but omits mean subtraction. Substituting it for layer normalization changes the model unless that is already the model's intended architecture.

## Exercises

1. In a width-33 layer-normalization tile padded to 64, how many lanes must be excluded from the centered sum of squares?
2. Why can fusion reduce useful device traffic yet increase wall time?
3. Does agreement of forward outputs justify using this wrapper for training?
4. Explain what information must be rescaled when combining online softmax blocks.

### Solutions

1. Thirty-one. They must contribute zero after centering, not merely have been loaded as zero.
2. Increased live state can cause spills, lower useful occupancy, longer dependencies, or more instruction work. The baseline may already be fused.
3. No. The wrapper has no registered backward and explicitly rejects gradients. Backward formulas, reductions, integration, and tests are separate requirements.
4. The previous exponential sum must be expressed relative to the new common maximum. In attention, the weighted-value accumulator must be rescaled consistently as well.

## Summary

Fusion is valuable when it removes real intermediate traffic without creating worse resource pressure. Derive normalization identities, padding, precision, and backward obligations before optimizing the schedule.

## Official reading

- [Fused softmax tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/02-fused-softmax.py)
- [Layer-normalization tutorial, including backward](https://github.com/triton-lang/triton/blob/main/python/tutorials/05-layer-norm.py)
- [Scaled dot-product attention API](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
