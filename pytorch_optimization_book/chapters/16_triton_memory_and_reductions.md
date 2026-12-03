---
title: "16 - Triton Memory and Reductions"
tags: [triton, memory, strides, reductions]
---

# 16. Triton memory and reductions

[Contents](../README.md) | [Previous](./15_triton_programming_model.md) | [Next](./17_triton_fusion_and_normalization.md)

Last chapter, one program added several pairs of numbers and wrote several results. Here one program reads several numbers and writes **one** result: the sum of a row. Start by finding the numbers in memory, then decide what the extra positions in a padded tile contribute. Those two decisions tell you what to check in the runnable row-sum script before worrying about GPU speed.

## From logical coordinates to pointer tensors

A two-dimensional tensor lets us name elements by row and column, but storage is a sequence. Its **stride** in a dimension tells us how many storage elements to step to move one position in that dimension. With `X` the pointer to the tensor's first logical element, the address of `(r, c)` is:

$$
\mathrm{address}(r,c)=X+r s_0+c s_1,
$$

where strides are measured in elements. For a slice selecting every second column, `s_1` can be 2. For a transpose, the original row/column roles exchange.

For example, store `[[0, 1, 2, 3], [4, 5, 6, 7]]` contiguously, then take every second column. You see `[[0, 2], [4, 6]]`, with strides `(4, 2)`. Element `(1, 1)` is at offset $1\cdot4+1\cdot2=6$, not offset 3 as it would be in a contiguous two-by-two tensor. The shape tells you which coordinates exist; the strides tell you where to look for them.

Triton expressions can construct an entire tensor of pointers. A row-index vector shaped `(BM, 1)` and a column-index vector shaped `(1, BN)` broadcast to a `(BM, BN)` address tile.

This makes pointer construction resemble tensor algebra, but the result is addresses, not automatically safe reads. The load/store mask must reflect every dimension that can be out of range.

For a 2D boundary tile, a common validity expression is the conjunction of a row condition and a column condition. Masking columns alone is insufficient if the launch includes extra rows.

## Layout correctness and layout performance are separate

A stride-aware kernel can correctly process a transpose while using memory inefficiently. Nearby logical columns may be far apart physically. **Coalescing** means combining nearby workers' memory accesses into fewer hardware transactions. Reading offsets `0, 1, 2, 3` and reading `0, 32, 64, 96` both fetch four values, but the second set is spread out and can require more transactions. The compiler cannot always fix an unfavorable access pattern without additional work.

You have three broad choices:

1. Support general strides and accept variable performance.
2. Specialize for a small set of important layouts.
3. Materialize a preferred layout and amortize the copy over later uses.

The third option is not free. Include the copy in the measurement unless a production caller already guarantees the transformed layout.

For a tensor reused many times, preprocessing can pay off. For a one-time reduction, an extra full read/write copy may cost more than it saves.

## Reductions need algebraic identities

A **reduction** combines many values into fewer values. An **identity** is a value that does not change the result when included, such as adding zero to a sum. Use the reduction's identity to fill invalid lanes:

| Reduction | Identity for padded lanes |
| --- | --- |
| Sum | 0 |
| Product | 1 |
| Maximum of finite values | Negative infinity |
| Minimum of finite values | Positive infinity |

Padding a row to a power of two does not increase its true number of elements. Sum first, then divide by the real width for a mean.

**Predict.** A row `[-5, -2, -8]` occupies a four-lane tile. If the skipped load gives back zero, what sum, mean, and maximum will you get?

<details markdown="1">
<summary>Check whether zero is neutral</summary>

The sum stays $-15$, and the mean is $-5$ if you divide by three. But a maximum over the padded tile gives $0$ instead of $-2$. For maximum, fill the last lane with negative infinity. The mask tells the kernel which memory not to touch; the fill value tells the arithmetic what to do with that position.

</details>

The reduction axis belongs to the **logical loaded tile**, not the original PyTorch tensor. A program that loads one row as a 1D tile reduces axis 0, even though a framework row reduction would use `dim=1`.

## Complete example: strided row sums

This standalone script supports finite FP32 2D inputs, 1-4,096 columns, arbitrary PyTorch input strides, zero rows, and distinct contiguous outputs. It is forward-only. The width cap is a teaching choice, not a universal Triton limit. It runs on a supported GPU, or on the CPU with `TRITON_INTERPRET=1` as a logic check that does not validate GPU compilation, resource use, or speed ([chapter 15](./15_triton_programming_model.md#read-the-complete-introductory-lab) states the convention).

Index expressions use 64-bit arithmetic before stride multiplication. This is a conservative correctness choice for general strides; narrower indexing can be a measured specialization where its range is proved safe.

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
def _sum_rows(X, Y, stride_r, stride_c, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK).to(tl.int64)
    values = tl.load(
        X + row * stride_r + col * stride_c,
        mask=col < width,
        other=0.0,
    )
    total = tl.sum(values.to(tl.float32), axis=0)
    tl.store(Y + row, total)


def row_sum(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2 or x.device.type != DEVICE.type:
        raise ValueError(f"Expected a 2D {DEVICE.type} tensor.")
    if x.dtype != torch.float32:
        raise TypeError("This example accepts float32 only.")
    if x.requires_grad:
        raise ValueError("This example is forward-only.")
    rows, width = x.shape
    if not 1 <= width <= 4096:
        raise ValueError("Expected 1-4096 columns.")
    out = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows > 0:
        with _device_guard(x):
            _sum_rows[(rows,)](
                x, out, x.stride(0), x.stride(1), width,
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
    torch.manual_seed(16)
    for rows, width in ((0, 33), (1, 1), (3, 33), (7, 1000)):
        base = torch.randn((rows, 2 * width), device=DEVICE)
        x = base[:, ::2]
        torch.testing.assert_close(
            row_sum(x), x.sum(dim=1), rtol=1e-4, atol=1e-5
        )
    x = torch.randn((33, 7), device=DEVICE).T
    torch.testing.assert_close(
        row_sum(x), x.sum(dim=1), rtol=1e-4, atol=1e-5
    )
    mode = "Triton interpreter on CPU" if INTERPRET else "GPU"
    print(f"Row-sum checks passed ({mode}).")
```

The output store needs no lane mask: each launched program owns exactly one valid output scalar. The input load needs a column mask because the padded width can exceed the true width.

For a contiguous input, `stride_c` is 1, so Triton's default value specialization (see [chapter 15](./15_triton_programming_model.md#specialization-is-a-performance-and-operational-trade-off)) compiles it as a constant and the compiler can see unit-stride column accesses. A sliced input with stride 2 uses a different compiled variant; both are correct.

The host deliberately avoids a per-call finite-value scan; finite inputs are a stated value-domain precondition. Production APIs should specify non-finite behavior and test it deliberately instead of treating accidental results as a policy.

## Why reduction order matters

Floating-point addition is not associative: changing the parentheses can change the answer. In FP32, `(1e8 + 1) - 1e8` rounds to zero, while `(1e8 - 1e8) + 1` is one. A sequential CPU sum, a tree reduction across workers, and a multi-stage GPU reduction may group terms differently.

FP32 accumulation helps but does not restore exact real arithmetic. Cancellation can make relative error especially misleading near zero, which is why absolute tolerance matters. Validate difficult value distributions, not only positive random inputs.

If strict reproducibility is required, the algorithm and allowed operation order become part of the contract. Do not assume a numerically close atomic reduction is bitwise deterministic.

## Reducing beyond one convenient tile

One program per entire row works well only within resource limits. With a wide row, each program may need so many registers to hold values that fewer groups of threads can be active at once (lower **occupancy**). A **hierarchical reduction** splits the row into chunks: for `[2, 5, 1, 4]`, two programs write `7` and `5`, and the next stage reads only those partial sums to produce `12`.

```text
Stage 1:
    each program reduces one input chunk
    each program writes one uniquely owned partial result

Stage 2:
    one or more programs reduce those partial results
    repeat levels if necessary
```

Launch stages in an appropriately ordered stream so later stages observe completed earlier writes. A separate kernel launch provides a dependency boundary; there is no need to invent a global spin barrier inside an ordinary kernel.

Scratch memory costs capacity and traffic. A second launch costs latency. These costs can still be worthwhile when they permit much better parallelism or avoid spills.

Atomics are another option, but need careful analysis:

- Initialize the destination to the correct identity, not uninitialized memory.
- Expect contention when many programs update the same location.
- Specify numerical/reproducibility expectations.
- Do not confuse an atomic update with a general-purpose grid barrier.

For moderate row reductions, unique ownership often gives a simpler and more reliable starting point. [Lab 02](../labs/02_triton_reductions_and_layernorm.md) gives hands-on practice with reductions and layer normalization, and [chapter 21](./21_triton_advanced_patterns.md) applies partial-result reasoning to split-K matrix multiplication and persistent kernels.

## Resource trade-offs you can predict

For a row width just above a power of two, padding can nearly double the logical tile. Width 2,049 rounds to 4,096. The valid input count increases by one relative to 2,048, but the logical resource footprint can change sharply.

This is a reason to benchmark boundary-adjacent widths rather than only powers of two. It is also a reason not to extrapolate one shape's optimal `num_warps` to every width. [Chapter 19](./19_triton_debugging_and_profiling.md) covers inspecting compiled kernels and profiling them, so resource hypotheses like these can be checked rather than guessed.

Strides can also change the result: the same shape with contiguous columns and a transpose can have very different transactions. The experiment matrix should therefore cross shape, dtype, layout, and target rather than vary only total element count.

## Exercises

1. Derive the address of `(3, 5)` for strides `(100, 2)`. What changes if elements are FP16 rather than FP32?
2. Why is loading padded lanes as zero insufficient for computing a variance from `(x - mean)^2`?
3. Explain why 2,049 columns can behave differently from 2,048 despite almost equal useful work.
4. A multi-stage reduction writes partials to `torch.empty`. Is that necessarily wrong?

### Solutions

1. The element offset is `3*100 + 5*2 = 310`. The typed-pointer offset is still 310; the byte displacement changes with element size.
2. Invalid lanes become `-mean` after subtraction and contribute `mean^2`. Mask the centered values back to zero before the sum of squares.
3. A next-power-of-two implementation doubles its tile width and may change register use, worker distribution, occupancy, or spills.
4. No, if every partial consumed by the next stage is definitely written first. It is wrong to atomically add into uninitialized entries or consume unwritten partials.

## Summary

Strides define addresses, masks define valid accesses, and reduction identities define valid padding. These three ideas should be proved together before tuning a reduction.

## Official reading

- [Triton vector addition](https://github.com/triton-lang/triton/blob/main/python/tutorials/01-vector-add.py)
- [Triton fused softmax](https://github.com/triton-lang/triton/blob/main/python/tutorials/02-fused-softmax.py)
- [Triton layer normalization](https://github.com/triton-lang/triton/blob/main/python/tutorials/05-layer-norm.py)
