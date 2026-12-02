---
title: "05. Tensor layouts and vectorization"
tags: [pytorch, optimization, tensors, layout, vectorization]
---

# 05. Tensor layouts and vectorization

[Book](../README.md) | [Previous](./04_profiling_and_diagnosis.md) | [Next](./06_autograd_and_training_loops.md)

In [chapter 04](./04_profiling_and_diagnosis.md), the row-by-row classifier needed a `stack` to put its results into one tensor. Stacking creates a new set of stored values. But when we wrote `features @ weight.T` in [chapter 01](./01_execution_and_autograd_runtime.md), did `.T` also copy the weights? Usually it doesn't: a transpose can keep the values in place and tell PyTorch to read them in a different order.

We'll first trace a tiny tensor by hand, then use the same reasoning to decide when reshaping copies and why broadcasting can still create a large result. The important distinction is between **viewing the same stored values differently** and **allocating space for new values**.

Examples use APIs available since PyTorch 2.9 and were re-run on PyTorch 2.15 (CPU). Standalone examples require PyTorch and run on CPU; they are illustrations and correctness checks, not measured performance results.

## 5.1 Shape describes coordinates; strides describe addresses

**A stride tells you how many storage slots to move when you increase one index by 1 and leave the other indices unchanged.** There's one stride per dimension. Shape tells you how many rows and columns you can index; strides tell you where to find their values in memory. PyTorch reports strides in **elements**, not bytes.

Imagine the three rows below laid out one after the other in memory. Which value is one column to the right of `5`? Which is one row below it?

```text
0  1  2  3
4  5  6  7
8  9 10 11
```

These numbers are stored as one flat sequence: `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11`. Starting at `5`, moving right takes one storage slot (to `6`); moving down takes four (to `9`). PyTorch lists the row stride first and the column stride second, so this tensor's `.stride()` returns `(4, 1)`.

Now transpose the table. The first row becomes `0, 4, 8`. Moving right now takes four slots, and moving down takes one. The shape changes from `(3, 4)` to `(4, 3)`, and the strides swap from `(4, 1)` to `(1, 4)`. **The flat sequence in memory hasn't moved.** Only the instructions for finding a value have changed.

Try finding `6` both ways, counting from storage slot zero:

| Tensor | Where `6` appears | How to find its storage slot |
| --- | --- | --- |
| Original | `[1, 2]` | `1 × 4 + 2 × 1 = 6` |
| Transpose | `[2, 1]` | `2 × 1 + 1 × 4 = 6` |

Both indices reach the **same storage slot**. The code below tests this by changing that slot through the transpose and checking the original.

More generally, a dense strided tensor can start partway into its storage. That starting slot is its **storage offset**. In the following formula, $i_k$ is the index along dimension $k$ and $s_k$ is its stride. Multiply the resulting slot number by the element size to get a byte offset:

$$
\text{storage base}+\text{element size}\left(\text{offset}+\sum_k i_k s_k\right).
$$

**Standalone example - aliasing versus packing:**

```python
import torch

base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
transposed = base.permute(1, 0)
cropped = base[:, 1:]
packed = transposed.contiguous()
flattened = transposed.reshape(-1)

assert transposed.shape == (4, 3)
assert transposed.stride() == (1, 4)
assert cropped.storage_offset() == 1
assert cropped.stride() == (4, 1)
assert flattened.tolist() == [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]

transposed[2, 1] = -6
assert base[1, 2].item() == -6
assert packed[2, 1].item() == 6
```

`permute` changes the coordinate interpretation, not physical storage. Basic slicing also returns views. Here the crop has a gap between consecutive logical rows, so it is not contiguous even though each row is contiguous. A small view can keep a large backing allocation alive; revisit this when diagnosing [memory lifetimes](./09_memory_and_checkpointing.md).

Contiguity is relative to a memory format, not a synonym for validity. Many operators accept strided inputs directly. A matrix library may handle a transpose efficiently, while an unrelated kernel may require packing. Inspect the consuming operator and its trace before adding `.contiguous()` everywhere.

## 5.2 `view`, `reshape`, and the price of an innocent expression

`view` requires a stride-compatible reinterpretation and fails rather than copying. For dimensions being merged, the usual compatibility condition is $s_i=s_{i+1}n_{i+1}$, with additional flexibility for size-one dimensions. The transpose above cannot become a one-dimensional view in its logical iteration order.

`reshape` expresses the desired logical shape and may return either a view or a copy. Do not make correctness depend on which occurs. `.contiguous()` returns the original tensor when it already satisfies the requested format; otherwise it copies. Neither method guarantees independent storage in every case. Use `clone()` when independence itself is required.

Suppose packing reads and writes $S$ bytes once. Its minimum traffic is roughly $2S$, before allocation and launch overhead. If it saves $\Delta T$ on each of $R$ consumers, the conversion is worthwhile only when its measured cost is below $R\Delta T$. Repacking the same tensor inside every consumer destroys that amortization. Conversely, preserving an awkward layout indefinitely may cost more than one deliberate conversion.

Aliasing is also a semantic constraint. Mutating a view mutates its base. During differentiation, overwriting a value needed by backward can trigger version-counter errors. Removing those checks with `.data` is not an optimization; it risks changing the derivative.

## 5.3 Broadcasting avoids replicated inputs, not necessarily large outputs

Broadcasting aligns dimensions from the right; compatible dimensions are equal or one has size one. `expand` represents repeated reads with zero strides, without allocating repeated elements. `repeat` materializes copies. Writing through an expanded view is unsafe when several logical positions share an address; clone before independent writes.

For $X\in\mathbb{R}^{N\times D}$ and $Y\in\mathbb{R}^{M\times D}$, the eager expression `(X[:, None, :] - Y[None, :, :]).square().sum(-1)` generally creates an $NMD$ intermediate. Broadcasting the inputs does not eliminate that difference tensor.

**Worked storage budget:** $N=1024$, $M=4096$, $D=128$, FP32. Inputs occupy 2.5 MiB together, but one broadcast difference occupies **2 GiB**. The final distance matrix occupies only 16 MiB. Squaring can create another large temporary in eager execution.

The identity

$$
\|x-y\|^2=\|x\|^2+\|y\|^2-2x^\mathsf{T}y
$$

replaces that three-dimensional intermediate with matrix multiplication and two-dimensional results.

**Integration fragment - returns raw squared-distance estimates.** Inputs must be finite, same-device, same-dtype floating tensors with shapes `(N, D)` and `(M, D)`. This is not a cancellation-resistant replacement for every application.

```python
import torch

def squared_distances(x, y):
    x_norm = x.square().sum(dim=1, keepdim=True)
    y_norm = y.square().sum(dim=1).unsqueeze(0)
    return x_norm + y_norm - 2 * (x @ y.T)
```

For nearly identical large vectors, subtracting large norms can lose the small distance or produce a negative estimate. Clamping to zero changes boundary behavior and potentially gradients. Validate close neighbors, ties, and downstream ranking under the [precision contract](./07_precision_and_amp.md). Tiling direct differences is an alternative when stability matters more than this algebraic reformulation.

Advanced indexing and `gather` are different from broadcasting: they select values and materialize an output. Irregular indices can produce scattered reads, and backward must accumulate contributions when indices repeat. A compact index tensor does not imply cheap memory access. Basic slices, indexed selection, and full copies should therefore appear as separate categories in a cost model.

## 5.4 Vectorization is a change in execution structure

Replacing a Python loop over examples with batched tensor operations can reduce dispatches and expose parallel work. It can also increase live intermediate storage. Compare the complete operation, including reductions, packing, and backward--not just the absence of a `for` statement.

`torch.func.vmap` lifts a single-example tensor function over a batch dimension. It uses batching rules rather than launching a separate Python invocation for every example.

**Standalone example - an explicit batch formula and a mapped function:**

```python
import torch

def row_energy(row):
    return row.sin().square().sum()

samples = torch.randn(8, 16)
mapped = torch.func.vmap(row_energy, chunk_size=4)(samples)
batched = samples.sin().square().sum(dim=-1)
torch.testing.assert_close(mapped, batched)
```

Use `in_dims=None` for arguments shared across examples. `chunk_size` limits how many examples are processed together, trading batching opportunity for intermediate memory; the complete output still needs storage.

The function must respect transform limitations. Tensor-dependent Python branches, `.item()`, ragged outputs such as per-row `nonzero`, and unsupported mutation cannot simply be lifted. Python side effects occur per transformed invocation, or per chunk, not reliably per logical example. Random PyTorch operations require an explicit policy: `"same"`, `"different"`, or the default `"error"`. This policy does not control Python or NumPy randomness. For per-example derivatives, compose `torch.func.grad` with `vmap` rather than putting arbitrary `backward()` calls inside the mapped function.

## 5.5 Channels-last is a physical layout, not renamed dimensions

For logical `(N, C, H, W)`, ordinary contiguous strides are `(CHW, HW, W, 1)`; channels-last strides are normally `(HWC, 1, WC, C)`. The logical channel dimension remains dimension one. `permute(0, 2, 3, 1)` instead changes the logical shape to NHWC and is not interchangeable with selecting `torch.channels_last`.

**Standalone example - preserve convolution semantics while changing storage:**

```python
import torch

conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1).eval()
images = torch.randn(2, 3, 16, 16)
with torch.no_grad():
    expected = conv(images)
    conv.to(memory_format=torch.channels_last)
    converted = images.to(memory_format=torch.channels_last)
    actual = conv(converted)
assert converted.shape == images.shape
assert converted.is_contiguous(memory_format=torch.channels_last)
torch.testing.assert_close(actual, expected)
```

Convolution backends on some CPUs and GPUs can exploit this layout, particularly with supported reduced-precision kernels. Unsupported operators can interrupt layout propagation or add conversions. Size-one dimensions can make format checks ambiguous; prefer explicit `.to(memory_format=...)` when choosing a format. Measure a representative chain with both input and weight conversion costs accounted for, not an isolated favorable convolution.

## Exercises with solutions

1. A contiguous `(2, 3, 4)` tensor is permuted to `(2, 4, 3)`. Find its strides and the storage element for index `(1, 3, 2)`.

   **Solution:** Strides become `(12, 1, 4)`. The offset is $12+3+8=23$. Flattening the final two dimensions in this order is not a simple view.

2. Budget one FP32 broadcast difference for `N=256`, `M=512`, `D=64`, then its reduced output.

   **Solution:** The difference needs $256\cdot512\cdot64\cdot4=32$ MiB; the output needs 0.5 MiB. Include additional eager temporaries and saved tensors before declaring the operation memory-safe.

3. Why cannot `vmap` directly batch a function returning only each row's positive entries?

   **Solution:** Rows can return different lengths, so there is no rectangular stacked output. Return fixed-size values plus a mask/count, pad explicitly, or retain an outer variable-length loop.

4. A bias `(D,)` is expanded over `(B, D)`. Does its backward need `B` independent bias tensors?

   **Solution:** No. Contributions sum over the broadcast dimension. Replication is logical, but the reduction remains real work; mutating expanded entries independently would violate their shared-storage semantics.

## Chapter summary

Follow coordinates through strides before reasoning about traffic. Views save copies but preserve aliases; `reshape` may copy, while broadcasting may still feed enormous intermediates. Vectorization changes batching and liveness, not mathematical cost automatically. Choose layouts for their consumers, then validate values and [gradients](./06_autograd_and_training_loops.md) using the [correctness and benchmark recipes](../appendices/b_correctness_and_benchmark_recipes.md).

## Official sources

- [Tensor views, PyTorch 2.9 source](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/tensor_view.rst).
- [`vmap` signature, chunking, and randomness](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/_functorch/apis.py) and [transform limitations](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/func.ux_limitations.md).
- [Official channels-last tutorial source](https://github.com/pytorch/tutorials/blob/main/intermediate_source/memory_format_tutorial.py). Its historical benchmark numbers are not predictions for this book's examples.

[Book](../README.md) | [Previous](./04_profiling_and_diagnosis.md) | [Next](./06_autograd_and_training_loops.md)
