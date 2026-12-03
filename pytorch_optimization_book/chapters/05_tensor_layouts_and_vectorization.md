---
title: "05. Tensor layouts and vectorization"
tags: [pytorch, optimization, tensors, layout, vectorization]
---

# 05. Tensor layouts and vectorization

[Book](../README.md) | [Previous](./04_profiling_and_diagnosis.md) | [Next](./06_autograd_and_training_loops.md)

In [chapter 04](./04_profiling_and_diagnosis.md), our row-by-row classifier needed a `stack` to put its results into one tensor. Stacking writes those results into new storage. But the first layer can also be expressed as `features @ weight.T + bias`. Does `weight.T` write a new copy of the weights? For this two-dimensional weight tensor, no: it tells PyTorch to read the same values with the row and column indices exchanged.

That difference matters when you try to make a program faster. Two operations can both return a new tensor object, yet only one pays to copy the data. And getting rid of a Python loop can help, but not if the new version builds a temporary so big that it doesn't fit in memory. We'll learn to spot both cases before opening a profiler.

> **The question to carry through this chapter:** When I change how a tensor looks, did I move any values, or did I just change how PyTorch finds them?

## What you'll do in this chapter

1. [Read one table two ways](#51-shape-describes-coordinates-strides-describe-addresses). Follow a value through a transpose and a slice without moving it.
2. [Decide when to copy](#52-view-reshape-and-the-price-of-an-innocent-expression). Predict what happens when you flatten the table or ask for contiguous storage.
3. [Add the same bias to every row](#53-broadcasting-avoids-replicated-inputs-not-necessarily-large-outputs). See how a small input can be reused without copying it, and why the result may still be large.
4. [Replace a row loop with batched work](#54-vectorization-is-a-change-in-execution-structure). Check that all versions compute the same answer.
5. [Apply the same ideas to images](#55-channels-last-is-a-physical-layout-not-renamed-dimensions). This last section is an optional first-read detour if you aren't working with image models.

Examples use APIs available since PyTorch 2.9 and were re-run on PyTorch 2.15 (CPU). Standalone examples require PyTorch and run on CPU; they are illustrations and correctness checks, not measured performance results.

## 5.1 Shape describes coordinates; strides describe addresses

An ordinary dense, strided tensor has a backing block of memory called **storage**. Think of it as a line of numbered slots. The tensor also carries instructions for interpreting those slots as a table: its **shape** says which indices are valid, and its **strides** say how far to move in storage when you change an index. A stride counts **elements**, not bytes.

Imagine the three rows below laid out one after the other in memory. Which value is one column to the right of `5`? Which is one row below it?

```text
0  1  2  3
4  5  6  7
8  9 10 11
```

These numbers are stored as one flat sequence: `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11`. Starting at `5`, moving right takes one storage slot (to `6`); moving down takes four (to `9`). PyTorch lists the row stride first and the column stride second, so this tensor's `.stride()` returns `(4, 1)`.

Now transpose the table. The first row becomes `0, 4, 8`. Moving right now takes four slots, and moving down takes one. The shape changes from `(3, 4)` to `(4, 3)`, and the strides swap from `(4, 1)` to `(1, 4)`. **The flat sequence in memory hasn't moved.** Only the instructions for finding a value have changed.

```text
       base                    base.T
  0  1  2  3                 0  4  8
  4  5  6  7                 1  5  9
  8  9 10 11                 2  6 10
                             3  7 11
       |                       |
       +-----------+-----------+
                   v
  Shared storage: [0  1  2  3  4  5  6  7  8  9  10  11]
```

In the diagram, the top tables show **what you see when you index each tensor**. The bottom row is **where the values actually live**. There are two ways to look at the values, but still only one copy.

Try finding `6` both ways, counting from storage slot zero:

| Tensor | Where `6` appears | How to find its storage slot |
| --- | --- | --- |
| Original | `[1, 2]` | `1 × 4 + 2 × 1 = 6` |
| Transpose | `[2, 1]` | `2 × 1 + 1 × 4 = 6` |

Both indices reach the **same storage slot**. The transpose is a **view**: another way of indexing the same storage. A view and its base are said to **alias** if they refer to overlapping slots. If you write to a shared slot through one, you'll see the new value through the other.

Here's the subtle point: **a non-contiguous tensor can still be backed by one contiguous block of memory**. In the default PyTorch format, *contiguous* means the tensor's own reading order visits consecutive slots. Reading the transpose across its first row visits `0, 4, 8`, so it isn't contiguous in that format. Even a one-dimensional slice can do this: `x[::2]` reads every other value, so a slice with several elements has stride `2`, not `1`.

Now take `base[:, 1:]`: keep every row, but drop the first column. The first value in this crop is in slot `1`, not slot `0`. That starting slot is its **storage offset**. Its row stride is still `4`, even though the crop now shows just three columns. At the end of one visible row, the crop skips the hidden value at the start of the next row. Shape, strides, and offset describe different things.

<details markdown="1">
<summary>Optional: The address formula behind the slot counts</summary>

The index along dimension $k$ is $i_k$ and its stride is $s_k$. Start at the storage offset, add the steps for each index, then multiply by the element size to turn slots into bytes:

$$
\text{storage base}+\text{element size}\left(\text{offset}+\sum_k i_k s_k\right).
$$

</details>

**Try it on CPU.** Before running the code, predict where a write to `transposed[2, 1]` will appear. `packed` is made before the write and should keep the old value.

```python
import torch

base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
transposed = base.permute(1, 0)
cropped = base[:, 1:]
packed = transposed.contiguous()
flattened = transposed.reshape(-1)

assert transposed.shape == (4, 3)
assert transposed.stride() == (1, 4)
assert base.is_contiguous()
assert not transposed.is_contiguous()
assert cropped.storage_offset() == 1
assert cropped.stride() == (4, 1)
assert flattened.tolist() == [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]

transposed[2, 1] = -6
assert base[1, 2].item() == -6
assert packed[2, 1].item() == 6
```

`permute(1, 0)` swaps the two axes. Both it and the basic slice share the original storage. A small view can therefore keep a much larger allocation alive; we'll revisit that in [chapter 09](./09_memory_and_checkpointing.md). `packed`, by contrast, has its own copy because the transpose wasn't already contiguous.

**Pause and predict.** Before the write in the example, what would `cropped[1, 1]` read? After the write through `transposed`, does it change too?

<details markdown="1">
<summary>Check your prediction</summary>

The crop starts one column to the right, so `cropped[1, 1]` points to `base[1, 2]`, the slot holding `6`. The transpose's write changes that slot to `-6`, so both `base` and `cropped` see the change. `packed` still sees `6` because it copied the values before the write.

Try adding `assert cropped[1, 1].item() == -6` at the end of the script.

</details>

## 5.2 `view`, `reshape`, and the price of an innocent expression

Flattening asks for a one-dimensional tensor in the current reading order. Flattening `base` reads slots `0, 1, 2, ...`, so one constant stride works. Flattening the transpose starts at `0, 4, 8`, then jumps back to `1` for the next row. A one-dimensional strided tensor needs one fixed step, so this order doesn't fit. To get that flattened result, PyTorch has to copy the values into a new order.

| If you want to say... | Use | What happens in our example |
| --- | --- | --- |
| Change shape, but never copy | `view(-1)` | Works for `base`; raises an error for the transpose. |
| Give me this shape, copying if needed | `reshape(-1)` | The transpose flattens to `[0, 4, 8, 1, 5, 9, ...]`, in new storage. |
| Keep the shape but arrange values contiguously | `contiguous()` | The transpose keeps shape `(4, 3)`, but its rows are now laid out consecutively. If already contiguous, no copy is needed. |
| Give me independent storage | `clone()` | The result doesn't share writes with the original, even if the original was already contiguous. |

Don't rely on `reshape` to share storage or to guarantee independence: it can return a view or a copy. And don't insert `.contiguous()` after every transpose. A matrix multiplication may already know how to read the transpose. Copy only if the next operation requires it or the measured savings justify it. For example, if making a contiguous copy costs 2 ms and saves 0.5 ms on each later read, one read costs you time; five reads can repay the copy if all five can reuse it.

Back to our classifier: `weight.T` doesn't copy the weights. But `weight.T.contiguous()` can. The fact that the second expression makes the weights contiguous doesn't tell us whether the *whole multiplication* gets faster. Time the multiplication and any copy you added, not just the easier half of the new code.

<details markdown="1">
<summary>Optional: When can two dimensions become one without copying?</summary>

For ordinary adjacent dimensions larger than one, the usual rule for merging them is $s_i=s_{i+1}n_{i+1}$: the outer stride must equal one inner stride times the inner dimension's size. For `base`, `4 = 1 × 4`. For its transpose, `1` is not `4 × 3`. Size-one dimensions allow more flexibility.

</details>

Aliasing is also a semantic constraint. Mutating a view mutates its base. During differentiation, overwriting a value needed by backward can trigger version-counter errors. Removing those checks with `.data` is not an optimization; it risks changing the derivative.

## 5.3 Broadcasting avoids replicated inputs, not necessarily large outputs

Return to `features @ weight.T + bias`. For a tiny version, imagine two examples with three scores each. We want to add the same three bias values to each row. Do we need two copies of the bias? No. **Broadcasting** lets an operation read a smaller tensor as if it were repeated along a dimension.

```text
scores (2, 3):  [10, 20, 30]   bias (3,): [1, 2, 3]
                [40, 50, 60]
result (2, 3):  [11, 22, 33]
                [41, 52, 63]
```

Line up the shapes from the right: `(2, 3)` and `(1, 3)`, treating the missing dimension as `1`. Sizes must match or one must be `1`. Here the last dimensions match, and the leading `1` lets both output rows read the same bias. Calling `bias.expand(2, 3)` makes this view explicit: its row stride is `0`, so moving down a row goes to the same storage slots. In contrast, `bias.repeat(2, 1)` creates actual copies. Don't write different values into the rows of an expanded view; use `clone()` first if you need independent writes.

**Pause and predict:** If the bias were shape `(2,)`, could you add it to `(2, 3)` to give each row its own bias?

<details markdown="1">
<summary>Check which axes match</summary>

Not as written: PyTorch compares the rightmost sizes `3` and `2`, and neither is `1`. Use `bias[:, None]` to give the bias shape `(2, 1)`. Now the two rows match and each row's one bias value is reused across its three columns.

</details>

**The input can be reused, but the result still needs storage.** The addition above produces six new values even though it doesn't copy the bias into two rows first. That's easy to miss when a short expression does all-pairs work.

<details markdown="1">
<summary>Go further: Why an all-pairs expression can use gigabytes</summary>

Suppose `X` contains `N` query vectors, `Y` contains `M` candidate vectors, and each vector has `D` features. To compare every query with every candidate, the subtraction below uses `None` to insert axes of size one. `(N, 1, D)` minus `(1, M, D)` produces `(N, M, D)`: one difference for every feature of every pair. Squaring and summing over the features leaves one distance per pair, `(N, M)`.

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

</details>

Another comparison: `base[:, 1:]` is a basic slice that shares storage. `base[:, [3, 0]]` asks PyTorch to pick columns in a specified order and write their values into a new result. This is **advanced indexing**. A short index list doesn't mean the reads are cheap: the chosen values may be far apart in memory.

## 5.4 Vectorization is a change in execution structure

In [chapter 03](./03_measurement_and_experiments.md), we replaced 32 classifier calls with one batched call. That was **vectorization**: ask PyTorch to apply an operation to many values or examples together instead of issuing a Python call for each. The same choice comes up after the classifier runs. Suppose you want one number per row: the sum of its squared values. For rows `[1, 2, 3]` and `[4, 5, 6]`, the answers are `14` and `77`.

Start with the loop; it is easy to check by hand. The explicit batch version squares the whole table, then sums only the last axis (`dim=-1`), leaving one value per row. If you already have a single-row function, `torch.func.vmap` can often make a batched function from it. It uses batching rules for the operations inside the function rather than calling Python once per row.

**Try it on CPU.** Predict what happens if you remove `dim=-1` from the batched version: how many values does it return?

```python
import torch

def row_energy(row):
    return row.square().sum()

samples = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
loop = torch.stack([row_energy(row) for row in samples])
batched = samples.square().sum(dim=-1)
mapped = torch.func.vmap(row_energy)(samples)
torch.testing.assert_close(batched, loop)
torch.testing.assert_close(mapped, loop)
print(batched.tolist())  # [14.0, 77.0]
```

Without `dim=-1`, the batch version sums everything and returns one number, `91`. That's a different operation, even if it runs faster. And a correct batched implementation can hold more temporary values than the loop: squaring the whole table at once creates a temporary the size of the table. Check both the output and how much memory the complete operation needs, including backward if you're training.

<details markdown="1">
<summary>Go further: When to chunk or avoid vmap</summary>

Set an argument's `in_dims` entry to `None` when all examples share that argument. `chunk_size` caps how many examples `vmap` processes together, trading batching opportunity for intermediate memory; the complete output still needs storage.

The function must respect transform limitations. Tensor-dependent Python branches, `.item()`, ragged outputs such as per-row `nonzero`, and unsupported mutation cannot simply be lifted. Python side effects occur per transformed invocation, or per chunk, not reliably per logical example. Random PyTorch operations require an explicit policy: `"same"`, `"different"`, or the default `"error"`. This policy does not control Python or NumPy randomness. For per-example derivatives, compose `torch.func.grad` with `vmap` rather than putting arbitrary `backward()` calls inside the mapped function.

</details>

## 5.5 Channels-last is a physical layout, not renamed dimensions

Imagine a batch of color images. In PyTorch's usual convolution interface, you index a value as `[image, channel, row, column]`, or `(N, C, H, W)`. `channel` selects red, green, or blue. You can store all the red values together, then green, then blue. Or you can store the red, green, and blue values for one pixel next to one another before moving to the next pixel. **Channels-last** picks the second storage order without changing how you index the image.

For one image with three channels and two pixels side by side, the two layouts look like this:

```text
Default:       R0 R1 G0 G1 B0 B1
Channels-last: R0 G0 B0 R1 G1 B1
```

In the first layout, changing the column index moves one storage slot. In the second, changing the channel index moves one slot. More generally, the default strides are `(CHW, HW, W, 1)` and channels-last strides are normally `(HWC, 1, WC, C)`. Both still have logical shape `(N, C, H, W)`. By contrast, `permute(0, 2, 3, 1)` changes the order of the indices you pass in, so it isn't a substitute for `torch.channels_last`.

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

**Start here:** `base[:, 1:]` has three visible columns. Why is its row stride still four? **Answer:** each original row still takes up four slots. The slice hides the first slot of each row without moving the others.

1. A contiguous `(2, 3, 4)` tensor is permuted to `(2, 4, 3)`. Find its strides and the storage element for index `(1, 3, 2)`.

   **Solution:** Strides become `(12, 1, 4)`. The offset is $12+3+8=23$. Flattening the final two dimensions in this order is not a simple view.

2. Budget one FP32 broadcast difference for `N=256`, `M=512`, `D=64`, then its reduced output.

   **Solution:** The difference needs $256\cdot512\cdot64\cdot4=32$ MiB; the output needs 0.5 MiB. Include additional eager temporaries and saved tensors before declaring the operation memory-safe.

3. Why cannot `vmap` directly batch a function returning only each row's positive entries?

   **Solution:** Rows can return different lengths, so there is no rectangular stacked output. Return fixed-size values plus a mask/count, pad explicitly, or retain an outer variable-length loop.

4. A bias `(D,)` is expanded over `(B, D)`. Does its backward need `B` independent bias tensors?

   **Solution:** No. Contributions sum over the broadcast dimension. Replication is logical, but the reduction remains real work; mutating expanded entries independently would violate their shared-storage semantics.

## Chapter summary

Before calling a rewrite faster, ask three questions: **Where do the values live? What new values did we allocate? Are we still computing the same thing?** A transpose can change the reading order without moving values. A broadcast can reuse an input without shrinking the output. A batch can replace many Python calls without removing the underlying arithmetic.

So far we checked what happens on the way forward. In [chapter 06](./06_autograd_and_training_loops.md), we'll split the classifier's batch and ask a stronger question: does the rewrite also produce the same weight update?

## Official sources

- [Tensor views, PyTorch 2.9 source](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/tensor_view.rst).
- [`vmap` signature, chunking, and randomness](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/_functorch/apis.py) and [transform limitations](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/func.ux_limitations.md).
- [Official channels-last tutorial source](https://github.com/pytorch/tutorials/blob/main/intermediate_source/memory_format_tutorial.py). Its historical benchmark numbers are not predictions for this book's examples.

[Book](../README.md) | [Previous](./04_profiling_and_diagnosis.md) | [Next](./06_autograd_and_training_loops.md)
