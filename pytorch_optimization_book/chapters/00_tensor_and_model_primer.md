---
title: "00 - Tensors, Models, and One Training Step"
tags: [pytorch, foundations, tensors]
---

# 00. Tensors, models, and one training step

[Contents](../README.md) | [Next: Execution](./01_execution_and_autograd_runtime.md)

## What this chapter establishes

Optimization starts with a precise description of the computation. You cannot safely make a program faster if you do not know what its dimensions mean, which quantities are trainable, or when state changes. This chapter builds that vocabulary from basic Python rather than assuming CUDA knowledge.

The central object is a **tensor**: a multidimensional collection of elements described by metadata and backed by storage. A scalar has zero dimensions, a vector one, and a matrix two. Higher dimensions do not make a tensor a different kind of mathematical object; their meanings come from your application.

A batch of embeddings might have shape `(B, D)`: `B` examples, each with `D` features. An attention tensor might have shape `(B, H, L, D)`: batches, heads, positions, and features. Naming these dimensions is more useful than repeatedly describing something as a "4D tensor."

## The metadata that changes both meaning and cost

Every tensor has several relevant properties:

| Property | Question | Why optimization depends on it |
| --- | --- | --- |
| Shape | How many elements along each axis? | Determines work, broadcasting, and valid operations |
| Dtype | How are values represented? | Determines numerical behavior, storage, and hardware paths |
| Device | Where is the storage? | Determines available kernels and transfer costs |
| Strides | How are logical positions mapped to storage? | Determines views, memory access patterns, and copy requirements |
| Gradient state | Does differentiation track this computation? | Determines graph construction and saved tensors |

`float32` uses four bytes per stored value; `float16` and `bfloat16` use two. That does not make the latter two interchangeable. Their precision and numerical range differ, as developed in [the precision chapter](./07_precision_and_amp.md).

For an ordinary dense tensor, `numel() * element_size()` gives its logical element bytes. It does **not** give total process memory or necessarily the unique storage attributable to that tensor. Multiple views can share storage, and an allocator can reserve memory not currently occupied by live tensor elements.

## Operations: elementwise is not matrix multiplication

For two tensors of shape `(B, D)`, `a * b` is elementwise multiplication with shape `(B, D)`. Summing the last dimension gives one paired dot product per row. In contrast, `a @ b.T` produces shape `(B, B)` and compares every row of `a` with every row of `b`.

Both operations can be correct in a retrieval system, but they answer different questions. Replacing a slow pairwise computation with a faster paired computation is not an optimization if it removes required comparisons.

Broadcasting aligns dimensions from the right. Dimensions must match or one must be `1`; a missing leading dimension behaves like `1`. This is convenient and dangerous. Subtracting predictions shaped `(B, 1)` from targets shaped `(B,)` produces `(B, B)`, not `(B, 1)`. A training loop can run, return a scalar loss, and optimize the wrong objective without a shape exception.

Write a shape contract before a performance experiment. For example:

```text
Input:     features, float32, shape (batch, 4)
Target:    class indices, int64, shape (batch,), values in {0, 1}
Output:    logits, float32, shape (batch, 2)
Objective: mean cross entropy over examples in this batch
```

"Logits" means unconstrained scores before a probability normalization. Standard cross entropy expects these raw scores, not an extra softmax you added beforehand.

## A model is computation plus state

An `nn.Module` organizes operations and state. A parameter is a tensor registered as something an optimizer may update. Modules can also have buffers: state such as running normalization statistics that moves with the module but is not updated by ordinary gradient descent. Buffers are saved in `state_dict()` unless registered with `persistent=False`.

There are at least three kinds of changing state in training:

1. **Model state:** Parameters and buffers.
2. **Optimizer state:** Momentum estimates, adaptive statistics, and step counters.
3. **Runtime state:** Random-number generators, gradient buffers, mixed-precision scaling, and sometimes compilation caches.

A fair training comparison must decide which of these to reset. Loading only model weights does not reset an already-used optimizer.

## A complete CPU training example

This standalone example needs PyTorch, but no GPU or external dataset. The labels are synthetic; it illustrates mechanics, not a useful classification benchmark.

```python
import torch
from torch import nn

torch.manual_seed(0)
features = torch.randn(32, 4)
targets = (features[:, 0] > 0).to(torch.int64)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

model.train()
for step in range(10):
    optimizer.zero_grad(set_to_none=True)
    logits = model(features)
    if logits.shape != (32, 2):
        raise RuntimeError("The classifier violated its output contract.")
    loss = nn.functional.cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()

model.eval()
with torch.inference_mode():
    predictions = model(features).argmax(dim=1)
    accuracy = (predictions == targets).float().mean()
print("Training-example accuracy:", accuracy.item())
```

The important sequence is:

1. Clear the gradients left by the preceding optimizer update.
2. Compute predictions from the current parameters.
3. Reduce prediction errors into the intended scalar objective.
4. Differentiate that objective with respect to trainable parameters.
5. Apply an optimizer update.

`backward()` computes and accumulates gradients; it does not itself update model weights. `optimizer.step()` updates weights using the gradients available at that point. Clearing gradients after every microbatch is therefore wrong if your intended algorithm accumulates several microbatches before an update.

The example's `.item()` is a CPU operation. On a GPU tensor, obtaining a Python scalar normally requires the host to wait for the corresponding GPU result. Logging is not automatically free.

## Training mode is not gradient mode

`model.train()` and `model.eval()` select behavior in modules such as dropout and batch normalization. They do not globally turn differentiation on or off.

`torch.no_grad()` and `torch.inference_mode()` control aspects of autograd tracking. Inference mode additionally skips view and version-counter tracking, and tensors created inside it cannot later be saved for backward in a recorded computation. Use an appropriate mode intentionally; do not assume calling `eval()` alone produces a complete inference path.

Likewise, a small batch is not merely a slower version of a large batch. Batch-dependent layers, stochastic operations, gradient averaging, and the number of optimizer updates can change the learning algorithm. Later chapters distinguish an equivalent implementation from a changed training recipe.

## A useful first cost inventory

For each tensor, annotate shape and dtype. For each stage, ask:

- Is this producing a view or allocating new storage?
- Is it reading/writing existing data or doing substantial arithmetic?
- Does it move data between devices?
- Will autograd need to retain something for backward?
- Is it repeated per element, per example, per batch, or per request?

A loop that loads a checkpoint once at startup and a loop that repeatedly copies embeddings per candidate require very different attention. Frequency matters as much as the visual complexity of the source.

Do not optimize the synthetic example by memorizing a "fast training loop." Instead, use it to identify where computation, state changes, and observation occur.

## Exercises

1. With `B = 16` and `D = 128`, compare the output shapes of paired row dots and all-pairs row dots. Which output requires more storage?
2. A dense FP32 activation has shape `(8, 512, 1024)`. How many logical bytes does it contain? What does that omit?
3. Explain why removing `zero_grad()` can change training even if every individual call to `backward()` succeeds.
4. You call `model.eval()` but continue using parameters with gradient tracking enabled. Is the program necessarily inference-only?

### Solutions

1. Paired dots produce `(16,)`; all-pairs dots produce `(16, 16)`. The latter contains 16 times as many output elements. It also computes a different problem.
2. There are 4,194,304 elements and 16,777,216 bytes, or 16 MiB. This excludes gradients, saved activations, workspaces, other tensors, allocator reservation, and non-PyTorch memory.
3. Gradients accumulate into existing buffers by default. An optimizer may therefore use sums of gradients from previous iterations instead of the current iteration's intended gradient.
4. No. Evaluation mode changes module behavior. It does not by itself disable autograd; the computation can still create a backward graph.

## Summary

A tensor's meaning includes metadata and application semantics. A training step includes ordered state transitions, not only matrix arithmetic. Your first optimization artifact should be a correct reference and an explicit contract, not a lower-precision dtype or a custom kernel.

## Official reading

- [Tensor fundamentals](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
- [Training-loop fundamentals](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
- [Module API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
- [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
