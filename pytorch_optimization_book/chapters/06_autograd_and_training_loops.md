---
title: "06. Autograd and training loops"
tags: [pytorch, optimization, autograd, training, gradients]
---

# 06. Autograd and training loops

[Book](../README.md) | [Previous](./05_tensor_layouts_and_vectorization.md) | [Next](./07_precision_and_amp.md)

In [chapter 00](./00_tensor_and_model_primer.md), the classifier scored 32 examples, called `backward()` once, and updated its weights once. Suppose only 20 examples fit at a time. Can we run the first 20 and the last 12 separately and still make the same update? Think about which lines we should repeat and which should run only once.

We'll follow what `backward()` keeps and clears, then use that to split a batch without changing its objective. There's a second detail besides where to call `zero_grad()`: if you average each chunk separately and give both averages equal weight, a row in the smaller chunk counts more. The [worked accumulation example](#64-accumulate-the-intended-objective-including-the-tail) shows how to check both the gradient and the resulting update against a one-batch reference.

Examples use APIs available since PyTorch 2.9 and were re-checked on PyTorch 2.15. The standalone script below requires only PyTorch on CPU; its comparisons are intended for execution in a PyTorch-equipped environment.

## 6.1 Autograd has lifetimes, not an immortal tape

In ordinary grad mode, operations involving inputs that require gradients create backward graph nodes. Some operators save inputs or outputs for their derivative. A matrix multiplication may need an input to compute a weight gradient even when that input does not require its own gradient.

Each forward execution constructs a new graph. `loss.backward()` traverses it and accumulates gradients into participating leaf tensors' `.grad` fields. Non-leaf intermediates do not normally retain `.grad`. Unless retention is requested, saved backward tensors are released as backward progresses; this is distinct from deleting every graph node or every user-held tensor.

`retain_graph=True` preserves saved information for another traversal of the same graph. It is not needed to accumulate gradients from independent forwards. `create_graph=True` records derivative computations for higher-order differentiation, with a different and potentially substantial memory cost.

References determine what can die. Keeping losses before backward can keep their saved activations alive. Keeping losses after ordinary backward still retains unnecessary graph objects and tensor references, although it does not necessarily retain already-freed saved activations. Repeatedly adding live losses and doing one backward at epoch end builds a much larger live graph than backward per microbatch. [Chapter 09](./09_memory_and_checkpointing.md) turns these lifetime distinctions into a memory investigation.

When a hand-written or fused kernel replaces a differentiable region, autograd no longer knows what to save or how to differentiate it. You must state that contract yourself with `torch.autograd.Function` (or a registered custom operator), then check it against the composite version. [Chapter 20](./20_triton_backward_and_custom_ops.md) builds this for Triton kernels.

## 6.2 Evaluation behavior and gradient recording are independent

| Mechanism | What changes | Appropriate use |
| --- | --- | --- |
| `model.eval()` | Modules' training-dependent behavior | Disable dropout and use BatchNorm's evaluation behavior |
| `torch.no_grad()` | Recording of operations inside the region | Validation or a frozen feature extractor feeding a trainable head |
| `torch.inference_mode()` | Recording plus additional autograd bookkeeping | Inference whose newly created tensors will not feed recorded training operations |
| `requires_grad_(False)` | A leaf's participation as a differentiation target | Freeze selected parameters |

`eval()` does not disable autograd. Conversely, `no_grad()` does not turn off dropout or stop training-mode BatchNorm buffer updates. Ordinary validation generally needs both evaluation behavior and disabled recording.

Inference tensors have stronger restrictions: they cannot generally be saved for a later autograd computation outside inference mode. A frozen backbone feeding a trainable linear head therefore often needs `no_grad`, not inference mode. Freezing backbone parameters alone also does not permit suppressing its graph when a trainable upstream module needs gradients through that backbone.

After validation, restore the intended training modes, including any deliberately frozen submodules. When freezing parameters mid-run, clear stale gradients as well; changing `requires_grad` does not erase an existing `.grad`.

## 6.3 A missing gradient is not a gradient containing zero

Imagine a model with two output heads: one scores class labels and the other predicts a number. This batch trains only the classification head. Its gradient might be exactly zero for a particular weight. The unused head, on the other hand, may get no gradient at all. The optimizer can tell those cases apart: a tensor full of zeros is an input to an update; `None` means there's no gradient to use for that parameter.

`optimizer.zero_grad(set_to_none=True)`, the default since PyTorch 2.0, removes gradient references for parameters owned by that optimizer. Backward creates gradients as needed. This can avoid writing zeros into existing buffers, but allocator caching means the corresponding device reservation need not disappear.

The semantic difference matters. Standard PyTorch optimizers skip parameters whose gradient is `None`. A zero gradient tensor still participates in an update: momentum or weight decay can move that parameter. `set_to_none=False` zeros existing gradients; it does not manufacture a gradient for every parameter that has never received one.

Manual gradient code must therefore check `p.grad is not None`. Clear at the beginning of each accumulation group, not every microbatch and not merely every epoch. Also remember that `optimizer.zero_grad()` covers its parameter groups, whereas `model.zero_grad()` covers the module's parameters.

## 6.4 Accumulate the intended objective, including the tail

Think of the two chunks as parts of **one** update. Each chunk small enough to run on its own is called a **microbatch**. In the example at the start of this chapter the first 20 rows should contribute `20/32` of the total mean, and the remaining 12 should contribute `12/32`.

```text
clear gradients
    |-- first 20 rows -> backward on 20/32 × their mean loss
    |-- last 12 rows  -> backward on 12/32 × their mean loss
apply one optimizer update
```

**Pause and predict:** If you clear the gradients just before the second backward call, which rows still influence the update?

<details markdown="1">
<summary>Check what the optimizer sees</summary>

Only the last 12. The second backward call has no way to recover the first chunk's gradient after you clear it. The script below checks the accumulated gradient against a single full-batch backward pass, so a misplaced reset becomes a detectable error.

</details>

For microbatch $j$, let $n_j$ be its number of equally weighted examples and $\bar L_j$ its mean loss. The effective-batch objective is

$$
L=\frac{\sum_j n_j\bar L_j}{\sum_j n_j},
\qquad
\nabla L=\sum_j\frac{n_j}{\sum_k n_k}\nabla\bar L_j.
$$

Dividing every microbatch mean by the number of microbatches is correct only when their denominators are equal. **Worked example:** three examples have mean loss 3, while one example has loss 11. The combined mean is $(3\cdot3+11)/4=5$, not $(3+11)/2=7$. The same weighting applies to gradients.

A final group containing fewer microbatches must use its actual denominator and still step. Dividing by the configured accumulation length silently shrinks that update. For padded tokens, class weights, or ignored labels, count the loss's effective denominator instead of blindly counting batch rows. Apply a per-update regularizer once with its intended coefficient. The same rule covers gradient clipping: clip the accumulated gradient once, after the group's last backward and before `step()`; clipping each microbatch's contribution enforces a different constraint. Under data parallelism, also decide when gradients are synchronized; [chapter 13](./13_distributed_training.md) extends this pattern to DDP.

**Standalone script - unequal microbatches and a partial final group.** Contract: single-process classification, valid unweighted class labels shaped `(N,)`, no ignored labels, FP32 inputs, and a deterministic model without cross-example interactions. The script compares gradients before each update and parameters after each update against concatenated batches.

```python
import copy
from itertools import islice

import torch
import torch.nn.functional as F

def grouped(batches, width):
    if width < 1:
        raise ValueError("width must be positive")
    iterator = iter(batches)
    while True:
        group = list(islice(iterator, width))
        if not group:
            return
        yield group

def backward_group(model, group):
    count = sum(target.numel() for _, target in group)
    if count == 0:
        raise ValueError("an update must contain examples")
    metric_sum = torch.zeros((), device=group[0][0].device)
    for inputs, target in group:
        loss_sum = F.cross_entropy(model(inputs), target, reduction="sum")
        (loss_sum / count).backward()
        metric_sum.add_(loss_sum.detach())
    return metric_sum, count

torch.manual_seed(6)
accumulated = torch.nn.Linear(3, 2).train()
reference = copy.deepcopy(accumulated)
opt_a = torch.optim.SGD(accumulated.parameters(), lr=0.05, momentum=0.9)
opt_b = torch.optim.SGD(reference.parameters(), lr=0.05, momentum=0.9)
inputs = torch.randn(11, 3)
targets = torch.randint(0, 2, (11,))
sizes = [3, 1, 4, 2, 1]
batches = list(zip(inputs.split(sizes), targets.split(sizes)))
epoch_sum = torch.zeros(())
epoch_count = 0
updates = 0

for group in grouped(batches, width=3):
    opt_a.zero_grad(set_to_none=True)
    opt_b.zero_grad(set_to_none=True)
    metric_sum, count = backward_group(accumulated, group)
    joined_x = torch.cat([x for x, _ in group])
    joined_y = torch.cat([y for _, y in group])
    F.cross_entropy(reference(joined_x), joined_y).backward()
    for a, b in zip(accumulated.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6)
    opt_a.step()
    opt_b.step()
    for a, b in zip(accumulated.parameters(), reference.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    epoch_sum.add_(metric_sum)
    epoch_count += count
    updates += 1

assert updates == 2
assert epoch_count == 11
print("Example-weighted mean loss:", (epoch_sum / epoch_count).item())
```

The group sizes are eight and three examples. Processing each microbatch backward immediately releases its saved activations before the next forward, while leaf gradients remain accumulated. Grouping buffers batch objects here; integrate this pattern with CPU batches rather than preloading a whole group onto a constrained GPU.

Accumulation is not universally equivalent to a large physical batch. Training-mode BatchNorm uses different batch statistics, contrastive losses can couple examples, and stochastic execution can differ. Nor does stepping an optimizer after every microbatch reproduce one accumulated step: parameters and optimizer state would change between gradients.

## 6.5 Metrics must not become a hidden training graph

For device-side reporting, add detached loss sums to a bounded scalar accumulator and transfer the final statistic only at the chosen reporting interval. Weight means by their denominators. Do not retain every prediction merely to compute a mean.

On CUDA, `.item()`, conversion to a Python number, formatting a tensor's value, and many CPU transfers require waiting for pending device work. `.detach()` alone does **not** synchronize or copy to CPU. Calling `.detach().item()` every iteration removes graph tracking but preserves the synchronization cost. Logging less frequently changes the execution schedule; include the intended logging policy in benchmarks.

Detaching a metric is appropriate; detaching a model activation to "save memory" changes the derivative reaching earlier layers. A detached tensor also shares storage, so it is not an immutable snapshot. Use a detached clone when an independently preserved value is genuinely required. Avoid `.data` mutations, which bypass autograd's safety mechanisms.

## 6.6 Validate derivatives and state, not just displayed loss

Start equivalent runs from independently copied model and optimizer states. Replay the same examples, modes, and controlled randomness. Compare pre-update gradients, distinguishing `None` from zero, then compare parameters and relevant buffers after updates. A matching scalar loss can conceal a detached branch with completely wrong gradients.

Check several updates because momentum, running statistics, clipping, schedulers, and loss scaling carry state. Use [the correctness recipes](../appendices/b_correctness_and_benchmark_recipes.md), then add [AMP](./07_precision_and_amp.md) or [compilation](./08_torch_compile.md) one change at a time.

Treat the optimizer implementation as one of those changes. Built-in optimizers such as `SGD` and `AdamW` accept `foreach` and, on supported devices and dtypes, `fused` flags. When neither is given, PyTorch tries the multi-tensor `foreach` path if all parameters are on a supported accelerator such as CUDA; `fused=True` must be requested. These implementations change kernel count, peak temporary memory, and possibly floating-point operation order, not the intended update rule. Compare a few updates against the for-loop implementation (`foreach=False`) before timing them. [Chapter 23](./23_fused_optimizers.md) develops fused optimizer steps.

## Exercises with solutions

1. Microbatches contain two and five valid tokens, with mean-loss gradients 4 and 1 for one parameter. Find the effective gradient.

   **Solution:** $(2\cdot4+5\cdot1)/7=13/7$, not 2.5. Normalize summed token losses by seven, excluding ignored tokens from the denominator.

2. An unused branch's parameter moves despite receiving a zero gradient. Is this necessarily an autograd bug?

   **Solution:** No. Existing momentum or weight decay can update it. A `None` gradient normally skips that parameter; test this distinction when changing reset semantics.

3. Validation uses inference mode but leaves the model in training mode. What remains wrong?

   **Solution:** Dropout and BatchNorm still use training behavior. Recording is disabled, but predictions and running statistics can change. Set and later restore the intended module modes.

4. Losses match after a memory optimization, but early-layer gradients vanish. What should be inspected first?

   **Solution:** Look for `detach`, no-grad regions, tensor reconstruction from values, or inference boundaries cutting the path. Compare intermediate derivatives before blaming numerical tolerance.

## Chapter summary

Define each update's objective and denominator explicitly. Release independent graphs with backward per microbatch, clear gradients per update, and handle unequal groups and the final tail. Treat module mode, gradient mode, missing gradients, metric references, and synchronization as separate mechanisms. Correct optimization preserves derivatives and state transitions--not merely a plausible loss curve.

## Official sources

- [Autograd mechanics, saved tensors, gradient modes, and in-place checks](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/autograd.rst).
- [`Optimizer.zero_grad` and `None` semantics](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/optim/optimizer.py).
- [Official AMP accumulation guidance](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/amp_examples.rst); its equal-microbatch example requires the weighting extension developed here.
- [CUDA asynchronous execution and synchronization](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/cuda.rst).

[Book](../README.md) | [Previous](./05_tensor_layouts_and_vectorization.md) | [Next](./07_precision_and_amp.md)
