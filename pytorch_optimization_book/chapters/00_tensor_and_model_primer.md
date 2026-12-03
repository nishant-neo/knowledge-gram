---
title: "00 - Tensors, Models, and One Training Step"
tags: [pytorch, foundations, tensors]
---

# 00. Tensors, models, and one training step

[Contents](../README.md) | [Next: Execution](./01_execution_and_autograd_runtime.md)

## Why a book about speed starts with a training step

Suppose a colleague rewrites your training loop and reports that each step is twice as fast. Before you look at the timing, what counts as a step? Did the rewrite score the same examples, compute the same loss, and make the same kind of weight update? A loop can run faster simply because it does less work. You need to know what the original program does before you can tell the difference.

That's the job of this chapter: build a small **reference** and learn to read it. By the end, you should be able to trace a batch from inputs to predictions, point to the line that changes the weights, and name what a faster version would need to preserve. This chapter assumes basic Python. You need PyTorch to run the example, but no GPU, dataset download, or previous training experience.

In the next chapter we'll look beneath the same Python calls to see how PyTorch executes them. Then we'll estimate the work and learn how to time and profile it. The order matters: **define the work, understand where it runs, then measure it.**

## What we'll do in this chapter

1. [Turn the question into tensors](#1-turn-the-question-into-tensors). Decide what each input and label means, and what the model should return.
2. [Follow one row through the model](#2-follow-one-row-through-the-model). See how four input values turn into two class scores, then extend that reasoning to a batch.
3. [Run the first update, then repeat](#3-run-the-first-update-then-repeat). Separate prediction, loss, gradient calculation, and the actual weight update.
4. [Check what changed, then ask what it cost](#4-check-what-changed-then-ask-what-it-cost). Compare before and after, then count the data one layer consumes and produces.

## 1. Turn the question into tensors

For our reference, we want real training mechanics without the distractions of preparing a dataset or judging ambiguous labels. So we'll generate 32 rows of four numbers and give each row a label we can check by eye: **is its first number positive?** Checking the sign directly would be the right solution if our goal were to classify the rows. Here the goal is to see how a PyTorch model learns from labels, and a known rule makes it easier to tell whether we've wired the loop correctly.

Imagine the first two rows are `[0.3, -0.5, 0.1, 0.9]` and `[-0.2, 0.4, 0.7, -0.1]`. Their labels are `1` and `0`. The program stores all 32 rows in one **tensor**: an array of values with metadata describing how to interpret its storage. The feature tensor is a matrix of shape `(32, 4)`; the labels form a vector of shape `(32,)`. The first axis of both means the same thing: example number.

Our classifier will return two scores per row, one for each class. Before writing the model, spell out which shapes and types represent those scores and labels. This is the contract a later rewrite must preserve:

```text
Input:     features, float32, shape (32, 4)
Target:    class indices, int64, shape (32,), values in {0, 1}
Output:    logits, float32, shape (32, 2)
Objective: mean cross entropy over the 32 examples
```

Why be this explicit? PyTorch knows the shape of an axis but not what the axis means. If you represent predictions as a `(32, 1)` column and subtract the `(32,)` labels, PyTorch aligns axes from the right and expands dimensions of size `1`. This is called **broadcasting**. You get a legal `(32, 32)` result that compares every prediction to every label, not 32 corresponding differences. Getting the program to run is not enough; the dimensions must still describe the right problem.

## 2. Follow one row through the model

Now that we know what goes in and what must come out, we can choose how to get there. We'll use two linear layers with eight values in between. We don't need that much machinery to check a sign; we use it here so we can follow an intermediate value from one operation into the next.

The first linear layer turns four features into eight intermediate values by taking eight dot products and adding eight biases. A ReLU replaces each negative value with zero. The second linear layer takes those eight values and produces two scores, or **logits**. The highest logit is the predicted class. During training we compare the full pair of raw scores to the target using cross-entropy; we don't take the class prediction or apply an extra softmax first.

Each row follows the same sequence and uses the same weights and biases. We can therefore pass the entire batch at once: `(32, 4)` becomes `(32, 8)`, then `(32, 2)`. The weights and biases are **parameters**: tensors registered with the model that the optimizer can update. The feature rows and labels are inputs. When the classifier gets a prediction wrong, we adjust the parameters rather than rewrite the inputs.

## 3. Run the first update, then repeat

Randomly initialized weights don't know our rule. In each iteration we'll score the same batch, measure how badly the scores fit the labels, and use that error to adjust the parameters. Before running the program, pick the line you think first changes a model weight. Keep the script for the next chapter; we'll compare two ways to compute its first layer.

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
    if step == 0:
        initial_loss = loss.item()
    loss.backward()
    optimizer.step()

model.eval()
with torch.inference_mode():
    final_logits = model(features)
    final_loss = nn.functional.cross_entropy(final_logits, targets).item()
    predictions = final_logits.argmax(dim=1)
    accuracy = (predictions == targets).float().mean()
print(f"Training loss: {initial_loss:.3f} -> {final_loss:.3f}")
print("Training-example accuracy:", accuracy.item())
```

Trace the first trip through the loop:

1. `zero_grad()` starts this step without gradients left over from an earlier step.
2. `model(features)` computes the 32 pairs of logits using the current weights.
3. `cross_entropy(...)` gives one number for the batch. It penalizes the model when it assigns low probability to the correct class.
4. `loss.backward()` computes how that loss changes as the parameters change. It accumulates those derivatives in the parameters' gradient buffers; the parameters themselves have not moved.
5. **`optimizer.step()`** is where the weights change. In this example SGD subtracts the learning rate times the gradient. The next iteration asks the same question with the new weights.

```text
features + current weights -> class scores
class scores + labels      -> one loss
loss.backward()            -> a gradient for each trainable weight
optimizer.step()           -> updated weights for the next forward pass
```

**Pause and predict:** Suppose one weight starts at `0.50`, its gradient is `2`, and the learning rate is `0.05`. What is the weight immediately after backward? What is it after `step()`?

<details markdown="1">
<summary>Check the weight at both points</summary>

It is still `0.50` after backward; only the gradient has changed. After the SGD step it is `0.50 - 0.05 × 2 = 0.40`. The gradient isn't the new weight. It tells the optimizer which direction to move and, together with the learning rate, how much.

</details>

> **Why doesn't PyTorch clear gradients automatically?** Each `backward()` adds to the gradients already stored, and `optimizer.step()` doesn't clear them. In this loop, skipping `zero_grad()` would make the second update use both the first and second gradients. But when a batch is too large to fit in memory, you can clear once, call `backward()` for each smaller chunk, and then call `optimizer.step()` once. That's why the rule is **clear once at the start of each update cycle**, not before every `backward()`. Here, `set_to_none=True` clears the stored gradients by setting them to `None`; it leaves the weights alone. See [chapter 06](./06_autograd_and_training_loops.md) for how to scale the loss across chunks.

Optimizers with momentum also carry their own state, so resetting only the weights need not recreate the start of a run.

## 4. Check what changed, then ask what it cost

The last block inspects the trained model without taking another update. `model.eval()` selects evaluation behavior for layers such as dropout and batch normalization; our linear and ReLU layers behave the same in either mode. `torch.inference_mode()` controls a different thing: whether to track the work for differentiation. Finally, `.item()` gives Python a number it can print. Compare the initial and final loss: a drop shows the updates helped on this batch, even if some predicted classes stayed the same. Both loss and accuracy are measured on the same 32 rows the model trained on, so neither tells us whether it generalizes.

We can now ask a performance question without changing the task. The first layer takes a CPU `float32` tensor with 128 elements, or 512 logical bytes, and returns a tensor with 256 elements, or 1,024 logical bytes. Multiply `numel()` by `element_size()` to get those counts. They don't tell you how many bytes the operation actually moves or how much memory the process uses: views can share storage, and intermediates may have to survive until backward. Even tensors with the same shape can have different [**strides**](./05_tensor_layouts_and_vectorization.md#51-shape-describes-coordinates-strides-describe-addresses): the number of storage slots PyTorch moves when you advance one row, one column, or one step along another axis.

## Exercises

1. If we give the model 16 rows instead of 32, what shapes must the labels, first linear layer's output, and final logits have?
2. A dense FP32 activation has shape `(8, 512, 1024)`. How many logical bytes does it contain? What does that omit?
3. Explain why removing `zero_grad()` can change training even if every individual call to `backward()` succeeds.
4. You call `model.eval()` but continue using parameters with gradient tracking enabled. Is the program necessarily inference-only?

### Solutions

1. The labels become `(16,)`, the first layer's output becomes `(16, 8)`, and the logits become `(16, 2)`. The model's parameter shapes do not change.
2. There are 4,194,304 elements and 16,777,216 bytes, or 16 MiB. This excludes gradients, saved activations, workspaces, other tensors, allocator reservation, and non-PyTorch memory.
3. Gradients accumulate into existing buffers by default. An optimizer may therefore use sums of gradients from previous iterations instead of the current iteration's intended gradient.
4. No. Evaluation mode changes module behavior. It does not by itself disable autograd; the computation can still create a backward graph.

## Take this example into chapter 01

We know what one training step computes and what it changes. But Python still hides most of the work behind three calls: `model(features)`, `loss.backward()`, and `optimizer.step()`. Start [chapter 01](./01_execution_and_autograd_runtime.md) with a prediction: if we give the first layer all 32 rows at once instead of calling it 32 times, what work stays the same, and what work can PyTorch avoid?

## Official reading

- [Tensor fundamentals](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
- [Training-loop fundamentals](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
- [Module API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
- [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
