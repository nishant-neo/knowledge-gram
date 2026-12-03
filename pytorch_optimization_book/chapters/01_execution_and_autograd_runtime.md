---
title: "01 - How PyTorch Actually Executes"
tags: [pytorch, execution, foundations, autograd]
---

# 01. How PyTorch actually executes

[Contents](../README.md) | [Previous](./00_tensor_and_model_primer.md) | [Next](./02_hardware_and_cost_models.md)

## What did we actually ask PyTorch to do?

In [chapter 00](./00_tensor_and_model_primer.md), we trained a classifier that predicts whether the first feature in each row is positive. One line, `model(features)`, scored all 32 rows. Now imagine rewriting just its first layer to score one row at a time. If both versions do the same arithmetic, why might they take different amounts of time? And why might a line as small as `loss.item()` appear to cost more than the forward pass?

Both puzzles come from treating a line of Python as a unit of work. It isn't. We'll trace the same training step in the order it happens: **run the forward pass, compute gradients, then update the weights**. At each point we'll ask who does the work, which values it needs, and when it is safe to say the work is finished. You can run both code examples on a CPU. The later GPU timeline is illustrative, not a benchmark.

## What we'll do in this chapter

1. [Follow `model(features)` into PyTorch](#1-follow-modelfeatures-into-pytorch). Separate the Python call from the code that computes its result.
2. [Compare one batched call with 32 row calls](#2-compare-one-batched-call-with-32-row-calls). Keep the arithmetic the same while changing how it is handed to PyTorch.
3. [Follow the saved values into `loss.backward()`](#3-follow-the-saved-values-into-lossbackward). Check which forward values a real weight gradient needs.
4. [Put the same step on a GPU](#4-put-the-same-step-on-a-gpu) and [find the path that sets the step time](#5-find-the-path-that-sets-the-step-time). Use one timeline to explain why work can show up under the wrong line.

## 1. Follow `model(features)` into PyTorch

`model(features)` calls three modules in order: the first linear layer, ReLU, and the second linear layer. Zoom in on the first one. It takes `(32, 4)` features, an `(8, 4)` weight, and an `(8,)` bias. Its result has shape `(32, 8)`, as if we had written `features @ weight.T + bias`. That's the math, not a claim that PyTorch runs a separate transpose, multiply, and add exactly as written.

PyTorch calls an operation such as `linear` an **operator**. To execute it, PyTorch needs to know the tensors' **device**: the target that holds their data and where tensor operations generally run. A **CPU** (central processing unit) is the general-purpose processor running our Python code. A **GPU** (graphics processing unit) is a processor designed to do many computations in parallel. **CUDA** is NVIDIA's software platform for computing on its GPUs. The GPU is the hardware; CUDA is how PyTorch gets work onto an NVIDIA GPU. In PyTorch, `cpu` selects the CPU, and on an NVIDIA CUDA setup, `cuda:0` selects the first visible GPU.

```mermaid
flowchart LR
    A["Python calls the first linear layer"] --> B["PyTorch receives a linear operation"]
    B --> C["Dispatcher routes the operation"]
    C --> D["CPU implementation"]
    C --> E["CUDA implementation"]
```

In **eager mode**, the default in our script, PyTorch handles each operation as Python reaches it. The **dispatcher** routes an operator call based on information such as where the tensors live and how they are laid out. The **backend** is the code that implements operations for that target. For our CPU tensors, it runs compiled CPU code, possibly via a math library; Python does not multiply the individual numbers. With CUDA tensors, the implementation can launch one or more GPU kernels. The diagram shows the main path, not every internal operator call.

With `torch.compile`, PyTorch can instead capture a stretch of tensor operations and optimize them together. That stretch is a **compiled region**. For example, eager execution of `x.square() + 1` produces a tensor of squares, then adds `1`. If both operations are captured together, the compiler may combine them and write only the final result. This is called **fusion**. A region can be just part of a function, and compiling it doesn't guarantee that it runs as one kernel. We'll use eager mode for this chapter and return to compilation in [chapter 08](./08_torch_compile.md).

**A GPU kernel is a function that runs on the GPU. A GPU thread is one logical worker that runs that function.** A kernel launch can start many threads running the same code. Each thread can use its own index to decide which part of the data to process. A thread is not a physical GPU core; the hardware schedules threads in groups, and they don't all have to run at once.

Take our classifier's ReLU, which turns negative values into zero. It has `32 × 8 = 256` values to process. A simple kernel could assign one value to each of 256 threads: thread 0 reads value 0 and writes its result, thread 1 does the same for value 1, and so on. The threads run the same instructions on different values. That's one possible design, not a claim about PyTorch's implementation: a thread can process more than one value.

So a single Python call can contain several tensor operations, and a single tensor operation need not map to a single kernel. We *can* count how often our own code asks PyTorch to apply the whole layer. That's what we change next.

## 2. Compare one batched call with 32 row calls

Recreate the input and first layer of the classifier from [chapter 00](./00_tensor_and_model_primer.md). Compare just that layer: no labels, loss, or optimizer are needed to check this forward rewrite. Both paths use the same weights and bias.

```python
import torch
from torch import nn

torch.manual_seed(0)
features = torch.randn(32, 4)
first_layer = nn.Linear(4, 8)

with torch.no_grad():
    loop_result = torch.stack([first_layer(row) for row in features])
    batched_result = first_layer(features)

torch.testing.assert_close(loop_result, batched_result)
print("Equivalent output shape:", tuple(batched_result.shape))
```

Each row needs eight dot products, so both versions compute 256 dot products of length four. What changes is how they reach the backend:

| Row loop | Batched call |
| --- | --- |
| Call the layer 32 times with a vector of shape `(4,)`. | Call it once with a matrix of shape `(32, 4)`. |
| Collect 32 outputs of shape `(8,)`, then stack them. | Get the `(32, 8)` output directly. |
| Give the backend one row at a time. | Give it all the rows in one call, so it can reuse weights across them. |

`assert_close` checks the outputs within numerical tolerance; it doesn't tell us how fast they are. Our **hypothesis** is a testable idea: the batched version will finish sooner on the same CPU because it makes fewer layer calls and skips stacking. When we time both versions in [chapter 03](./03_measurement_and_experiments.md), we can check whether it finishes sooner. The timing alone won't tell us why.

We also turned off gradient tracking to isolate the forward pass. If this were a rewrite of the *training* loop, agreeing on forward outputs alone would not check the gradients or the update. Let's look at what the training step needs that this comparison didn't.

## 3. Follow the saved values into `loss.backward()`

The first layer feeds ReLU, which produces a `(32, 8)` **activation**: a tensor of intermediate values passed to the next layer. The second layer reads that activation to make `(32, 2)` **logits**, the raw class scores. This is the **forward pass**: using the current weights to compute outputs and, in training, the loss. Once we have the logits, do we still need the activation? Not to report a prediction, but yes to compute a weight **gradient**: how sensitive the loss is to changes in that weight.

Take one weight in the second layer that connects hidden feature 3 to class 0. For a single row, the logit contains `hidden[3] * weight[0, 3]`. If `hidden[3]` was `2`, increasing that weight by `0.01` would increase the logit by `0.02`. If the feature was zero after ReLU, changing the weight wouldn't affect this row's logit at all. The backward pass therefore needs two things for each row: **how much the loss changes with the logit**, and **the feature value used to produce that logit**. It multiplies those two numbers and sums the contributions across the batch.

Append this block to the previous script, **outside** `torch.no_grad()`. It finishes the classifier and checks that calculation for one weight. `retain_grad()` lets us inspect the gradient on the intermediate `logits`; we don't need it for ordinary training.

```python
targets = (features[:, 0] > 0).long()
second_layer = nn.Linear(8, 2)

hidden = first_layer(features).relu()       # (32, 8)
logits = second_layer(hidden)               # (32, 2)
logits.retain_grad()
loss = nn.functional.cross_entropy(logits, targets)
loss.backward()

expected = (logits.grad[:, 0] * hidden.detach()[:, 3]).sum()
torch.testing.assert_close(second_layer.weight.grad[0, 3], expected)
print("The checked weight gradient matches the sum over the 32 rows.")
```

In the script, `hidden` is visible because we gave it a name. In the original `nn.Sequential` it had no name in our Python code, but **autograd**, PyTorch's automatic differentiation system, still recorded the dependencies and kept the values its formulas needed. The **backward pass** follows those dependencies from the loss toward the weights to compute their gradients. That's why deleting a variable name doesn't necessarily release a tensor's storage during training, and why overwriting a saved value in place can make `backward()` fail. After a normal backward pass, autograd releases its saved values as it no longer needs them; references your own code keeps can still hold storage.

We stopped at `loss.backward()` to inspect the gradient. The next line in the original loop, `optimizer.step()`, consumes that gradient and changes the weights. This gives us the dependencies to trace on a GPU: **scores before loss, loss before backward, gradients before update**.

**Pause and predict:** `features` doesn't require a gradient. Does that mean backward can forget the feature values before it computes the first layer's weight gradients?

<details markdown="1">
<summary>Check which values backward needs</summary>

There is no gradient on `features` in this script because we didn't ask PyTorch to compute one. That doesn't make the features disposable: the first linear layer still needs their *values* to compute its own weight gradients. Whether a tensor needs a derivative and whether a backward formula needs its value are two different questions.

</details>

## 4. Put the same step on a GPU

Suppose the classifier and its inputs are already on a CUDA device. In GPU documentation, the CPU side is the **host** and the GPU side is the **device**. Python still runs on the host. When it calls `model(features)`, PyTorch does some work on the host and **enqueues** (submits) GPU work to a **stream**, an ordered queue. When the call returns, `logits` is a CUDA tensor that the next call can use to submit more GPU work; its values don't have to be ready yet. This is **asynchronous execution**: submitting work and finishing it are separate events.

Here's the part of the classifier step we're following. Compare leaving the optional line out with putting it in:

```python
logits = model(features)
loss = nn.functional.cross_entropy(logits, targets)
# value = loss.item()  # Optional: read the loss as a Python number.
loss.backward()
optimizer.step()
```

Read across each row to see what the CPU and GPU are doing **at the same time**. The numbers are illustrative time units, not measurements. Each stage stands in for potentially several kernel launches; assume one stream and ignore the scalar copy time.

| Time | GPU in either version | CPU without `.item()` | CPU with `.item()` |
| --- | --- | --- | --- |
| 0-1 | Waiting for the first work | Submits forward work | Submits forward work |
| 1-2 | Runs forward | Submits loss work | Submits loss work |
| 2-4 | Still runs forward | Runs backward bookkeeping on the host and submits backward and update work | Waits inside `.item()` |
| 4-5 | Finishes forward | Has returned from the update call in this example; can do other host work | Still waits |
| 5-7 | Runs the loss calculation | Doesn't need to read the loss | Still waits until the loss value is ready |
| At 7 | Can start backward **if already queued** | Backward and update are already queued | `.item()` returns; the host can now start submitting backward work |

**What overlaps?** From time 1 to 2, the CPU submits the loss while the GPU is still running forward. The loss itself does **not** run alongside forward on this stream: it needs the logits. Likewise, the update can be queued before backward finishes, but can't run ahead of it. The overlap here is between **host submission and GPU execution**, not between dependent GPU stages.

**What does `.item()` change?** It asks for the actual loss as a Python number, so the host must wait for the GPU to produce it. That's a point of **synchronization**. In the example, timing the first two Python calls gives 2 units; timing `.item()` gives 5. Those 5 units mostly belong to forward and loss work that was still running. Removing the read doesn't remove that work, but it does let the host submit backward sooner. [Chapter 03](./03_measurement_and_experiments.md) shows how to time completed GPU work instead of mistaking submission time for execution time.

## 5. Find the path that sets the step time

Extend the classifier to use a new batch on every iteration. Suppose the CPU can prepare the next batch in **4 ms** while the GPU takes **6 ms** to finish the current update, both starting at the same time. Ignoring transfer costs, the next forward pass can't start until *both* are ready: it needs the new data and the updated weights. That's **6 ms**, not 10 ms. Making the loader twice as fast doesn't change the start time in this example. If instead loading took **8 ms**, the GPU would wait 2 ms after the update, and faster loading could help.

The chain of work and waits that determines when we can finish is the **critical path**. To find it in a trace, ask what the next operation is waiting for. In our example the answer might be CPU submissions, the first layer's device computation, or the next batch. Each calls for a different change. Batching may cut repeated submissions, but it doesn't remove the first layer's dot products. Later we'll use [compilation](./08_torch_compile.md) and [multiple streams](./11_transfers_streams_and_graphs.md) when there's evidence they can shorten that path, not just because they're available.

## Quick terminology review

| If you're asking... | Recall... |
| --- | --- |
| What did Python ask for, and what ran it? | `linear` is a PyTorch **operator**. The **dispatcher** routes the call to an implementation; the **backend** does the work. On a GPU that can involve several **kernels**: functions run by many logical workers called **threads**. |
| Is CUDA the GPU? | No. The **GPU** is the processor. **CUDA** is NVIDIA's software platform for using it. |
| What passes from forward to backward? | The **forward pass** produces activations, logits, and the loss. **Autograd** keeps values needed to compute **gradients** in the **backward pass**. The optimizer then uses those gradients to update the weights. |
| Why can Python move on before the GPU finishes? | The **host** submits work to a **stream** on the GPU. Submission is **asynchronous**; reading the loss back with `.item()` is a point where the host **synchronizes** with the device. |

For a reference across chapters, see [Appendix A](../appendices/a_glossary_and_math.md#execution-and-systems-vocabulary).

## Exercises

1. What changes and what stays the same when you replace the 32 calls to `first_layer` with one? Can you infer the number of GPU kernels from the Python code?
2. If hidden feature 3 is zero for one row, how much does that row contribute to the gradient of `second_layer.weight[0, 3]`?
3. At time 2, can the CPU submit backward without `.item()`? Can the GPU begin running it at that point? What changes if you insert `.item()`?
4. If loading takes 8 ms and the update takes 6 ms, both starting together, will cutting the update to 3 ms let the next forward pass start earlier?

### Solutions

1. Both versions compute the same dot products and bias additions. Batching removes repeated layer calls and the final stack; it doesn't tell you how many kernels the backend launches.
2. Zero. That row's contribution is its logit gradient multiplied by the hidden feature, which is zero.
3. The CPU can submit backward, but the GPU can't run it until forward and loss work ahead of it have finished. With `.item()`, the host waits for the loss before it can even submit backward. A timer around `.item()` therefore includes waiting for work requested by earlier lines.
4. No. With those assumptions, the next batch still isn't ready until 8 ms. The GPU would wait 5 ms instead of 2 ms.

## Take this example into chapter 02

We've followed one step from Python calls to backend work, seen why training keeps some intermediates alive, and separated when work is queued from when it completes. We still haven't established what will dominate runtime. In [chapter 02](./02_hardware_and_cost_models.md), we'll start by counting the arithmetic and data behind the first layer, then use those counts to decide what to measure.

## Official reading

- [CUDA semantics and asynchronous execution](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [PyTorch compiler overview](https://docs.pytorch.org/docs/stable/torch.compiler.html)
- [CPU threading notes](https://docs.pytorch.org/docs/stable/notes/cpu_threading_torchscript_inference.html)
