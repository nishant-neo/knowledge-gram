---
title: "01 - How PyTorch Actually Executes"
tags: [pytorch, execution, foundations, autograd]
---

# 01. How PyTorch actually executes

[Contents](../README.md) | [Previous](./00_tensor_and_model_primer.md) | [Next](./02_hardware_and_cost_models.md)

## One source line can involve many layers

Consider `y = torch.relu(x @ weight + bias)`. The Python expression describes mathematics, not an execution schedule. In eager execution, it can lead to separate matrix multiplication, addition, and activation work, with dispatch, allocations, and possibly autograd bookkeeping between them. The exact implementation depends on shapes, dtype, device, layouts, and library/compiler choices.

A useful layered picture is:

```mermaid
flowchart TD
    A[Python application and input pipeline] --> B[PyTorch operators and dispatcher]
    B --> C[Backend libraries or generated kernels]
    C --> D[CPU workers or GPU queues]
    D --> E[Memory and arithmetic hardware]
    B --> F[Autograd graph and saved values]
    F --> C
```

The layers are not interchangeable. Removing Python overhead helps a host-limited program; it does not necessarily accelerate a single long matrix multiplication. Rewriting an already efficient matrix multiplication kernel does not eliminate JSON decoding or a blocking data read.

## Eager dispatch and library calls

In eager mode, Python invokes operations as control flow reaches them. The dispatcher selects an implementation using properties such as device and dtype. A backend may invoke a vendor library or a native PyTorch kernel. That backend can itself allocate workspaces or launch more than one kernel.

This explains why these quantities differ:

- Number of Python source lines.
- Number of PyTorch operator calls.
- Number of device kernels.
- Number of physical hardware instructions.

An `einsum` expression is not automatically one fused kernel. A short Python expression can still materialize a large intermediate. Conversely, an apparently complex library operation may use an exceptionally optimized implementation.

On the CPU, tensor operations may execute in native code with internal worker threads. A Python loop around many small operations can pay interpreter and dispatch cost repeatedly. More CPU threads are not always better: small operations, memory contention, multiple processes, and thread startup/scheduling can make an oversized thread budget counterproductive.

## GPU execution is queued, not a synchronous function call

The CPU typically enqueues GPU work and continues. A **stream** is an ordered queue of device work. Operations in a stream observe that stream's ordering, but independent streams require explicit dependencies when they share data.

Suppose the host enqueues three kernels and then reads the clock. The elapsed host time may mostly measure enqueue overhead. It does not establish that the kernels finished. A later `.item()`, blocking transfer, or synchronization can appear slow because it waits for previously queued work.

Some synchronizations are implicit. Operators whose output size depends on device values, such as `nonzero` or boolean-mask indexing, must wait for those values before allocating a result. `torch.cuda.set_sync_debug_mode("warn")` reports many synchronizing CUDA calls, which helps locate waits you did not write explicitly.

This book calls this **attribution displacement**: the location where the host waits is not necessarily the location responsible for all the queued computation. Removing a visible wait can merely move the wait somewhere else.

Correct timing is developed in [chapter 03](./03_measurement_and_experiments.md). Correct multi-stream dependencies and lifetimes are developed in [chapter 11](./11_transfers_streams_and_graphs.md). Do not introduce side streams merely because an application has several conceptual stages.

## A concrete vectorization example

This standalone CPU example compares two equivalent ways to apply a weight matrix to rows. It checks numerical agreement; it does not assert which implementation is faster.

```python
import torch

torch.manual_seed(2)
x = torch.randn(64, 32, dtype=torch.float64)
weight = torch.randn(32, 16, dtype=torch.float64)

row_results = []
for row in x:
    row_results.append(row @ weight)
loop_result = torch.stack(row_results)
batched_result = x @ weight

torch.testing.assert_close(
    loop_result, batched_result, rtol=1e-10, atol=1e-10
)
print("Equivalent output shape:", tuple(batched_result.shape))
```

The first version performs 64 individual row operations and constructs a result list. The second exposes a matrix multiplication, allowing the backend to operate on a larger problem with more reuse and fewer dispatches.

This is not a universal "replace every loop" rule. A loop over variable-sized sequences might avoid enormous padding. An all-pairs broadcast might replace a small loop with an unmanageable intermediate. Vectorization must preserve the work definition and respect memory limits.

## Autograd adds a second execution problem

When gradients are enabled and relevant inputs require them, autograd records a graph of differentiable operations. Backward traverses the dependencies needed to propagate gradients. Some forward values must remain available until backward consumes them.

Three consequences matter for optimization:

1. A forward expression's temporary can have a longer lifetime during training than during inference.
2. An in-place operation can invalidate a value required by backward, even if the forward output looks correct.
3. Saving an output tensor in a Python container can retain more computation history and storage than expected.

For example, accumulating graph-connected loss tensors for an entire epoch can retain their graphs. Detaching an observation separates it from differentiation, but detached tensors can still occupy device storage. "Detached" does not mean "stored on CPU" or "free."

Autograd generally frees saved values as permitted during a normal backward traversal; explicitly retaining graphs changes that behavior. Use `retain_graph=True` only for an actual need, not as a routine response to an unexplained error.

## Compilation changes the boundaries

`torch.compile` can capture suitable regions, reduce Python/dispatch overhead, fuse operations, and select generated implementations. It does not mean the whole application has become one kernel, nor does it mean every possible input shares one compiled program.

Compilation may introduce:

- Up-front compilation and autotuning work.
- Guards on assumptions such as shape, dtype, stride, or Python values.
- Multiple specialized variants.
- Graph breaks around unsupported or intentionally eager regions.
- Different numerical operation order.

This makes compiled and eager execution separate experimental configurations. A compile-enabled model with a (hypothetical) five-minute cold-start cost may still be useful for long training, but inappropriate for a short-lived worker unless caches and startup behavior are addressed.

The detailed workflow is in [chapter 08](./08_torch_compile.md).

## Critical paths, not sums of isolated costs

A timeline can contain CPU work, transfers, kernels, and communication that overlap. The application's completion time follows the longest dependency chain, or **critical path**. Adding the duration of every recorded event can overestimate wall time because some events run concurrently.

The reverse mistake is to ignore dependencies and assume perfect overlap. A GPU cannot consume a batch before the batch exists. A CPU buffer cannot be overwritten safely while an asynchronous transfer is still reading it. Resource contention can also prevent independent work from overlapping usefully.

Before optimizing a stage, draw:

1. Which stage produces each input.
2. Which stage waits for it.
3. Which resource executes the work.
4. Which buffers must stay alive.

A performance explanation that omits these four facts is often only a guess.

## Exercises

1. Why might `loss.item()` appear expensive even when converting one scalar should require little arithmetic?
2. A vectorized rewrite increases memory by 20 times and becomes slower. Does that disprove vectorization?
3. Why can a tensor become unnecessary for a forward-only function but remain necessary during training?
4. A profiler reports 30 ms of CPU events and 40 ms of GPU events, but wall time is 50 ms. Is the measurement necessarily inconsistent?

### Solutions

1. The host may wait for queued GPU work that produces the scalar. The cost includes dependency waiting, not merely scalar conversion.
2. No. The rewrite changed materialization and memory traffic. Exposing larger operations is useful only when the resulting resource trade-off is appropriate.
3. A backward formula may need its value. Liveness is determined by future consumers, including differentiation.
4. No. Some CPU and GPU intervals can overlap, and nested CPU events can overlap in accounting as well. Inspect the timeline and measurement boundary.

## Summary

Think in layers and dependencies. Python, operators, kernels, and hardware instructions are different accounting units. A correct optimization targets the layer on the critical path and preserves the values, state, and ordering that other layers require.

## Official reading

- [CUDA semantics and asynchronous execution](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [PyTorch compiler overview](https://docs.pytorch.org/docs/stable/torch.compiler.html)
- [CPU threading notes](https://docs.pytorch.org/docs/stable/notes/cpu_threading_torchscript_inference.html)
