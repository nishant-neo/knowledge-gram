---
title: "09. Memory, allocation, and checkpointing"
tags: [pytorch, optimization, memory, checkpointing, offload]
---

# 09. Memory, allocation, and checkpointing

[Book](../README.md) | [Previous](./08_torch_compile.md) | [Next](./10_data_pipeline.md)

Imagine increasing the classifier's batch size until a training step no longer fits on the GPU. Which values were still needed when it ran out of room? Recall that the second layer needs the first layer's activation during [backward](./01_execution_and_autograd_runtime.md#3-follow-the-saved-values-into-lossbackward). If we keep more rows, we also keep more of those values. A value is **live** as long as something still needs it or keeps its storage alive.

We'll first distinguish memory in use from memory PyTorch has set aside for reuse. Then we'll look at what is live at the busiest point in a step and try a way to save memory: discard some forward values and recompute them when backward needs them. That's **activation checkpointing**, not saving model weights to disk.

Examples follow PyTorch 2.15 (APIs checked against v2.15.0 sources). CUDA measurements require CUDA-enabled PyTorch and a suitable GPU; the checkpoint correctness script requires only PyTorch on CPU. No GPU runtime results are asserted here.

## 9.1 Allocated, reserved, and externally visible are different quantities

PyTorch's CUDA **allocator** obtains device memory and hands it out to tensors. It can keep freed blocks for reuse instead of immediately returning them to the driver. `torch.cuda.memory_allocated()` reports currently allocated tensor memory through that allocator; `memory_reserved()` also includes blocks it still manages but can reuse. Freeing a tensor can therefore reduce allocated memory while leaving reserved memory unchanged.

`max_memory_allocated()` and `max_memory_reserved()` report peaks since their statistics were reset. Their maxima need not occur at the same instant, so subtracting the two maxima does not yield a meaningful "peak wasted memory" measurement. Resetting peak statistics does not free storage.

An external utility also sees memory outside these counters: CUDA context overhead, some library or communication allocations, direct allocations by extensions, and potentially other processes depending on the display. Reserved memory is therefore not a complete device-capacity ledger. CPU resident memory and pinned host buffers require separate accounting.

**Worked parameter budget:** ten million FP32 parameters require 40 MB in decimal units. Add 40 MB of dense gradients and 80 MB for two FP32 Adam moment buffers: approximately 160 MB before activations, workspaces, temporary updates, and allocator overhead. Optimizer state may be initialized lazily on the first update. Conventional [AMP](./07_precision_and_amp.md), with parameters left FP32, does not automatically halve all these components.

## 9.2 Liveness explains both genuine leaks and misleading plateaus

Storage remains live while anything references it: model state, gradients, saved backward tensors, Python lists, closures, hooks, views, or outputs held by a caller. The graph lifetime rules from [Chapter 06](./06_autograd_and_training_loops.md) explain why delaying backward can retain whole forward histories.

**Predict.** A loop keeps `output.detach()` in a list and deletes the original variable after each update. Will the GPU storage used by those outputs be free at the start of the next update?

<details markdown="1">
<summary>Check the two kinds of ownership</summary>

No. The list still owns a tensor that uses each output's storage. Detaching breaks the connection to the operations that produced it; it does not copy the values or move them off the GPU. Compare allocated memory at the start of successive updates to look for this pattern.

</details>

`history.append(output.detach())` removes differentiation history but still retains each output on its device. A bounded detached scalar metric is different from an unbounded collection of detached activations. Moving retained diagnostics to CPU trades device memory for host memory and transfer cost; it does not make an unlimited archive safe.

Views add a less obvious lifetime. A tiny slice can retain its original large allocation, and `detach()` preserves that alias. If an independently stored small sample is needed, clone the detached slice and release every reference to the original. Logical `numel() * element_size()` counts a view's addressed elements, not necessarily the backing allocation it keeps alive.

Compare allocated memory at the **same lifecycle point** across iterations, after lazy state initialization and consistent gradient clearing. A growing same-point allocation suggests retained state. A stable allocated level with a higher reserved plateau can instead reflect normal caching. Shape-dependent workspace peaks and compiled/CUDA-graph pools can also change reservation without an unbounded Python leak.

## 9.3 Fragmentation requires evidence, not just a reserved gap

A caching allocator reuses blocks to avoid repeatedly asking the driver for memory. Fragmentation occurs when available pieces cannot conveniently satisfy a requested allocation, often because live blocks separate otherwise free regions or allocation sizes vary substantially.

Think of a simplified block map: `[free 3][live 2][free 3]`, in MiB. There are 6 MiB free in total, but a single 5 MiB request cannot fit in either hole. Compare that with `[live 2][free 6]`: same totals, different answer. A real allocator can ask for more device memory or use other blocks, so a failed allocation still needs evidence about the available blocks and device capacity.

The gap between reserved and allocated includes useful cache; it is not itself proof of fragmentation. Inspect `torch.cuda.memory_summary()`, `memory_stats()`, and, for deeper investigation, `memory_snapshot()`. With the native allocator, inactive split blocks can support a fragmentation hypothesis. Some statistics and tuning controls are allocator-backend-specific.

For a timeline of who allocated what, the official workflow records allocation history with stack traces and then inspects it visually:

```text
torch.cuda.memory._record_memory_history()   # before the steps of interest
... run a few representative steps ...
torch.cuda.memory._dump_snapshot("snapshot.pickle")
# open the pickle in https://pytorch.org/memory_viz
```

The leading underscores mean these functions lack the usual public-API stability promise, even though the official memory guide documents them. Recording stack traces adds overhead, so do not time steps while it is enabled; allocations made outside PyTorch's allocator, such as NCCL buffers, do not appear.

First reduce unnecessary live tensors and stabilize pathological shape variation. Only then test an allocator configuration against the actual failure pattern, following the installed release's documentation. Options are set through `PYTORCH_ALLOC_CONF` before the first CUDA allocation (2.15 keeps `PYTORCH_CUDA_ALLOC_CONF` as an alias). For example, the native allocator's `max_split_size_mb` setting is ignored by `backend:cudaMallocAsync` and can also worsen performance, while `expandable_segments:True` (documented as experimental) lets segments grow instead of creating many fixed-size ones, which can reduce fragmentation from varying allocation sizes.

`torch.cuda.empty_cache()` releases unused releasable cache, not live tensors. It can be useful between phases or when sharing capacity with another application. Calling it every training step does not fix a retained reference and can force later allocations back through expensive paths. A lower external memory number is not evidence of faster or more memory-efficient training.

## 9.4 Measure a complete, explicitly bounded step

**Integration fragment - one-device CUDA measurement.** `step` must perform one full training update, return no retained GPU output, and use the selected device. Warm up representative shapes first, including optimizer-state initialization. Keep gradient-clearing and input-residency policies identical between candidates.

```python
import time

import torch

def measure_step(step, device="cuda:0"):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("measure_step requires an available CUDA device")
    torch.cuda.synchronize(device)
    allocated_before = torch.cuda.memory_allocated(device)
    reserved_before = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    step()
    torch.cuda.synchronize(device)
    elapsed_ms = 1000 * (time.perf_counter() - start)
    return {
        "elapsed_ms": elapsed_ms,
        "allocated_before": allocated_before,
        "allocated_after": torch.cuda.memory_allocated(device),
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "reserved_before": reserved_before,
        "reserved_after": torch.cuda.memory_reserved(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
    }
```

The peak includes allocations already live at entry. Subtracting the starting allocation gives an incremental high-water mark, not total allocation traffic. This synchronized wall-clock boundary measures host work plus completion of device work, not only kernel duration.

Read the return fields in time order. If a toy step enters at 100 MiB, rises to 180 MiB during backward, and exits at 100 MiB, an end-of-step reading misses the entire 80 MiB excursion. The first synchronization keeps earlier work out of the timing window; the last keeps the stopwatch running until the update finishes.

Warm-up executes real updates: use independently restored training states when comparing alternatives. Measure cold-start memory separately when [compilation](./08_torch_compile.md) or graph capture matters. A single measured step is a diagnostic sample, not a statistically reliable performance result; repeat representative blocks without introducing cache-clearing behavior absent from deployment.

## 9.5 Checkpointing changes what backward must reconstruct

Activation checkpointing avoids retaining selected internal tensors and recomputes them during backward. Parameters, boundaries needed for replay, outputs referenced elsewhere, and non-checkpointed activations remain live. It is not model serialization or an optimizer-state checkpoint.

Picture a region `x → first layer → h → second layer → y`. If the second layer's weight gradient needs `h`, ordinary backward can read the saved `h`. With the two layers checkpointed as one region, backward can rebuild `h` from the saved boundary `x` and the layer parameters. Keeping an extra reference to `h` outside the region defeats that particular saving. Changing a parameter inside the region would also make the replay a different calculation.

Use `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` explicitly. In 2.15, omitting the argument warns and falls back to the older reentrant variant, and the documentation states that a future release will raise instead. The recommended non-reentrant implementation supports broader autograd usage and can stop recomputation once needed intermediates have been recovered. It still records graph structure; "checkpointed" does not mean "executed under no-grad with no graph."

An idealized activation-only budget illustrates the trade-off. Suppose twelve blocks retain twelve 32 MiB tensors, totaling 384 MiB. A hypothetical four-segment schedule retains four 32 MiB boundaries and needs at most three such tensors during one segment's replay: about $128+96=224$ MiB. This estimate excludes common inputs, outputs, workspaces, and overlapping lifetimes; it is not a guaranteed peak reduction. Measure the real peak because recomputation can create a new maximum.

Choose boundaries by saved bytes versus replay cost. Recomputing cheap pointwise chains can be preferable to repeating expensive matrix multiplications, although the actual saved tensors and backend fusion determine the result. Selective activation checkpointing expresses that choice per ATen operator: with `ops = [torch.ops.aten.mm.default, torch.ops.aten.addmm.default]`, pass `context_fn=functools.partial(create_selective_checkpoint_contexts, ops)` (from `torch.utils.checkpoint`, non-reentrant only) to save matrix-multiplication outputs and recompute everything else. A biased `nn.Linear` dispatches `addmm`, so listing only `mm` would miss it. A policy function allows finer decisions. If optimizer temporaries dominate the peak, activation checkpointing may address the wrong component.

**Standalone CPU correctness script - replay dropout consistently:**

```python
import copy

import torch
from torch.utils.checkpoint import checkpoint

torch.manual_seed(29)
plain = torch.nn.Sequential(
    torch.nn.Linear(8, 16),
    torch.nn.GELU(),
    torch.nn.Dropout(0.2),
    torch.nn.Linear(16, 8),
).train()
rematerialized = copy.deepcopy(plain)
source = torch.randn(4, 8)
x_plain = source.clone().requires_grad_()
x_checkpoint = source.clone().requires_grad_()

torch.manual_seed(91)
y_plain = plain(x_plain)
torch.manual_seed(91)
y_checkpoint = checkpoint(
    rematerialized,
    x_checkpoint,
    use_reentrant=False,
    preserve_rng_state=True,
)
torch.testing.assert_close(y_checkpoint, y_plain)
y_plain.square().mean().backward()
y_checkpoint.square().mean().backward()
torch.testing.assert_close(x_checkpoint.grad, x_plain.grad)
for a, b in zip(plain.parameters(), rematerialized.parameters()):
    torch.testing.assert_close(b.grad, a.grad)
```

Checkpointed functions must tolerate replay without changing the intended computation. Updating BatchNorm running statistics, incrementing counters, mutating caches, doing I/O, or stepping an optimizer inside the region can produce extra state changes. Non-reentrant early stopping means side effects should not even be assumed to run exactly twice.

Default RNG preservation covers CPU and one inferred accelerator device type, not arbitrary Python/NumPy generators or newly introduced devices. Disabling preservation can change dropout masks between forward and replay, invalidating a same-forward gradient comparison. The checked implementation also documents that compilation can enforce RNG preservation regardless of that flag.

The default determinism check compares metadata such as shapes, dtypes, and devices--not tensor values or arbitrary state. Passing it is not a gradient-correctness certificate. Compare derivatives and state explicitly.

## 9.6 Offload exchanges device capacity for transfer and host capacity

`torch.autograd.graph.save_on_cpu(pin_memory=True)` stores tensors saved for backward on CPU and retrieves them when needed. It does not move the entire model, outputs, or optimizer state, and independent references can keep original GPU storage alive.

**Integration fragment - CUDA model and same-device floating regression batches.** Call backward on the returned scalar outside this function; sufficient host and pinned-memory capacity is required.

```python
import torch
import torch.nn.functional as F

def offloaded_loss(model, inputs, targets):
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        prediction = model(inputs)
        loss = F.mse_loss(prediction, targets)
    return loss
```

For $S$ bytes offloaded and later restored over a hypothetical link budget $B$, serial transfer time is at least approximately $2S/B$, before latency and contention. Pinned memory enables suitable asynchronous copies; it does not establish useful overlap automatically. Offload can be attractive when recomputation is expensive, but host pressure and transfer stalls can become the new bottleneck.

Compare checkpointing, offload, [smaller correctly accumulated microbatches](./06_autograd_and_training_loops.md), and precision changes against the same quality and update contract. Report both peak memory and time, including transfers and replay.

## Exercises with solutions

1. Allocated memory is 3 GiB and reserved memory is 5 GiB. Is 2 GiB necessarily fragmentation?

   **Solution:** No. It includes reusable cache. Inspect allocation patterns and allocator statistics, and establish that a required allocation cannot use available pieces before diagnosing fragmentation.

2. A detached 4 KiB slice keeps a 1 GiB allocation alive. What must change?

   **Solution:** Make an independent small copy and release all aliases to the large storage. Detachment alone changes graph ownership, not storage ownership.

3. Checkpointed gradients match, but a module counter advances differently. Is the change acceptable?

   **Solution:** Not under an equivalent-state contract. RNG preservation does not restore arbitrary buffers or counters. Move the state change outside replay and test it separately.

4. Offloading 512 MiB over a hypothetical sustained 16 GiB/s link takes what serial round-trip budget?

   **Solution:** $2\cdot0.5/16=0.0625$ seconds, or 62.5 ms, before overhead. Overlap can hide part of that cost only if the schedule and resources actually permit it.

## Chapter summary

Separate live allocations, allocator reservation, peaks, and external device usage. Diagnose references before fragmentation and measure full-step liveness before choosing a remedy. Checkpointing trades retention for replay; offload trades it for transfers and host storage. Both require derivative and state validation using the [correctness and benchmark recipes](../appendices/b_correctness_and_benchmark_recipes.md).

## Official sources

- [CUDA memory management, statistics, and allocator controls, PyTorch v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/notes/cuda.md).
- [Understanding CUDA memory usage: snapshots and the memory visualizer](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/torch_cuda_memory.md).
- [Checkpoint documentation and RNG/device limitations](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/checkpoint.md).
- [`checkpoint` implementation: non-reentrant behavior, determinism checks, and selective checkpointing](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/checkpoint.py).
- [`save_on_cpu` implementation and pinned-memory contract](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/graph.py).

[Book](../README.md) | [Previous](./08_torch_compile.md) | [Next](./10_data_pipeline.md)
