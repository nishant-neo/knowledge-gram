---
title: "04 - Profiling and Bottleneck Diagnosis"
tags: [profiling, diagnosis, performance]
---

# 04. Profiling and bottleneck diagnosis

[Contents](../README.md) | [Previous](./03_measurement_and_experiments.md) | [Next](./05_tensor_layouts_and_vectorization.md)

Bring the two timings from [chapter 03](./03_measurement_and_experiments.md). They tell you how long each first-layer implementation took, not what PyTorch did inside it. In this chapter we'll use a profiler to check one prediction: **the row loop asks PyTorch to apply the linear layer 32 times, while the batched version asks once.** Then we'll use that same habit to read a more complicated training or inference trace.

On a first read, [run the CPU trace](#a-complete-cpu-profiling-example) and look at the call counts. Read the timeline and scoring-batch sections next. Save profiler schedules and device-specific options for when you need to profile a longer run.

## A profiler answers where, not automatically why

A benchmark says that a defined workload takes some amount of time. A profiler gives observations about operations, call counts, shapes, allocations, and timing relationships. The optimization task is to turn those observations into a causal hypothesis.

For example:

> The GPU timeline contains many short scoring kernels separated by host gaps. The application loops over candidates in Python. Batching candidates may reduce enqueue overhead.

That hypothesis names an observation, a mechanism, and a proposed intervention. "GPU utilization is low, so increase batch size" skips the mechanism and can easily target the wrong problem.

Start broad. Distinguish input preparation, transfer, forward, backward, optimizer work, postprocessing, and output writing. Only then zoom into an expensive region.

## Read operator tables carefully

Profiler tables commonly show:

- **Self CPU time:** Time attributed to the operator excluding nested operators.
- **Total CPU time:** Includes child operations.
- **Device time:** Time associated with device execution; aggregation/column names depend on the profiler version/backend.
- **Call count:** How frequently an operation appears.
- **Input shapes:** Which workload instances produced those calls.
- **Memory allocation deltas:** Allocation activity, not necessarily full peak live memory.

Adding parent and child total times double-counts work. Adding concurrent device intervals can exceed wall time. A large CPU time for a synchronization function can reflect waiting for earlier GPU work.

**Pause and predict:** In a simplified trace, `row_loop` takes 12 ms total, including 9 ms in its linear calls. Does `12 + 9` tell you the time spent in the loop?

<details markdown="1">
<summary>Check the nesting</summary>

No. Picture a 12 ms bar for `row_loop` with the linear calls drawn *inside* it. Adding 9 ms again counts those calls twice. If the linear calls are the only children in this simplified trace, the parent has 3 ms of self time.

</details>

The correct next step after a suspicious table entry is often a timeline, not a rewrite.

## A complete CPU profiling example

This standalone example repeats the CPU benchmark's setup, but profiles just **one call of each implementation**. Predict the number of linear calls and stack calls before running it. The script prints the operator names as PyTorch reports them: `aten::linear` is a name for the linear operator, not the name of a GPU kernel.

```python
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function

torch.manual_seed(0)
torch.set_num_threads(1)
features = torch.randn(32, 4)
layer = nn.Linear(4, 8)


def row_loop():
    return torch.stack([layer(row) for row in features])


def batched():
    return layer(features)


with torch.no_grad():
    torch.testing.assert_close(row_loop(), batched())
    for name, operation in (("row_loop", row_loop), ("batched", batched)):
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            with record_function(name):
                operation()
        stats = prof.key_averages()
        counts = {event.key: event.count for event in stats}
        print(f"{name}: linear={counts.get('aten::linear', 0)}, "
              f"stack={counts.get('aten::stack', 0)}")
        print(stats.table(sort_by="self_cpu_time_total", row_limit=8))
        prof.export_chrome_trace(f"{name}_cpu_trace.json")
```

Expect `linear=32, stack=1` for the row loop and `linear=1, stack=0` for the batched call. The `record_function` label is a named region that groups the work for one implementation. Its total CPU time can include the linear calls underneath it, so don't add the parent time to the child times. Also, 32 linear calls doesn't prove dispatch is responsible for the entire timing difference: the backend can do different work for a vector and a matrix. Use the trace to check what changed; use the benchmark to put a number on the difference.

For a CUDA profiling run, deliberately move the model/inputs to the intended GPU, request `ProfilerActivity.CPU` and `ProfilerActivity.CUDA`, warm the actual path, and sort by device time. Current releases (checked against 2.15) name these aggregates `device_time_total` and `self_device_time_total`; the older `cuda_time_total`-style attribute names are deprecated aliases. Do not interpret the CPU example as a substitute for measuring GPU kernels.

The PyTorch profiler shows a Triton kernel, including one generated by `torch.compile`, as a named device interval. It does not explain what happens inside that kernel. [Chapter 19](./19_triton_debugging_and_profiling.md) covers inspecting and profiling Triton kernels once the timeline has shown that one matters.

Trace files can contain names, shapes, paths, and application metadata. Keep sensitive traces local or use approved tooling; do not casually upload them to a public viewer.

## Capture representative windows

A training job might run for hours. Profiling all of it creates overhead, large traces, and difficult analysis. PyTorch's profiler supports a schedule with wait, warm-up, and active intervals; calling `prof.step()` advances the schedule at your chosen iteration boundary.

The intervals are iterations, not seconds. A schedule for a dataloader step is meaningful only if you consistently call `step()` after that step. An empty trace can result from collecting no active interval or failing to advance the schedule.

**Standalone CPU example - one scheduled window.** Steps 0 and 1 are wait and warm-up, steps 2-3 are recorded, and `on_trace_ready` fires once when the active window closes. `schedule` takes keyword-only arguments in current releases.

```python
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, schedule

torch.manual_seed(5)
model = nn.Linear(64, 64)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
inputs = torch.randn(32, 64)
saved = []


def save_trace(prof):
    path = f"scheduled_trace_{prof.step_num}.json"
    prof.export_chrome_trace(path)
    saved.append(path)


with profile(
    activities=[ProfilerActivity.CPU],
    schedule=schedule(wait=1, warmup=1, active=2, repeat=1),
    on_trace_ready=save_trace,
) as prof:
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        model(inputs).square().mean().backward()
        optimizer.step()
        prof.step()

assert len(saved) == 1, saved
print("Saved one active window:", saved[0])
```

Use a small active window after startup for steady state, plus a separate capture for startup or shape changes if those are important. Enable expensive stack tracing or detailed memory capture only when investigating a question that needs them.

Record-shapes instrumentation can alter object lifetimes and overhead. Confirm performance conclusions outside the profiler.

## A timeline reading method

Here's what to look for before worrying about exact operator names. In this sketch, time moves right. The CPU submits work for batch B while the GPU runs A, so the two rows overlap. The gap after A is where you should ask "what is B waiting for?" The picture alone doesn't tell you whether it is a slow transfer, late submission, or another dependency.

```text
CPU: [submit A] [--- submit B ---]
GPU:            [-- run A --]     [-- run B --]
                            ^ gap ^
```

Inspect the following in order:

1. **CPU supply:** Is the application preparing the next unit of work in time?
2. **Copies:** Are transfers repeated, unexpectedly large, blocking, or serialized?
3. **Device timeline:** Are there large idle intervals between useful kernels? This is a question about GPU busy time, not the warp occupancy defined in chapter 02.
4. **Kernel pattern:** Few long kernels, many tiny kernels, or repeated layout conversions?
5. **Synchronization:** Which dependencies cause the host or other streams to wait?
6. **Memory:** Which tensors or workspaces become live near the peak?
7. **Shape changes:** Do slow intervals correlate with larger sequences or recompilation?

A few long matrix kernels suggest a different investigation from thousands of tiny elementwise kernels. The latter can indicate launch overhead or fusion opportunities; the former may call for better dimensions, precision, algorithm selection, or simply accepting a strong library baseline.

Device "busy" time is not the same as achieving high arithmetic efficiency. A memory-stalled kernel can keep the GPU busy while doing little arithmetic.

## Worked diagnosis: a slow scoring batch

Suppose a **hypothetical** serial batch has:

| Region | Time |
| --- | --- |
| Read/decode/collate | 10 ms |
| Host bookkeeping | 1 ms |
| Host-to-device transfer | 4 ms |
| GPU model and scoring | 5 ms |

Total is 20 ms under the stated no-overlap assumption. Halving GPU compute saves only 2.5 ms, yielding 17.5 ms total. Halving preparation saves 5 ms, yielding 15 ms total.

Now imagine the profiler table highlights an expensive device reduction. That reduction may still be worth optimizing, but it does not become the largest end-to-end opportunity merely because it tops the device-only table.

A sensible sequence is:

1. Measure preparation separately with representative data.
2. Check whether input caching, batching, worker configuration, or decoding changes reduce the 10 ms region.
3. Check transfer volume and whether unchanged data is copied repeatedly.
4. Measure whether useful overlap is possible without buffer hazards.
5. Reprofile, because the dominant region may have changed.
6. Investigate the reduction only with the updated cost model.

If the initial assumption of serial execution was wrong, redraw the critical path before applying this arithmetic.

## Make the hypothesis falsifiable

These are possible explanations for a slow or memory-hungry run, not facts you can read straight from a trace. **Dominates** means you suspect something accounts for much of the runtime or memory you're measuring. Here's what each label means:

- **Python dispatch dominates.** The host spends enough time calling PyTorch and submitting many small GPU operations that the GPU sometimes waits for the next one. Think of the classifier's [32 separate layer calls versus one batched call](./01_execution_and_autograd_runtime.md#2-compare-one-batched-call-with-32-row-calls). The GPU gaps in the table are a clue, not proof: other things can leave the GPU waiting too.
- **Repeated copies dominate.** The program spends much of its time moving the same data again and again. For example, a loop might copy the same fixed weight tensor from CPU to GPU on every iteration even though the GPU could keep and reuse it.
- **Recompilation dominates slow calls.** With [`torch.compile`](./08_torch_compile.md), a compiled version may not cover a new input shape. The first call at that shape can spend time compiling another version, while later calls at the same shape reuse it. This hypothesis is about those slow calls, not necessarily the average.
- **Saved activations dominate peak memory.** An **activation** is an intermediate result, like the classifier's ReLU output. It's still **live** if its storage has to stay in memory, for example because backward needs it to compute a weight gradient. The hypothesis is that these saved results account for much of the memory in use at the busiest point of the step, rather than weights, optimizer state, or temporary buffers. If the peak grows with batch size while the model stays the same, that's a clue, not proof: other buffers can grow too.

Pick one explanation, change one thing, and measure the same outcome again. Decide in advance what result would count against your explanation:

| Hypothesis | What to look for | What to try | What would count against it |
| --- | --- | --- | --- |
| Python dispatch dominates | Short GPU operations with gaps while the host submits work | Batch equivalent operations, keeping the same useful work | Calls and host submission time drop, but the measured workload takes just as long |
| Repeated copies dominate | The same CPU-to-GPU transfer appears every step | Move the fixed tensor to GPU once before the loop | The repeated copies disappear, but step time barely changes |
| Recompilation dominates slow calls | Slow calls on new shapes line up with recompilation logs | Warm up the same shapes before repeating the test | The logs show no recompilation on the rerun, but the slow calls persist |
| Saved activations dominate peak memory | Many saved forward results are still in memory at the peak | Try [activation checkpointing](./09_memory_and_checkpointing.md#95-checkpointing-changes-what-backward-must-reconstruct): save fewer intermediate results and recompute them during backward | Saved activation memory drops substantially at the original peak, but total memory in use there barely changes |

Ruling out an explanation is progress: it tells you where not to spend more time.

## Exercises

1. Why can sorting by total CPU time repeatedly show both a module range and its matrix multiplication as expensive?
2. A GPU is idle while the host is blocked in data loading. Is a Triton rewrite your first experiment?
3. A function allocates 200 MiB over a window. Does it necessarily increase peak memory by 200 MiB?
4. After fusion, kernel count halves but request latency does not improve. Give two explanations.

### Solutions

1. The module's total includes its children. The table is hierarchical accounting, not disjoint wall-time segments.
2. No. First investigate the measured supply bottleneck. A device kernel cannot process unavailable input.
3. No. Allocations can be freed and reused, and their live intervals may not overlap the actual peak. Conversely, retained storage can matter even with little new allocation activity.
4. The fused region may be off the critical path or too small a fraction; the new kernel may consume more resources or do more traffic. Measurement noise and queueing are other possibilities to test.

## Take your trace into chapter 05

Our trace showed a `stack` in one version and not the other. Stacking builds a new result in memory; other operations, like transposing, may only change how an existing result is read. In [chapter 05](./05_tensor_layouts_and_vectorization.md), we'll learn to predict which is which before a profiler has to tell us.

## Official reading

- [Profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Profiler API and scheduling](https://docs.pytorch.org/docs/stable/profiler.html)
- [CUDA memory visualization](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)
