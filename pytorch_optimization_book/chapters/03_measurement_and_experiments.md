---
title: "03 - Measurement and Experimental Design"
tags: [benchmarking, experiments, correctness]
---

# 03. Measurement and experimental design

[Contents](../README.md) | [Previous](./02_hardware_and_cost_models.md) | [Next](./04_profiling_and_diagnosis.md)

We have two ways to compute the classifier's first layer: call it once per row or once for the whole batch. [Chapter 02](./02_hardware_and_cost_models.md) counted the same dot products in both. Now we'll find out what the cost model couldn't tell us: **which version finishes sooner on our CPU, under the same conditions?** You can run the main experiment without a GPU.

On a first read, follow three steps: [decide what to time](#define-the-question-before-choosing-a-timer), [check that the two versions agree](#correctness-is-a-gate-not-a-final-footnote), then [run the experiment](#a-complete-cpu-microbenchmark). After you have a result, return to warm-up and read the GPU section to see how the same timing question changes on a GPU.

## Define the question before choosing a timer

"How fast is this model?" could mean how long it takes to score a batch or how long it takes to train. We only changed the first layer, so start with the smaller question. Put the start of the timer just before the layer call or row loop. Stop when the `(32, 8)` result is ready. That includes stacking the rows in the loop; without stacking, the two versions don't return the same kind of result. It excludes generating the input and initializing the weights, since neither happens inside the layer.

Where we start and stop is the **measurement boundary**. For a separate GPU experiment, we might write:

> Measure one already-initialized forward pass, with input resident on the GPU, including output allocation but excluding input generation, transfers, compilation, and postprocessing.

That is a legitimate operator/model experiment. It is not end-to-end request latency. For a service, the boundary might instead begin when a request enters a queue and end after serialization. Both are useful; confusing them produces misleading claims.

**Pause and predict:** A request waits 8 ms in a queue, then spends 2 ms in the model. Ignoring all other work, what would the model timer report? What would the caller's timer report?

<details markdown="1">
<summary>Check the two clocks</summary>

The model timer reports `2 ms`; the caller waits `8 + 2 = 10 ms`. Both clocks can be right. If the model time drops to 1 ms but queueing stays unchanged, the caller now waits 9 ms, not 5 ms.

</details>

Record the unit of useful work too. Samples/s is ambiguous when sequence lengths vary. Tokens/s, candidate-scores/s, or milliseconds per batch at a specified shape can be more informative.

## Correctness is a gate, not a final footnote

In our experiment the contract is a `(32, 8)` output with the same scores, allowing small floating-point differences. `torch.testing.assert_close` checks the two tensors before we start timing. If a candidate returns only the first row, it might be very fast, but it doesn't pass. Check other promises when they apply:

- Shape, dtype, device, and layout promises.
- Numerical agreement with a suitable reference.
- Finite values and specified corner cases.
- Input mutation and output aliasing.
- Gradients and state updates if training is supported.
- Task quality if precision, quantization, or algorithms changed.

A faster implementation that silently omits candidates is not a successful scoring optimization. A training benchmark that forgets backward is not a valid comparison with a complete training step.

Use the [correctness recipes](../appendices/b_correctness_and_benchmark_recipes.md) to make these gates explicit.

## Separate cold, warm, and steady-state behavior

The first invocation can include module loading, allocation pools, library initialization, compilation, autotuning, or cache population. These are real costs, but should not be mixed invisibly into steady-state statistics.

Report at least the relevant categories:

1. Process/model startup.
2. First invocation for a shape/configuration.
3. Warm repeated execution.
4. Behavior after a new shape, batch size, or dtype.

If compilation costs 400 ms and reduces each invocation from 20 ms to 10 ms, the simple break-even point is about 40 invocations, excluding other differences. If a worker handles only five requests, the cold cost matters greatly.

Do not delete shared compilation caches or change system-wide GPU settings to make a local experiment look cleaner. Use an isolated experiment configuration and document what was warmed.

## A complete CPU microbenchmark

Run this standalone example on a CPU. It recreates the input and first layer from [chapter 01](./01_execution_and_autograd_runtime.md). Before you run it, predict which version will finish sooner and why. Both use the same weights, batch, and CPU thread setting.

```python
import torch
import torch.utils.benchmark as benchmark
from torch import nn

torch.manual_seed(0)
features = torch.randn(32, 4)
layer = nn.Linear(4, 8)


def row_loop():
    return torch.stack([layer(row) for row in features])


def batched():
    return layer(features)


with torch.no_grad():
    torch.testing.assert_close(row_loop(), batched())
    results = []
    for name, operation in (("row loop", row_loop), ("batched", batched)):
        timer = benchmark.Timer(
            stmt="operation()",
            globals={"operation": operation},
            num_threads=1,
            label="classifier first layer",
            sub_label="32 x 4, float32, CPU",
            description=name,
        )
        results.append(timer.blocked_autorange(min_run_time=0.3))
benchmark.Compare(results).print()
```

Start by reading the unit at the bottom of the table. Each number is the median time for **one call on the full batch**, not the time for all the repetitions. `Timer` warms up the operation. `blocked_autorange` times groups of repeated calls so the cost of reading the clock doesn't dominate a small operation. No gradients are recorded: this is a forward-only result, not a training speedup.

Your table can tell you which version was faster on this setup. It can't tell you *why*. The row loop calls the layer more often, but the calls can also use different math implementations. We'll look for evidence of what actually ran in the next chapter.

The thread count is not cosmetic. Repeating the comparison with the deployment's thread budget can change the relative result. Keep the rest of the workload fixed while investigating it.

## GPU events and host wall time answer different questions

Recall the [CPU/GPU timeline](./01_execution_and_autograd_runtime.md#4-put-the-same-step-on-a-gpu): Python can finish submitting work before the GPU finishes executing it. If you start a stopwatch on the CPU, call `operation()`, and stop immediately, you might mostly time submission. There are two ways to ask a better question:

- **How long elapsed on the GPU stream?** Put GPU timing markers, called *events*, before and after the operation in the stream. The device records each marker when it gets there.
- **How long would the host wait for the full result?** Clear earlier work, start a CPU timer, submit the operation, and wait for it to finish before stopping the timer.

The following standalone GPU example provides two boundaries. It requires a working CUDA/ROCm PyTorch environment; it does not pretend CPU fallback is a GPU test.

```python
from collections.abc import Callable
from statistics import median
from time import perf_counter
import torch

if not torch.cuda.is_available():
    raise RuntimeError("This timing example requires a CUDA/ROCm GPU.")


def stream_median_ms(
    operation: Callable[[], object], warmup: int = 10, repeats: int = 30
) -> float:
    if warmup < 0 or repeats < 1:
        raise ValueError("Require nonnegative warmup and positive repeats.")
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return median(samples)


def synchronized_wall_ms(operation: Callable[[], object]) -> float:
    torch.cuda.synchronize()
    start = perf_counter()
    operation()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000


x = torch.randn(1 << 20, device="cuda")
operation = lambda: x.square()
print("Median current-stream interval, ms:", stream_median_ms(operation))
print("One synchronized wall sample, ms:", synchronized_wall_ms(operation))
```

The event function assumes the relevant work is ordered on the current stream. Independent side-stream work needs explicit dependencies before the end event. The measured interval can include stream idle time caused by host launch gaps; it is not automatically pure arithmetic time.

The wall function includes host execution and the work it waits for. Device-wide synchronization can also wait for unrelated device work in the process. One sample is shown to expose the boundary, not to justify a production conclusion.

Per-iteration synchronization is useful for isolated latency samples but can destroy natural overlap. For sustained throughput, measure a representative window of many operations with appropriate synchronization around the window, not necessarily every iteration.

## Statistics and experimental discipline

Use repeated measurements, not one favorable run. Record a central tendency and spread. A median is robust to a few outliers but can hide important tail behavior. A p99 computed from a tiny sample has little evidential value.

For service latency, distinguish warm-up from measured traffic and include an appropriate arrival process. A closed-loop client that waits for every response can conceal queue buildup that appears under fixed external request arrivals.

Alternate or randomize baseline/candidate order when drift matters. GPU clocks, temperature, shared-machine contention, CPU frequency, filesystem caches, and background jobs can all drift during a long experiment.

Repeating an operation on the same inputs also keeps them in CPU or GPU caches. A small operator timed this way can look faster than it would on data arriving from elsewhere in a real step. If the deployment sees cold data, rotate among several input buffers whose combined size exceeds the last-level cache, or flush that cache between samples, and state which condition you measured.

An ablation table should have one coherent change per row:

| Candidate | Expected mechanism | Correctness gate | Timing boundary |
| --- | --- | --- | --- |
| Batched scoring | Fewer dispatches | Same candidates and scores | Scoring region and whole batch |
| Lower precision | Smaller traffic/faster arithmetic | Numerical and ranking quality | Same batch/shape policy |
| Compiled region | Fusion/less dispatch | Outputs, gradients if relevant | Cold and warm separately |

Do not add all three changes and attribute the result to your favorite one.

## Exercises

1. An unsynchronized host timer reports 0.02 ms around a GPU operation, while events report 2 ms. Which is necessarily wrong?
2. An operator is 30% of total latency and becomes 1.5x faster. Compute the expected overall speedup if all else is unchanged.
3. You compare a candidate with preallocated outputs against a baseline allocating every call. When is that fair?
4. Why is profiling not a substitute for a low-overhead benchmark?

### Solutions

1. Neither must be wrong. They can measure enqueue overhead versus a device-stream interval. State the boundary before interpreting the result.
2. `1 / (0.7 + 0.3 / 1.5)`, approximately 1.11x.
3. When preallocation is part of the deployable candidate and the comparison intentionally includes that API change. It is not a fair claim of kernel-only improvement with otherwise identical allocation policy.
4. Instrumentation, stack recording, shape tracking, and trace collection alter execution. Use profiling to explain and a representative low-overhead benchmark to quantify.

## Take your timing into chapter 04

Write down your two timings, their units, and what they exclude. In [chapter 04](./04_profiling_and_diagnosis.md), you'll trace the same two functions and check whether the row loop really asked PyTorch to apply the linear layer 32 times as often.

## Official reading

- [PyTorch benchmark recipe](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)
- [Benchmark utility API](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
- [CUDA timing notes](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)
