---
title: "03 - Measurement and Experimental Design"
tags: [benchmarking, experiments, correctness]
---

# 03. Measurement and experimental design

[Contents](../README.md) | [Previous](./02_hardware_and_cost_models.md) | [Next](./04_profiling_and_diagnosis.md)

## Define the question before choosing a timer

"How fast is this model?" is underspecified. You might mean time to first response, steady-state forward latency, training step time, examples per second, tokens per second, peak memory, or time to reach an accuracy target.

Write a measurement boundary in ordinary language:

> Measure one already-initialized forward pass, with input resident on the GPU, including output allocation but excluding input generation, transfers, compilation, and postprocessing.

That is a legitimate operator/model experiment. It is not end-to-end request latency. For a service, the boundary might instead begin when a request enters a queue and end after serialization. Both are useful; confusing them produces misleading claims.

Record the unit of useful work too. Samples/s is ambiguous when sequence lengths vary. Tokens/s, candidate-scores/s, or milliseconds per batch at a specified shape can be more informative.

## Correctness is a gate, not a final footnote

The candidate implementation should pass its correctness contract before its timings influence a decision. Check:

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

This standalone PyTorch example checks paired row-dot implementations, then measures them with an explicit one-thread policy. It intentionally makes no prediction about the winner.

```python
import torch
import torch.utils.benchmark as benchmark

torch.manual_seed(3)
x = torch.randn(2048, 128)
y = torch.randn_like(x)


def multiply_sum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=1)


def einsum_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.einsum("nd,nd->n", a, b)


torch.testing.assert_close(
    multiply_sum(x, y), einsum_dot(x, y), rtol=1e-4, atol=1e-5
)
results = []
for name, operation in (("multiply_sum", multiply_sum), ("einsum", einsum_dot)):
    timer = benchmark.Timer(
        stmt="operation(x, y)",
        globals={"operation": operation, "x": x, "y": y},
        num_threads=1,
        label="paired row dot",
        sub_label="2048 x 128, float32, CPU",
        description=name,
    )
    results.append(timer.blocked_autorange(min_run_time=0.3))
benchmark.Compare(results).print()
```

`Timer` performs warm-up and manages accelerator synchronization where applicable. `blocked_autorange` chooses repeated blocks so timer overhead is relatively small and collects multiple measurements. Its reported per-run time is not the same quantity as a raw `timeit` total.

The thread count is not cosmetic. Repeating the comparison with the deployment's thread budget can change the relative result. Keep the rest of the workload fixed while investigating it.

## GPU events and host wall time answer different questions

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

## Summary

A trustworthy result specifies useful work, boundary, environment, state, warm-up, sampling, and correctness. These details are not administrative overhead; they determine what the number means.

## Official reading

- [PyTorch benchmark recipe](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)
- [Benchmark utility API](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
- [CUDA timing notes](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)
