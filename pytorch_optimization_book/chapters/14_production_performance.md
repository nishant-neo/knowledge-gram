---
title: "14. Production Performance Engineering"
tags: [pytorch, optimization, production, latency, reproducibility]
---

# 14. Production performance engineering

[Book](../README.md) | [Previous: LLM serving](./25_llm_serving_systems.md) | [Next: NVIDIA Triton Inference Server](./35_nvidia_triton_inference_server.md)

A profiler says the model now runs in 6 ms instead of 10 ms. A customer says the app feels slower. Both can be right: the timer may exclude time spent in a queue. Start by following the request from arrival to response. Next, replay traffic that can expose waiting, including bursts. Finally, decide what evidence would let you deploy or force you to roll back.

Write the contract before measuring: what work requests ask for, how many arrive per second (**offered load**), how many complete successfully per second (**successful throughput**), and how long different requests wait. Add memory and cost limits, quality thresholds, and an acceptable failure rate. Otherwise moving work or failures outside a timer can masquerade as an improvement.

Nothing in this chapter is a measured claim about this repository. Numerical scenarios are hypothetical, and the standalone queue example is a deliberately simplified model.

## 14.1 Latency is an end-to-end distribution

Request latency can include network transit, queueing, preprocessing, batch formation, transfers, model execution, postprocessing, and serialization. Define where timestamps begin and end. GPU event time measures a device interval, not client-observed service latency.

A **percentile** describes a position in the sorted latency observations. The median (p50) describes a typical request; p95 and p99 show what users near the slow end see, often called **tail latency**. In the *nearest-rank* estimator, sort the values, multiply the percentile as a fraction by the count, round up, and count from one. With five responses at `[6, 8, 8, 9, 40]` ms, p50 is the third value (8 ms) and p95 is the fifth (40 ms). Quantile definitions differ, so name the estimator. Do not average worker p99 values and label the result global p99: merge observations or compatible histograms, then calculate the quantile.

Report offered, admitted, completed, failed, timed-out, and rejected requests separately. Counting only successful responses can hide overload and censor the worst latencies. For generation, distinguish time to first token, inter-token latency, and completion time, conditional on prompt/output lengths; [chapter 25](./25_llm_serving_systems.md) applies these metrics to LLM serving schedulers and KV-cache management.

Throughput and concurrency are not interchangeable. In a stable system, Little's law gives

$$
\bar L=\lambda\bar W,
$$

where $\bar L$ is average requests in the system, $\lambda$ completed throughput, and $\bar W$ mean residence time over a consistent boundary. Queue capacity and active execution slots are different quantities.

## 14.2 Why utilization amplifies tails

Even if a server clears requests faster than they arrive *on average*, two arriving together can make the second wait. The busier the server, the less slack it has to clear that backlog. For an idealized example, consider the **M/M/1** queue: arrivals independently distributed over time as a Poisson process at rate $\lambda$, independent exponential service times with mean $1/\mu$, one server, and $\lambda<\mu$. Its mean residence time and latency quantile are

$$
\mathbb E[W]=\frac1{\mu-\lambda},
\qquad W_p=\frac{-\ln(1-p)}{\mu-\lambda}.
$$

**Hypothetical worked scenario.** Mean service time is 10 ms, so $\mu=100$/s. At 80 arrivals/s, utilization is 80%, but mean residence time is 50 ms; p50 is approximately 34.7 ms, p95 149.8 ms, and p99 230.3 ms. At 95 arrivals/s, modeled p99 is about 921 ms. These are consequences of this queue's assumptions, not predictions for a batched GPU service.

Real requests have correlated arrivals and variable service costs. Long prompts, cache misses, compilation, retries, and shared-resource interference can produce heavier tails. Admission control, bounded queues, deadlines, request-size limits, and isolation of expensive requests are performance mechanisms. Rejection is not free capacity: report its rate and user impact.

Dynamic batching couples waiting time to service efficiency. Tune maximum wait, batch/token limits, and scheduler fairness together. Cancellation also needs safe resource retirement: a timed-out request's CUDA buffers cannot necessarily be reused before its submitted work completes.

## 14.3 Reproduce arrivals, not just average requests per second

A closed-loop client sends another request after a response. As the server slows, that client automatically reduces offered load. This is appropriate for some concurrency experiments, but can conceal externally imposed overload. Open-loop testing schedules arrivals independently; preserve intended arrival timestamps and measure driver scheduling lag so a saturated load generator does not become an invisible throttle.

Replay burst patterns, request-size correlations, cache locality, retries, and a realistic mix of models. Poisson arrivals are a useful synthetic baseline, not a universal model of production traffic.

**Standalone standard-library example - one first-come, first-served server, fixed 4 ms service, no batching, drops, or network.** Both traces offer roughly 200 requests/s; the bursty trace releases ten every 50 ms. Unlike the queue model above, this example uses fixed arrival and service times. It demonstrates queue arithmetic, not PyTorch performance.

**Predict.** If the first three requests all arrive at time zero, when do they finish? Each starts at the later of its arrival and the previous finish, so the answers are 4, 8, and 12 ms. Now predict what happens if they arrive 5 ms apart, then run the script to check the same reasoning on longer traces.

<!-- book-test: stdlib -->
```python
import math


def latencies(arrivals, service_seconds):
    if len(arrivals) != len(service_seconds) or not arrivals:
        raise ValueError("Provide equally sized nonempty sequences")
    if any(b < a for a, b in zip(arrivals, arrivals[1:])):
        raise ValueError("Arrivals must be ordered")
    if any(value < 0 for value in arrivals):
        raise ValueError("Arrival times must be nonnegative")
    if any(value <= 0 for value in service_seconds):
        raise ValueError("Service times must be positive")
    available = 0.0
    result = []
    for arrival, duration in zip(arrivals, service_seconds):
        available = max(available, arrival) + duration
        result.append(available - arrival)
    return result


def nearest_rank(values, probability):
    if not values or not 0 < probability <= 1:
        raise ValueError("Require observations and probability in (0, 1]")
    ordered = sorted(values)
    return ordered[math.ceil(probability * len(ordered)) - 1]


if __name__ == "__main__":
    traces = {
        "smooth": [index * 0.005 for index in range(1000)],
        "bursty": [group * 0.05 for group in range(100) for _ in range(10)],
    }
    for name, arrivals in traces.items():
        observed = latencies(arrivals, [0.004] * len(arrivals))
        report = {
            f"p{int(p * 100)}_ms": round(1000 * nearest_rank(observed, p), 3)
            for p in (0.50, 0.95, 0.99)
        }
        print(name, report)
```

The smooth trace produces approximately 4 ms for all three quantiles; the bursty trace produces 20, 40, and 40 ms. Equal average load does not imply equal waiting time.

Separate cold-start behavior from warmed steady state. Cold paths may load weights, initialize CUDA, compile shape specializations, populate caches, or capture graphs. Warm every supported shape bucket deliberately; report first-use costs and autoscaling readiness separately rather than hiding them in discarded samples.

## 14.4 Budget the CPUs around the GPU

Service processes, PyTorch intra-op threads, inter-op work, loader workers, decoder libraries, and networking compete for a finite CPU allocation. Eight processes each requesting eight compute threads already imply 64 runnable compute threads before decoding. A container assigned 16 cores cannot obtain additional capacity from that configuration.

Treat process count times per-process thread demand, plus concurrently active worker/library pools, as a starting budget; reserve headroom for scheduling and communication. Measure affinity, NUMA placement, host bandwidth, and pinning overhead where relevant.

Set `torch.set_num_threads` before tensor/model work. `torch.set_num_interop_threads` can be set only once, before inter-op parallel work starts. Set relevant OpenMP/MKL environment variables before library initialization. Do not repeatedly reconfigure thread pools inside a request handler.

PyTorch's benchmark `Timer` defaults to one intra-op thread in the inspected release. A microbenchmark can therefore disagree with production simply because thread budgets differ. Record the benchmark's explicit thread configuration, not just machine core count.

## 14.5 Correctness determinism is not measurement reproducibility

Seeds control random-number streams, not every algorithm, scheduling decision, or hardware state. Deterministic algorithms can help isolate correctness regressions but may be slower or reject unsupported operations. Identical seeds do not promise bitwise agreement across releases, devices, and platforms.

Reproducible measurement additionally needs stable workload boundaries, inputs, concurrency, warmup, precision/compiler settings, and resource allocation. Use repeated independent windows, report sample counts and dispersion, and retain the latency distribution. Ten thousand independent requests provide only about 100 observations beyond p99; correlated bursts reduce effective information.

Compare correctness under the intended deployment settings, not solely a slower debugging configuration. Numerical tolerances and task-quality thresholds should be chosen before seeing candidate results. Preserve rare/long-input slices so aggregate averages cannot hide localized regressions.

## 14.6 Turn an experiment into a guarded deployment

Use the [experiment workbook](../appendices/c_experiment_workbook.md) to retain hypotheses, rejected changes, and acceptance evidence. A useful environment manifest records:

- Code revision; model/checkpoint, tokenizer, preprocessing, dataset, and arrival-trace identifiers or hashes.
- Python, PyTorch, optional torchao/Triton/compiler versions; build options and dependency lock.
- OS/container, CPU allocation/affinity, GPU model/count, driver and runtime versions.
- Dtypes, precision policy, deterministic settings, compiler options, shape buckets, graph/cache policy.
- Thread/worker counts, batching/admission settings, warmup, timing boundaries, seeds, and repetition policy.

`python -m torch.utils.collect_env` can supplement this manifest in an installed environment; it does not capture model identity, workload semantics, or every deployment option. Review environment reports before sharing because they can expose paths or host details.

Use stages in which each test answers a different question: reference-output and task-quality checks ask whether behavior is acceptable; focused benchmarks ask whether the changed work got faster; end-to-end replay asks whether users would benefit under load. Then try a **canary**, a deployment to a limited share of real traffic with a tested way back, before releasing more broadly. Canary comparisons need matched traffic slices and enough duration to encounter cold paths and bursts.

Set absolute service limits and relative regression limits. For example, a **hypothetical** gate might require p99 below 150 ms at a specified offered load, no more than 0.2 percentage points of accuracy loss, and adequate memory headroom. These values are not defaults. Test long contexts, concurrency extremes, cancellation, and recovery as well as common shapes.

When a gate fails, retain traces and the candidate manifest. Roll back model, preprocessing, precision, compiler artifacts, and scheduler settings as one compatible deployment unit. A performance improvement is not complete until it remains observable and reversible outside the benchmark.

## 14.7 Exercises

### 1. Is concurrency 100 equivalent to 100 requests/s?

Mean residence time is 250 ms in a stable closed-loop test.

<details markdown="1">
<summary>Solution</summary>

No. Little's law suggests throughput near $100/0.25=400$ requests/s if those 100 requests remain in the measured system. Concurrency is an occupancy; requests/s is a rate. Client think time changes the applicable boundary.

</details>

### 2. Why did p99 improve when failures increased?

A dashboard excludes timed-out responses from its histogram.

<details markdown="1">
<summary>Solution</summary>

The distribution is censored: the worst requests disappeared from successful-response latency. Report timeout/rejection rates alongside latency and evaluate the fraction meeting the full success-and-deadline objective. Faster survivors do not establish better service.

</details>

### 3. Should deterministic mode be disabled for a fair comparison?

A candidate is measured without it, while the baseline uses it.

<details markdown="1">
<summary>Solution</summary>

First compare under identical intended deployment policies. If changing determinism is itself the intervention, state that explicitly and revalidate correctness/reproducibility requirements. Do not attribute its effect to an unrelated kernel optimization.

</details>

### 4. What evidence should block rollout?

Median latency improves, but long-context p99 regresses and quantized rare-class accuracy falls.

<details markdown="1">
<summary>Solution</summary>

Apply predeclared slice-level latency and quality gates. Reject or restrict the candidate even if aggregate throughput improves. Preserve the counterexamples, investigate scheduling versus numerical causes separately, and rerun matched-traffic experiments before another canary.

</details>

## Summary

Optimize successful, quality-preserving work under realistic arrivals. Queueing, cold starts, CPU budgets, and statistical uncertainty belong in the performance model. Keep environment manifests, staged gates, and rollback paths. Only then consider [custom kernels](./15_triton_programming_model.md) for a demonstrated remaining bottleneck.

## Official references

Checked 2026-12-01; PyTorch contracts use v2.15.0.

- [Reproducibility notes](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/notes/randomness.md).
- [Thread-setting API documentation source](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/_torch_docs.py) and [benchmark Timer source](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/benchmark/utils/timer.py).
- [Environment collection utility](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/collect_env.py).
- [NVIDIA Perf Analyzer request-generation controls](https://github.com/triton-inference-server/perf_analyzer/blob/main/docs/cli.md): concurrency, request rates, and constant/Poisson arrivals. This inference-server tool is distinct from the Triton kernel language in later chapters.

[Book](../README.md) | [Previous: LLM serving](./25_llm_serving_systems.md) | [Next: NVIDIA Triton Inference Server](./35_nvidia_triton_inference_server.md)
