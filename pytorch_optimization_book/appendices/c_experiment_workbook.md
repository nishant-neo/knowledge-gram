---
title: "Appendix C - Experiment Workbook"
tags: [experiments, workbook, study, templates]
---

# Appendix C. Experiment workbook

[Contents](../README.md) | [Correctness recipes](./b_correctness_and_benchmark_recipes.md) | [Capstones](../chapters/27_capstones_and_mastery.md)

## Why keep an experiment notebook?

Performance work generates persuasive stories faster than reliable evidence. A notebook forces you to state the objective before seeing a favorable result, preserve the baseline, and remember why a tempting optimization was rejected.

The forms below are intentionally reusable worksheets, not unfinished chapters or claimed benchmark results. Copy one into your own Obsidian note per experiment. Keep raw measurements separately from your interpretation, and link both to the relevant implementation revision.

## 1. Problem and contract

| Field | What to record |
| --- | --- |
| Useful work | Examples, tokens, candidate pairs, completed requests, or optimizer updates |
| Primary objective | Latency/throughput/memory/time-to-quality, with a precise unit |
| Constraint | Memory ceiling, p99 bound, quality budget, startup budget, compatibility |
| Input distribution | Shape/length/batch/layout/value distributions, not only one favorite case |
| Output semantics | Shape, schema, keys, ordering, dtype, device, tie/missing-value behavior |
| Training semantics | Reduction units, global batch, updates, optimizer/RNG/scaler state |
| Unsupported cases | Explicit errors, validated fallback policy, or excluded domain |

State the boundary in one sentence. If two people could implement different timers from it, make it more specific.

For example:

> Measure warmed paired-candidate scoring with FP32 inputs resident on one GPU, including output allocation and excluding encoding, transfer, and file output; separately measure the full request-to-artifact batch.

That sentence prevents a scoring-only win from being presented as an end-to-end inference win.

## 2. Environment manifest

Record:

- Date, implementation revision, configuration, and input snapshot identifier.
- OS, CPU model, physical/logical core information, and thread budgets.
- Accelerator model/count, driver/runtime, and relevant library versions.
- Python, PyTorch, Triton, and optional compiler/quantization packages.
- Precision policy, determinism settings, compiler mode, and cache/warm-up policy.
- Data location, storage/network characteristics, and data-loader settings.
- Whether the machine/device was shared and what contention was observed.

Do not publish credentials, private package URLs, raw sensitive inputs, or traces containing protected metadata. A reproducibility manifest should identify the environment, not leak access to it.

### Additions for kernel experiments

For a Triton or other custom-kernel experiment, also record:

- Execution mode of each result: Triton CPU interpreter (`TRITON_INTERPRET=1`), compiled on a named GPU, or cross-compiled only for artifact inspection.
- Triton version and target architecture (for example `sm_90` or `gfx942`), plus relevant environment settings such as `TRITON_F32_DEFAULT`, `TRITON_DEFAULT_FP_FUSION`, `TRITON_DEBUG`, and the cache directory.
- Every launch configuration that ships: block sizes, `num_warps`, `num_stages`, grid formula, and the autotuning key, configuration list, and whether tuning results are cached.
- Precision choices inside the kernel: input and accumulation dtypes, `input_precision` for FP32 dots, and output rounding.
- Compiled-artifact facts relevant to the hypothesis: registers and spills per thread, shared memory, and whether expected vector or matrix instructions appear ([chapter 19](../chapters/19_triton_debugging_and_profiling.md#inspecting-compiled-artifacts)).
- The baseline it must beat, including `torch.compile` of the reference expression at the same shapes, dtypes, and layouts.

### Additions for serving experiments

For an LLM or other generative serving experiment, also record:

- Engine and version, model and tokenizer revisions, chat template, and any adapters.
- Weight and KV-cache dtypes, KV block size, memory reserved for the cache, and the resulting capacity in tokens.
- Scheduler budgets (maximum running sequences, tokens per iteration), chunked prefill, preemption mode, prefix caching (and any cache salt), speculative decoding (draft method, draft length), CUDA-graph batch buckets, and compilation settings.
- Parallelism layout: tensor, pipeline, and data degrees and how they map onto devices and nodes.
- The workload: arrival process and offered loads, prompt and output length distributions, fraction of shared prefixes, sampling settings, and the latency objectives (TTFT, TPOT, maximum inter-token gap).

## 3. Hypothesis card

Write four statements before changing code:

1. **Observation:** What measured evidence suggests a bottleneck?
2. **Mechanism:** Why would the proposed change reduce critical-path work?
3. **Prediction:** Which counters/timings should change, and which should not?
4. **Falsifier:** What outcome would make you reject the explanation?

Example, entirely hypothetical:

- Observation: many short kernels separated by host gaps in candidate scoring.
- Mechanism: batching reduces Python/dispatch overhead.
- Prediction: fewer launches and shorter scoring wall time, unchanged candidate count and values.
- Falsifier: launches fall but end-to-end latency is unchanged because input preparation remains dominant.

Notice that the prediction names an application correctness invariant as well as a performance metric.

## 4. Correctness gate

Before timing a candidate, record the actual cases checked:

- Ordinary inputs and a justified reference.
- Empty/one-element/boundary/irregular sizes as supported.
- Intended layouts and explicitly rejected layouts.
- Zero, constant, cancellation, and specified extreme/non-finite cases.
- Input mutation and output aliasing.
- Gradient and one-step optimizer equivalence where required.
- Task metrics for precision/quantization/algorithm changes.
- Stable row keys and ordering for evaluation artifacts.
- For kernels: interpreter results and target-GPU results recorded separately, every shipped configuration included, and the interpreter's blind spots covered ([appendix B, section 9](./b_correctness_and_benchmark_recipes.md#9-interpreter-first-kernel-checks)).
- For custom operators: `opcheck` and FP64 `gradcheck` results ([appendix B, section 8](./b_correctness_and_benchmark_recipes.md#8-custom-operator-registration-and-gradient-checks)).
- For serving: teacher-forced logit comparison with a reference, greedy agreement, and the top-1 margin at each first divergence.
- For distributed layouts: outputs and every shard's gradients against a single-device reference, and replica agreement after optimizer steps.

Write tolerances and their justification. "Tests passed" without the input matrix and criteria is not enough for later reuse.

## 5. Measurement plan

Choose the plan before selecting the best configuration:

| Decision | Required detail |
| --- | --- |
| Cold path | Process startup, first shape, compilation/tuning, cache policy |
| Warm path | Warm-up count/condition and representative measured window |
| Timer | Host wall, GPU events, framework benchmark, or external service boundary |
| Synchronization | Placement and whether it changes natural overlap |
| Statistics | Repeats, runs, median/spread/tails, named quantile convention |
| Workload order | Fixed replay, alternating baseline/candidate, or randomized order |
| Memory | Starting live bytes, peak allocated/reserved, retained outputs |
| Acceptance | Minimum useful effect and quality/latency/memory limits |

Avoid benchmarking so long or allocating so aggressively that you disrupt a shared machine. Use bounded representative experiments, and coordinate access to scarce accelerators.

## 6. Results table

Use one row per coherent configuration. These column headings are a template; no measurements are supplied:

| Revision / change | Shape policy | Dtype / layout | Cold cost | Warm median / spread | Tail latency | Peak memory | Quality | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

For throughput, replace or supplement latency with the completed useful-work count and wall-time window. Keep raw samples so a later statistical summary can be recomputed.

For a serving experiment, use one row per configuration and offered load, and keep the raw per-request token timestamps. Again, no measurements are supplied:

| Revision / change | Offered load | TTFT p50 / p99 | ITL p99 / max | End-to-end p99 | SLO attainment | Goodput | Preemptions / rejections | KV capacity | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

A configuration whose queue grows throughout the run has no steady-state latency; record it as saturated rather than quoting its percentiles.

Do not silently remove unfavorable shapes or failed configurations. Report unsupported/resource-failing configurations explicitly and explain whether they violate the intended deployment contract.

## 7. Ablation and integration

Once one intervention helps, do not immediately combine every promising setting. First understand its mechanism.

An ablation sequence could be:

```text
Reference
  -> batching only
  -> layout change only
  -> compilation only
  -> precision change only
  -> justified combination
  -> end-to-end application validation
```

Interactions matter. Compilation might remove the intermediate that motivated your custom fusion. Lower precision might enable a larger batch but change queueing. A layout copy might be worthwhile only if reused many times.

After integration, reprofile and redraw the critical path. The earlier optimization may remain correct while the next highest-value task changes completely.

## 8. Decision record

Use these questions for the final note:

1. Was the original hypothesis supported, refuted, or unresolved?
2. What changed in useful work, launches, traffic, or dependencies?
3. Did the result survive multiple representative shapes and repeated runs?
4. Did correctness and task quality remain within the declared contract?
5. What was the end-to-end effect, including newly required preprocessing/copies?
6. What startup, memory, portability, and maintenance costs were introduced?
7. Should the change ship, remain an experimental specialization, or be rejected?

"Unresolved because variance is larger than the apparent effect" is an honest outcome. Do not convert an uncertain result into approval by quoting only the fastest run.

## 9. Regression gates

Separate gates:

- **Functional:** Exact schema/contracts and agreed numerical comparisons.
- **Quality:** Dataset-level metrics with a stable evaluation procedure.
- **Performance:** Representative workload, known environment, allowed regression policy.
- **Operational:** Cold start, memory, errors, concurrency, restart, and fallback behavior.

A performance test in noisy generic CI should not randomly fail on a tiny timing difference. Use controlled hardware where needed, robust thresholds, and investigation rather than automatic acceptance of every "faster" observation.

If a specialization is intentionally limited, test its dispatch conditions and the correctness of the alternative path. Silent invalid-input returns are not an acceptable fallback.

## 10. Study journal prompts

After a chapter, write:

- A one-paragraph explanation from memory.
- One formula with its units and assumptions.
- One bug the technique could introduce.
- One measurement that would show the technique is irrelevant.
- A link to an actual experiment or an explanation of what hardware is still needed.

After a month, revisit one rejected optimization. Can you still explain why it was rejected? If the workload changed, is its original conclusion still valid?

The goal is not a vault full of copied API documentation. It is a connected record of models, predictions, evidence, and decisions.
