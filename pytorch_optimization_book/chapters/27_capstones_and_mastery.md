---
title: "27 - Capstones and Mastery Checks"
tags: [projects, study, mastery, experiments]
---

# 27. Capstones and mastery checks

[Contents](../README.md) | [Previous](./24_tensor_and_pipeline_parallelism.md) | [Next: LLM pretraining](./28_decoder_pretraining.md) | [Experiment workbook](../appendices/c_experiment_workbook.md)

## What "zero to advanced" should mean

A teammate asks, “Can you make this faster?” Before choosing a tool, ask what result must stay the same and where the clock starts and stops. A **reference** is the implementation you trust for correctness; a **baseline** is the unchanged version you measure against. They can be different: a simple FP64 loop may be the clearest reference, while the current production library call is the fair performance baseline. The projects below practice making and defending that distinction.

Start with A for a CPU-only experiment you can finish end to end. Try B and C to practice preserving an update or a compiled workload's semantics; D and F turn the same habits toward input and communication bottlenecks. For custom kernels, E isolates one row reduction, G adds training integration, and H scales the reduction idea to attention. Choose I for optimizer or model-parallel work, or J for serving. You do not need to complete every project before starting a track; use the prerequisites listed with each one.

The projects below deliberately do not require a fixed percentage speedup. Hardware and workloads differ, and a strong baseline may be difficult to beat. A reproducible negative result with a sound explanation is better evidence of skill than a large but invalid speedup.

Use the [experiment workbook](../appendices/c_experiment_workbook.md) for every project. Keep the baseline immutable and record unsuccessful hypotheses.

Record where each piece of evidence came from. For the Triton projects (E, G, H), pass the full correctness matrix under the CPU interpreter (`TRITON_INTERPRET=1`, [chapter 19](./19_triton_debugging_and_profiling.md#the-interpreter-sequential-programs-on-the-cpu)) before the first GPU run, then rerun the same matrix on the GPU: the interpreter checks indexing, masks, and arithmetic, but not concurrency, resource limits, or speed. [Appendix D](../appendices/d_sources_and_compatibility.md#set-up-the-triton-cpu-interpreter-track) sets up that track and lists its known gaps. Projects I and J likewise separate what ran on CPU (gloo collectives, simulators, reference oracles) from what needs accelerators.

## Project A: CPU tensor computation

**Prerequisites:** Chapters 00-05.

Choose paired row-dot products, feature normalization, or another small tensor workload with clear semantics.

### Required experiment

1. Write a straightforward reference.
2. Produce an alternative exposing larger tensor operations.
3. Check outputs over boundary sizes and multiple layouts.
4. Benchmark at two explicit CPU thread budgets.
5. Sweep small and large shapes.
6. Explain temporary allocations and expected memory traffic.

**Deliverables:** Runnable code, shape contracts, correctness results, a timing table, and a paragraph explaining each observed crossover.

### Solution strategy

For paired dots, compare a loop, multiply-plus-reduce, and an appropriate batched-library formulation. Avoid changing paired scoring into all-pairs scoring. Expect the loop's repeated dispatch overhead to matter most at some sizes, but do not assume one tensor expression wins everywhere.

Separate the effect of operation choice from thread count. If a candidate wins only with a different thread budget, report that as a configuration result, not a universal algorithm result.

## Project B: Equivalent training updates

**Prerequisites:** Chapters 06-09; [chapter 23](./23_fused_optimizers.md#verifying-trajectory-equivalence) for comparing optimizer state across implementations.

Use a small MLP and a fixed synthetic dataset first. Disable dropout/batch-dependent behavior when establishing an exact accumulation reference; introduce such behavior later as an explicit semantic complication.

### Required experiment

- Compare one full-batch update with an equivalent weighted microbatch accumulation update.
- Include a final accumulation group smaller than the nominal group size.
- Compare parameter gradients and resulting optimizer state from identical initial states.
- Measure full-step latency and peak memory.
- Add AMP and checkpointing as separate experiments where supported.

**Deliverables:** Gradient/parameter checks, a memory-time table, and a clear statement about which training semantics were held fixed.

### Solution strategy

For a mean loss over examples, accumulate sample-summed losses and divide by the true group sample count, or weight each microbatch mean accordingly. Dividing every microbatch by a fixed accumulation count is wrong when microbatches or the last group have unequal sizes.

Make the smallest test one that can fail: three per-example gradients are `2, 4, 9`, with the first two in one microbatch and the third alone. **Predict:** Is the mean of the two microbatch means the full-batch result? **Check:** No. Equal weight gives `(3 + 9)/2 = 6`; weighting by sample count gives `(2·3 + 9)/3 = 5`. Now test the same pattern with tensors and compare optimizer state as well as the final weights.

Reset model, optimizer, RNG, inputs, and gradient state before comparing implementations. AMP comparisons require numerical and longer-run quality checks, not exact equality. With gradient scaling, unscale before clipping.

If dropout or batch normalization makes microbatch execution differ from a full batch, explain why. Do not hide a changed optimization trajectory behind loose tolerances.

## Project C: Dynamic-shape compilation

**Prerequisites:** Chapters 03-04 and 08.

Construct a workload with several realistic sequence or batch lengths. The model can be small; the point is to investigate capture, shape policy, and amortization.

### Required experiment

1. Compare eager and compiled execution.
2. Record first-call cost separately for previously unseen shapes.
3. Inspect graph-break/recompilation diagnostics.
4. Compare a dynamic-shape policy with a small bucketing policy.
5. Include padding in useful-work accounting and verify all masks.
6. Evaluate warm throughput and tail latency under the same input sequence.

### Solution strategy

Compile the tensor-heavy region, not storage access or Python result assembly. Reduce accidental graph breaks rather than insisting that `fullgraph=True` is always the best production setting.

Bucketing trades fewer variants and regular kernels against padded work. It can reduce compiler churn yet increase FLOPs and activation memory. The useful outcome is a documented crossover, not a slogan that dynamic shapes or static shapes always win. LLM decode faces the same trade-off with CUDA-graph batch buckets ([chapter 25](./25_llm_serving_systems.md#cuda-graphs-and-torchcompile-for-decode)).

## Project D: Input pipeline and overlap

**Prerequisites:** Chapters 10-11.

Use a representative CPU preprocessing workload and a GPU model. Begin with a correct serialized implementation.

### Required experiment

- Measure preparation, transfer, compute, and end-to-end time.
- Sweep worker/prefetch settings while observing CPU and host-memory use.
- Investigate pinning and nonblocking copies.
- Add overlap only after drawing buffer ownership and dependencies.
- Verify identical sample coverage and model inputs.

### Solution strategy

One device stream already provides ordering, not necessarily overlap. Useful transfer/compute overlap usually needs independent work, appropriate copy behavior, explicit stream dependencies, and safe lifetimes.

Draw two batches before tuning workers: transfer of batch A must precede compute on A, but transfer of B may overlap compute on A if it uses an independent buffer. If a trace shows overlap but the delivered batch order or values change, it is not a successful optimization. That check belongs beside the timing, not after the fastest configuration is chosen.

Do not overwrite pinned source buffers until the transfer has completed. Do not allow allocator reuse of a device tensor while another stream still uses it. Treat `record_stream` and waits as lifetime/order tools with specific purposes, not interchangeable incantations.

Report startup worker cost separately from persistent steady state. A worker count that improves a single process can oversubscribe a shared machine or a multi-rank job.

## Project E: Fused paired cosine in Triton

**Prerequisites:** Chapters 15-19, chapter 26, and Labs 1-2 (Lab 3 for the benchmark harness). Use chapter 20 for the backward extension and operator registration, and chapter 21 if rows are few and very wide.

Implement one output score for each corresponding row of two FP32 matrices.

### Contract and acceptance criteria

- Input shape `(R, D)`, same device and dtype; first version may require contiguous inputs.
- First version targets finite ordinary-magnitude embeddings whose dot products, squared sums, and norm products do not overflow; broaden this domain only with additional numerical design and tests.
- Support `R=0` and `1 <= D <= 4096`; reject unsupported cases.
- Forward-only unless you actually implement and test backward.
- Match `F.cosine_similarity(..., dim=1, eps=1e-8)` semantics.
- Compare against an appropriate reference with explicit tolerances.
- Include zero vectors, identical vectors, opposite vectors, ordinary random values, and widths around tile boundaries.
- Pass the whole matrix under `TRITON_INTERPRET=1` first, then on the GPU, before any timing.
- Benchmark the actual framework/compiled baseline and the full surrounding stage.

### Solution strategy

Load both rows once with zero padding. Compute three reductions: dot product, first squared norm, and second squared norm. Take square roots and clamp each norm separately before multiplying denominators.

Allocate one distinct output per row. The launch grid equals the number of rows, giving unique output ownership without atomics. Handle zero rows on the host. Broaden layout support only after the simple contract is correct. If only a few very wide rows arrive, one program per row cannot fill a GPU; split the reduction dimension into uniquely owned partials combined in a fixed order ([Lab 2, exercise 4](../labs/02_triton_reductions_and_layernorm.md#exercise-4-deterministic-split-row-reduction-for-very-wide-rows); the same idea as [split-K](./21_triton_advanced_patterns.md#split-k-matmul)).

Use the compiled baseline as a reference implementation too: [chapter 19](./19_triton_debugging_and_profiling.md#reading-inductor-generated-triton) shows how to read the Triton code Inductor generates for `F.cosine_similarity`, which your kernel must beat at the same shapes and layouts.

For an extension, derive the backward formula under the epsilon/clamping convention. The derivative near a clamped norm is not obtained by blindly using the unclamped cosine derivative. If reference-autograd compatibility is required, test its actual behavior near the clamp boundary rather than assuming an algebraic forward identity specifies identical backward implementation details. To call the kernel inside `torch.compile`, register it as [chapter 20](./20_triton_backward_and_custom_ops.md#registering-the-operator-with-torchlibrary) does and run `opcheck` as well as `gradcheck`.

## Project F: Scaling study

**Prerequisites:** Chapters 06, 10, and 13; chapter 23 for optimizer-state memory. [Project I](#project-i-optimizer-step-or-model-parallel-scaling-study) continues this study beyond data parallelism.

Begin from a strong single-device training baseline, then compare multiple data-parallel workers.

### Required experiment

- State whether global batch or per-rank batch remains fixed.
- Verify data partitioning, sampler behavior, and final-batch policy.
- Derive the effective gradient normalization.
- Measure slowest-rank step time, communication, and time to target quality.
- Include checkpoint/restart considerations and the memory cost of optimizer state ([chapter 23's budget](./23_fused_optimizers.md#optimizer-state-memory)).

### Solution strategy

With DDP's gradient averaging, unequal sample counts per rank require deliberate weighting if the objective is a true global sample mean. `no_sync()` must encompass the relevant forward/backward region for accumulation. All ranks must follow compatible collective schedules.

A throughput improvement obtained by increasing global batch is a joint systems-and-training-recipe change. Evaluate convergence/time-to-quality rather than reporting only samples/s.

## Project G: A training-ready Triton normalization operator

**Prerequisites:** Chapters 07-08, 16-17, and 19-20, and [Lab 2](../labs/02_triton_reductions_and_layernorm.md). Chapter 21 if you choose atomics for the affine gradient.

Turn a normalization kernel into an operator a training loop can depend on. Choose RMSNorm (forward from [Lab 2, exercise 2](../labs/02_triton_reductions_and_layernorm.md#exercise-2-rmsnorm-forward), backward from chapter 20's exercise 1) or a LayerNorm whose forward and backward accept widths beyond one tile by using Lab 2's chunked loops. Chapter 20's single-tile LayerNorm is the template, not the answer.

### Required experiment

1. Derive the vector-Jacobian product on paper and state checks that would expose a wrong derivation before any code runs.
2. Write the contract: shapes, dtypes, parameter dtypes, `eps`, layouts, empty inputs, output freshness, the AMP policy table, and the double-backward policy.
3. Decide who owns each affine-gradient element; justify atomics, two-stage reduction, or locks against your determinism requirement.
4. Pass Lab 2's [test matrix](../labs/02_triton_reductions_and_layernorm.md#4-a-reusable-test-matrix) for forward and every gradient under `TRITON_INTERPRET=1`, including FP64 `gradcheck` and non-contiguous `grad_output`; then rerun the same matrix on the GPU.
5. Register the operator with `torch.library` (fake kernels, `register_autograd`, accurate `mutates_args`), pass `opcheck` on representative inputs, and compile a block containing it with `fullgraph=True`, comparing gradients with eager.
6. On the GPU, check correctness at the benchmark shapes, then time forward and forward-plus-backward against eager and compiled PyTorch references at several widths, including boundary-adjacent ones such as 4,093 and 4,096. Compare each time with a compulsory-byte model.

**Deliverables:** The derivation and paper checks, the contract, interpreter and GPU test results reported separately, `opcheck`/`gradcheck`/compile logs, a bitwise-repeat result on the GPU if you promise determinism, the byte model with a timing table, and a decision: ship, keep as an experiment, or keep the compiled baseline.

### Solution strategy

For RMSNorm with `xhat = x * r`, `r = (mean(x^2) + eps)^(-1/2)`, and `g = dy * gamma`, the input gradient is `dx = r * (g - xhat * mean(g * xhat))`, `dgamma` sums `dy * xhat` over rows, and forward saves only `rstd`. LayerNorm's checks (rows of `dx` sum to zero) do not transfer: RMSNorm is invariant to scaling, not shifting, so `sum_j x_j dx_j = D * mean(g * xhat) * eps / (mean(x^2) + eps)`, which approaches zero as `eps` does. Width 1 and constant rows remain useful edge cases. Validate these identities in FP64 against autograd through a PyTorch reference before writing kernels.

Reuse [chapter 20's two-stage affine reduction](./20_triton_backward_and_custom_ops.md#who-owns-dgamma-and-dbeta) with the bias accumulator removed: it needs no zero-fill and repeats bitwise for a fixed configuration. Atomics are shorter but make `gradcheck` (whose reentrancy check uses `nondet_tol=0.0`) fail spuriously. Call `.contiguous()` on `grad_output`, because the gradient of `y.sum()` arrives with zero strides. The fake kernel must report a contiguous output with `x`'s shape and dtype plus FP32 statistics (FP64 for FP64 inputs); returning `empty_like(x)` for a strided `x` fails `opcheck`'s `test_faketensor`.

Know what the interpreter run proves. It checks the formulas, masks, reduction structure, and autograd wiring. It does not run `tl.device_assert`, check bounds, or exhibit nondeterminism, so the bitwise-repeat test means something only on the GPU. It also truncates FP32-to-BF16 casts where GPUs round to nearest, so confirm BF16 tolerances on the GPU. The opaque `custom_op` path compiles on CPU (Inductor needs a C++ compiler, or use `backend="aot_eager"`); the fake-tensor and compiled paths of a `triton_op` variant need a GPU, as [chapter 20](./20_triton_backward_and_custom_ops.md#the-triton_op-variant-gpu-integration-fragment) reports.

For the byte model, forward moves about `2RDs` plus parameters and statistics; a backward split into a `dx` kernel and a partial-sum kernel rereads `x` and `dy`, about `5RDs` in total ([chapter 20's exercise 4](./20_triton_backward_and_custom_ops.md#exercises)). Compiled PyTorch already fuses normalization well, so a result within noise of it, with a documented reason, is a legitimate outcome. Work through [chapter 20's testing checklist](./20_triton_backward_and_custom_ops.md#a-testing-checklist-for-custom-training-operators) item by item.

## Project H: Fused attention forward against SDPA and FlexAttention

**Prerequisites:** Chapters 12, 17-19, and 22, and [Lab 3](../labs/03_triton_matmul_and_benchmarking.md). Chapter 20 for the optional backward and registration.

Build and defend a FlashAttention-style forward kernel, with backward as an optional extension. The aim is to explain the gap to the library implementations, not to beat them.

### Required experiment

1. Write the contract: `(B, H, N_q, d)` and `(B, H, N_k, d)` inputs, supported dtypes and head dimensions, causal alignment (SDPA's `is_causal` uses upper-left), the fully masked row policy, layouts, and the grid limit on `B*H`.
2. Check the recurrence first with a tiled PyTorch reference, then the kernel against FP64 SDPA outputs and `logsumexp`: one token, lengths that are not block multiples, `N_q < N_k` and `N_q > N_k` under causal masking, `BLOCK_M > BLOCK_N`, strided `(B, N, H, d)` views, empty queries, and `N_k = 0`.
3. Run that matrix under `TRITON_INTERPRET=1` in FP32 and FP16, then on the GPU, adding BF16 there.
4. Add one variant (GQA, a sliding window, ALiBi, or packed variable lengths) and check it against SDPA (`enable_gqa=True` or an additive mask) or FlexAttention.
5. Before timing, write down the FLOP count, the minimal byte count, and the K/V streaming estimate for each benchmark shape, and predict which shapes are compute-bound.
6. On the GPU, check correctness at the benchmark shape, restrict SDPA with `sdpa_kernel` so that the backend is named, compile FlexAttention for the variant, and sweep `N`, `d`, `B*H`, and causality. Profile the largest gap.
7. Optional backward: implement `D = rowsum(dO * O)`, choose atomic or separate-pass `dQ`, and compare all three gradients with FP64 SDPA autograd.

**Deliverables:** The contract and test results (interpreter and GPU separately), the FLOP and traffic predictions next to the measurements, a backend-named comparison table, profiler evidence for the largest gap, and a recommendation stating whether any measured requirement justifies a custom kernel instead of SDPA or FlexAttention.

### Solution strategy

Start from [chapter 22's forward kernel](./22_triton_fused_attention.md#a-standalone-triton-forward-kernel). The correctness details carry most of the risk: give padded keys a score of `-inf` (a zero key yields a legitimate score of 0), load `V` with a mask, use the safe maximum so fully masked prefixes do not produce NaN, keep `BLOCK_M` a multiple of `BLOCK_N` so the causal phases do not overlap, store natural-log LSE if you exponentiate in base 2, pass `input_precision="ieee"` for FP32, and cast offsets to 64 bits before multiplying by strides. The [failure-mode table](./22_triton_fused_attention.md#failure-modes-and-the-engineering-contract) maps symptoms to these causes.

Count FLOPs by [chapter 22's convention](./22_triton_fused_attention.md#benchmark-methodology): `4*B*H*N_q*N_k*d` forward, halved for causal attention, 2.5 times forward for backward, 3.5 times for both. These are model FLOPs; masked work on diagonal tiles and a separate `dQ` pass do not count. A rate above the device's peak means the formula is wrong. The minimal traffic, reading `Q`, `K`, and `V` once and writing `O` and FP32 LSE once, is `(2*N_q + 2*N_k)*B*H*d*s + 4*B*H*N_q` bytes; divided by time it gives a lower bound on bandwidth, not a measurement. Without cache reuse, each query block streams all of `K` and `V`, about `(N_q/BLOCK_M) * 2*N_k*d` elements per head, so raising `BLOCK_M` cuts traffic until register pressure or spills reverse the gain ([chapter 19](./19_triton_debugging_and_profiling.md#what-to-look-for)). DRAM bytes from Nsight Compute below the streaming estimate indicate L2 reuse.

Under the interpreter, BF16 `tl.dot` returns wrong values, so BF16 is a GPU-only test, and its tolerances must be measured there. The teaching kernel has no autotuning, peeled tails, or warp specialization, so expect a gap to SDPA's FlashAttention backend and use the profiler to attribute it. For GQA, a `dK`/`dV` program that loops over its group's query heads keeps backward deterministic. A custom kernel is justified only by a requirement outside [SDPA and FlexAttention](./22_triton_fused_attention.md#prefer-sdpa-and-flexattention-before-a-custom-kernel), such as a fused dequantization of a compressed K/V format, and then you own backward, compiler integration, and re-tuning per GPU.

## Project I: Optimizer-step or model-parallel scaling study

**Prerequisites:** Chapters 04, 06-07, 09, 13, and 23-24. Project F is a useful warm-up.

Choose one track. Track 1 measures and improves the optimizer step. Track 2 scales one model beyond data parallelism with tensor or pipeline parallelism. Both can run partly on CPU (the `foreach` path, gloo process groups) but need accelerators for any performance claim.

### Required experiment

**Track 1: optimizer step.**

1. Measure the optimizer's share of a training step from the profiler's `Optimizer.step#<Class>.step` range for a model with many small tensors and one with a few large ones. On the GPU, read device time under the range, not CPU time.
2. Predict bytes per parameter, the bandwidth floor `bP/B`, and launch counts for the for-loop, `foreach`, and `fused` paths before measuring them, optionally adding a compiled step or chapter 23's flat-buffer Triton AdamW.
3. Establish equivalence at the step level (injected identical gradients; parameters and every state tensor, including `step`, against an FP64 reference), then the loop level, and test checkpoint interchange between fused and for-loop runs.
4. Under AMP, count host synchronizations around `GradScaler`, unscaling, and clipping, and verify unscale-before-clip ordering.
5. Compare the persistent-memory budget for your recipe with the measured peak.

**Track 2: tensor or pipeline parallelism.**

1. Build a single-device FP64 reference and compare outputs, input gradients, and every shard's parameter gradients for a two-rank tensor-parallel block, then compare replicas after several optimizer steps.
2. Run GPipe, 1F1B, and interleaved 1F1B with `scale_grads` chosen to match your loss, compare gradients with the reference, and predict each schedule's bubble before measuring step time against `m`.
3. Predict per-layer communication with the ring model for intra-node and inter-node links, choose the mesh order, and compare the predictions with traces on the target cluster.
4. Fill in the memory ledger for at least two layouts and compare it with measured peaks.
5. Hold the global batch `B = d*b*m` fixed when comparing layouts, or report the training-recipe change explicitly.
6. Rehearse failure handling: a finite `timeout`, a `TORCH_DISTRIBUTED_DEBUG=DETAIL` reproduction of a deliberately mismatched collective, and a checkpoint saved under one mesh and loaded under another.

**Deliverables:** For either track, the cost-model predictions next to the measurements, the equivalence evidence, a memory table, the execution environment of each result (CPU/gloo versus accelerator/NCCL), and a recommendation with its maintenance cost.

### Solution strategy

**Track 1.** One-pass FP32 AdamW moves 28 bytes per parameter, while the op-by-op path moves about 80 ([chapter 23](./23_fused_optimizers.md#bytes-per-parameter)). For many small tensors, launches dominate instead: roughly `K*T` for the loop, `K*ceil(T/L)` for `foreach`, `ceil(T/L)` for `fused`. Remember the defaults: `fused` is never chosen automatically, CPU and MPS parameters default to the for-loop, and DTensor parameters fail the `foreach` type check unless you pass a flag. Fused Adam, AdamW, and SGD unscale and skip inside the kernel, so they remove `GradScaler`'s per-step synchronization. Bitwise agreement across implementations is not expected over many steps; bound the step-level difference by the update size and compare outcome-level metrics across seeds ([chapter 23](./23_fused_optimizers.md#verifying-trajectory-equivalence)). If the optimizer is 5% of the step, Amdahl's law caps the gain at about 1.05x, and reporting that is a complete answer. Write a custom update only to change the algorithm or fuse work `fused=True` does not cover, and keep it only if it beats `fused=True` on the target.

**Track 2.** Tensor parallelism is correct only under the replicated-loss convention: `f` is identity forward and all-reduce backward, `g` the reverse. A differentiable all-reduce in place of `g` passes forward checks and scales gradients by `t`, so only gradient comparisons catch it; a row-parallel bias added on every rank fails the first output check ([chapter 24](./24_tensor_and_pipeline_parallelism.md#deriving-the-conjugate-collectives)). The 1F1B bubble equals GPipe's, `(p-1)/(m+p-1)`, while its activation peak is bounded by `p` rather than `m`. Interleaving gives `(p-1)/(v*m+p-1)` at the cost of `v` times the point-to-point messages. Use the [schedule simulator](./24_tensor_and_pipeline_parallelism.md#a-schedule-simulator) for predictions. With `scale_grads=True` and equal microbatches, pipelined gradients match a full-batch mean loss. Short final microbatches need chapter 13's weighting argument. Put `"tp"` last in the mesh so TP groups stay inside a node. CPU gloo runs validate placement and gradient algebra, not NCCL behavior, overlap, or speed. Make every rank issue the same collectives: decide to skip a step collectively by all-reducing a non-finite flag.

## Project J: LLM serving capacity and latency study

**Prerequisites:** Chapters 12, 14, and 25; [chapter 22](./22_triton_fused_attention.md#variants-and-their-index-changes) for split-KV decoding; Little's law in [appendix A](../appendices/a_glossary_and_math.md#queueing-and-concurrency).

Determine how many requests a model deployment can serve within latency objectives, and which serving mechanism changes that number most. Use an existing engine for the GPU part; chapter 25's simulator and oracles cover what can run on a CPU.

### Required experiment

1. Compute the KV-cache budget: bytes per token `2*L*H_kv*d*b` (plus quantization metadata), memory left after weights, CUDA graphs, and workspace, and resident sequences for your length distribution and block size. Compare it with the KV capacity the engine reports.
2. Build an open-loop workload with realistic prompt and output length distributions, a stated fraction of shared prefixes, and objectives on TTFT and TPOT (plus a maximum inter-token gap).
3. Sweep offered load. Report TTFT, ITL, and end-to-end percentiles, the maximum ITL, rejections, preemptions, SLO attainment, and the goodput knee.
4. Change one mechanism at a time: the per-iteration token budget (chunked prefill), prefix caching on a shared-system-prompt workload, or speculative decoding with a measured acceptance rate. Predict each direction with chapter 25's simulator or cost model first.
5. Gate every configuration on output equivalence: teacher-forced logits against a reference, greedy agreement, and the top-1 margin at each first divergence.
6. Check the Little's-law bound: resident sequences divided by mean residence time bounds completed requests per second.

**Deliverables:** The capacity calculation next to the engine's figure, a load-sweep table with SLO attainment and goodput, one-change ablations with their predictions, the equivalence report, and a deployment manifest naming the engine version and every scheduler, cache, compilation, and speculation setting.

### Solution strategy

KV memory, not FLOPs, usually sets concurrency. In chapter 25's hypothetical model, MHA, GQA-8, and MQA need 800, 160, and 20 KiB per token, so the same 24 GiB holds 7, 38, or 307 full-length sequences ([chapter 25](./25_llm_serving_systems.md#kv-cache-memory-is-the-capacity-limit)). Paging limits waste to under one block per sequence. The resident-sequence count then bounds throughput through Little's law, however fast the kernels are.

Report goodput, not peak tokens per second. A configuration whose queue grows during the run has no steady-state latency, and its throughput at saturation hides that. Chunked prefill trades long-prompt TTFT for a bounded worst inter-token gap; mean TPOT barely registers the stalls it removes, so report the maximum ITL. Prefix caching helps only when token ids, positions, and K/V producers (weights, adapter, KV dtype) are identical; a changed chat template or an adapter defeats it ([chapter 25](./25_llm_serving_systems.md#prefix-caching)). For speculative decoding, the expected tokens per target pass are `(1 - alpha^(gamma+1)) / (1 - alpha)`, and the modeled speedup divides that by `gamma*c + v`. It helps while decode is memory-bound and shrinks or reverses at high load, where verification makes iterations compute-bound and `v` grows. Measure `alpha` on real traffic at the production temperature.

Expect outputs to change with batch composition. Divergences at tiny top-two margins indicate [batch variance](./25_llm_serving_systems.md#batch-invariance-why-outputs-change-with-batch-composition); divergences at large margins indicate a bug, so bisect by disabling prefix caching, chunking, and speculation one at a time. CPU-only readers can complete the capacity calculation of step 1, simulated versions of step 4, and the bound of step 6 with chapter 25's code, and must label the remaining steps as unverified.

## A report rubric

Try these hypothetical observations before writing your first report: a 40 ms step includes an 8 ms region that you make twice as fast. **Predict:** With everything else unchanged and no overlap, what should step time be? **Check:** 36 ms, not 20 ms. If you still see 40 ms, check that the step trace includes the faster region and look for another region that grew or for overlap that invalidates the serial assumption. Record the prediction, the differing observation, and the next test. That is stronger evidence than “the kernel got twice as fast” on its own.

| Category | Evidence |
| --- | --- |
| Correctness | Explicit contract, independent reference, edge cases, gradients/quality where relevant; `gradcheck` and `opcheck` for custom operators |
| Measurement | Boundary, warm/cold distinction, repeated samples, fair baseline, named backend, stated FLOP/byte or SLO convention, environment |
| Causal reasoning | Cost model predicted before measuring, trace evidence, one-change ablations, rejected hypotheses |
| Coverage | Representative shapes/layouts, tails, unsupported inputs, deployment workload |
| Reliability | Clear failures, safe lifetimes, identical collective sequences on every rank, no silent precision/layout/device changes |
| Validation scope | Which checks ran under the interpreter, on CPU, or on the target accelerator, and what remains unverified |
| Maintainability | Smallest useful specialization, fallback policy if applicable, documented constraints |

A project is not complete because a benchmark prints a smaller number. It is complete when another person can reproduce what changed, decide whether it is correct, and understand when not to use it.

## Spaced review for later study

After one day, explain the ownership and cost model without opening the implementation. After one week, reproduce the measurement from the experiment manifest. After one month, change a shape or layout and predict the result before testing.

Useful retrieval-practice prompts:

1. What does my timer include and exclude?
2. Which resource is limiting the current critical path?
3. Which state must be identical for this comparison?
4. Which invalid input does my fast path reject?
5. What would falsify my explanation?
6. What is the maintenance cost of the specialization?
7. Which of my results came from the interpreter, a CPU run, or the target accelerator, and what did each not establish?
8. Which formula (bytes per parameter, attention FLOPs, bubble fraction, KV bytes per token) predicted this result, and how far was the measurement from it?

## Final diagnostic exercises

1. A custom kernel is 3x faster, but the application improves by 2%. What should you investigate?
2. A compiled model has better median latency but worse p99. Give a hypothesis and an experiment.
3. A training candidate has matching forward outputs but different gradients. Can you approve it?
4. Your best experiment shows no improvement over compiled PyTorch. Has the project failed?
5. A Triton kernel passes its whole test matrix under `TRITON_INTERPRET=1`. What may you claim, and what must happen before you time it on a GPU?
6. A custom operator matches eager outputs and gradients, but `opcheck` fails `test_faketensor`. Can it be used inside `torch.compile`?
7. A serving change raises tokens per second at the highest offered load but lowers goodput. Which result decides, and what would you inspect?

### Solutions

1. Measure the region's original fraction, actual critical path, integration overhead, copies, and allocation policy. A small isolated region has a strict Amdahl limit.
2. Unseen-shape compilation or queueing is one hypothesis. Replay a recorded shape/arrival sequence while logging recompilations and separating cold from warm requests.
3. Not as an equivalent training replacement. Determine whether the objective, reduction scaling, saved state, dtype, or backward is different.
4. No. A validated strong baseline, explained negative result, and avoided maintenance burden can be the correct engineering outcome.
5. That indexing, masks, and arithmetic are right for the tested shapes. The interpreter runs programs sequentially without bounds checks or device assertions, ignores `num_warps`, `num_stages`, and `input_precision`, and mishandles BF16 `tl.dot`. Rerun the same matrix on the GPU, including every configuration you ship, repeat runs where races or atomics are possible, and use a sanitizer on a small shape. Only then measure.
6. Not safely. The fake kernel reports different output metadata (often strides) from the real kernel, so the compiled graph may plan later operations for the wrong layout. Fix the fake kernel until `opcheck` passes; matching eager results do not test it.
7. Goodput under the stated objectives decides. Throughput at saturation can rise while queues grow and TTFT or ITL tails miss their objectives. Inspect the latency percentiles and maximum ITL per offered load, preemptions, and rejections, and locate the knee where SLO attainment falls.

## Summary

The advanced skill is choosing and validating the right intervention, not always choosing the lowest-level tool. Preserve semantics, measure honestly, explain trade-offs, and leave evidence your future self can use.
