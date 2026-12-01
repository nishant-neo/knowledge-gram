---
title: "30 - Plan Compute, Tokens, and Memory"
tags: [llm, pretraining, scaling]
---

# 30 - Plan Compute, Tokens, and Memory

[Contents](../README.md) | [Previous](./29_pretraining_data.md) | [Next](./31_multinode_training_and_recovery.md)

Start with a time, GPU-hour, or cost ceiling and a target quality measure. Compare candidate model sizes and token budgets before locking the architecture. A performance estimate is not a promise that a model will reach a particular loss.

## From a token budget to an update budget

For a fixed-length, fully scored workload:

$$
B_{\text{tokens}} = D_{\text{data}} \times A_{\text{accum}} \times M_{\text{sequences}} \times S_{\text{context}}.
$$

For example, eight data replicas, four accumulation microsteps, two sequences per replica per microstep, and context length 2,048 give 131,072 tokens per update. A 2.62B-token budget is roughly 20,000 such updates. TP, CP, and PP ranks collaborating on the same sequence do not multiply the effective batch. With variable lengths or masked targets, sum actual scored tokens across the update and choose a tail policy. Record both input positions and scored targets: hardware processes some positions that do not contribute to loss.

Hold global batch, model, and data order fixed in a strong-scaling comparison. In a separate recipe experiment, change global batch deliberately and measure both throughput and tokens to target loss. Training faster per token can still increase time to quality if the new batch needs more tokens.

## Estimate FLOPs, then measure goodput

For a dense decoder, $6ND$ is a first-pass estimate of forward and backward **model FLOPs**, using an approximate count $N$ of parameters used in dense matmuls per token and $D$ positions processed. It comes from roughly two FLOPs per multiply-add in forward and two comparable backward products. It is not a profiler: account separately for sequence-length-dependent attention, recomputation, optimizer work, padding, and how embeddings and the vocabulary head are counted. The approximation is especially weak at very long context or for sparse models. Activation recompute costs wall time even when it is excluded from model FLOPs.

**Worked scenario (not measured):** For $N=10^9$ and $D=2.62 \times 10^9$, the first-pass estimate is $1.572 \times 10^{19}$ FLOPs. If an eight-GPU pilot measures 40,000 scored tokens/s during steady-state training and 85% of allocated wall time is productive at that rate, the delivered goodput is 34,000 scored tokens/s. At the same workload mix, expect about 21.4 wall hours, or 171 GPU-hours. At a hypothetical \$3 per GPU-hour that is about \$514 before storage, idle reservations, extra pilots, and contingency. If the measured throughput already includes evaluation, checkpoints, and recovery, **do not** discount it again.

To compare efficiency, model FLOPs utilization (MFU) divides model FLOPs/s by the relevant aggregate **dense** hardware peak at the reported precision. State what is counted in the numerator and denominator. MFU is not the fraction of time the GPU is busy and does not replace time-to-quality or progress per billed hour.

## Check peak memory on the worst rank

Build a per-rank ledger for persistent weights, gradients, optimizer moments, optional FP32 master weights, activations, transient gathers and optimizer temporaries, allocator slack, and communication buffers. For one billion parameters, two FP32 AdamW moment arrays alone total 8 GB decimal **before** sharding; the rest depends on the actual dtype, implementation, and layout. FSDP reduces persistent copies but materializes parameters for compute; activations can still dominate and nonuniform allocations can make the worst rank more important than the mean. Measure peak allocated and reserved memory over representative shapes, including the first optimizer update and any save or evaluation phase. See [chapters 09](./09_memory_and_checkpointing.md), [13](./13_distributed_training.md), and [24](./24_tensor_and_pipeline_parallelism.md).

## Use scaling laws as a prior, not a command

Compute-optimal scaling research estimates how loss changes with model size and training tokens under a particular recipe and compute regime. A rule such as a fixed number of tokens per parameter is not universal; data quality, tokenizer, architecture, sequence length, and inference economics change the trade-off. A deployment that must serve cheaply may prefer a smaller model trained on more tokens than a training-compute-only optimum suggests.

1. Choose a small grid of model sizes and token budgets that fit a pilot allocation, preserving tokenizer, data mixture, and evaluation split.
2. Record held-out loss at matched token and matched compute checkpoints. Use enough runs to separate seed variation from a recipe change; don't fit a scaling curve to one run.
3. Measure throughput and memory on the planned topology. Include startup, validation, checkpointing, recovery reserve, and time for a rejected run.
4. Report optimistic, expected, and conservative budgets and what would invalidate the extrapolation. Confirm on an intermediate run before extrapolating across orders of magnitude.

**Exercise:** The pilot reports 40,000 input positions/s but 10% are unscored. At 85% productive time, what should estimate time for a scored-token budget? **Answer:** 30,600 scored tokens/s if the workload has the same mask ratio. Use input positions, not scored targets, for the first-pass compute estimate when both are processed.

## Further reading

- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- [PaLM](https://arxiv.org/abs/2204.02311), including the definition of model FLOPs utilization.
