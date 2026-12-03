---
title: "30 - Plan Compute, Tokens, and Memory"
tags: [llm, pretraining, scaling]
---

# 30 - Plan Compute, Tokens, and Memory

[Contents](../README.md) | [Previous](./29_pretraining_data.md) | [Next](./31_multinode_training_and_recovery.md)

Your tiny decoder ran for 60 updates. On a cluster, “60 updates” says little unless you also know how much text each update covers, how long the job spends training, and whether it fits in memory. Start with a time, GPU-hour, or cost ceiling and a quality target on held-out data. Work backward: turn the token goal into updates, use a pilot to estimate hours, and check the worst memory peak before committing to the run. A budget tells you what you can try, not what loss you will reach.

## From a token budget to an update budget

An **optimizer update** is one change to the model weights. A **microstep** computes gradients for a small batch; with accumulation, several microsteps contribute to the same update. First count positions on one replica, then multiply by the number of independent data replicas. For a fixed-length, fully scored workload:

$$
B_{\text{tokens}} = D_{\text{data}} \times A_{\text{accum}} \times M_{\text{sequences}} \times S_{\text{context}}.
$$

**Predict:** Two GPUs process two sequences of four positions each per update. How many scored targets are there if the GPUs hold two data replicas? What if they instead work together on the same two sequences? **Check:** 16 with separate data, eight with shared data. Tensor, context, and pipeline parallelism (TP, CP, and PP) split different parts of the same model computation; they do not multiply the effective batch.

Now scale up: eight data replicas, four accumulation microsteps, two sequences per replica per microstep, and a context of 2,048 positions give 131,072 scored tokens per update. A 2.62B-token budget is roughly 20,000 such updates. With variable lengths or masked targets, sum actual scored tokens and choose what to do with the final partial batch. Record both input positions and scored targets: hardware processes some positions that do not contribute to loss.

To find out whether more GPUs complete the *same* work faster (**strong scaling**), hold global batch, model, and data order fixed. In a separate recipe experiment, change global batch deliberately and measure both throughput and tokens to target loss. Training faster per token can still increase time to quality if the new batch needs more tokens.

## Estimate FLOPs, then measure goodput

**FLOPs** count floating-point operations. For a dense decoder, $6ND$ is a first-pass estimate of forward and backward **model FLOPs**, using an approximate count $N$ of parameters used in dense matrix multiplications per token and $D$ positions processed. Think of one dense layer: the forward product costs roughly two operations per weight and position (multiply and add), and the backward pass has similar products to find input and weight gradients. It is not a profiler: account separately for sequence-length-dependent attention, recomputation, optimizer work, padding, and how embeddings and the vocabulary head are counted. The approximation is especially weak at very long context or for sparse models. Activation recompute costs wall time even when it is excluded from model FLOPs.

Use the compute estimate to make candidate runs comparable; use a real pilot to estimate the bill. **Goodput** here is useful training progress per second of allocated time, including time lost to overhead. For example, a 100-second window at 1,000 scored tokens/s for 70 seconds yields 70,000 tokens, or 700 tokens/s across the whole window. GPU-hours multiply allocated hours by the number of GPUs, including periods when they are waiting.

**Worked scenario (not measured):** For $N=10^9$ and $D=2.62 \times 10^9$, the first-pass estimate is $1.572 \times 10^{19}$ FLOPs. If an eight-GPU pilot measures 40,000 scored tokens/s during steady-state training and 85% of allocated wall time is productive at that rate, the delivered goodput is 34,000 scored tokens/s. At the same workload mix, expect about 21.4 wall hours, or 171 GPU-hours. At a hypothetical \$3 per GPU-hour that is about \$514 before storage, idle reservations, extra pilots, and contingency. If the measured throughput already includes evaluation, checkpoints, and recovery, **do not** discount it again.

To compare efficiency, model FLOPs utilization (MFU) divides model FLOPs/s by the relevant aggregate **dense** hardware peak at the reported precision. State what is counted in the numerator and denominator. MFU is not the fraction of time the GPU is busy and does not replace time-to-quality or progress per billed hour.

## Check peak memory on the worst rank

Start a ledger for each worker process (rank). Separate state that stays resident, such as weights, gradients while needed, optimizer moments (running statistics), and optional FP32 master weights, from what overlaps at a particular phase: activations for backward, temporary gathers, optimizer workspaces, and communication buffers. Include allocator slack. For one billion parameters, two FP32 AdamW moment arrays alone total 8 GB decimal **before** sharding; the rest depends on dtype, implementation, and layout. Fully Sharded Data Parallel (FSDP) reduces persistent copies but temporarily gathers parameters for compute.

**Predict:** Two 16 GB devices peak at 12 GB and 17 GB. Does the job fit because the mean is under 16 GB? **Check:** No; one worker would exceed its device's capacity. Measure peak allocated and reserved memory over representative shapes, including the first optimizer update and any save or evaluation phase. Activations can dominate even when weights are sharded. See [chapters 09](./09_memory_and_checkpointing.md), [13](./13_distributed_training.md), and [24](./24_tensor_and_pipeline_parallelism.md).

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
