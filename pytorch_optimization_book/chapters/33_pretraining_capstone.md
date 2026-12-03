---
title: "33 - Capstone: From a Tiny Decoder to a Cluster Pilot"
tags: [pytorch, llm, pretraining, capstone]
---

# 33 - Capstone: From a Tiny Decoder to a Cluster Pilot

[Contents](../README.md) | [Previous](./32_pretraining_stability_and_eval.md) | [Next: Inference and serving](./34_inference_optimization_path.md) | [Experiment workbook](../appendices/c_experiment_workbook.md)

This project grows one experiment, not four unrelated demos. Start with a **dense base model** (no router choosing which experts to run, no instruction tuning). Use [the decoder](./28_decoder_pretraining.md) as your correctness reference. At each **gate**, change one source of complexity and require evidence before moving on: restart on CPU, swap in real data on one GPU, split the same update across workers, then recover across machines. The cluster stages require your own allocated GPUs and a distributed trainer; they are acceptance tests, not claims of measured results. With CPU only, complete Gate 1 and prepare the manifests and budget for Gate 2.

Carry the same evidence forward: sequence IDs tell you what was fed to the model, scored-token counts tell you what was graded, and locked validation examples tell you how to compare models. Throughput cannot substitute for any of the three.

## Gate 1: Reference and resume

Run the uninterrupted and interrupted commands in [chapter 28](./28_decoder_pretraining.md#standalone-reference-train-and-restart-a-tiny-decoder). The CPU reference must pass the causal prefix assertion, score 7,680 tokens, and reduce final validation loss below 0.1 nats/token on the counting task. These are checks on this specific fixture, not targets for real language data.

**Predict:** Both runs finish at the same loss, but an optimizer moment differs. Is this a pass? **Check:** No. A future step depends on the optimizer's running statistics; one rounded loss cannot prove the same continuation.

Run the following in the same directory as the two output checkpoint files. It compares saved progress, model and optimizer state, not just the printed losses. Exact equality is the acceptance criterion for this same-build CPU fixture; do not assume it applies across GPU counts, kernels, or hardware.

```python
import torch

full = torch.load("full.pt", map_location="cpu", weights_only=True)
resumed = torch.load("resumed.pt", map_location="cpu", weights_only=True)
assert full["next_update"] == resumed["next_update"] == 60
assert full["device"] == resumed["device"] == "cpu"
assert full["optimizer"]["param_groups"] == resumed["optimizer"]["param_groups"]
torch.testing.assert_close(full["model"], resumed["model"], rtol=0, atol=0)
torch.testing.assert_close(
    full["optimizer"]["state"], resumed["optimizer"]["state"], rtol=0, atol=0
)
print("Uninterrupted and resumed checkpoints match exactly.")
```

## Gate 2: Reproducible single-GPU data path

1. Select a small corpus you have permission to train on. Freeze a tokenizer and apply [the corpus pipeline](./29_pretraining_data.md). Lock a validation split and record split, tokenizer, and shard hashes. Retain a sample of the logical sequence order without logging private text.
2. Use a short context and a dense reference model that comfortably fits on one GPU. Overfit one fixed batch before training on the corpus. On a hand-written packed example, compare valid target counts and loss against separately scored documents if you chose independent packing.
3. Run a fixed-token pilot and record seed, LR schedule, loss by domain, peak allocated/reserved memory, input and scored tokens/s, and actual checkpoint pause. Repeat a short portion from a checkpoint. Produce [a budget](./30_pretraining_compute_budget.md) for the next gate, including overhead, with all assumptions marked.

Do not carry over the counting task's loss threshold. The reference now tells you whether targets and restarts are wired correctly; the single-GPU corpus pilot establishes the quality baseline for the next two gates.

**Accept when:** repeat runs agree on data identities, target counts, and LR, and loss is comparable on the locked validation set. Choose a tolerance on observable metrics using repeated runs of your reference setup, before inspecting any scaled result.

## Gate 3: Preserve the update on one node

Adapt the one-device trainer to DistributedDataParallel (DDP) using [chapter 13](./13_distributed_training.md) and [the token weighting recipe](./31_multinode_training_and_recovery.md#preserve-the-update-under-ddp). Start with two GPUs: for example, replace a single-rank batch of eight sequences by four per rank with the same sequence IDs and no LR change.

**Parity** means computing the same update within an agreed tolerance, not seeing similar training curves later. Use a deliberately unequal valid-token count across ranks: if one worker has six valid targets and the other has ten, write down 16 as the loss denominator before running the test. A check with eight targets on each rank would not catch accidental averaging of local means. Compare against a single-rank concatenated batch, including loss, gradient norms, and one parameter update. Compare at matching precision using numerical tolerances rather than forcing identical floating-point reduction order.

**Accept when:** batch identity and counters match exactly, update parity passes your numerical checks, and short validation trajectories remain within the declared tolerance. Report actual strong-scaling speedup and the slowest rank. If DDP fits and meets the goal, don't introduce TP or PP just to exercise a larger mesh.

## Gate 4: Two-node restart drill

Use the [multi-node runbook](./31_multinode_training_and_recovery.md) on the smallest available allocation. Match the Gate 3 recipe and compare at equal scored-token counts. Run one uninterrupted pilot and one where you deliberately stop the job after a known committed checkpoint. Restore and record the next batch IDs, LR and optimizer state, progress counters, losses, and recovery time. In a separate attempt, interrupt a save and confirm that the restore path selects the preceding committed version, not an incomplete checkpoint. Coordinate the drill with the cluster owner; keep it within allocated jobs.

**Accept when:** no committed updates or logical batch positions are skipped or counted twice, evaluation matches within the declared tolerance, and throughput and recovery meet the pilot budget. Report replayed work separately from committed progress. Use [chapter 32](./32_pretraining_stability_and_eval.md) to define the go, pause, or stop decision before requesting a larger allocation.

For instance, if checkpoint 40 restores and the job repeats batches 41 and 42, show both as replayed work in the operational report. Neither should add to the committed count twice on the quality plot. Identify the first unique batch after the replay to show that training moved on.

## What to submit

Use the [experiment workbook](../appendices/c_experiment_workbook.md) for the report. Include the environment and data manifests, the topology and recipe, a budget with uncertainty, the parity and restart results, and one plot of validation loss against **committed scored tokens**. Put throughput and restart time in a separate table so hardware speed doesn't get mistaken for model quality. Mark any gate you could not run as **not tested**.

## Where to go next

These are separate experiments, not prerequisites for a dense base model:

| Track | First experiment |
| --- | --- |
| **Long-context training** | Increase context at a fixed token budget, measure activation memory and attention cost, and evaluate on locked long-document tasks rather than only short-window perplexity. Try [context parallelism](./24_tensor_and_pipeline_parallelism.md#sequence-and-context-parallelism) if memory requires it. Test the positional encoding at the target lengths; increasing a context setting alone doesn't demonstrate that the model uses distant tokens. |
| **MoE and expert parallelism** | Compare a dense baseline with a small top-$k$ router pilot. Track per-expert occupancy, overflow/drop policy, load-balancing loss, and all-to-all dispatch/return cost. Report active parameters per token separately from total parameter storage. See [Switch Transformers](https://arxiv.org/abs/2101.03961). |
| **Post-training** | Start with supervised fine-tuning on licensed prompt/response data and test response-only masking. Compare behavior with the base checkpoint on held-out tasks. Add preference optimization (for example, [DPO](https://arxiv.org/abs/2305.18290)) or a separately evaluated RL stage only if the intended behavior calls for it. Track regressions and data leakage independently of base-model perplexity. |
