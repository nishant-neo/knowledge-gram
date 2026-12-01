---
title: "31 - Launch, Observe, and Recover a Multi-Node Run"
tags: [pytorch, llm, distributed, pretraining]
---

# 31 - Launch, Observe, and Recover a Multi-Node Run

[Contents](../README.md) | [Previous](./30_pretraining_compute_budget.md) | [Next](./32_pretraining_stability_and_eval.md)

[Chapter 13](./13_distributed_training.md) explains DDP and FSDP; [chapter 24](./24_tensor_and_pipeline_parallelism.md) explains model-parallel groups. This chapter turns those tools into a launch and restart procedure. It assumes an allocated cluster, a working trainer, and authorization to use its network, storage, and scheduler.

## Define the topology before launching

1. Record the image or environment, CUDA/driver/NCCL versions, exact trainer revision, tokenizer/data hashes, checkpoint location, allocation, and expected rank-to-GPU map. Check that every node can read its assigned shards and write to the checkpoint store.
2. Verify GPU and NIC locality with your cluster tools. Start with one node, then measure an intra-node baseline and a two-node collective baseline at representative message sizes. Check which transport and interfaces the job actually uses; an apparently successful job may have fallen back to a slower transport.
3. Use one launcher per node and one worker per assigned GPU for the simple DDP baseline. Bind each worker to its local GPU before initializing NCCL. Keep high-frequency TP traffic on fast local links where practical; choose DP/FSDP and PP placement based on measured communication and model fit rather than a universal rule.
4. Preflight a few full training updates, validation, checkpoint publication, and restore **on the target allocation**. A rendezvous only proves that the workers joined.

For example, with four GPUs on each of two allocated nodes, set `MASTER_ADDR` to the reachable hostname of node 0, `MASTER_PORT` to a free port allowed by your scheduler, and `NODE_RANK` to `0` or `1` on the respective node. Run the same command concurrently on both nodes:

```bash
torchrun --nnodes=2 --nproc-per-node=4 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  train_ddp.py
```

`train_ddp.py` here is your adapted trainer, **not** the single-process script in chapter 28. Read `LOCAL_RANK` from the worker environment for the CUDA device and `RANK` for the process identity; sample by **data-parallel** rank if you later add model parallelism. Use the launcher supplied by your cluster when its process binding or rendezvous differs. Relaunch the whole job from the last committed checkpoint after a worker loss unless your orchestration layer explicitly provides and validates another recovery policy.

## Preserve the update under DDP

Give each data replica disjoint input slots from the same logical global batch. Run the same number of microsteps on every replica. Let $T$ be the global number of scored targets in the **entire** accumulated update, and $D$ the DDP group size. Sum the local cross-entropy over valid targets, then backpropagate each local microbatch sum multiplied by $D/T$. With ordinary DDP gradient averaging this yields the gradient of the global token mean after accumulation. Do not divide by accumulation steps again. Compute $T$ using an all-reduce of target counts before backward, or derive it from a fixed fully scored batch. Ensure every rank participates even if its local count is zero; if the global count is zero, all ranks must take the same explicit error or skip path. For DDP `no_sync()`, enclose both forward and backward on nonsync microsteps and synchronize on the last one.

## Save recoverable progress, not just weights

| State at a committed update boundary | Why it matters |
| --- | --- |
| Model, optimizer, scheduler, and grad scaler if used | Restoring only the weights restarts the optimization trajectory |
| Next logical batch position, sampler state, corpus/tokenizer manifests | Prefetch, retries, and workers must not silently skip or duplicate data |
| Per-rank Python, NumPy, CPU and accelerator RNG states as applicable; state of explicit generators | A single seed is not the current state; include stochastic augmentation and dropout where used |
| Optimizer update counter, consumed and scored tokens, recipe, software, and original mesh | Reconcile accounting, LR, and compatibility before spending GPU hours |

Use [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) when managing sharded model and optimizer state. Integrate the remaining application state explicitly. Resharding model/optimizer tensors does not by itself reshard a sampler or make RNG streams equivalent across a changed mesh.

Publish a new checkpoint version only after all ranks finish the save and the required shards and metadata have been validated by your storage protocol. With asynchronous saves, wait for the background save to complete before publishing. Use a last-written commit marker or an atomic update of the latest pointer as appropriate for the store; a directory appearing or an object-store prefix listing is not a commit. Retain the previous verified checkpoint. Test interruption **during** save as well as after it: an incomplete version must not mask a good one. For a mid-update crash, roll back to the last committed update boundary and replay the pending work; do not pretend prefetched work was committed.

Measure checkpoint duration, pause, recovery time, and expected replay against the allocation's preemption policy. Run a forced interruption on a cheap pilot before relying on scheduler notifications. Compare next sample IDs, LR and token counters before comparing loss; a plausible curve can hide a skipped shard.

## Triage from the first failure

| Symptom | First checks |
| --- | --- |
| Job never starts | Worker count, rendezvous endpoint, per-node rank, device assignment, and the earliest worker exception |
| One or more ranks stall mid-step | Compare rank-tagged phases and last collective, input waits, and the first exception; later collective timeouts are often downstream symptoms |
| All steps slow after adding nodes | Compare communication baseline, transport/topology, per-rank step tails, loader skew, and overlap traces; test one hypothesis per run |
| Save or validation hangs | Check that every owning rank participates in the same order, that storage has room and permissions, and that the code did not call a collective on only rank 0 |

Collect rank-local logs, synchronize clocks, and record progress in both optimizer updates and scored tokens. Monitor per-rank memory and time, delivered tokens per allocated wall hour, checkpoint age, and input lag. Per-step global timers and debug tracing can perturb the workload; use detailed traces for bounded diagnostic windows.

**Exercise:** A restarted job restores update 500, but its sampler says update 504 because four batches were prefetched. Which position should it use? **Answer:** Restore the next logical batch implied by the committed update boundary. Prefetched but uncommitted batches may be read again; their updates must not be skipped.

## Further reading

- [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)
- [NCCL troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html) and [nccl-tests](https://github.com/NVIDIA/nccl-tests)
- [TorchTitan](https://github.com/pytorch/torchtitan) for an example of composing checkpointing, parallelism, and training configuration.
