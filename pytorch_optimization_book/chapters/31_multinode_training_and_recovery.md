---
title: "31 - Launch, Observe, and Recover a Multi-Node Run"
tags: [pytorch, llm, distributed, pretraining]
---

# 31 - Launch, Observe, and Recover a Multi-Node Run

[Contents](../README.md) | [Previous](./30_pretraining_compute_budget.md) | [Next](./32_pretraining_stability_and_eval.md)

The CPU restart in chapter 28 had one worker and one file. On a cluster, every worker needs to agree on the update, and a restart must recover a point all workers finished. First draw where workers run, then check that they compute the same update as one GPU would, then interrupt a cheap pilot and prove it can recover. This chapter assumes an allocated cluster, a working trainer, and authorization to use its network, storage, and scheduler. Review [chapter 13](./13_distributed_training.md) for DistributedDataParallel (DDP) and Fully Sharded Data Parallel (FSDP), and [chapter 24](./24_tensor_and_pipeline_parallelism.md) for model-parallel groups.

## Define the topology before launching

A **node** is a machine. Each worker has a unique job-wide **rank** and a **local rank** within its node. **Topology** describes where those workers sit and which links connect them. A **collective** is an operation that needs an entire worker group, such as summing its gradients. Joining the group at **rendezvous** is just the introduction; it doesn't prove that a training collective or save can finish.

For GPU workers, NCCL is the library that runs the collectives. A network interface card (NIC) is how a node connects to the network. Which NIC a GPU uses can matter: a path that crosses extra links within a node can be slower even before traffic leaves the machine.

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

**Predict:** In this launch, can both nodes have a worker with `LOCAL_RANK=0`? **Check:** Yes: each uses its own device 0, but the job-wide ranks are different (0 and 4 in this layout). Naming both logs `rank0` would hide the difference. Use job-wide ranks for log IDs, local ranks for device selection.

## Preserve the update under DDP

Give each data replica disjoint input slots from the same logical global batch. Run the same number of microsteps on every replica. **Predict:** Rank 0 scores one target with loss 2, and rank 1 scores three targets each with loss 6. Is the batch loss 4 or 5? **Check:** It is $(2+18)/4=5$. The mean of local means would be 4 and would give the lone target half the influence.

Let $T$ be the global number of scored targets in the **entire** accumulated update, and $D$ the DDP group size. Sum the local cross-entropy over valid targets, then backpropagate each local microbatch sum multiplied by $D/T$. In the example the scaled sums are 1 and 9; DDP averages the gradients, so the resulting gradient is that of $(1+9)/2=5$. The factor $D$ cancels DDP's division by the group size. Do not divide by accumulation steps again. Compute $T$ before backward using an **all-reduce** (here, sum the counts and return that sum to every rank), or derive it from a fixed fully scored batch. Ensure every rank participates even if its local count is zero; if the global count is zero, all ranks must take the same explicit error or skip path. For DDP `no_sync()`, enclose both forward and backward on nonsync microsteps and synchronize on the last one.

## Save recoverable progress, not just weights

A **committed checkpoint** is a complete, validated save the restore procedure is allowed to select. Picture update 40 committed, update 41 training finished, and the job crashing halfway through writing checkpoint 41. Which checkpoint should be visible to restore?

| State at a committed update boundary | Why it matters |
| --- | --- |
| Model, optimizer, scheduler, and grad scaler if used | Restoring only the weights restarts the optimization trajectory |
| Next logical batch position, sampler state, corpus/tokenizer manifests | Prefetch, retries, and workers must not silently skip or duplicate data |
| Per-rank Python, NumPy, CPU and accelerator RNG states as applicable; state of explicit generators | A single seed is not the current state; include stochastic augmentation and dropout where used |
| Optimizer update counter, consumed and scored tokens, recipe, software, and original mesh | Reconcile accounting, LR, and compatibility before spending GPU hours |

Use [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) when managing sharded model and optimizer state. Integrate the remaining application state explicitly. Resharding model/optimizer tensors does not by itself reshard a sampler or make RNG streams equivalent across a changed mesh.

Publish a new checkpoint version only after all ranks finish the save and the required shards and metadata have been validated by your storage protocol. With asynchronous saves, wait for the background save to complete before publishing. Use a last-written commit marker or an atomic update of the latest pointer as appropriate for the store; a directory appearing or an object-store prefix listing is not a commit. Retain the previous verified checkpoint. Test interruption **during** save as well as after it: an incomplete version must not mask a good one. For a mid-update crash, roll back to the last committed update boundary and replay the pending work; do not pretend prefetched work was committed.

**Check:** Restore 40 and redo 41. The compute spent on 41 was real, but checkpoint 41 was never committed. For example, if the `latest` pointer names 40 before the save, it must still name 40 after the interrupted write, even if some files for 41 exist.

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
