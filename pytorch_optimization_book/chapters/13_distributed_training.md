---
title: "13. Distributed Training"
tags: [pytorch, optimization, distributed, ddp, fsdp]
---

# 13. Distributed training

[Book](../README.md) | [Previous](./11_transfers_streams_and_graphs.md) | [Next](./15_triton_programming_model.md)

Imagine running the classifier's batch of 32 rows on two GPUs. Put an identical model on each GPU. Give rows 0-15 to the first and rows 16-31 to the second. They can do their forward and backward work separately, but if each updates its weights using only its own rows, the two models can diverge. Before the update, combine the gradients so both models use the same gradient for all 32 rows. That's **data parallelism**: split the examples, not the model's computation for a given example.

We'll first check when averaging gradients gives the right answer, then look at how each worker gets its rows. Only after that will we ask whether moving the gradients between devices is worth the time we save. Start from a measured single-GPU run so you can tell what adding a device actually changed.

Each participating process has a number called its **rank**. A common setup uses one process per GPU. Averaging gradients across processes is a **collective**: all members of the group must take part in the matching operations. PyTorch's **DistributedDataParallel (DDP)** handles gradient synchronization; you still have to give the processes their own rows.

> **Scope and evidence.** DDP, sampler, and FSDP2 contracts were checked against official PyTorch **v2.15.0** sources. The training fragments assume initialized distributed execution; they were exercised only on CPU with the `gloo` backend, which checks API use and gradient arithmetic, not GPU communication performance.

## 13.1 What DDP averages

DistributedDataParallel replicates a model, computes local gradients, and ordinarily averages them across its process group. For $R$ ranks with equally sized local batches, averaging gradients of local mean losses gives the gradient of the global mean loss.

**Predict.** On rank 0, one example contributes a scalar gradient of $0$. On rank 1, three examples each contribute $4$. If each rank computes a local mean, what does DDP produce? What gradient do all four examples give together?

<details markdown="1">
<summary>Check what gets equal weight</summary>

DDP averages the local means, so $(0+4)/2=2$. The example mean is $(0+4+4+4)/4=3$. The model copies need to agree with one another, but agreement alone does not make the update correct. The local scaling below compensates for that distinction.

</details>

Unequal local sizes break that shortcut. Let rank $r$ contribute $n_r$ examples and loss sum $S_r$. The desired example-mean objective is

$$
\mathcal L=\frac{\sum_r S_r}{N},\qquad N=\sum_r n_r.
$$

Averaging local means instead gives $\frac1R\sum_r S_r/n_r$, assigning more weight per example to smaller ranks. To recover the desired objective under ordinary DDP averaging, backpropagate the locally scaled sum

$$
\mathcal L_r^{\mathrm{backward}}=\frac{R}{N}S_r.
$$

Then $(1/R)\sum_r\nabla\mathcal L_r^{\mathrm{backward}}=\nabla\mathcal L$. For token-level objectives, replace example counts by valid-token counts; class weights and ignored targets may require a different denominator.

**Hypothetical worked example.** Two ranks contain two and six examples. Their scalar mean gradients are one and three. The unweighted rank average is two, but the correct global example mean is $(2\cdot1+6\cdot3)/8=2.5$.

Decide whether scaling holds global batch size fixed or increases it. With uniform microbatches of size $b$ and $A$ accumulation steps, the nominal global batch is $RbA$. Increasing that quantity changes optimization and may require learning-rate/schedule investigation. Ordinary local BatchNorm and microbatch-dependent computations also prevent exact equivalence to one giant batch, even when gradient normalization is correct.

## 13.2 Sampling, epochs, and tails

For a map-style dataset, `DistributedSampler` constructs rank-specific index sequences. Use the same sampler seed across ranks, disable loader-level shuffling when supplying it, and call `sampler.set_epoch(epoch)` **before creating each epoch's loader iterator**. Otherwise shuffled epochs can repeat the same ordering.

Two independent tail policies exist:

- Sampler `drop_last=False` pads its index sequence with repeated indices to give ranks equal sample counts. `True` removes indices to achieve divisibility by rank count.
- DataLoader `drop_last=True` removes an incomplete batch from each rank's already sampled sequence.

**Hypothetical example.** Ten examples over three ranks become twelve sample draws with sampler padding, or nine with sampler dropping. Neither is exact once-only validation over all ten examples. Deduplicate/weight padded validation records using explicit ownership metadata, or use an exact evaluation partition and a collective schedule compatible with uneven work.

To see why the two `drop_last` settings are separate, use ordered indices `0–4` and two ranks. Padding gives `[0, 1, 2, 3, 4, 0]`; taking alternating positions gives `[0, 2, 4]` and `[1, 3, 0]`. A loader with batch size two and `drop_last=True` then removes `4` on rank 0 and the padded `0` on rank 1. Dropping locally happened *after* rank ownership was assigned.

Equal examples need not mean equal work: variable sequence lengths create stragglers. Length-aware global batching can balance token or attention-work budgets, but must preserve sampling and update counts. Naively letting one rank exhaust its iterator early can hang peers. DDP's uneven-input facilities have separate contracts; they do not automatically make arbitrary extra collectives safe.

## 13.3 Accumulation with a correct final group

**Gradient accumulation** splits an update into smaller forward/backward passes called **microsteps**. Backward adds into existing gradients; then the optimizer updates once after the group. With five microsteps and a group size of three, the groups are `[1, 2, 3]` and `[4, 5]`: synchronize on 3 and 5, update after each, and clear gradients before the next group. This can reduce communication frequency. `no_sync()` must contain the **forward and backward** of nonsynchronizing microsteps. Wrapping only `backward()` is insufficient.

**Integration fragment - initialized ordinary DDP, default process group and gradient averaging, no custom communication hook or join mode.** Every rank has the same number of nonempty microbatches and matching accumulation boundaries, though their batch sizes may differ. Inputs are host tensors; targets are one-dimensional class indices with no class weighting or ignored labels. All model parameters participate each microstep. AMP and clipping are deliberately omitted.

```python
from contextlib import nullcontext
from itertools import islice

import torch
import torch.distributed as dist
import torch.nn.functional as F


def train_epoch(ddp, optimizer, loader, accumulation_steps):
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    ddp.train()
    device = next(ddp.parameters()).device
    world = dist.get_world_size()
    batches = iter(loader)

    while True:
        window = list(islice(batches, accumulation_steps))
        if not window:
            return
        local_count = sum(target.numel() for _, target in window)
        global_count = torch.tensor(local_count, dtype=torch.int64, device=device)
        dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
        scale = world / global_count
        optimizer.zero_grad(set_to_none=True)

        for index, (inputs, targets) in enumerate(window):
            final_microstep = index == len(window) - 1
            context = nullcontext() if final_microstep else ddp.no_sync()
            with context:
                logits = ddp(inputs.to(device))
                loss_sum = F.cross_entropy(
                    logits, targets.to(device), reduction="sum"
                )
                (loss_sum * scale).backward()
        optimizer.step()
```

The denominator includes every example in this actual global window, not a configured full-window size. There is one count collective per window, followed by matching DDP work on all ranks. Buffering the window retains host batches, so include this memory in the input-pipeline budget.

For uniform batches this scaling reduces to the usual microbatch-mean divided by the **actual** number of microsteps. Never divide the last two microsteps by four merely because four was configured. With AMP, preserve scaling/unscaling order and consistent skipped updates; clip only the correctly normalized, unscaled gradients. Test against a small reference global objective before adding overlap or compilation.

## 13.4 Communication, overlap, and stragglers

DDP groups gradients into **buckets**, batches of gradients sent together. An **all-reduce** combines each rank's contribution and returns the combined result to every rank. Suppose backward finishes layer B before layer A. If B's gradients fill a bucket, its collective can start while A is still computing; if the bucket includes both layers, it has to wait for A. Smaller buckets can start earlier but pay more collective startup overhead; larger buckets spread that overhead across more bytes but may leave a longer communication tail after backward compute ends.

For a simplified ring all-reduce of $G$ gradient bytes over $R$ ranks,

$$
t_{\mathrm{allreduce}}\approx
2(R-1)\alpha+
\frac{2(R-1)}{R}\frac{G}{B_{\mathrm{eff}}},
$$

where $\alpha$ is per-phase latency and $B_{\mathrm{eff}}$ is effective bandwidth. This is a cost model, not a promise about the backend's chosen algorithm or network topology.

**Hypothetical calculation.** Eight ranks, 128 MiB of gradients, 20 GiB/s effective bandwidth, and $5\,\mu$s phase latency give about $10.94+0.07=11.01$ ms. Multiple buckets alter startup costs and overlap. Increasing GPU compute speed can expose communication that was previously hidden.

A useful step model is forward time plus the larger of backward computation and overlappable communication, plus optimizer time and any exposed communication tail. Actual dependencies determine what overlaps. Profile every rank: a slow decoder, network contention, thermal throttling, or unbalanced lengths can make healthy ranks appear communication-bound while they wait. A barrier before every timing sample can also erase natural imbalance and change the workload.

## 13.5 Sharding solves a different memory problem

DDP normally keeps full parameters, gradients, and optimizer state on every rank. With FP32 parameters/gradients and two FP32 Adam moment buffers, that persistent payload is approximately $16P$ bytes for $P$ parameters, before activations and other storage. [Chapter 23](./23_fused_optimizers.md) examines optimizer-state layout and fused update kernels.

Full sharding distributes these states. For a two-value parameter vector, picture rank 0 storing the left value and rank 1 the right. An **all-gather** gives each rank both values just in time to compute on its own inputs. The temporary full vector can be released after forward and gathered again for backward. A **reduce-scatter** combines gradient contributions from both ranks but gives each owner only its slice of the result. Persistent state can approach $16P/R$, but activations, temporarily unsharded groups, communication buffers, and prefetching remain. Mixed precision changes the accounting.

Grouping determines both peak memory and collective efficiency. One enormous group creates large temporary storage; tiny groups increase startup costs. Resharding saves memory at additional communication cost. CPU offload substitutes host memory and transfer costs for device capacity.

PyTorch calls this approach **fully sharded data parallelism** (FSDP). For new code, use FSDP2's `torch.distributed.fsdp.fully_shard`, applied bottom-up to each block and then to the root. Each call defines one all-gather/reduce-scatter group, so the modules you shard replace DDP's `bucket_cap_mb` as the grouping knob. Parameters become `DTensor`s (distributed tensors) sharded along their first dimension in place, so construct the optimizer afterward. The older `FullyShardedDataParallel` wrapper (FSDP1) remains importable, but the official documentation points users to FSDP2 and a migration guide.

Do not translate DDP accumulation mechanically. FSDP2 skips gradient reduction through `set_requires_gradient_sync(False)` rather than `no_sync()`, and unsynchronized gradients stay unsharded, so avoiding communication costs memory. The loss scaling from section 13.3 still applies because reduction averages over ranks by default.

**Integration fragment - FSDP2 accumulation.** Assumes an initialized process group, a model whose `blocks` attribute lists its layers, and the same window and `scale` as the DDP fragment above.

```python
from torch.distributed.fsdp import fully_shard


def shard(model):
    for block in model.blocks:
        fully_shard(block)
    fully_shard(model)
    return model


def accumulate(model, window, scale, loss_sum_fn):
    for index, (inputs, targets) in enumerate(window):
        model.set_requires_gradient_sync(index == len(window) - 1)
        (loss_sum_fn(model(inputs), targets) * scale).backward()
```

Save and restore sharded training state with Distributed Checkpoint: `get_state_dict` and `set_state_dict` from `torch.distributed.checkpoint.state_dict`, plus `torch.distributed.checkpoint.save`/`load`. Each rank writes its own shards, and loading can reshard to a different world size. FSDP1's `state_dict_type` controls now emit deprecation warnings pointing to these APIs.

Sharding parameters does not shrink one layer's activations or the matrix multiplication each rank performs. When those limits bind, the layers themselves must be split across devices; [chapter 24](./24_tensor_and_pipeline_parallelism.md) develops tensor and pipeline parallelism.

Judge the result by **time to target quality**. Hypothetically, four GPUs providing threefold example throughput but requiring 20% more examples to hit the target turn an eight-hour run into $8(1.2)/3=3.2$ hours, not $8/3$. GPU-hours rise from eight to 12.8. Include startup, validation, checkpointing, recovery, and failed runs in the operational comparison.

## 13.6 Exercises

### 1. Which normalization is correct?

Ranks contain 16 and 48 valid tokens in an update.

<details markdown="1">
<summary>Solution</summary>

Sum token losses locally, all-reduce the count to 64, and scale each local sum by $2/64$ before ordinary DDP averaging. Averaging the two local token means would overweight tokens on the smaller rank.

</details>

### 2. What is wrong with an epoch of ten microsteps?

Accumulation is four, but synchronization happens only when the step index is divisible by four.

<details markdown="1">
<summary>Solution</summary>

Steps nine and ten remain unsynchronized or are discarded. Form groups of four, four, and two; synchronize each group's final backward and normalize by its actual global example/token count. Do not mix unsynchronized gradients into a rank-local optimizer update.

</details>

### 3. Why do validation counts exceed dataset length?

Sampler dropping and loader dropping are both disabled.

<details markdown="1">
<summary>Solution</summary>

The distributed sampler may pad with repeated indices to equalize ranks. Aggregate metrics using audited unique ownership or an exact evaluation partition; dividing by the original dataset length while counting duplicate losses is incorrect.

</details>

### 4. Should sharding be the first scaling experiment?

The model fits comfortably on one GPU, but four-rank throughput scales poorly.

<details markdown="1">
<summary>Solution</summary>

First inspect rank timelines, input starvation, bucket overlap, and communication. Sharding primarily changes memory ownership and can add parameter transfers. Record fixed-batch scaling and time-to-quality separately in the [workbook](../appendices/c_experiment_workbook.md).

</details>

## Summary

Start from a single-GPU reference. DDP's rank averaging requires deliberate global loss normalization; sampling and accumulation tails need explicit policies. Communication overlap is dependency-limited, and sharding trades communication for capacity. Optimize quality-constrained training time, not GPU count.

## Official references

Checked 2026-12-01.

- [DDP public documentation/source, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/nn/parallel/distributed.py): gradient averaging, `no_sync`, and uneven-input contracts.
- [DistributedSampler source, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/data/distributed.py): padding, dropping, shared seed, and `set_epoch`.
- [DDP design note, v2.15.0 tree](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/notes/ddp.md): bucket/overlap intuition; its historical implementation details are explicitly dated.
- [FSDP2 `fully_shard` guide, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/distributed.fsdp.fully_shard.md) and [source](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py): grouping, overlap, resharding, `set_requires_gradient_sync`, and FSDP1 comparison.
- [Distributed Checkpoint documentation, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/distributed.checkpoint.md): sharded save/load and state-dict helpers.

[Book](../README.md) | [Previous](./11_transfers_streams_and_graphs.md) | [Next](./15_triton_programming_model.md)
