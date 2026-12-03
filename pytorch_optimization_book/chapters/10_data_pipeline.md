---
title: "10. The Input and Data Pipeline"
tags: [pytorch, optimization, data-loading, sampling]
---

# 10. The input and data pipeline

[Book](../README.md) | [Previous](./09_memory_and_checkpointing.md) | [Next](./11_transfers_streams_and_graphs.md)

Until now, our classifier could reuse one batch already in memory. A real job needs the next batch before it can run the next forward pass. Follow a single example: read its stored record, turn the bytes into values the model understands (**decode**), and combine it with other examples into a batch (**collate**). Then transfer the batch if the model lives on a GPU. Those steps make up the **input pipeline**.

We'll first ask which step is making the model wait, then build a CPU loader that turns uneven lists into a batch. Only after that will we add workers and ask whether they help. Faster loading must still preserve which examples and labels the model sees; silently skipping expensive records changes the training problem.

The central distinction is **latency of one batch versus production interval between batches**. A batch might take 40 milliseconds to prepare, yet several workers can collectively produce one every 10 milliseconds. Conversely, a full prefetch queue can temporarily hide a producer that is too slow. Measure beyond its initial contents.

> **Assumptions and evidence.** Examples use public PyTorch APIs checked against the official **v2.15.0** sources below. The standalone script needs PyTorch, but not CUDA; its assertions check coverage and masks, not speed. These are teaching examples, not PyTorch benchmarks.

## 10.1 Model the stages before adding workers

Follow two batches instead of one: while the GPU trains on batch A, the CPU can prepare batch B. Time from storage to the first result includes both stages, but after that the stages can work side by side. The [overlap rule from chapter 01](./01_execution_and_autograd_runtime.md#5-find-the-path-that-sets-the-step-time) tells us to look for the stage with the slowest sustained output. In the bound below, **pinning** means making host storage nonpageable so it can serve as the source for suitable asynchronous transfers.

Let a batch require $D$ compressed bytes, storage bandwidth $B_s$, CPU decoding/collation work $C$ CPU-seconds, effective worker parallelism $W$, pinning time $t_p$, transfer time $t_h$, and device time $t_g$. An optimistic steady-state bound is

$$
t_{\mathrm{batch}}\geq
\max\left(\frac{D}{B_s},\frac{C}{W},t_p,t_h,t_g\right).
$$

This assumes stages can overlap; dependent work on one execution resource adds instead. Workers share storage, memory bandwidth, caches, and sometimes decoder thread pools, so doubling their count rarely doubles $W$. Transfers need the conditions developed in [chapter 11](./11_transfers_streams_and_graphs.md).

**Hypothetical worked scenario.** A worker spends 24 ms preparing a batch; device computation needs 8 ms. Ignoring other bottlenecks, one worker supports at most 41.7 batches/s, four support 166.7, and the device caps consumption at 125. Increasing from four to eight cannot exceed that device limit. If shared storage supports only 90 batches/s, neither configuration can sustain 125.

Queue depth buys resilience to jitter, not additional long-run capacity. With four workers, `prefetch_factor=2`, and 32 MiB decoded batches, the configured eight outstanding batch tasks represent roughly 256 MiB of batch payload. This is a budget estimate, not an exact allocation formula: in-progress decoding, pageable/pinned copies, the consumer's batch, and dataset replicas add memory.

## 10.2 Storage, decoding, and collation

Tiny random files pay metadata and seek/request overhead repeatedly. Sequential shards can amortize those costs, but shard order still needs deliberate randomization. Compression saves storage traffic while spending CPU cycles; predecoded tensors reverse that trade-off. Benchmark both cold storage and warm filesystem caches. A warm-cache result does not establish remote-store throughput.

Decode only required fields and avoid repeated conversions through Python lists. Open worker-local file handles lazily rather than serializing live connections. Bound retries, surface corrupt records, and count failures; an unbounded retry becomes a tail-latency problem.

Collation determines more than stacking. Specify dtype, padding value, valid-position mask, lengths, and identifiers. Padded targets must not accidentally contribute to the loss denominator. Returning a dictionary of tensors also lets the standard pinning traversal recognize its contents; custom batch classes need a suitable `pin_memory()` method.

**Predict.** Collate rows `[7, 9]` and `[4]` into a rectangular batch `[[7, 9], [4, 0]]`. If the training objective averages a loss over real tokens, what mask and denominator should it use?

<details markdown="1">
<summary>Check the batch contract</summary>

Use `[[True, True], [True, False]]` and divide the sum of valid losses by three, not four. The extra slot is a storage convenience, not a training example. The example below constructs this mask by comparing each column index with that row's original length.

</details>

## 10.3 A loader that also works with zero workers

`num_workers=0` is a legitimate baseline: it avoids process startup, serialization, interprocess communication, and replicated dataset state. It is often useful for resident datasets and debugging. With zero workers, omit `prefetch_factor` or set it to `None`, leave `persistent_workers=False`, use `timeout=0`, and do not supply a multiprocessing context.

For positive workers, `prefetch_factor` counts batches **per worker**. `persistent_workers=True` retains processes and their dataset objects across iterations, saving startup but retaining memory and mutable state. Neither setting guarantees a speedup. `pin_memory=True` returns page-locked host tensors for the current accelerator (in 2.15 the separate `pin_memory_device` argument is deprecated and ignored); it does not place batches on the GPU. Keep CUDA work out of ordinary loader workers. With positive workers, `in_order=False` lets the loader return whichever worker's batch is ready first. That can reduce stalls behind one slow sample, but batch order then depends on timing, and the documentation warns it can skew the data distribution reaching the trainer when sample costs are imbalanced; keep the default `True` when order or reproducibility matters.

**Standalone example - CPU, synthetic variable-length integer sequences.** Save as a normal script when enabling workers; top-level definitions and the main guard support the explicitly selected `spawn` context. Token zero is reserved exclusively for padding.

```python
import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


class TokenRows(Dataset):
    def __init__(self, size=23):
        self.lengths = tuple(3 + index % 6 for index in range(size))

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        tokens = torch.arange(1, self.lengths[index] + 1, dtype=torch.int64)
        return tokens, index


def collate_rows(rows):
    tokens, identifiers = zip(*rows)
    lengths = torch.tensor([row.numel() for row in tokens], dtype=torch.int64)
    padded = pad_sequence(tokens, batch_first=True, padding_value=0)
    valid = torch.arange(padded.shape[1])[None, :] < lengths[:, None]
    return {
        "tokens": padded,
        "valid": valid,
        "lengths": lengths,
        "ids": torch.tensor(identifiers, dtype=torch.int64),
    }


def seed_worker(worker_id):
    random.seed(torch.initial_seed())


def make_loader(workers=0, pin=False):
    options = {}
    if workers > 0:
        options.update(
            prefetch_factor=2,
            persistent_workers=True,
            multiprocessing_context="spawn",
        )
    return DataLoader(
        TokenRows(),
        batch_size=4,
        shuffle=True,
        drop_last=False,
        num_workers=workers,
        pin_memory=pin,
        collate_fn=collate_rows,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(17),
        **options,
    )


if __name__ == "__main__":
    random.seed(17)
    torch.manual_seed(17)
    loader = make_loader(workers=0, pin=False)
    for epoch in range(2):
        seen = []
        for batch in loader:
            assert torch.equal(batch["valid"].sum(dim=1), batch["lengths"])
            seen.extend(batch["ids"].tolist())
        assert sorted(seen) == list(range(23))
```

Read the assertions as two separate promises. The mask count verifies how many positions are real in each row; sorted IDs verify that every one of the 23 records arrived exactly once, including the final three-record batch. Neither proves speed. Start with this zero-worker baseline, vary workers independently of pinning, then measure an actual dataset.

## 10.4 Replication, seeds, and sample ownership

A dataset containing millions of Python filename strings can become expensive in every worker. Under `spawn`, state is serialized; under fork-based mechanisms, accessing reference-counted objects can dirty copy-on-write pages. Compact numeric metadata and memory-mapped storage can help, but an array is not automatically shared under every start method. Measure resident memory across **all** processes, not just the parent. Start-method defaults depend on platform and Python release.

PyTorch derives each worker's seed from a base seed and worker identifier. In current releases the worker loop seeds `torch`, Python's `random`, and, when installed, NumPy's legacy global RNG from it. It does not reseed generator objects already stored on the dataset, such as a NumPy `Generator` created in `__init__` that every replica copies with identical state, nor other libraries' RNGs: derive those from `torch.utils.data.get_worker_info().seed` in `worker_init_fn`. The example's callback is therefore redundant for Python's `random`; it marks where such seeding belongs. With zero workers the initialization callback is not invoked, so main-process seeding still matters.

Persistent workers do not rerun `worker_init_fn` each epoch. Editing `dataset.epoch` in the parent does not generally edit worker replicas. For augmentations that must remain identical despite worker-count changes, derive randomness from a documented stable combination of run seed, epoch, sample ID, and augmentation view; do not use Python's process-randomized `hash()`. Carry epoch information through an explicit worker-visible mechanism.

A **map-style** dataset answers requests for indices, like `TokenRows` above. A **sampler** chooses those indices in the main process before workers fetch them. Do not combine a custom sampler with `shuffle=True`; a custom batch sampler also replaces the loader's batch-size/drop policy. An **iterable** dataset, by contrast, yields its own records as it advances. If two workers each open the same unpartitioned stream, each can produce records A, B, and C; faster iteration would then count duplicates. Explicit sharding assigns disjoint subsets across distributed processes (ranks) and their workers. For iterable datasets, `drop_last=True` can drop a tail **per worker**, and `len(loader)` can be only an estimate.

## 10.5 Bucketing without changing the objective

For lengths $\ell_i$, linear padded work scales approximately as $B\max_i\ell_i$, while useful work scales as $\sum_i\ell_i$. Dense attention's sequence-dependent component scales approximately as $B(\max_i\ell_i)^2$. Length buckets reduce padding and can reduce compiler shape variation.

**Hypothetical worked scenario.** Pair lengths $(32,128)$ and $(40,120)$: padding processes $256+240=496$ token positions. Pair $(32,40)$ and $(120,128)$ instead: $80+256=336$, with the same 320 useful tokens. Token utilization rises from 64.5% to 95.2%; this is arithmetic, not a measured kernel speedup.

Avoid globally sorting every epoch without shuffling: length may correlate with class or difficulty. Shuffle pools, bucket within pools, shuffle batch order, and audit sample IDs. Token-budget batching changes examples per update; normalize losses by the intended example/token measure and review the resulting optimizer schedule. Preserve tail examples for evaluation and explicitly account for any duplicates introduced by distributed sampling in [chapter 13](./13_distributed_training.md).

## 10.6 Exercises

### 1. Can prefetch repair insufficient capacity?

A producer supplies 80 batches/s, a consumer needs 100, and the initial queue contains 40. How long until starvation?

<details markdown="1">
<summary>Solution</summary>

Net depletion is 20 batches/s, so about two seconds. Deeper queues postpone starvation but cannot remove the 80-batch/s steady-state limit. Improve service capacity or reduce demand.

</details>

### 2. Why does an epoch flag stop working?

The parent changes a dataset attribute, but persistent workers keep applying the previous epoch's policy.

<details markdown="1">
<summary>Solution</summary>

Workers retain separate dataset objects. Rebuilding workers propagates fresh state but costs startup; alternatively use explicit shared state or epoch-bearing sample requests, updating only at a safe epoch boundary. Re-running a parent assignment is insufficient.

</details>

### 3. Is a faster loader still correct?

An iterable dataset reports higher throughput after enabling four workers, but validation improves suspiciously quickly.

<details markdown="1">
<summary>Solution</summary>

Record stable sample IDs and counts across workers and ranks. Unsharded replicas may duplicate examples; per-worker tail dropping may also change coverage. Compare against a single-worker reference before interpreting training metrics.

</details>

### 4. What should the experiment record?

Design a comparison of zero, two, and four workers.

<details markdown="1">
<summary>Solution</summary>

Hold dataset, transforms, sampling, batch policy, and model fixed. Record startup separately, steady-state useful examples/tokens per second, loader wait intervals, device idle gaps, aggregate host memory, and coverage. Repeat warm/cold-cache conditions and save results in the [experiment workbook](../appendices/c_experiment_workbook.md).

</details>

## Summary

Optimize useful batch production, not worker count. Storage locality, decoding, collation, queue memory, sampling, and randomness form one correctness contract. Start with zero workers, add concurrency only against evidence, and audit the data that actually reaches the model.

## Official references

Checked 2026-12-01; pinned sources make the described contracts inspectable.

- [Data loading guide, PyTorch v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/data.md): datasets, collation, worker replication, and pinning.
- [DataLoader source and option validation, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/data/dataloader.py): authoritative zero-worker constraints, `in_order`, and `pin_memory_device` deprecation.
- [Worker loop source, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/data/_utils/worker.py): which RNGs each worker seeds.
- [Reproducibility notes, v2.15.0](https://github.com/pytorch/pytorch/blob/v2.15.0/docs/source/notes/randomness.md): worker seeding and reproducibility limits.

[Book](../README.md) | [Previous](./09_memory_and_checkpointing.md) | [Next](./11_transfers_streams_and_graphs.md)
