---
title: "35 - Recsys Training Infrastructure"
tags: [interviews, recsys, training-infrastructure, embeddings, dlrm, torchrec, distributed-training, online-training, feature-store]
---

# 35. Recsys training infrastructure

[Contents](../README.md) | [Previous: Forecasting for marketplaces and ads](./34_forecasting_for_marketplaces_and_ads.md) | [Next: ML product sense and metric trees](./36_ml_product_sense_and_metric_trees.md)

> *An LLM is a compute problem pretending to be a memory problem; a recommender is a memory problem pretending to be a model.*

## Why this matters at Staff and Principal level

Every large recommendation, ads and search-ranking organisation eventually discovers that its modelling roadmap is gated by infrastructure. The model that wins offline needs 3x the embedding rows, a longer user sequence and hourly freshness; whether it ships depends on whether someone can fit 12 TB of embeddings across a cluster, keep the all-to-all off the critical path, feed the GPUs fast enough from a preprocessing fleet that costs more power than the trainers, checkpoint the whole thing without stalling for twenty minutes, and keep a streaming label join exactly-once while Kafka partitions rebalance. None of this is glamorous. All of it decides launch dates and cloud bills.

The interview signal is unusually clean. Senior engineers can describe the DLRM picture: sparse features go through embedding tables, dense features through an MLP, an interaction layer combines them. Staff engineers can do the arithmetic: bytes per step through the all-to-all, HBM needed per table including optimiser state, cache hit rates under a Zipf distribution, the optimal checkpoint interval given a failure rate. Principal engineers can explain why the cluster should look the way it does: why recsys MFU is 2-5% and that is not necessarily a bug, when a parameter-server design is still the right answer, what hardware to buy for the next three years, and how to charge eleven product teams fairly for a shared trillion-parameter model.

Where candidates plateau: they transfer LLM intuitions wholesale. They talk about tensor parallelism and FLOPs when the bottleneck is HBM capacity, memory bandwidth and network bisection. They describe sharding schemes but cannot say what the planner optimises. They treat the data loader as someone else's problem and are surprised when GPUs sit at 40% utilisation waiting on feature decoding. They know "online training" as a phrase but not the join semantics that make labels correct.

This chapter goes into the internals. For the system-level view of feature stores, skew, monitoring and rollout, see [Production ML systems](./22_production_ml_systems.md); for the models these systems train, see [CTR prediction](./11_ctr_prediction.md), [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md) and [User modeling and embeddings](./13_user_modeling_and_embeddings.md).

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Training step mechanics | Describes embeddings plus MLP plus interaction | Traces every collective and kernel in a step with byte counts; finds the critical path | Reasons about which component will bottleneck at 3x scale and what hardware or algorithm moves it |
| Sharding and memory | Knows table-wise and row-wise exist | Computes memory with optimiser state, designs planner cost models, uses caching tiers with hit-rate math | Sets the capacity strategy: tiered memory, compression, hashing policy, hardware co-design |
| Data and freshness | Uses a batch data loader | Diagnoses input-bound training, designs disaggregated preprocessing, streaming label joins with correct semantics | Owns freshness-versus-cost economics and the data platform contract across teams |
| Reliability | Restarts from checkpoint | Computes checkpoint interval from failure rate, incremental checkpoints, resharding on restore, straggler mitigation | Defines SLOs for training as a service; elastic capacity; post-mortem-driven investment |
| Cost and strategy | Knows GPUs are expensive | Compares CPU and GPU cost per trained example with real numbers | Build vs buy, PS vs collectives, multi-year fleet roadmap, cost attribution and chargeback |

## Primer: what you must own

This primer explains how large recommendation and ads models are actually trained: where the parameters live, how data moves between GPUs, why the hardware looks underused, and how the surrounding systems (data loading, checkpointing, streaming joins, feature stores) keep the trainer fed and safe. It starts with the anatomy of one training step and the memory arithmetic that follows from it, then works outward to communication, caching, kernels, pipelining, data, reliability, hardware and cost. Each section opens with the idea in one sentence, builds intuition with a concrete example, and only then gives formulas. One fact runs through every section: recsys models are dominated by huge, sparsely accessed embedding tables, and that single property shapes the whole infrastructure.

### 1. Anatomy of a DLRM-style training step

**The idea in one sentence.** A recommendation model is a gigantic, memory-bound lookup table glued to a small, compute-bound neural network, so the two halves are parallelised in different ways.

**Building intuition.** Picture a ranking model scoring "will this user click this video?". Some inputs are **dense**: numbers such as the user's age of account or the video's watch-through rate. Most inputs are **sparse categorical** features: the user ID, the video ID, the last 50 videos watched, the creator ID. A sparse feature is turned into numbers by looking up a row in an **embedding table** (one learned vector per ID). When a feature has several IDs, such as a watch history, the looked-up rows are **pooled** (summed or averaged) into one vector; this group of IDs is called a **bag**.

The canonical architecture (Naumov et al., 2019, DLRM) has three parts:

- sparse categorical features mapped through embedding tables and pooled;
- dense features passed through a **bottom MLP**;
- an **interaction** layer (dot products, DCN cross layers, or attention) feeding a **top MLP** that produces the prediction.

Modern rankers replace the interaction with transformers over user sequences, but the infrastructure skeleton is unchanged: **a very large, sparsely accessed, memory-bound embedding layer and a comparatively small, dense, compute-bound network.**

**The size asymmetry drives everything.** A production ranker can have 10-100 billion embedding parameters (sometimes over a trillion) and 50-500 million dense parameters. A quick sense of scale: 50 billion FP16 embedding parameters is 100 GB, more than one 80 GB GPU holds, while 200 million dense FP16 parameters is only 400 MB.

So embeddings cannot be replicated on each GPU. Instead each GPU holds a different slice of the tables, which is called **model-parallel**. The dense network is small enough to copy onto every GPU, with each GPU processing different examples, which is called **data-parallel**. Using both at once is **hybrid parallelism**, the design in TorchRec (Ivchenko et al., 2022), HugeCTR and Meta's ZionEX work (Mudigere et al., 2022).

**One synchronous step.** Suppose there are $W$ GPUs, each with a local batch of $B_\ell$ examples. Here $W$ is the world size (number of GPUs) and $B_\ell$ is the number of examples each GPU starts with. The diagram shows the flow of one step; the two branches at the end run concurrently.

```mermaid
flowchart LR
  A[Load batch B_l per GPU] --> B[Input dist all-to-all of IDs]
  B --> C[Local embedding lookup and pooling]
  C --> D[Output dist all-to-all of pooled vectors]
  D --> E[Dense forward and backward data parallel]
  E --> F[Gradient all-to-all back to shard owners]
  F --> G[Fused sparse optimiser update]
  E --> H[All-reduce dense gradients]
  H --> I[Dense optimiser step]
```

1. **Input distribution.** Each GPU holds a batch with sparse IDs for all features, stored as **jagged tensors** (per-feature lengths plus a flat list of values, because bags have different sizes). It must send the IDs for feature $f$ to whichever GPU owns the shard of table $f$ containing those rows. This is an **all-to-all** (every GPU sends a different piece to every other GPU) of variable-length index tensors, a "KJT all-to-all" in TorchRec terms (KJT is KeyedJaggedTensor).
2. **Lookup and pooling.** Each GPU runs a fused embedding-bag kernel over all its local shards: gather rows, apply per-sample weights, sum or mean within each bag, and produce pooled vectors of shape (global batch slice, features owned, $d$), where $d$ is the embedding dimension.
3. **Output distribution.** Pooled vectors are routed back to the GPU that owns each sample: a second all-to-all, this time dense and fixed-size.
4. **Dense forward and backward.** Purely data-parallel. This produces gradients for the dense weights and for the pooled embeddings.
5. **Backward all-to-all.** Gradients for pooled vectors flow back to the shard owners (the reverse of step 3).
6. **Sparse update.** Each shard owner expands pooled gradients to row gradients, aggregates duplicates, and applies the optimiser to touched rows only, usually fused into the backward kernel so the gradient is never materialised.
7. **Dense all-reduce.** Dense gradients are **all-reduced** (summed across all GPUs, by ring or tree algorithms), overlapped with backward computation in buckets, exactly as in PyTorch DDP.

**A tiny walk-through.** Take $W = 2$ GPUs and one table, "video ID", split so GPU 0 owns even IDs and GPU 1 owns odd IDs. GPU 0's example has history bag {4, 7}. In step 1, GPU 0 keeps ID 4 and sends ID 7 to GPU 1. In step 2, GPU 0 looks up row 4 and GPU 1 looks up row 7; each produces a partial pooled vector. In step 3, GPU 1 sends its partial vector back, and GPU 0 adds the two to get the full pooled vector for its example. In backward, the gradient for that pooled vector travels the same route in reverse, and GPU 1 updates row 7 locally.

**What is absent.** There is no all-reduce of embedding gradients. Each row has a single owner, and updates are local. That is the whole point of model-parallel embeddings.

### 2. Memory arithmetic

**The idea in one sentence.** The bytes needed to store the tables and their optimiser state, not the FLOPs, decide the minimum number of GPUs you must buy.

**Building intuition.** Think of a warehouse: before asking how fast the workers are, you ask how many shelves you need. For a table with $N$ rows and dimension $d$, the weight footprint is

$$
\text{bytes} = N \, d \, b_w
$$

Here $N$ is the number of rows (IDs), $d$ is the embedding dimension, and $b_w$ is the bytes per weight (4 for FP32, 2 for FP16 or BF16).

The optimiser adds its own state on top:

| Optimiser | State per row | Overhead for $d=128$ FP32 |
|---|---|---|
| SGD | none | 0 |
| Row-wise Adagrad | 1 scalar | about 0.8% |
| Element-wise Adagrad | $d$ scalars | 100% |
| Adam | $2d$ scalars | 200% |

The 0.8% is simply $1/128$: one extra float for every 128 weights.

**Why row-wise Adagrad is the default.** Row-wise Adagrad keeps one accumulator per row, using the mean squared gradient across the row. It is almost free in memory, yet still gives each row its own adaptive learning rate. That matters because row frequencies span eight orders of magnitude: a viral video may be seen a hundred million times a day while a tail video is seen once, and each should take steps of a sensible size. Element-wise Adam on embeddings triples memory for a gain that is usually small and sometimes negative.

**Worked example.** Take 5 billion rows across all tables, $d = 128$, FP32 weights and row-wise Adagrad.

- Weights: $5\times10^9 \times 128 \times 4 = 2.56$ TB.
- Optimiser state: $5\times10^9 \times 4$ bytes $= 20$ GB.
- FP16 weights halve the weights to 1.28 TB.

An 8-GPU H100 node has 640 GB of HBM (high-bandwidth memory on the GPU), of which perhaps 60-70% is usable for tables after activations, workspace, communication buffers and the dense model, so roughly 400-450 GB. FP16 therefore needs about 3-4 nodes for capacity alone; FP32 needs 6-8.

**Why it matters in practice.** Capacity, not compute, sets the minimum cluster size. That is the defining fact of recsys training, and it explains why later sections care so much about caching, low precision and memory tiers.

### 3. Sharding strategies

**The idea in one sentence.** Sharding decides how each embedding table is cut up and spread over GPUs, trading memory balance against communication.

**Building intuition.** Imagine splitting a library across branches. You can put whole collections in different branches (by table), split one huge collection by shelf number (by row), split each book's chapters across branches (by column), or put popular books in every branch (replicate). Each choice changes who walks where to fetch a book.

| Strategy | Mechanism | Use when | Cost |
|---|---|---|---|
| Table-wise (TW) | Whole table on one device | Many medium tables | Load imbalance; one hot table saturates one GPU |
| Row-wise (RW) | Rows partitioned across devices, often by hash or range | Tables too big for one device | Every device participates in every lookup; IDs travel |
| Column-wise (CW) | Embedding dimensions split into chunks | Very wide tables; balancing load | More all-to-all messages; concat on output |
| Table-row-wise (TWRW) | Row-wise within one node only | Big tables; exploit NVLink, avoid inter-node traffic | Node-level imbalance |
| Data-parallel (DP) | Replicate on every device | Small hot tables | Memory duplication; all-reduce of table gradients |

The diagram is a quick decision guide that follows the table.

```mermaid
flowchart TD
    A[Embedding table] --> B[Fits on one GPU]
    B -->|no| C[Row-wise or table-row-wise]
    B -->|yes| D[Tiny and hot]
    D -->|yes| E[Data-parallel replicate]
    D -->|no| F[Very wide or causes imbalance]
    F -->|yes| G[Column-wise]
    F -->|no| H[Table-wise]
```

**Subtlety one: partial sums in row-wise sharding.** A sample's bag may have rows on many shards. Rather than ship raw rows back, each shard returns **partial sums** for every bag, and the partial pooled vectors are summed after the exchange (reduce-scatter style). That keeps output volume at $B \times d$ per shard instead of $B \times L \times d$, where $B$ is the batch size and $L$ is the number of IDs per bag. With $L = 20$, that is 20 times less data.

**Subtlety two: data-parallel tables are not free.** Replication converts sparse gradients into a dense all-reduce of the entire table. A 4 MB table costs about 8 MB of ring all-reduce traffic per GPU per step regardless of how few rows were touched. That is only cheaper than the all-to-all for tables of a few MB at most.

### 4. Planners and cost models

**The idea in one sentence.** A planner is an optimiser that picks a sharding type and a device for every table so the slowest GPU is as fast as possible, while everything still fits in memory.

**Building intuition.** In a synchronous step, every GPU waits for the last one to finish, like a relay team that can only start the next lap when the slowest runner arrives. Suppose four GPUs have step costs of 10, 10, 10 and 16 ms. The step takes 16 ms, not the average of 11.5 ms. Moving one table from GPU 4 to GPU 1 so costs become 13, 10, 10, 13 cuts the step to 13 ms, a 19% speed-up without any new hardware. So planners minimise the **maximum** per-device cost.

**How TorchRec's planner works.** It illustrates the general pattern, shown in the diagram below.

```mermaid
flowchart LR
    A[Tables and stats] --> B[Enumerate candidate shardings per table]
    B --> C[Estimate memory: HBM and host]
    B --> D[Estimate compute and comms time from cost model]
    C --> E[Search placement: greedy or bin-packing]
    D --> E
    E --> F[Plan minimising max per-device cost]
```

The cost model uses lookup bytes, pooling factor, and the bandwidths of HBM, NVLink and the network. The search is greedy or heuristic partitioning, often a bin-packing variant. Research systems go further: RecShard (Sethi et al., 2022) and AutoShard and DreamShard (Zha et al., 2022) use profiled access statistics or learned cost models.

**The inputs that matter, in order.**

1. Table size.
2. **Pooling factor**: the average number of IDs per bag, which sets lookup bytes.
3. Access skew, which sets cache hit rates.
4. Embedding dim.
5. Topology.

Planners that use only table size produce memory-feasible but slow plans.

**A common trap.** Pooling factors drift. A feature that had length 20 when the plan was made has length 80 after the product team extended the history window. That table's lookup cost just quadrupled, and the plan silently becomes imbalanced. Re-plan on every material model or data change and monitor per-rank step time.

### 5. All-to-all communication math

**The idea in one sentence.** You can estimate the network traffic of every step from batch size, feature count, bag length and embedding size, and that estimate often shows the step is communication-bound.

**Building intuition.** Use these symbols: $W$ devices, local batch $B_\ell$, $F$ sparse features, average pooling factor $L$, embedding dim $d$, $b_e$ bytes per embedding element and $b_i$ bytes per index. With features spread across devices, each device keeps $1/W$ of its data and sends the remaining fraction $(W-1)/W$ to others.

**Input all-to-all (IDs)** per device:

$$
V_{\text{in}} \approx B_\ell \, F \, L \, b_i \cdot \frac{W-1}{W}.
$$

Each of $B_\ell$ examples has $F$ features with $L$ IDs each, and each ID takes $b_i$ bytes.

**Output all-to-all (pooled vectors)** per device, forward, and the same again for gradients in backward:

$$
V_{\text{out}} \approx B_\ell \, F \, d \, b_e \cdot \frac{W-1}{W}.
$$

After pooling, each example-feature pair is one vector of $d$ elements, each of $b_e$ bytes.

**Worked example.** Take $B_\ell = 4096$, $F = 300$, $L = 20$, $d = 128$, FP16 embeddings ($b_e = 2$), int32 indices ($b_i = 4$), $W = 64$.

- $V_{\text{in}} \approx 4096 \cdot 300 \cdot 20 \cdot 4 \approx 98$ MB.
- $V_{\text{out}} \approx 4096 \cdot 300 \cdot 128 \cdot 2 \approx 315$ MB, each per direction per step.

With 64 GPUs over 8 nodes, about $7/8$ of the traffic crosses the network (only peers in the same node are reachable over NVLink). Assume 50 GB/s per GPU (one 400 Gb/s NIC per GPU), achievable perhaps 40 GB/s.

- Forward output alone: $315 \times 7/8 \approx 275$ MB, about 7-8 ms.
- Forward output plus backward gradient plus IDs: about 640 MB on the network, 16 ms at 40 GB/s, and closer to 20 ms at realistic all-to-all efficiency.

If dense compute is 15 ms, the step is communication-bound unless overlapped.

**Observations that separate strong candidates.**

- **IDs are not free.** With long sequences ($L$ in the hundreds for user history features), the input all-to-all can exceed the output all-to-all; at $L = 200$ and int32, IDs would be about 983 MB against 315 MB of pooled vectors. Int64 indices double it. Deduplicating IDs per batch before sending (a hot item appears thousands of times in a batch) can cut volume by 2-10x on skewed features.
- **All-to-all is bisection-bound.** Ring all-reduce has a per-device volume of about $2P$ independent of $W$, where $P$ is the payload size. All-to-all sends traffic between all pairs, so it stresses the **bisection bandwidth** (the capacity across the cut that splits the cluster in half). On a non-blocking fat tree it scales; on an oversubscribed network it degrades badly as $W$ grows. Topology-aware sharding (TWRW, hierarchical all-to-all: intra-node over NVLink first, then inter-node) is the standard remedy.
- **Weak scaling keeps per-device volume roughly constant**, but the fraction crossing nodes rises toward 1, and latency per message grows with $W$ because message sizes per pair shrink as $1/W$. At very large $W$, all-to-all becomes latency-bound with many tiny messages. For example, 315 MB split over 1,024 peers is about 300 KB per message.
- **Dense all-reduce** of $P$ dense parameters costs $2P b \, (W-1)/W$ per device for a ring, where $b$ is bytes per parameter. For $P = 200$M in BF16 that is about 800 MB per step, comparable to the sparse traffic, but it overlaps nicely with backward. Gradient compression or less frequent dense synchronisation are levers when it does not.

### 6. Why MFU is low and what to measure instead

**The idea in one sentence.** Recsys training is limited by memory bandwidth, network and data loading, none of which produce FLOPs, so a low FLOPs utilisation is normal and the wrong thing to optimise.

**Building intuition.** **Model FLOPs utilisation (MFU)** is achieved model FLOPs divided by the hardware's peak FLOPs. It is the headline metric for LLM training. For recsys it is typically 1-10%, and that is mostly structural:

- Embedding pooling has **arithmetic intensity** (FLOPs per byte moved) near zero: one add per 2 bytes read in FP16. It is bound by HBM bandwidth (about 3.35 TB/s on H100) and random-access efficiency, not FLOPs.
- All-to-all and data loading time contributes zero FLOPs.
- Dense networks are small and shaped awkwardly (many narrow MLPs, element-wise feature interaction ops), giving poor tensor-core occupancy.

**Worked example.** Dense forward is 50 MFLOP per example. Forward plus backward is about 3 times that, so 150 MFLOP. At 120k examples/s per H100:

$$
150 \times 10^6 \times 1.2 \times 10^5 = 1.8 \times 10^{13} \text{ FLOP/s} = 18 \text{ TFLOP/s}
$$

Against a BF16 dense peak near 990 TFLOP/s, that is under 2% MFU, while the GPU may be fully saturated on HBM bandwidth and the NIC at 80% of line rate. The hardware is busy; it is just busy moving bytes.

**What to measure instead.**

- **Examples per second per dollar** (or per watt).
- **Step time breakdown**: input, all-to-all, lookup, dense, all-reduce, optimiser, each split into exposed versus overlapped time.
- **HBM bandwidth utilisation** in embedding kernels.
- **Network utilisation**.

**Why it matters in practice.** MFU becomes meaningful again as rankers adopt large sequence transformers (generative recommenders), which is exactly why those architectures change the hardware conversation. See [Transformers and LLM internals](./17_transformers_and_llm_internals.md) for the compute side.

### 7. Embedding caching and memory tiers

**The idea in one sentence.** When tables exceed total GPU memory, keep the popular rows in fast HBM and the rest in slower, bigger tiers, relying on skewed popularity to make most lookups hit the fast tier.

**Building intuition.** It is like a kitchen: the spices you use daily sit on the counter, the rest are in the pantry, and bulk stock is in the basement. When tables exceed aggregate HBM, a tiered store holds rows:

| Tier | Typical capacity per node | Bandwidth to GPU | Role |
|---|---|---|---|
| HBM | 640 GB to 1.5 TB per 8 GPUs | 2-8 TB/s per GPU | Hot rows, cache |
| Host DRAM via UVM or explicit copy | 1-4 TB | PCIe Gen5 about 50 GB/s per GPU | Warm rows |
| CPU memory via NVLink-C2C (Grace Hopper) | up to 480 GB per superchip | about 900 GB/s total | Warm rows with better bandwidth |
| NVMe SSD | 10-60 TB | a few GB/s, high latency | Cold rows, needs prefetch |

**Two ways to reach host memory.** **UVM** (unified virtual memory) lets kernels dereference host memory directly. It is simple but slow at page-fault granularity. **Software-managed caches**, such as FBGEMM's split table-batched embeddings with an LRU (least recently used) or LFU (least frequently used) cache in HBM, are better. The flow is shown below.

```mermaid
flowchart LR
    A[Next batch IDs] --> B[Prefetch kernel finds missing rows]
    B --> C[Bulk fetch from host DRAM]
    C --> D[Evict victim rows from HBM cache]
    D --> E[Write dirty victims back to host]
    C --> F[Insert rows into HBM cache]
    F --> G[Lookup runs fully from HBM]
```

Because recsys access is heavy-tailed, a small cache absorbs most traffic.

**Hit-rate derivation under Zipf.** Assume row popularity follows a **Zipf law** $p_k \propto k^{-s}$ over $N$ rows. Here $k$ is a row's popularity rank, $p_k$ its access probability, and $s$ the skew (larger $s$ means more concentrated). If the cache holds the top $C$ rows, the hit rate is the share of probability mass in those rows:

$$
h(C) = \frac{\sum_{k=1}^{C} k^{-s}}{\sum_{k=1}^{N} k^{-s}}.
$$

For $s = 1$, each sum is a harmonic number, roughly a natural log, so $h \approx \ln C / \ln N$. With $N = 10^9$ and $C = 10^7$ (1% of rows), $h \approx 16.1/20.7 \approx 0.78$. For $s = 1.2$ the hit rate is well above 0.9. Real caches do worse than this ideal because popularity shifts and LRU is not an oracle, but the shape is right.

**Effective bandwidth.** Time per byte is a weighted average of the two tiers:

$$
\frac{1}{BW_{\text{eff}}} = \frac{h}{BW_{\text{HBM}}} + \frac{1-h}{BW_{\text{host}}},
$$

Here $BW_{\text{HBM}}$ and $BW_{\text{host}}$ are the two tiers' bandwidths and $BW_{\text{eff}}$ is what the lookup actually sees.

Worked example with a 60x bandwidth gap: set $BW_{\text{host}} = 1$ and $BW_{\text{HBM}} = 60$, and take $h = 0.98$. Then $1/BW_{\text{eff}} = 0.98/60 + 0.02/1 \approx 0.0163 + 0.0200 = 0.0363$, so $BW_{\text{eff}} \approx 27.5$, less than half of HBM speed. The 2% of misses take 55% of the time. In general, the miss path dominates as soon as $1-h$ exceeds a couple of percent: each 1% of misses costs roughly as much as 60% of hits.

**Why it matters in practice.** This is why prefetching the **next** batch's misses during the current step is essential, and why skewed features are cached while uniform ones (some hashed cross features) are poor candidates for tiering.

### 8. Fused embedding kernels and sparse optimisers

**The idea in one sentence.** Because embedding work is bandwidth-bound, the big wins come from doing all tables in one kernel and applying the optimiser inside the backward pass so each touched row is read and written only once.

**Building intuition.** A naive implementation launches one `EmbeddingBag` per table (hundreds of kernel launches), materialises a dense or sparse gradient tensor for each table, then runs an optimiser that reads and writes the touched rows again. That is like a delivery driver making a separate trip for every parcel and then coming back to collect signatures. Production systems (FBGEMM table-batched embeddings, HugeCTR) instead:

1. **Batch all tables into one kernel** with offset arrays: a single launch handles every local table and feature.
2. **Fuse the optimiser into backward.** The backward kernel sorts or segments indices by row, sums the gradient contributions for each unique row, then immediately applies the update. The row gradient is never written to HBM.

For row-wise Adagrad the update for row $i$ is:

$$
G_i \leftarrow G_i + \frac{1}{d}\lVert g_i\rVert^2, \qquad w_i \leftarrow w_i - \eta\, \frac{g_i}{\sqrt{G_i} + \epsilon}
$$

Here $w_i$ is the row's embedding vector, $g_i$ its summed gradient for this batch, $G_i$ the single per-row accumulator, $d$ the dimension, $\eta$ the learning rate and $\epsilon$ a small constant for numerical safety.

**Worked example.** Let $d = 4$, $G_i = 0$, $\eta = 0.1$. Row $i$ appears twice in the batch with gradients $(0.1, -0.1, 0.2, 0)$ and $(0.1, -0.1, 0.2, 0)$. First aggregate: $g_i = (0.2, -0.2, 0.4, 0)$. Then $\lVert g_i\rVert^2 = 0.04 + 0.04 + 0.16 = 0.24$, so $G_i = 0.24/4 = 0.06$ and $\sqrt{G_i} \approx 0.245$. The step is $0.1 \times g_i / 0.245 \approx (0.082, -0.082, 0.163, 0)$, subtracted from $w_i$. If instead the two copies were applied as two separate Adagrad steps, the result would differ (the accumulator grows between them), and if two threads did it concurrently the outcome would depend on timing.

**Savings.** The update touches each unique row once (read weights, read state, write both), instead of materialising a gradient and running a second pass. For bandwidth-bound work, removing a full read-write pass is close to a 2x win on the backward embedding phase.

**Trade-offs.** The optimiser becomes part of the kernel, so swapping optimisers or adding gradient clipping per row requires kernel support. The "gradient" is not available for debugging or for gradient accumulation across micro-batches.

**A common confusion.** Duplicate IDs within a batch must be aggregated **before** the update (sum of gradients, one Adagrad step), as in the example above. Otherwise the update is order-dependent and racy.

### 9. Mixed precision and quantised embeddings

**The idea in one sentence.** Embeddings tolerate low precision well because each row is updated rarely and contributes additively, and every byte saved per row pays off in memory, bandwidth, network and checkpoints at once.

**Building intuition.** Common choices:

- **FP16 or BF16 weights for training**, often with FP32 optimiser state. BF16 has only 8 bits of mantissa (7 stored plus 1 implicit), so small updates to large weights round away. **Stochastic rounding** (round up with probability proportional to the remainder) makes the update unbiased in expectation and is the standard fix. FP16 has more mantissa but less range; embedding values are bounded so range is rarely a problem.
- **Mixed-precision cache**: FP32 or FP16 master in host memory, lower precision in HBM (Yang et al., 2020, mixed-precision embedding with a cache).
- **INT8 row-wise quantisation** (a scale and bias per row) is standard for inference and increasingly used for storing cold tiers in training. Training directly in INT8 needs stochastic rounding and care with the per-row scale updates.
- Dense layers use BF16 autocast as usual.

**Worked example: why stochastic rounding matters.** In BF16, numbers between 1 and 2 are spaced $2^{-7} = 0.0078125$ apart. Take a weight of 1.5 and an update of $-0.001$. The exact result 1.499 lies between the neighbours 1.4921875 and 1.5. Round-to-nearest always returns 1.5, so the update vanishes, and it will vanish every time: the row never learns. Stochastic rounding returns 1.4921875 with probability $0.001 / 0.0078125 = 0.128$ and 1.5 otherwise. The expected value is $1.5 - 0.128 \times 0.0078125 = 1.499$, exactly the intended result on average.

**Rule of thumb.** Halving bytes per row halves lookup bandwidth, all-to-all volume and checkpoint size, so the gain compounds across the system. In Section 2's example, FP16 cut the minimum cluster from 6-8 nodes to 3-4.

**A common confusion.** Average metrics can hide precision damage. Always validate with a normalised-entropy or calibration check on tail rows, which are where precision loss shows first (see [CTR prediction](./11_ctr_prediction.md) for normalised entropy).

### 10. Pipelining and relaxed synchrony

**The idea in one sentence.** Overlap the stages of consecutive batches so the GPU never waits, and accept a tiny, controlled amount of staleness in embeddings to make that possible.

**Building intuition.** A naive step serialises input transfer, input all-to-all, lookup, output all-to-all, dense compute, backward all-to-all and update. Pipelining works like a laundry: while one load dries, the next one washes. Suppose host-to-device copy takes 3 ms, input all-to-all 5 ms, and the rest of the step 15 ms. Run serially, each step costs 23 ms. Pipelined, the copy and input distribution for batch $t+1$ hide under batch $t$'s 15 ms of compute, so the steady-state step is about 15 ms, a 35% speed-up.

**The mechanisms.**

- **Train pipeline with prefetch.** While batch $t$ runs dense compute, batch $t+1$ is copied host-to-device and its input all-to-all is issued; with a cache, batch $t+1$'s missing rows are fetched from host. TorchRec's sparse-data-distribution pipeline is the canonical three-stage version (copy, input dist, compute), shown below.

```mermaid
flowchart TD
    subgraph StepNow
        A3[Batch t: compute and update]
        B2[Batch t plus 1: input dist all-to-all]
        C1[Batch t plus 2: host to device copy]
    end
    subgraph StepNext
        B3[Batch t plus 1: compute and update]
        C2[Batch t plus 2: input dist all-to-all]
        D1[Batch t plus 3: host to device copy]
    end
    A3 --> B3
    B2 --> B3
    C1 --> C2
```

- **The read-after-write hazard.** If batch $t+1$'s lookup is issued before batch $t$'s sparse update finishes, rows shared by both batches are read stale. Options: accept one step of staleness (empirically harmless for most features because a given row is updated rarely), or detect overlapping rows and patch them. Cache prefetch has the same hazard: a row prefetched for $t+1$ must not be evicted, and must observe $t$'s update.
- **Semi-synchronous training.** Keep dense parameters synchronous (all-reduce every step) but let embeddings update asynchronously or with bounded staleness. Persia (Lian et al., 2022) made this argument explicitly: embedding updates are sparse and individually small, so staleness is tolerable, while dense parameters are touched by every example and need synchrony. This decouples the slow embedding path from the dense critical path.

**What staleness does to quality.** This is empirical. For most CTR models, one to a few steps of embedding staleness are statistically invisible. For dense layers, asynchronous SGD with hundreds of workers measurably hurts convergence, which is one reason the industry moved off fully asynchronous parameter servers (Section 15).

### 11. The input pipeline

**The idea in one sentence.** Recsys training is frequently **input-bound**: the CPUs that read, decode and transform examples cannot keep up with the GPUs, which surprises people from vision and LLM backgrounds.

**Building intuition.** Each example carries hundreds of features, many variable-length. Raw rows are stored in columnar formats (Parquet, ORC, internal equivalents), and the trainer needs them decoded, filtered, transformed (bucketise, hash, normalise, truncate sequences, compute derived features) and packed into jagged tensors.

**The arithmetic.** A node with 8 GPUs consuming 1M examples/s at 2 KB per example compressed needs:

- storage read: $10^6 \times 2$ KB $= 2$ GB/s;
- CPU to decode and transform 1M examples/s: at 5-20 microseconds of CPU per example, that is 5-20 core-seconds per second (5-20 fully busy cores) at best, and in practice transformations push it to 50-100 cores.

Trainer hosts often have fewer spare cores than that, and Python data loaders with per-example logic fall over long before.

**Remedies, roughly in order of maturity.**

1. **Push transforms offline**: materialise preprocessed features in the training table so the loader only decodes. Cheaper per epoch, but every feature change requires a backfill.
2. **Vectorised, columnar loaders** in C++ that operate on batches, not examples.
3. **GPU preprocessing** for hashing and bucketising (cheap on GPU, but steals HBM bandwidth).
4. **Disaggregated preprocessing**: a separate, elastically sized fleet of CPU workers reads storage, transforms and streams ready tensors to trainers over the network. Meta's Data PreProcessing Service (DPP) is the published example (Zhao et al., 2022, *Understanding Data Storage and Ingestion for Large-Scale Deep Recommendation Model Training*), which reported that data storage and preprocessing can consume power comparable to or exceeding the trainers themselves. The point: preprocessing must scale independently of GPUs.

The diagram shows the disaggregated layout.

```mermaid
flowchart LR
    A[Columnar training tables] -->|filter pushdown| B[Preprocessing worker fleet]
    B --> C[Decode, hash, bucketise, truncate]
    C --> D[Pack jagged tensors]
    D -->|network stream| E[GPU trainer node 1]
    D -->|network stream| F[GPU trainer node 2]
    G[Autoscaler] --> B
```

**Other high-leverage details.**

- **Filter pushdown**: read only the features the model uses. Typical training tables have 2-10x more columns than any given model consumes.
- **Feature deduplication** across examples from the same request: user features repeat across the 50 impressions in one request, so send them once with an index. That cuts user-feature bytes for those examples by up to 50x.
- **Sequence truncation** at the source, so long histories are not read and shipped only to be cut later.

### 12. Checkpointing huge tables

**The idea in one sentence.** A multi-terabyte checkpoint must be written in parallel, in the background, preferably only for what changed, and in a layout that can be restored onto a different cluster shape.

**Building intuition.** A checkpoint of a multi-terabyte model must be:

- **sharded**: each rank writes its own shards in parallel;
- **asynchronous**: snapshot to host memory, then upload in the background while training continues;
- ideally **incremental**.

Check-N-Run (Eisenman et al., 2022) described the two key ideas for recsys. First, write only rows modified since the last checkpoint: with Zipf access, an hour of training touches a small fraction of rows. Second, quantise checkpoint rows to reduce bytes, accepting a small, bounded precision loss on restore.

**Write bandwidth sets the floor.** A 4 TB model written to a distributed store at an aggregate 40 GB/s takes 100 s; at 4 GB/s, 1,000 s. The training stall is only the snapshot time (device-to-host copy) if upload is asynchronous, but host memory must hold the snapshot.

**Optimal interval.** Let $C$ be the checkpoint cost (time lost per checkpoint) and $M$ the mean time between failures (MTBF). The Young/Daly approximation gives the best interval $T^\star$ between checkpoints:

$$
T^\star \approx \sqrt{2 C M}.
$$

Derivation, step by step:

1. Checkpointing every $T$ wastes $C$ per interval, a fraction $C/T$ of time.
2. A failure lands uniformly inside an interval, so on average half an interval, $T/2$, of work is recomputed. Failures occur at rate $1/M$, so this wastes a fraction $T/(2M)$.
3. Total waste is $f(T) = C/T + T/(2M)$. Setting $f'(T) = -C/T^2 + 1/(2M) = 0$ gives $T^2 = 2CM$.
4. At the optimum the two terms are equal, so the waste is $2 \cdot C/T^\star = \sqrt{2C/M}$.

**Worked example.** With $C = 2$ min and $M = 6$ h $= 360$ min, $T^\star \approx \sqrt{2 \cdot 2 \cdot 360} = \sqrt{1440} \approx 38$ min, and the waste is about $\sqrt{2C/M} = \sqrt{4/360} \approx 11\%$. Halving $C$ via async snapshots cuts waste by $\sqrt{2}$, to about 7.5%.

**Resharding on restore.** Checkpoints must be stored in a **logical** layout (table, row range, column range) rather than as rank-indexed blobs, so that a restore onto a different world size or a different sharding plan works. Distributed checkpoint libraries (PyTorch DCP and equivalents) store metadata mapping logical shards to files and let each new rank read exactly the slices it owns. Without this, every planner change or capacity shrink forces a full gather-and-redistribute. The diagram shows the save and restore path.

```mermaid
flowchart LR
    A[GPU shards] -->|short stall| B[Snapshot to host memory]
    B -->|background upload| C[Distributed store]
    C --> D[Metadata: table, row range, column range to file]
    D --> E[New plan or new world size]
    E --> F[Each new rank reads only its slices]
```

### 13. Continuous and online training

**The idea in one sentence.** Recommendation and ads models go stale within hours, so many systems train continuously on a stream that joins what was shown with what the user later did.

**Building intuition.** Models decay within hours because of new items, new campaigns and shifting intent. Teams respond in one of two ways: frequent incremental batch jobs (every hour, warm-started from the last model), or true streaming training with minute-level freshness (Monolith, Liu et al., 2022, is the published example from ByteDance). See [Production ML systems](./22_production_ml_systems.md) for the lifecycle view; the internals are below.

```mermaid
flowchart LR
  S[Serving logs features at request time] --> K1[Impression stream]
  U[User actions clicks conversions] --> K2[Label stream]
  K1 --> J[Stream join keyed by request and item id]
  K2 --> J
  J --> X[Training examples stream]
  X --> T[Online trainer]
  T --> P[Parameter sync to serving]
```

**Join semantics.** Each impression waits in keyed state for its labels. A click typically arrives within seconds to minutes; a conversion within hours to days. The join must decide when to emit. It emits a negative after a **window** (say 15 minutes for clicks) and then does one of three things:

| Policy | What happens to a late positive | Consequence |
|---|---|---|
| Drop late positives | Ignored | Biased labels |
| Emit a correction | A later positive for the same impression | Trainer must handle duplicate keys |
| Emit immediately, correct with importance weighting | Reweighted | Unbiased in expectation, more complex |

Delayed feedback is treated in depth in [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md). Window length is a direct trade between freshness and label completeness. For example, if 90% of clicks arrive within 15 minutes, a 15-minute window labels about 10% of eventual positives as negatives at first emission.

**Exactly-once.** Duplicates double-count examples and bias CTR upward; losses bias it downward. Kafka-style transactional producers plus Flink-style checkpointed operator state and two-phase-commit sinks give end-to-end exactly-once for the join output. The trainer then needs to commit its consumed offsets **atomically with** its model checkpoint, otherwise a restart replays or skips data. In practice many teams accept at-least-once delivery plus idempotent dedup on (request id, item id, label type), which is simpler and almost as good.

**Logging features at serve time** ("log and wait") avoids point-in-time reconstruction for streaming training entirely: the features used at serving are exactly what the trainer sees, eliminating one class of training-serving skew. The cost is log volume (hundreds of features per impression, billions of impressions per day) and the inability to train on a new feature until it has been logged long enough.

### 14. Feature store internals for training

**The idea in one sentence.** Training must see each feature exactly as it was at the moment of the prediction, and computing that "as-of" view at scale is a large distributed join.

**Building intuition.** A feature store has two halves:

- The **online store** is a low-latency key-value store (entity key to feature vector, often with a TTL, a time-to-live after which values expire) optimised for point reads at p99 under a few ms.
- The **offline store** is a columnar, time-partitioned log of feature values with event timestamps.

The training-specific hard part is the **point-in-time (as-of) join**: for each training example at time $t$, fetch each feature's latest value with timestamp at most $t$ (minus any serving propagation delay).

**Worked example.** A user's "clicks in last 7 days" feature was written at 09:00 with value 12 and at 11:00 with value 15. An impression at 10:30 must get 12, not 15. Using 15 would leak future information (the 15 may include the very click being predicted). If serving lags writes by 5 minutes, an impression at 11:03 should still get 12, because at 11:03 the server had not yet seen the 11:00 value.

**How it runs at scale.** It is a distributed sort-merge:

1. Partition both the label table and each feature table by entity key.
2. Sort by timestamp within partitions.
3. Merge-scan, picking the latest feature row not after each label row.

Cost is dominated by shuffles (moving data between machines to co-locate keys). Practical tricks:

- bucket feature tables by entity key at write time so the join is co-partitioned and needs no shuffle;
- snapshot features daily and join on (key, day) plus an intraday delta;
- **broadcast** small dimension tables to every worker.

**Why it matters in practice.** Backfilling a new feature over 90 days of training data is a full pass over the label log and the new feature history. It is often the single largest cost of launching a feature, which is one reason "log at serving time" (Section 13) wins for high-velocity teams.

### 15. Parameter servers versus collectives

**The idea in one sentence.** The older design keeps embeddings on CPU servers that workers pull from and push to; the newer design keeps them in GPU memory and moves data with collective operations; the right answer is often a hybrid.

**Building intuition.** The previous generation (Li et al., 2014, *Scaling Distributed Machine Learning with the Parameter Server*) put embeddings on CPU server shards. Workers pull rows, compute, and push gradients, often asynchronously. The GPU generation uses **collectives**: model-parallel embeddings in HBM with all-to-all, synchronous data-parallel dense layers with all-reduce.

```mermaid
flowchart LR
    subgraph ParameterServer
        W1[Worker] -->|pull rows| PS[CPU server shards]
        PS -->|rows| W1
        W1 -->|push gradients| PS
    end
    subgraph Collectives
        G1[GPU with table shard] -->|all-to-all both ways| G2[GPU with table shard]
        G1 -->|all-reduce dense| G2
    end
```

| Aspect | Parameter server | Collectives |
|---|---|---|
| Elasticity and fault tolerance | Elastic; a dead worker is irrelevant | Rigid: fixed world size, a single failure stops the job |
| Capacity | Scales with cheap DRAM | Limited by HBM |
| Hardware | Works on CPU fleets | GPUs |
| Speed | Pull and push over TCP or RPC are slow; CPU compute is too slow for modern dense towers | Much higher throughput per dollar when the model fits |
| Consistency | Asynchrony hurts dense convergence | Synchronous |

**Hybrids are common and often correct.** Examples: a hierarchical PS with HBM cache, host DRAM and SSD tiers (Zhao et al., 2020, Baidu's distributed hierarchical GPU parameter server); Persia's asynchronous embedding PS with synchronous dense all-reduce; HugeCTR's embedding cache.

**Why it matters in practice.** The design question is not "which is modern" but where each row lives, how it moves, and what consistency the model needs.

### 16. Reliability at scale

**The idea in one sentence.** In a large synchronous job, rare per-machine problems become frequent job-level problems, so failures and slow ranks must be detected and handled automatically.

**Building intuition.** Large synchronous jobs fail often. Public reports from large GPU training runs put interruption rates in the range of several per day for jobs of ten thousand-plus GPUs, dominated by GPU, HBM, NIC and host failures. That extrapolates to roughly a few tenths to one interruption per day per thousand GPUs.

If a single component's MTBF is $m$ and a job has $n$ independent components, the job MTBF is about

$$
M_{\text{job}} \approx \frac{m}{n}.
$$

Here $m$ is the mean time between failures of one component and $n$ is the number of components the job depends on. Example: 1,000 GPUs whose individual MTBF is 3 years (about 26,000 hours) give a job MTBF near $26{,}000 / 1{,}000 = 26$ hours, about one day, before counting network and software.

**Mitigations.**

- **Fast detection**: health checks, and NCCL watchdog timeouts tuned so a hang becomes a crash in minutes, not hours.
- **Hot spares and automatic rescheduling.**
- **Elastic training**: continue at a reduced world size by resharding from the last checkpoint, which requires the logical checkpoint layout of Section 12.
- **Straggler handling.**

**Stragglers.** A straggler is a rank that is slow on a given step; in a synchronous job it costs the whole cluster. If each of $W$ ranks independently has a slow step with probability $q$, the step is slow with probability

$$
P(\text{slow step}) = 1-(1-q)^W.
$$

For $q = 0.001$ and $W = 1024$ that is $1 - 0.999^{1024} \approx 1 - 0.36 = 64\%$. A one-in-a-thousand event per GPU becomes the common case for the job.

Root causes are usually thermal throttling, a degraded NIC or link, a noisy neighbour on a host, or data skew (one rank's batch has much longer sequences). Planners also cause "systematic stragglers": one rank with a heavy table is slow every step (Section 4).

```mermaid
flowchart TD
    A[Rank is slow] --> B[Random: thermal throttling, noisy neighbour]
    A --> C[Hardware: degraded NIC or link]
    A --> D[Data skew: long sequences on one rank]
    A --> E[Systematic: heavy table from planner]
    B --> F[Whole synchronous step waits]
    C --> F
    D --> F
    E --> F
```

### 17. Hardware co-design

**The idea in one sentence.** Recsys asks different questions of hardware than LLMs do: memory capacity, memory bandwidth and all-to-all network performance matter more than peak FLOPs.

**Building intuition.** Map each bottleneck from earlier sections to a hardware property:

- **HBM capacity per dollar** sets the minimum cluster size (80 GB on H100, 141 GB on H200, 192 GB on B200-class parts). Section 2's FP16 example needing about 1.28 TB of usable memory would need fewer GPUs as capacity rises.
- **HBM bandwidth** sets lookup speed (Section 6).
- **Network bisection bandwidth and all-to-all efficiency** set the scaling ceiling (Section 5). NVLink domains (900 GB/s per GPU on H100, larger domains in rack-scale NVLink systems) make intra-domain all-to-all cheap; scale-out networks at 400-800 Gb/s per GPU are 10-20x slower.
- **CPU-GPU coherent memory** (Grace Hopper's NVLink-C2C) turns host DRAM into a fast warm tier (Section 7).
- **Purpose-built units**: Google's TPU v4 includes SparseCores dedicated to embedding lookups (Jouppi et al., 2023), an explicit acknowledgement that embeddings are a different workload.

**Co-design runs both ways.** Model designers trade embedding rows for dense compute (hashing, compositional embeddings, smaller $d$ on tail features). Infrastructure designers pick hardware for the model mix forecast two to three years out.

### 18. Cost attribution

**The idea in one sentence.** Shared clusters and shared models need a simple, published rule for who pays for what, charged on what teams reserve rather than what they use.

**Building intuition.** Shared training clusters and shared foundation rankers need a cost model. The standard approach charges:

- **GPU-hours reserved**, not used, because idle reservations are the main waste;
- storage for checkpoints and training data;
- preprocessing CPU;
- amortised network.

**Shared models.** For a common user tower or a multi-task ranker serving several surfaces, allocate by a driver:

| Driver | Example split for a 100-unit model shared by teams A and B |
|---|---|
| Traffic share | A serves 70% of requests, pays 70 |
| Examples contributed | A contributes 40% of training examples, pays 40 |
| Marginal cost | Model costs 80 with only A's task, 100 with both; B pays the marginal 20 |

Marginal-cost allocation (the cost increase caused by adding a team's task) is economically right but unstable and contentious: the answer depends on which team is counted as "added" first. Most organisations settle on a simple, published formula reviewed annually. Governance ideas in [Production ML systems](./22_production_ml_systems.md) apply.

### Key takeaways

- A recsys model is a huge, memory-bound embedding layer plus a small, compute-bound dense network, so embeddings are model-parallel (all-to-all) and the dense part is data-parallel (all-reduce); there is no all-reduce of embedding gradients.
- Memory capacity, not compute, sets the minimum cluster size; row-wise Adagrad and FP16 or BF16 weights (with stochastic rounding) keep that footprint down.
- Planners must minimise the slowest device's cost using pooling factors and skew, not just table size, and must re-plan when features drift.
- All-to-all volume can be estimated from $B_\ell F L b_i$ and $B_\ell F d b_e$; IDs, topology and bisection bandwidth often make the step communication-bound.
- Low MFU is structural; measure examples per second per dollar, step-time breakdown, HBM bandwidth and network utilisation instead.
- Zipf skew makes HBM caching work, but misses dominate time once they exceed a few percent, so prefetch the next batch and fuse the optimiser into backward.
- The input pipeline, streaming joins and point-in-time feature joins are often the real bottlenecks; disaggregate preprocessing and consider logging features at serve time.
- At scale, failures and stragglers are routine: checkpoint asynchronously at roughly $\sqrt{2CM}$ intervals in a logical, reshardable layout, and detect hangs fast.

## Question bank

The questions move from the mechanics of one training step to memory, communication and data, then to reliability and freshness, and finally to fleet strategy. Make the candidate do arithmetic out loud: the numbers reveal more than the vocabulary.

### Foundations

#### Q35.1 — Trace one training step
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Walk me through everything that happens in one synchronous training step of a DLRM-style ranker sharded across 32 GPUs: which collectives run, in what order, and what data each one moves.

**Listen for:**

- Model-parallel embeddings, data-parallel dense: and why
- Two all-to-alls forward (IDs, pooled vectors) and one backward (pooled gradients)
- No all-reduce for embedding gradients; dense all-reduce overlapped with backward
- Sparse optimiser updates only touched rows on the owning rank
- Some sense of which phase is on the critical path

<details markdown="1">
<summary>Model answer</summary>

Embedding tables are too large to replicate (tens of billions of parameters), so each table or shard lives on one rank: model parallelism. Dense layers are small (hundreds of millions of parameters at most), so they are replicated: data parallelism.

Per step on each rank with local batch $B_\ell$:

1. **Host to device** copy of the batch: dense features, labels and jagged sparse IDs.
2. **Input all-to-all**: IDs for each feature are sent to the rank owning that table (or row shard). Variable-sized; volume $\propto B_\ell F L$ indices.
3. **Lookup and pool** on each owner with a fused, table-batched embedding-bag kernel. Bandwidth-bound on HBM.
4. **Output all-to-all**: pooled vectors return to the rank owning each sample. Fixed size $\propto B_\ell F d$. For row-wise sharded tables, partial sums from several shards are reduced.
5. **Dense forward and backward**, data-parallel. Backward produces gradients for dense weights and for pooled embeddings.
6. **Backward all-to-all**: pooled embedding gradients go back to owners.
7. **Fused sparse backward and update**: gradients are expanded to rows, duplicates aggregated, and the optimiser (row-wise Adagrad typically) is applied in the same kernel.
8. **Dense gradient all-reduce**, bucketed and overlapped with the dense backward, then the dense optimiser step.

No collective synchronises embedding gradients across ranks because each row has a single owner. The critical path is usually input all-to-all, lookup, output all-to-all, dense forward; pipelines hide the input all-to-all and host copy of the next batch behind the current step's dense compute.

</details>

**Follow-ups:**

- Which of these steps changes if one table is data-parallel? (Its lookup is local, no all-to-all; its gradient joins the dense all-reduce.)
- Where can the next batch's work start early? (Host copy, input all-to-all, cache prefetch.)
- What breaks if you overlap too aggressively? (Read-after-write staleness on shared rows.)

**Red flags:**

- Describes all-reducing the embedding tables.
- Talks only about tensor or pipeline parallelism from LLM training.

#### Q35.2 — Memory budget for the embedding layer
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** We have 40 tables totalling 3 billion rows at dimension 128. How many H100s do we need just to hold them if we train with Adam in FP32? With row-wise Adagrad and FP16 weights? What else competes for HBM?

**Listen for:**

- Correct per-row byte counts including optimiser state
- Knows row-wise Adagrad is almost free and why it is the default
- Usable HBM fraction, not the full 80 GB
- Mentions caching or tiering as the alternative to buying GPUs

<details markdown="1">
<summary>Model answer</summary>

Weights: $3\times10^9 \times 128 = 3.84\times10^{11}$ parameters.

- **Adam, FP32**: weights plus two moments, 12 bytes per parameter: about 4.6 TB.
- **Row-wise Adagrad, FP16 weights, FP32 state**: $3.84\times10^{11}\times 2 = 768$ GB plus $3\times10^9 \times 4 = 12$ GB of state: about 780 GB.

Usable HBM per H100 for tables: of 80 GB, reserve a few GB for the CUDA context, the dense model and its optimiser, activations (larger with sequence models), all-to-all buffers and kernel workspace, plus slack for fragmentation and imbalance. Assume 50-55 GB usable. Then Adam FP32 needs about 85-90 GPUs; row-wise Adagrad FP16 about 15, so 16 (two nodes).

That 6x difference is the whole argument for row-wise Adagrad and reduced precision on embeddings. Further levers before buying hardware: a software-managed HBM cache with host DRAM backing (a two-node job with 4 TB host DRAM can hold the Adam variant if the hit rate is high), pruning rows that have not been seen in N days, hashing tail IDs into shared buckets, and smaller $d$ for low-value tables. Also budget for imbalance: the planner cannot pack perfectly, so a 10-20% headroom is realistic.

</details>

**Follow-ups:**

- Why does row-wise Adagrad work nearly as well as element-wise for embeddings? (Dimensions within a row see correlated gradient scales; the main adaptivity needed is across rows of very different frequency.)
- What if the user sequence model needs 30 GB of activations per GPU? (Usable table memory halves; more GPUs or activation checkpointing.)

**Red flags:**

- Forgets optimiser state entirely.
- Assumes 100% of HBM is usable.

#### Q35.3 — Choosing a sharding scheme
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Explain table-wise, row-wise, column-wise and data-parallel sharding of embedding tables. For each, give me a table you would use it for and the cost you pay.

**Listen for:**

- Matches scheme to table size, access pattern and topology
- Load imbalance for table-wise; all-ranks participation for row-wise
- Column-wise for balancing very wide or very hot tables
- Data-parallel only for tiny tables; converts sparse gradients to dense all-reduce
- Mentions hierarchical (table-row-wise) to exploit NVLink

<details markdown="1">
<summary>Model answer</summary>

- **Table-wise**: whole table on one rank. Good for the hundreds of medium tables (millions of rows) in a typical ranker. Simple, one owner per feature, communication limited to that feature's IDs and pooled vectors. Cost: imbalance. A table with pooling factor 200 costs 100x the lookup bandwidth of one with pooling factor 2, and a 40 GB table plus nothing else fills a GPU.
- **Row-wise**: rows split across ranks (by hash or range). Necessary for tables bigger than a device (user ID, item ID, hashed crosses at billions of rows). Balances memory and, with hashing, load. Cost: every rank holding a shard receives IDs for that feature from every sample rank, and pooled partial sums must be reduced; more messages and more total traffic.
- **Column-wise**: split the $d$ dimensions into chunks on different ranks. Used for wide tables (say $d = 512$) or to spread a hot table's bandwidth. Cost: each lookup is repeated per chunk (IDs are sent to every chunk owner), and outputs are concatenated.
- **Table-row-wise**: row-wise within a node. Large tables get the capacity benefit while lookups stay on NVLink; only pooled outputs cross the network.
- **Data-parallel**: replicate the table everywhere. Only for small tables (a few MB: country, device type, hour of week). Lookup is local, no all-to-all; but the table's gradient joins the dense all-reduce as a dense tensor, so a 1 GB DP table would add 2 GB of all-reduce traffic per step per rank.

In practice a planner mixes all of them in one model: DP for tiny tables, TW for the long tail of medium tables, TWRW or RW for the giant ID tables, CW to break up a hot wide table.

</details>

**Follow-ups:**

- Row-wise by hash or by range: which, and why? (Hash for balance; range can exploit locality but hot ID ranges, such as new items with recent IDs, cluster on one shard.)
- How would you shard a 1 TB table on 2 nodes of 8 GPUs? (TWRW across 16 ranks, or RW plus caching; examine bandwidth of the inter-node link.)

**Red flags:**

- Thinks column-wise reduces communication.
- Would data-parallelise a large table "to avoid all-to-all".

#### Q35.4 — Why is recsys MFU so low?
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Our recsys training job reports 3% MFU and someone wants to file it as a performance bug. Is it? What should we measure instead?

**Listen for:**

- Embedding operations are memory-bound with near-zero arithmetic intensity
- Communication and input time contribute no FLOPs
- Small, irregular dense layers
- Proposes examples per second per dollar and a step time breakdown
- Notes that MFU becomes meaningful with large sequence or transformer rankers

<details markdown="1">
<summary>Model answer</summary>

Probably not a bug. MFU counts model FLOPs against tensor-core peak. A recsys step spends most of its time in work with almost no FLOPs: embedding pooling (one add per element read; arithmetic intensity well below 1 FLOP per byte, while an H100 needs roughly 300 FLOPs per byte of HBM traffic to be compute-bound), all-to-all communication, host-to-device copies, data loading, and sparse optimiser updates. The dense part is small: e.g. 150 MFLOP per example for forward and backward; at 100k examples/s per GPU that is 15 TFLOP/s, 1.5% of a BF16 peak near 990 TFLOP/s.

What to measure: (1) examples per second per GPU and per dollar; (2) a step time breakdown from a profiler: data wait, input all-to-all, lookup, output all-to-all, dense compute, all-reduce, optimiser, and how much of the communication is exposed versus overlapped; (3) achieved HBM bandwidth in the embedding kernels versus peak (should be 50-80% on random gathers); (4) NIC utilisation during all-to-all. A performance bug would look like: data wait greater than zero (input-bound), exposed communication much greater than its bandwidth-bound minimum, embedding kernels at 10% of HBM bandwidth (bad access pattern, cache thrash, UVM faults), or one rank consistently slower than others (planner imbalance).

The exception: when a ranker contains a large sequence transformer over user history, dense FLOPs dominate, and MFU becomes a meaningful target again.

</details>

**Follow-ups:**

- What arithmetic intensity does an H100 need to be compute-bound? (Peak FLOPs divided by HBM bandwidth: roughly 990 / 3.35, about 300 FLOPs per byte.)
- Which single metric would you put on the team dashboard? (Cost per million trained examples at fixed model quality, with a step-time breakdown beneath.)

**Red flags:**

- Proposes increasing batch size to "fix MFU" without checking what is bound.

#### Q35.5 — Why do we train recsys models for one epoch?
`Level: Foundations` · `Type: Concept` · `Time: ~5 min`

**Ask:** Vision and language teams run many epochs, or at least many passes over a curated corpus. Most production CTR and ranking models see each logged example once. Why? And what does that choice mean for how you size and build the training infrastructure?

**Listen for:**

- The one-epoch overfitting effect: training loss drops sharply at the start of epoch two and eval loss jumps.
- The cause is the high-cardinality ID embeddings memorising rows, not the dense tower.
- The data is a non-stationary stream, so a pass over newer data is worth more than a second pass over old data.
- Infra consequence: throughput is measured in examples per second against a freshness deadline, not in epochs to convergence.

<details markdown="1">
<summary>Model answer</summary>

**The empirical fact.** If you train a DLRM-style model with large sparse ID features for a second epoch, training loss falls abruptly at the epoch boundary and held-out loss gets worse almost at once. Zhang et al. (2022) called this the one-epoch phenomenon. It is easy to reproduce and holds across optimisers, though Adagrad and Adam make it sharper.

**Why it happens.** Most embedding rows are rare. A user or item ID that appears a handful of times gets a few sparse updates per epoch. On the second pass, that row has already been fitted to exactly those examples. The model can lower the loss on them by moving the row further, with nothing to stop it, because no other example touches that row. In effect each rare row is a per-example memory. The dense MLP is shared by every example, so it does not memorise in the same way. That is why freezing embeddings in epoch two, or using strong regularisation on them, reduces the jump. Adaptive optimisers make it worse: rare rows keep large effective learning rates because their accumulated squared gradient is small.

**Why one epoch is also the right goal.** Recsys data is not a fixed corpus. Item catalogues churn, user tastes drift and logging policies change. A fresh day of data almost always beats a second pass over last week. So the natural regime is a stream: train once over each example in roughly time order, then evaluate on the next time slice.

**What this means for infrastructure.**

- **The budget is throughput against a deadline.** Suppose you log 10 billion training examples per day. To keep up in real time you need $10^{10} / 86{,}400 \approx 116{,}000$ examples per second. To backfill 30 days in 24 hours you need $3 \times 10^{11} / 86{,}400 \approx 3.5$ million examples per second. That number, not epochs to convergence, drives cluster size.
- **The input pipeline is read once.** Caching decoded data across epochs, which helps vision training, buys little. You pay full decode, join and shuffle cost on every byte. That is why the reader fleet is often as large as the trainer fleet.
- **Shuffling is local.** You want rough time order for realism, but enough mixing inside a window that one batch is not all from one user or one minute. A shuffle buffer of a few minutes of data is a common compromise.
- **Evaluation is progressive.** You score each batch before you train on it, or hold out the next day. A random split leaks future rows into training and hides the overfitting.
- **Reruns cost a full pass.** Every hyperparameter or architecture change means replaying the whole window. This makes the data window length a direct cost knob.

**When multiple passes do help.** Dense-only models, or models whose IDs are replaced by hashed semantic IDs or content features, overfit much less and can benefit from more than one pass. Very small datasets in cold-start products are another exception. The lesson is about memorising sparse rows, not a law of nature.

</details>

**Follow-ups:**

- How would you test whether a new model is suffering from the one-epoch effect?
- If you must reuse data, for example to warm-start a new architecture, what would you freeze or regularise?
- Why does progressive validation give a different answer from a random holdout?

**Red flags:**

- "We just stop early because of compute cost" with no mention of overfitting.
- Blaming the dense MLP rather than the embeddings.
- Using a random train/test split on time-ordered logs.

#### Q35.6 — Sizing a hashed embedding table
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** You have 2 billion distinct item IDs a year but budget for only 500 million embedding rows of dimension 128 in FP32. You hash IDs modulo the table size. Estimate the memory, the fraction of IDs that collide, and how much that collision matters for the traffic that actually reaches the model.

**Listen for:**

- Memory: rows times dimension times bytes, plus optimiser state.
- Collision fraction from the balls-into-bins approximation, $1 - e^{-n/m}$.
- The key point that traffic is heavy-tailed, so the collisions that matter are between head items and tail items, not the raw count.
- Mitigations: frequency-based admission, a separate head table, multiple hashes or compositional embeddings.

<details markdown="1">
<summary>Model answer</summary>

**Memory.** $5 \times 10^8$ rows $\times 128 \times 4$ bytes $= 256$ GB for weights. Row-wise Adagrad adds one float per row, which is 2 GB. Full Adam would add two more copies of the table, 512 GB. Most teams use row-wise Adagrad for this reason. So the table is roughly 258 GB, which fits across a handful of 80 GB GPUs or in host memory with a cache. See [the memory arithmetic in the primer](./35_recsys_training_infrastructure.md).

**Raw collision rate.** Throw $n = 2 \times 10^9$ IDs into $m = 5 \times 10^8$ buckets uniformly. The load is $\lambda = n/m = 4$. For a given ID, the number of other IDs in its bucket is about Poisson with mean $\lambda$, so the chance it is alone is

$$
P(\text{no collision}) \approx e^{-\lambda} = e^{-4} \approx 0.018.
$$

So about 98% of IDs share a row with someone. That sounds terrible. It is the wrong number to look at.

**What matters is traffic, not IDs.** Item popularity follows something close to a power law. Say the top 1% of IDs, 20 million items, carry 80% of impressions. Ask a different question: what fraction of a head item's row gradient comes from other items? A head item with a million impressions shares its bucket with about four random items, which are almost always tail items with a few impressions each. The head item dominates the row, so its embedding is nearly clean. The damage falls on the tail items. Their rows are dragged toward whatever head item they landed with. They get a confident but wrong embedding instead of an uninformed one. That is often worse than no embedding, because the model cannot tell that it does not know.

Head-head collisions are the real risk. With 20 million head items in 500 million buckets, the chance that a given head item shares with another head item is about $1 - e^{-0.04} \approx 4\%$. That is 800,000 popular items with a contaminated embedding. You see this in production as a few popular items getting oddly bad predictions.

**Mitigations, roughly in order of cost.**

1. **Frequency admission.** Only give a dedicated row to IDs seen more than $k$ times. Everything else maps to a small shared "rare" bucket or to a content-based fallback. This removes most of the tail from the hash space and drops the load factor sharply.
2. **Split head and tail tables.** An exact-ID table for the top tens of millions, and a hashed table for the rest. Head items never collide.
3. **Multiple hash functions.** Look up two or more rows with independent hashes and sum or concatenate them. Two items collide fully only if all hashes collide, so the effective collision rate for a pair falls from $1/m$ to about $1/m^2$, at the cost of extra lookups.
4. **Compositional or semantic IDs.** Quotient-remainder embeddings, or codebooks from a learned quantiser, so that similar items share rows by design rather than by accident.
5. **Dynamic tables.** A hash map that grows and evicts by recency, so there are no collisions, only evictions. This moves the problem to memory management and checkpoint size.

**The interview point.** A Foundations candidate should compute the 256 GB and the $e^{-4}$. A good one then says the raw collision rate is misleading and reframes it around traffic-weighted and head-head collisions.

</details>

**Follow-ups:**

- How would you measure the quality cost of collisions offline? (Train with a larger table on a sample and compare per-popularity-bucket NE.)
- If you switch to FP16 rows, what changes besides memory?
- Why might doubling the table size give almost no metric gain?

**Red flags:**

- Concluding that a 98% collision rate means the model is broken.
- Forgetting optimiser state in the memory estimate.
- Assuming popularity is uniform.

### Depth

#### Q35.7 — All-to-all bandwidth budget
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** 64 H100s across 8 nodes, one 400 Gb/s NIC per GPU, NVLink inside the node. Local batch 8,192, 400 sparse features, mean pooling factor 15, dimension 64, FP16 embeddings, int64 IDs. Dense compute takes 25 ms per step. Estimate the all-to-all time and tell me whether we are communication-bound and what you would change first.

**Listen for:**

- Separates ID traffic from pooled-vector traffic, forward from backward
- Uses the fraction of traffic that crosses nodes
- Realistic achieved bandwidth, not line rate
- Levers: int32 IDs, dedup, hierarchical or TWRW sharding, overlap, FP8 or quantised communication
- Considers per-message latency at large $W$

<details markdown="1">
<summary>Model answer</summary>

Per GPU per step:

- IDs: $8192 \times 400 \times 15 \times 8 \approx 393$ MB.
- Pooled forward: $8192 \times 400 \times 64 \times 2 \approx 419$ MB.
- Pooled gradients backward: another 419 MB.

Total about 1.23 GB. With features evenly spread over 64 ranks, $63/64$ of it leaves the GPU and $56/64 = 7/8$ crosses the network (the remaining $7/64$ stays on NVLink). Network bytes $\approx 1.08$ GB per GPU per step. 400 Gb/s is 50 GB/s line rate; all-to-all on a good fabric achieves perhaps 60-80%, say 35 GB/s. Time $\approx 31$ ms, larger than dense compute. Even with perfect overlap, the step is at least about 31 ms, and in practice the output all-to-all sits on the critical path between lookup and dense forward, so the step is 45-55 ms. Communication-bound.

Changes, in order of effort:

1. **Int32 IDs**: rows below $2^{31}$ per shard need no int64 after local remapping. Saves 196 MB.
2. **Deduplicate IDs** per destination: skewed features repeat heavily within an 8k batch. Typical 2-5x reduction on the ID payload.
3. **Pipeline**: the input all-to-all for batch $t+1$ runs during dense compute of batch $t$; removes IDs from the critical path entirely.
4. **Hierarchical sharding**: put the highest-traffic tables as TWRW so the ID exchange stays on NVLink and only pooled vectors cross nodes; or pool within node first (the reduce step of row-wise sharding happens on NVLink).
5. **Lower-precision communication**: FP8 or row-wise INT8 for the pooled forward and gradient exchange, with error feedback if needed; halves the dominant term. Validate quality.
6. **Bigger or smaller batch**: communication scales linearly with $B_\ell$ as does compute, so the ratio does not change; batch size is not the lever here.

After (1)-(3) and FP8 pooled exchange: network bytes about $2 \times 210 \times 7/8 \approx 367$ MB, about 10.5 ms, comfortably hidden under 25 ms of dense compute with a two-stage pipeline.

</details>

**Follow-ups:**

- What happens at 1,024 GPUs with the same local batch? (Per-pair messages shrink by 16x; latency and the number of flows start to dominate; topology-aware hierarchical all-to-all becomes mandatory.)
- Why is all-to-all more sensitive to network oversubscription than all-reduce? (Ring all-reduce traffic is neighbour-to-neighbour; all-to-all needs full bisection bandwidth.)

**Red flags:**

- Forgets the backward all-to-all.
- Uses line rate and ignores the intra-node fraction.
- Proposes changing batch size as the fix.

#### Q35.8 — Fusing row-wise Adagrad into backward
`Level: Senior` · `Type: Coding` · `Time: ~20 min`

**Ask:** Write a reference implementation of a sum-pooled embedding bag whose backward pass applies row-wise Adagrad directly to the touched rows, without materialising a full-table gradient. Then explain what a production GPU kernel does differently.

**Listen for:**

- Correct handling of duplicate IDs: aggregate before updating
- Row-wise state: mean of squared row gradient
- Touches only unique rows
- Understands sort or segment-reduce on GPU and why atomics are problematic
- Notes debuggability and gradient-accumulation trade-offs

<details markdown="1">
<summary>Model answer</summary>

```python
import torch


def embedding_bag_forward(weight, indices, offsets):
    """Sum pooling. indices: 1D int64, offsets: 1D int64 start of each bag."""
    lengths = torch.diff(offsets, append=torch.tensor([indices.numel()]))
    bag_ids = torch.repeat_interleave(torch.arange(offsets.numel()), lengths)
    pooled = torch.zeros(offsets.numel(), weight.shape[1], dtype=weight.dtype)
    pooled.index_add_(0, bag_ids, weight[indices])
    return pooled, bag_ids


@torch.no_grad()
def fused_backward_rowwise_adagrad(weight, state, indices, bag_ids, grad_pooled,
                                   lr=0.05, eps=1e-8):
    """Apply row-wise Adagrad to touched rows in place; never builds a dense grad."""
    per_lookup = grad_pooled[bag_ids]                      # (num_lookups, d)
    uniq, inverse = torch.unique(indices, return_inverse=True)
    row_grad = torch.zeros(uniq.numel(), weight.shape[1], dtype=grad_pooled.dtype)
    row_grad.index_add_(0, inverse, per_lookup)            # aggregate duplicates
    state[uniq] += row_grad.pow(2).mean(dim=1)             # one scalar per row
    step = lr * row_grad / (state[uniq].sqrt() + eps).unsqueeze(1)
    weight[uniq] -= step.to(weight.dtype)


num_rows, dim = 1_000, 16
weight = torch.randn(num_rows, dim) * 0.01
state = torch.zeros(num_rows)
indices = torch.tensor([3, 7, 7, 42, 3])
offsets = torch.tensor([0, 2, 4])                          # bags: [3,7] [7,42] [3]

pooled, bag_ids = embedding_bag_forward(weight, indices, offsets)
pooled_leaf = pooled.clone().requires_grad_(True)
loss = (pooled_leaf ** 2).sum()                            # stand-in for the dense net
loss.backward()
fused_backward_rowwise_adagrad(weight, state, indices, bag_ids, pooled_leaf.grad)
```

The update per unique row $i$ with aggregated gradient $g_i$ is $G_i \leftarrow G_i + \frac{1}{d}\lVert g_i\rVert_2^2$ and $w_i \leftarrow w_i - \eta\, g_i / (\sqrt{G_i}+\epsilon)$. Aggregating duplicates first matters: applying two Adagrad steps for row 7 would grow its accumulator twice and make the result depend on order.

What a production kernel (FBGEMM's table-batched embedding, for example) does differently:

- **One launch for all tables** using per-table offsets into a single weight buffer.
- **Sort indices** (radix sort on GPU) to bring duplicates together, then a segmented reduction per unique row. Atomics on weights would be non-deterministic and race with the optimiser read-modify-write.
- **Warp per row**: each unique row is processed by a warp that reads the row, the state, the gradient contributions, computes the update and writes back in registers. The row gradient lives only in registers or shared memory.
- **Stochastic rounding** when weights are FP16 or BF16.
- **Cache awareness**: when rows live in a software-managed cache, the kernel updates the cache slot and marks it dirty.

Trade-offs: no gradient tensor to inspect or clip globally; gradient accumulation across micro-batches is not possible without unfusing; changing the optimiser means changing the kernel. Most teams accept this because the backward embedding phase becomes roughly twice as fast.

</details>

**Follow-ups:**

- How would you support global gradient-norm clipping with a fused optimiser? (You cannot cheaply; use per-row clipping or clip only dense gradients.)
- What changes for mean pooling and per-sample weights? (Scale each lookup's gradient by its weight or by $1/\text{length}$ before aggregation.)

**Red flags:**

- Updates each lookup independently without aggregating duplicates.
- Builds a dense gradient of shape (num_rows, d).

#### Q35.9 — Is a cache enough?
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Our item-ID table has 2 billion rows at FP16, dimension 128: 512 GB. We have 16 GPUs with about 40 GB each to spare for this table and plenty of host DRAM. Can we train with an HBM cache backed by host memory without slowing down? Show me the arithmetic.

**Listen for:**

- Zipf hit-rate estimate and its sensitivity to the exponent
- Effective bandwidth formula and the cost of misses
- Prefetching the next batch and write-back of dirty rows
- Popularity drift and which features are poor cache candidates
- Proposes measuring the actual access distribution

<details markdown="1">
<summary>Model answer</summary>

Cache capacity first: row-wise sharded over 16 GPUs, each shard is 512 / 16 = 32 GB, which fits in the 40 GB budget. No tiering is needed at this size, and a candidate who notices that before reaching for a cache gets credit. The interesting case is when the table grows: suppose 8 TB, so each GPU owns a 500 GB shard of about $2\times10^9$ rows at 256 bytes per row, and can cache 40 GB, about $1.6\times10^8$ rows or 8% of its shard.

Hit rate with Zipf $s=1$: $h \approx \ln C/\ln N \approx 18.9/21.4 \approx 0.88$. With $s = 1.1$ it rises above 0.95; for a near-uniform hashed cross feature it is about 0.08, the cache fraction itself.

Lookup volume per GPU per step: say $B \cdot L$ = 8192 x 30 = 245k lookups at 256 bytes = 63 MB. Misses at $h = 0.95$: 3.1 MB from host at about 25-50 GB/s effective over PCIe for scattered rows (far worse for small rows without batching): roughly 0.1-0.2 ms of transfer plus eviction write-back of a similar size. Hits: 60 MB at 2-3 TB/s, about 0.03 ms. So the miss path is 3-6x the hit path even at 95% hit rate, but in absolute terms well under a millisecond, and it can be prefetched during the previous step. At $h = 0.88$ the miss traffic is 7.5 MB: still fine if prefetched.

Conditions for "no slowdown":

1. **Prefetch**: identify batch $t+1$'s misses while batch $t$ computes; this requires the input pipeline to run at least one batch ahead.
2. **Pin prefetched rows** so they are not evicted before use, and ensure they observe batch $t$'s updates (write-back or patch).
3. **Do not tier low-skew features**: hashed crosses or high-entropy IDs get no benefit; keep them fully in HBM or shrink them.
4. **Watch drift**: new items (a launch event, a viral item) create bursts of misses; LFU with decay or LRU handles shifts better than static placement.
5. **Measure**: compute the empirical CDF of row accesses per table from a day of logs. Exponents vary from about 0.6 (some user features) to 1.3 (items in a head-heavy catalogue).

So yes, with the real access distribution measured and prefetch implemented. The failure mode is a cache that works on average but thrashes during traffic spikes, causing periodic step-time blowups.

</details>

**Follow-ups:**

- When would SSD be a viable third tier? (Very cold rows touched rarely, read in large batches with lead time of several steps; never on the synchronous path.)
- How would you choose which tables to cache versus keep fully resident? (Rank by bytes saved per unit of miss traffic, which is a function of skew; that is a planner input.)

**Red flags:**

- Assumes hit rate equals cache fraction.
- Ignores the write-back of updated rows.

#### Q35.10 — GPUs at 40% utilisation
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A new ranker trains at 40% of the expected throughput. The GPU profiler shows long gaps between steps. Walk me through how you would find and fix the bottleneck.

**Listen for:**

- Confirms input-bound by measuring data wait directly
- Breaks the input pipeline into read, decode, transform, collate, host-to-device
- Checks CPU saturation, storage read throughput and Python overhead
- Knows disaggregated preprocessing and offline materialisation
- Considers the possibility of stragglers or imbalance instead

<details markdown="1">
<summary>Model answer</summary>

**Confirm the hypothesis.** Gaps between steps usually mean the trainer waits for data, but a synchronous job also shows gaps when one rank is slow (others wait in the collective). Instrument data-wait time per rank and per-rank step time. If all ranks show data wait, it is input; if one rank is slow, it is imbalance or a straggler.

**Decompose the input pipeline.** Time each stage on a single loader: storage read (bytes per second against the storage service's per-client limit), decompression, decoding columnar data into tensors, transforms (hashing, bucketising, sequence truncation, joins), collation into jagged tensors, pinned-memory copy and host-to-device. Typical findings:

- **Reading too many columns.** The training table has 2,000 columns; the model uses 400. Push down the projection.
- **Per-example Python transforms.** Replace with vectorised batch ops or move into a C++ or GPU stage.
- **CPU starvation.** The host has 96 cores; 8 GPUs need 1M examples/s; transforms cost 50 microseconds per example: that needs 50 cores fully busy, plus the cores used by NCCL proxies, the trainer and the OS. Over-subscribed hosts thrash.
- **Small files or bad partitioning.** Storage latency per file dominates.
- **Unpinned memory** or synchronous copies.

**Fixes, in order of leverage.** (1) Projection and filter pushdown. (2) Precompute stable transforms offline in the training table. (3) Vectorise the remaining transforms. (4) If still CPU-bound, **disaggregate**: a preprocessing fleet sized independently of trainers (as in Meta's DPP) streams ready-to-use tensors, so a 2x increase in transform cost becomes a CPU-fleet scaling decision, not a GPU idle-time problem. (5) Deduplicate request-level features: impressions from the same request share user features, so send them once with an index.

**Verify.** Run a synthetic data loader that produces random tensors of identical shape; its throughput is the upper bound the trainer can reach. If real data is within 5-10% of synthetic, the input pipeline is solved.

</details>

**Follow-ups:**

- The preprocessing fleet costs more than the GPUs. Is that wrong? (Not necessarily; compare total cost per trained example and the cost of materialising transforms offline instead.)
- How do you keep transforms identical between preprocessing and serving? (Shared transform library or logging transformed features at serving; see skew in [Production ML systems](./22_production_ml_systems.md).)

**Red flags:**

- Jumps to "add more GPUs" or "increase batch size".
- Never measures data wait directly.

#### Q35.11 — Training embeddings in low precision
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** We want to store embedding weights in BF16 during training to halve memory. What can go wrong, and how do you make it work?

**Listen for:**

- Update underflow relative to weight magnitude due to 8-bit mantissa
- Stochastic rounding as the fix; or FP32 master copy in a cheaper tier
- Row-wise optimiser state kept in FP32
- FP16 as an alternative with better mantissa
- Evaluation on tail rows and calibration

<details markdown="1">
<summary>Model answer</summary>

BF16 has an 8-bit significand (7 stored bits), so the spacing between representable numbers near a value $w$ is between $2^{-8}$ and $2^{-7}$ times its magnitude. If an update $\Delta w$ is smaller than half that spacing, round-to-nearest discards it. Embedding updates are small (Adagrad steps shrink as the accumulator grows), so popular rows, which have large accumulators, stop learning; this shows as slowly degrading normalised entropy over long training. For a weight of 0.1 the spacing is $2^{-11} \approx 5\times10^{-4}$; an update of $10^{-4}$ disappears every time.

Fixes:

1. **Stochastic rounding**: round up with probability equal to the fractional remainder. $\mathbb{E}[\text{round}(w + \Delta)] = w + \Delta$, so updates are unbiased; variance adds noise but SGD tolerates it. This is the standard approach in FBGEMM-style kernels.
2. **FP16 instead of BF16**: 11-bit significand gives 8x finer resolution; embedding values are bounded, so FP16's narrower range rarely matters.
3. **FP32 master weights** in host memory or a lower tier with low-precision cache copies in HBM; more traffic but exact accumulation.
4. Keep **optimiser state in FP32** always; it is one scalar per row with row-wise Adagrad, so it costs nothing.

Validate on a long run, not a short one: the effect accumulates. Check normalised entropy, calibration, and quality on head versus tail item slices.

</details>

**Follow-ups:**

- Would you train with INT8 weights? (Possible with per-row scale and stochastic rounding, but scale updates are fiddly; more common for cold tiers and inference.)
- Does low precision help communication too? (Yes: pooled vectors and gradients in the all-to-all can be FP16 or FP8, independently of storage precision.)

**Red flags:**

- Believes BF16 and FP16 are interchangeable for small updates.

#### Q35.12 — Throughput dropped 35% after adding one feature
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A team added a single new sparse feature, "the last 200 item IDs the user viewed", to a DLRM-style model. Training throughput dropped from 1.2M to 780K examples per second on the same 64 GPUs. Walk through how you would find the cause.

**Listen for:**

- Estimating the extra lookups and all-to-all volume from pooling factor and dimension.
- Checking the input pipeline: larger jagged tensors, preprocessing cost on CPUs.
- Checking the sharding plan: the new table may be placed badly or be hot.
- Profiling per stage to confirm, then remedies.

<details markdown="1">
<summary>Model answer</summary>

**Back-of-envelope.** A pooling factor of up to 200 per example, at 1.2M examples per second and 128-dimensional fp16 embeddings, means up to $1.2 \times 10^6 \times 200 \times 128 \times 2$ bytes, about 61 GB/s of embedding reads across the cluster for that feature alone. That is roughly 1 GB/s per GPU, which HBM handles easily, so lookup bandwidth alone is unlikely to explain a 35% drop.

**Likely culprits, in order.**

1. **Input pipeline.** The feature makes each example much larger (200 IDs versus a handful), so data loading, decompression and the conversion into jagged tensors on CPUs may now be the bottleneck. Check GPU idle time waiting on input; if the data loader cannot keep up, GPUs stall.
2. **Sharding.** If the planner put the new table on one GPU (table-wise) and it is used by every example, that GPU becomes a hotspot in both lookup and all-to-all. Check per-rank step times; a straggler pattern points here.
3. **All-to-all volume.** The pooled output is one 128-dim vector per example, so all-to-all grows only modestly; but if the feature is used unpooled (as a sequence for attention), the communicated volume grows 200 times. Confirm how the model consumes it.
4. **Kernel efficiency.** Very variable lengths can make embedding-bag kernels inefficient; check kernel times in the profiler.

**Fix by cause.** Move preprocessing to a disaggregated service or precompute the feature; shard the table row-wise across GPUs; pool or truncate the sequence before communication; or bucket by length.

</details>

**Follow-ups:**

- How would you make such regressions visible before merge? *A throughput benchmark in the model's CI with a budget per feature.*

**Red flags:**

- Assuming more GPUs is the fix.

#### Q35.13 — Jagged tensors and pooled embeddings
`Level: Senior` · `Type: Coding` · `Time: ~10 min`

**Ask:** Explain how variable-length sparse features are represented in a batch, and write the logic that computes sum-pooled embeddings for a jagged feature using values and offsets.

**Listen for:**

- Values plus offsets (or lengths) representation instead of padding.
- The pooling computation with segment sums.
- Awareness of fused kernels such as embedding-bag in practice.
- Handling empty bags.

<details markdown="1">
<summary>Model answer</summary>

A jagged feature for a batch of $B$ examples is stored as a flat `values` tensor of all IDs and an `offsets` tensor of length $B+1$, where example $b$ owns `values[offsets[b]:offsets[b+1]]`. This avoids padding to the maximum length, which can waste most of the memory and compute when lengths vary widely.

```python
import torch

def pooled_embeddings(table: torch.Tensor, values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Sum-pool rows of `table` for each bag defined by offsets (length B + 1)."""
    lengths = offsets[1:] - offsets[:-1]
    bag_ids = torch.repeat_interleave(torch.arange(lengths.numel(), device=values.device), lengths)
    rows = table[values]
    out = torch.zeros(lengths.numel(), table.shape[1], dtype=table.dtype, device=table.device)
    out.index_add_(0, bag_ids, rows)
    return out

table = torch.randn(10, 4)
values = torch.tensor([1, 2, 7, 3])
offsets = torch.tensor([0, 2, 2, 4])  # bag 1 is empty
pooled = pooled_embeddings(table, values, offsets)
assert torch.allclose(pooled[0], table[1] + table[2])
assert torch.allclose(pooled[1], torch.zeros(4))
```

In production, `torch.nn.EmbeddingBag` (or the fused kernels in recommendation libraries) does this in one kernel and also fuses the backward pass with the sparse optimiser update, avoiding materialising `rows`. Empty bags produce zeros with sum pooling; with mean pooling you must guard the division by zero.

</details>

**Follow-ups:**

- Why not pad? *Padding to the 99th-percentile length can multiply memory and compute several times for long-tailed features.*

**Red flags:**

- A Python loop over examples.

### Staff

#### Q35.14 — Design a sharding planner
`Level: Staff` · `Type: Design` · `Time: ~25 min`

**Ask:** You own the sharding planner for a shared training platform used by 30 ranking models. Design it: inputs, cost model, search, and how you know a plan is good.

**Listen for:**

- Objective is the max per-rank cost (synchronous step), subject to memory constraints
- Cost model includes lookup bandwidth from pooling factors, communication per scheme and topology, cache effects
- Uses profiled statistics, not just table sizes
- Search: heuristics or bin-packing with refinement; calibration against measured step times
- Re-planning triggers and observability

<details markdown="1">
<summary>Model answer</summary>

**Inputs.** Per table: rows, dim, precision, optimiser; per feature: average and p99 pooling factor, access skew (fitted Zipf exponent or empirical hit-rate curve), whether it is used in sequence models; per cluster: world size, HBM per device, host memory, intra-node and inter-node bandwidth, NVLink domain size; per job: batch size, dense model memory and activation memory.

**Candidate generation.** For each table enumerate feasible options: DP (if tiny), TW on each rank, CW with chunk sizes that are multiples of a kernel-friendly width, TWRW within a node, RW across all ranks, each optionally with a cache ratio (fraction of rows in HBM).

**Cost model per option, per rank.**

- Memory: $N_r d\, b_w$ for owned rows plus optimiser state plus cache metadata; host memory for uncached rows.
- Lookup time: $\frac{B \cdot L \cdot d \cdot b_w}{BW_{\text{HBM,eff}}}$ for hits plus miss bytes over host bandwidth, using the hit-rate curve at the chosen cache ratio.
- Communication: input and output all-to-all bytes attributable to this table, split by intra- and inter-node, divided by the respective achieved bandwidths. RW adds the partial-sum reduction; CW multiplies ID traffic by the number of chunks.
- Backward: roughly 1.5-2x the forward lookup cost for fused updates.

**Objective.** Minimise $\max_r \text{cost}_r$ subject to memory on every rank, because the slowest rank sets the step time. A secondary objective minimises total network bytes (shared fabric with other jobs).

**Search.** Exhaustive search is impossible (hundreds of tables, dozens of options, hundreds of ranks). Practical: sort tables by cost descending, choose for each the option with the lowest marginal increase in the max-rank cost (greedy, longest-processing-time style), then improve with local search (swap tables between ranks, change one table's scheme) and accept improvements. Learned or profiled cost models can replace the analytic one (as in RecShard and DreamShard-style work); RL-based planners are research territory with modest wins.

**Calibration.** The analytic model is wrong in absolute terms; what matters is ranking plans correctly. Run micro-benchmarks per kernel and per collective size on each hardware generation and fit correction factors. After launch, compare predicted and measured per-rank time; large residuals flag model drift.

**Operations.** Re-plan when pooling factors or table sizes change by more than a threshold, when the model changes, or when moving hardware. Persist plans with the checkpoint (restore needs them) and support resharding. Expose a dry-run tool for modellers: "adding this 500M-row feature costs 3 more GPUs or 8% throughput". That tool changes behaviour more than any optimisation inside the planner.

</details>

**Follow-ups:**

- Pooling factors have a heavy tail per batch. Plan on the mean or the p99? (The step waits for the slowest rank in each step, so per-batch variance matters; plan on a high percentile or spread heavy features.)
- How do you test a new cost model safely? (Shadow-plan existing jobs, compare predicted against measured, A/B on throughput.)

**Red flags:**

- Optimises total cost rather than the maximum per rank.
- Uses only table sizes.

#### Q35.15 — Pipelining and staleness
`Level: Staff` · `Type: Concept` · `Time: ~15 min`

**Ask:** We want to overlap the embedding lookup of the next batch with the dense computation of the current one. What correctness issue appears, how big is it, and how would you decide whether to go further to semi-synchronous training?

**Listen for:**

- Read-after-write hazard on rows shared by consecutive batches
- Quantifies the overlap fraction using access skew
- Options: tolerate, detect and patch, or delay
- Semi-sync: dense sync, embeddings async with bounded staleness; Persia-style argument
- Experimental design to prove no quality loss

<details markdown="1">
<summary>Model answer</summary>

If batch $t+1$'s lookup runs before batch $t$'s sparse update has been applied, any row used by both batches is read one update stale. For tail rows the overlap is negligible. For head rows (popular items, common categorical values like country) it is near-certain: the top items appear in every batch. So the hazard concentrates on exactly the rows with the most gradient signal per step, where one step of staleness is a tiny relative change because their accumulators are large and their per-step updates small.

Options:

1. **Tolerate one-step staleness**: simplest; in practice usually invisible in normalised entropy for CTR models.
2. **Detect and patch**: compute the intersection of row sets of batches $t$ and $t+1$ (cheap with sorted unique IDs), and re-read only those rows after update $t$. Costs an extra small lookup.
3. **Delay**: prefetch only the cache misses for $t+1$ and run the actual lookup after update $t$. This keeps host-to-device latency hidden while preserving exact semantics, and is the common default in cache-backed pipelines.

**Semi-synchronous training** goes further: dense parameters synchronise every step, while embedding updates are applied asynchronously with bounded staleness $\tau$. Rationale (argued in Persia): each embedding row is touched by a tiny fraction of examples, so staleness in row $i$ affects only those examples; dense parameters are touched by every example, so their staleness hurts every gradient. The win is decoupling: the embedding path can lag without blocking the dense critical path, which matters when embeddings sit in a CPU parameter server or across a slower network.

**Deciding.** Train synchronous and pipelined variants from the same checkpoint on the same data for several days of data, compare normalised entropy and calibration on held-out data, sliced by item popularity, plus throughput. Measure the staleness distribution actually achieved. Accept if the quality delta is within run-to-run noise (measure that noise with two seeds of the baseline), which for many CTR models is around 0.02-0.05% relative normalised entropy.

</details>

**Follow-ups:**

- What staleness bound would you set, and how would you enforce it? (A few steps; block the producer when the embedding update queue exceeds $\tau$.)
- Why did the industry largely leave fully asynchronous dense training? (Stale dense gradients degrade convergence with many workers; GPU collectives made synchrony cheap.)

**Red flags:**

- Claims overlap has no correctness implication.
- Cannot propose an experiment that separates staleness effects from noise.

#### Q35.16 — Checkpointing a 6 TB model
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Design checkpointing for a 6 TB ranker on 256 GPUs that trains continuously. Interruptions happen about every 8 hours. I also want to be able to restore onto 192 GPUs if capacity is short.

**Listen for:**

- Sharded, asynchronous snapshot; host memory budget for the snapshot
- Incremental (touched rows only) with periodic full; quantised checkpoint option
- Interval from Young/Daly with numbers
- Logical layout with metadata for resharding; plan saved with checkpoint
- Data-loader and stream offsets saved atomically

<details markdown="1">
<summary>Model answer</summary>

**Mechanics.** Each rank owns about 23 GB of table shards. A snapshot copies those shards (plus optimiser state and dense parameters on rank 0 or sharded) from HBM to pinned host memory: at about 20 GB/s per GPU over PCIe, roughly 1.2 s, during which training pauses (or uses copy-on-write by pausing only updates to rows not yet copied). Upload to the distributed store then proceeds in the background. 6 TB at an aggregate 30 GB/s takes about 200 s; fine as long as it finishes before the next checkpoint.

**Incremental.** Track a dirty bitmap per row. With Zipf access, over 30 minutes perhaps 5-20% of rows are touched; incremental checkpoints write only those, at 0.3-1.2 TB. Every N increments write a full checkpoint (or compact increments in the background) so that restore does not replay a long chain. Optionally quantise rows to INT8 with per-row scale in the checkpoint; Check-N-Run reported large bandwidth and storage savings with negligible quality loss, but restore then perturbs weights slightly, so validate.

**Interval.** If the effective stall is $C \approx 10$ s (snapshot plus coordination) and $M = 8$ h, $T^\star = \sqrt{2 C M} = \sqrt{2 \times 10 \times 28{,}800} \approx 760$ s, about 13 minutes; expected waste about $\sqrt{2C/M} \approx 2.6\%$ of time, plus restart cost (job rescheduling, loading the checkpoint, warming caches; often 10-20 minutes and the dominant term). The lesson: once snapshot cost is small, restart time, not checkpoint cost, dominates, so invest in fast restore.

**Resharding.** Store tables in a logical layout: each file covers (table, row range, column range) with a manifest. On restore to 192 GPUs, the planner produces a new plan and each rank reads the byte ranges it now owns; no rank needs to load the whole table. Save the original plan and data-pipeline state with the checkpoint.

**Consistency.** The checkpoint must atomically record model state and data position: reader offsets for batch data, or Kafka offsets for streaming. Otherwise a restore replays or skips examples. Write the manifest last, after all shards are durable, so an incomplete checkpoint is never visible.

**Retention and serving.** Keep the last few checkpoints plus daily ones; the serving export is a separate, pruned and quantised artefact derived from a checkpoint.

</details>

**Follow-ups:**

- How do you restore an increment chain efficiently? (Read the full base, then apply increments in order per shard in parallel; or compact continuously.)
- What if the optimiser state is lost but weights are intact? (Restarting Adagrad accumulators at zero causes large steps on head rows; restore it or warm up the learning rate.)

**Red flags:**

- Saves rank-indexed blobs with no way to reshard.
- Forgets data offsets.

#### Q35.17 — Streaming label join for online training
`Level: Staff` · `Type: Design` · `Time: ~25 min`

**Ask:** Design the pipeline that turns serving logs and user actions into training examples for an ads CTR model that must be no more than 15 minutes stale. Cover the join, the label window, state size, exactly-once and what happens on failures.

**Listen for:**

- Keyed join on impression id; feature logging at serve time
- Window choice as freshness versus label completeness, with numbers
- State size estimate and TTL
- Exactly-once mechanism or at-least-once plus idempotent dedup; offsets committed with the model checkpoint
- Handling late labels and replay

<details markdown="1">
<summary>Model answer</summary>

**Sources.** The serving system logs one record per impression: impression id, request id, timestamp, model version, and the full feature vector used at serving (so training sees exactly what serving saw). User actions (clicks) arrive on a separate stream keyed by impression id. Both go to a partitioned log (Kafka-style), partitioned by impression id so the join is local.

**Join.** A stream processor (Flink-style) keeps each impression in keyed state, waiting for a click. On click arrival, emit a positive immediately. When the window closes without a click, emit a negative. Window length: if 95% of clicks arrive within 5 minutes and 99% within 15, a 5-minute window gives 5-minute label latency and mislabels about 5% of positives as negatives (biasing CTR down by about 5% relative). Two standard remedies: emit a correction positive later and let the loss handle duplicates (fake-negative calibration, as in the delayed-feedback literature covered in [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)), or choose a longer window and accept staleness. For a 15-minute budget, a 5-10 minute window plus corrections is typical.

**State size.** 500k impressions/s times a 10-minute window is 300M pending impressions. If the feature vector is stored in state at 2 KB each, that is 600 GB of state; storing only the impression id and a pointer to the logged features (joined later) reduces it to tens of GB. Use RocksDB-backed state with TTL slightly over the window.

**Exactly-once.** Duplicated examples inflate CTR; dropped clicks deflate it. Options:

- **End-to-end exactly-once**: Flink checkpoints of operator state and source offsets, transactional producer to the output topic (two-phase commit), and the trainer reads committed messages only. The trainer must commit its consumed offsets together with its model checkpoint, so that after restore it resumes exactly where its parameters were saved.
- **At-least-once plus dedup**: simpler and robust. Each example carries (impression id, label type, version); the trainer or a dedup stage drops repeats seen within a bounded horizon (a Bloom filter or keyed state). Most production systems end up here.

**Failures.** If the join job restarts, it resumes from its checkpoint and replays from saved offsets. If the trainer falls behind, the topic retains data (retention sized to several hours); if it falls further, switch to catch-up mode or skip forward with an alert, because training on very stale data for an ads model may be worse than skipping. If serving logs are delayed relative to clicks (clicks arrive first), buffer clicks keyed by impression id for a short time too.

**Validation.** Continuously compare the streaming join's label rate to a batch recomputation over the same hour; a gap of more than a fraction of a percent indicates loss or duplication.

</details>

**Follow-ups:**

- Conversions arrive up to 7 days later. Same pipeline? (No: separate long-window joins, delayed-feedback modelling, and periodic batch recomputation.)
- What if two model versions serve in an A/B test? (Log model version; train per arm or share data with care about feedback loops.)

**Red flags:**

- Joins labels to features looked up at training time from the online store.
- Ignores duplicates and losses.

#### Q35.18 — Point-in-time joins and the backfill bill
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** A modeller wants to add 20 new user aggregate features and train on 180 days of history. The labels table has 50 billion rows. How do you build the training set with point-in-time correctness, and what does it cost?

**Listen for:**

- As-of join semantics including propagation delay
- Distributed sort-merge with co-partitioning by entity key
- Cost estimate in shuffled bytes
- Alternatives: daily snapshots plus deltas, log-and-wait, sampling
- Validation for leakage

<details markdown="1">
<summary>Model answer</summary>

**Semantics.** For each label row (user $u$, event time $t$) we want each feature's value as served at $t$: the latest feature row with timestamp at most $t - \delta$, where $\delta$ is the feature pipeline's real propagation delay to the online store. Ignoring $\delta$ leaks a few minutes of future into training: small for slow aggregates, large for "clicks in the last 5 minutes".

**Execution.** First, the features themselves must exist historically: if the 20 aggregates are new, compute their time series by replaying raw events over 180 days plus lookback (a 30-day window feature needs 210 days of raw events). Then the as-of join: partition labels and features by user id into the same buckets, sort by timestamp within each bucket, merge-scan. If both tables are already bucketed and sorted on write, no shuffle is needed; otherwise the shuffle dominates.

**Cost.** 50B label rows at about 40 bytes of key and timestamp each is 2 TB to shuffle; the feature history might be 5-20 TB depending on update frequency; writing the joined output (50B rows times 20 features at 4 bytes) is 4 TB. On a large batch cluster that is a few thousand to tens of thousands of core-hours: hours of wall time and a real line item, before the 210-day raw-event replay, which is often the larger term.

**Cheaper alternatives.**

- **Daily snapshot plus intraday delta**: join on (user, day) to the start-of-day snapshot, then apply events from the day up to $t$. Good for slowly changing features.
- **Sample**: train the evaluation model on 30 days or on a 10% sample to decide whether the features are worth the full backfill.
- **Log and wait**: add the features to serving logs and train after accumulating enough days. No backfill, no PIT risk, but weeks of delay.

**Validation.** Train with and without a deliberate one-hour future shift; if the shifted version is much better, the feature is leakage-sensitive and the $\delta$ must be exact. Compare offline feature distributions to logged serving values for recent days to catch skew.

</details>

**Follow-ups:**

- How do you make this self-service without letting teams burn the batch cluster? (Cost estimates before launch, quotas, shared backfills for features used by several models.)

**Red flags:**

- Joins the latest feature value to all historical labels.
- No notion of propagation delay.

#### Q35.19 — Failures and stragglers at 1,000 GPUs
`Level: Staff` · `Type: Math` · `Time: ~15 min`

**Ask:** We are scaling a synchronous recsys job from 128 to 1,024 GPUs. Estimate how often it will be interrupted, how much time is lost, and what you would build so it stays productive. Also: we see step time spikes every few minutes. Diagnose.

**Listen for:**

- MTBF scales inversely with component count; numbers
- Lost time decomposition: checkpoint, rollback, restart
- Elastic restart, hot spares, fast detection
- Straggler probability with W ranks; sources: hardware, data skew, planner imbalance, cache thrash
- Per-rank telemetry to localise

<details markdown="1">
<summary>Model answer</summary>

**Interruptions.** If a GPU-plus-host-share has an MTBF around 3 years, 1,024 of them give a job MTBF of roughly $3 \times 365 / 1024 \approx 1.1$ days; adding network, NIC, storage and software faults, plan for one to two interruptions per day. At 128 GPUs it was about one per week. Public reports from large GPU training runs are consistent with this order of magnitude.

**Lost time.** Per interruption: half a checkpoint interval of recomputation on average, plus detection time (a hung collective can sit for the full NCCL timeout), plus rescheduling and restore (often 10-30 minutes for multi-TB models), plus cache warm-up. With 2 interruptions per day and 30 minutes each, about 4% of capacity. With an hour-long timeout and a slow restore, easily 10-15%.

**What to build.** Watchdogs that convert hangs into failures in minutes; automatic node health checks and exclusion; hot spare nodes so restart does not wait for repair; fast, parallel, resharding restore (so the job can restart on 1,016 GPUs if needed); asynchronous checkpoints at the Young/Daly interval; an SLO on "productive training time fraction" tracked per job.

**Step-time spikes.** In a synchronous job the step is gated by the slowest rank. If each rank independently has a slow step with probability $q$, the job does with probability $1-(1-q)^{W}$; at $q=10^{-3}$, that is 12% at $W=128$ and 64% at $W=1024$. So problems invisible at small scale become dominant. Diagnose with per-rank step-phase timings:

- **Same rank every time**: hardware (thermal throttling, degraded NVLink or NIC, ECC retries) or planner imbalance. Swap the node or re-plan.
- **Random ranks, periodic**: background processes (log shipping, checkpoint upload competing for PCIe or NIC), garbage collection in the data loader, a noisy neighbour on a shared storage system.
- **Correlated with data**: batches with very long sequences or large pooling factors (a bot user with 10,000 history items). Cap lengths at the source.
- **Cache thrash**: a burst of new IDs causes misses on one shard.

</details>

**Follow-ups:**

- Would you rather run 1,024 GPUs synchronously or 8 jobs of 128 with periodic averaging? (Discuss quality, communication, and failure blast radius; for recsys with model-parallel embeddings, averaging is awkward.)
- What is a good productive-time SLO? (Above 90-95% for large jobs; track it as seriously as throughput.)

**Red flags:**

- Treats failures as rare events not worth engineering for.
- Cannot explain why stragglers get worse with scale.

#### Q35.20 — Making distributed recsys training reproducible
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** Two runs of the same recommendation model with the same configuration differ by 0.15% in normalised entropy, which is larger than many of the improvements your team ships. How do you make training reproducible enough to trust comparisons?

**Listen for:**

- Sources of nondeterminism: data order, sharding, atomic adds in embedding backward, asynchronous pipelining, hardware differences.
- The distinction between bitwise determinism and statistical reproducibility.
- Multiple seeds and confidence intervals as the practical answer.
- Deterministic modes for debugging and their cost.

<details markdown="1">
<summary>Model answer</summary>

**Sources.** Data order (shuffling, streaming readers that interleave files differently), floating-point non-associativity in all-reduce and in atomic adds used by embedding backward kernels, pipelined or semi-synchronous training where updates arrive in different orders, random initialisation, and dropout. Restarts after failures change the order further.

**Two goals.** Bitwise determinism is useful for debugging but costly: deterministic kernels are slower, and asynchronous pipelining must be disabled. Statistical reproducibility is what decisions need: knowing the seed-to-seed spread so that comparisons account for it.

**Practice.**

1. Measure the noise floor: train the baseline with five seeds and report the standard deviation of the metric. If it is 0.08% and the observed spread is 0.15%, a claimed 0.1% gain is not distinguishable from noise with one run each.
2. Require multiple seeds for launch decisions on small effects, or paired comparisons where both arms share data order and seeds.
3. Fix data order per seed (deterministic file sharding and shuffling) so that differences come from model changes.
4. Offer a deterministic debug mode (deterministic kernels, synchronous training) for bisecting regressions, accepting slower runs.
5. Track the noise floor over time; infrastructure changes that increase it are regressions.

</details>

**Follow-ups:**

- Multiple seeds are expensive at this scale. What do you do? *Use smaller proxy runs to estimate variance, and reserve multi-seed runs for decisions near the threshold.*

**Red flags:**

- Claiming 0.05% wins from single runs.

#### Q35.21 — Scheduling continuous training on a shared cluster
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** Your GPU cluster runs continuous-training jobs for production rankers, large experimental runs, and ad-hoc research. Production models must never fall more than two hours behind fresh data. Design the scheduling and capacity policy.

**Listen for:**

- Priority classes with guaranteed capacity for production freshness.
- Preemption with checkpointing for lower-priority jobs.
- Freshness SLOs as the metric, not utilisation alone.
- Capacity planning and showback to keep demand honest.

<details markdown="1">
<summary>Model answer</summary>

**Priority classes.** (1) Production continuous training with guaranteed capacity sized for peak data rates plus catch-up headroom; (2) launch-candidate experiments with reserved but borrowable capacity; (3) research and ad-hoc jobs on best-effort capacity that can be preempted.

**Preemption.** Lower-priority jobs must checkpoint frequently (every 10-30 minutes) so that preemption loses little work. The scheduler preempts class 3 first, then class 2, when production falls behind.

**Freshness SLOs.** Define the SLO as model staleness: the age of the newest data included in the serving model. Alert when it exceeds one hour, and automatically grant catch-up capacity. Track utilisation too, but optimise for the SLO first.

**Capacity planning.** Size class 1 using forecasts of data volume growth; when production jobs need catch-up capacity often, it is a signal to add capacity rather than keep preempting research.

**Showback.** Report GPU-hours by team and class; with costs visible, teams cancel low-value jobs, and the experiment queue stays honest.

</details>

**Follow-ups:**

- A production job crash-loops and consumes its guaranteed capacity. What protects the rest? *Per-job quotas, crash-loop detection and automatic fallback to the last good model.*

**Red flags:**

- First-come, first-served scheduling with production jobs in the same queue.

### Principal

#### Q35.22 — Leave the parameter server?
`Level: Principal` · `Type: Strategy` · `Time: ~30 min`

**Ask:** Our ads ranking models train on a CPU parameter-server cluster of 3,000 machines with asynchronous updates. A team proposes moving everything to GPUs with collective-based hybrid parallelism. Make the case for and against, show the cost comparison, and give me a migration plan.

**Listen for:**

- Cost per trained example on both, not per hour
- What the PS does well: elasticity, capacity, fault tolerance, heterogeneous models
- What GPUs unlock: larger dense models, sequence models, iteration speed
- Hybrid end state rather than a binary choice
- Migration with quality parity, dual running, and organisational sequencing

<details markdown="1">
<summary>Model answer</summary>

**Cost comparison (illustrative, calibrate with your own numbers).** Suppose the CPU cluster processes 2M examples/s. A CPU node might cost about 1.5 dollars per hour all-in; 3,000 nodes is 4,500 dollars per hour, so $4500 / (2\times10^6 \times 3600) \approx 6.3\times10^{-7}$ dollars per example, about 625 dollars per billion examples. An 8-GPU node at, say, 30 dollars per hour that trains 1M examples/s costs $30 / 3.6\times10^9 \approx 8.3\times10^{-9}$ dollars per example, about 8 dollars per billion. Even if real numbers are 5x less favourable, GPUs win by an order of magnitude on today's model; published industry migrations (Meta's ZionEX work, Baidu's hierarchical GPU PS, HugeCTR-based systems) report large speedups and cost reductions. The bigger win is not cost but **what the model can become**: dense towers and sequence transformers that are infeasible on CPUs.

**For the PS.** Elastic: workers come and go, failures are local, capacity grows with cheap DRAM. Handles many small heterogeneous jobs well. Asynchrony tolerates stragglers. Existing tooling, on-call knowledge, and capacity already paid for.

**Against moving everything.** Synchronous GPU jobs have a large failure blast radius, rigid world sizes, and need a high-bandwidth fabric; very large embeddings may exceed HBM and need tiering; many small models do not need GPUs.

**End state: hybrid by workload.** Large flagship rankers on GPU with model-parallel embeddings, cache tiers in host DRAM for the tail. Small models and long-tail experiments can run on CPUs or share GPUs. Where embeddings vastly exceed HBM, a GPU-side cache over a distributed host-memory parameter store is a legitimate design (it is a PS, just with GPUs as workers).

**Migration plan.**

1. **Parity first**: port one flagship model; match normalised entropy and calibration on identical data. Expect differences from synchronous versus asynchronous updates and optimiser implementation; budget time to tune learning rates.
2. **Dual run**: train both for weeks; online A/B of the GPU-trained model at parity architecture. Only then let modellers exploit the new capacity.
3. **Platform investment**: planner, checkpointing with resharding, input pipeline (the CPU cluster's preprocessing may have been implicit in the workers and now needs a separate service), reliability tooling.
4. **Capacity transition**: retire CPU capacity in tranches tied to model migrations; keep a CPU pool for small jobs.
5. **Organisation**: a platform team owns the training stack; model teams get a quota. Communicate the cost-per-example dashboard publicly to make the case.

Risks: the first GPU model underperforms due to subtle differences and the programme loses credibility; preprocessing becomes the bottleneck; network fabric procurement lags GPU procurement.

</details>

**Follow-ups:**

- How do you handle the model that only fits with 40 TB of embeddings? (Tiered PS with GPU cache, row pruning, hashing, or row-level compression; reconsider whether those rows earn their memory.)
- What is the hidden cost in the migration? (Engineering time, dual running, preprocessing service, new on-call.)

**Red flags:**

- Compares cost per hour instead of per example.
- Dogmatic: "parameter servers are obsolete".

#### Q35.23 — Trillion-parameter embeddings and the next fleet
`Level: Principal` · `Type: Strategy` · `Time: ~30 min`

**Ask:** Product leadership wants a single foundation ranking model across feed, ads and search, with about 1.5 trillion embedding parameters and a long user-sequence transformer. You must decide what hardware to buy for the next three years and how the software stack must evolve. Walk me through your reasoning.

**Listen for:**

- Capacity arithmetic that decides minimum cluster size and tiering
- Shift of bottleneck as sequence transformers add dense FLOPs
- Hardware criteria: HBM capacity and bandwidth, NVLink domain size, coherent host memory, scale-out bandwidth
- Challenges whether 1.5T parameters are valuable; compression and hashing
- Risk management: hedges, benchmarks, staged procurement

<details markdown="1">
<summary>Model answer</summary>

**Capacity.** 1.5T parameters at FP16 is 3 TB; with FP32 master weights somewhere and row-wise state, about 9 TB of total state per replica. One 8-GPU node with 80 GB parts has 640 GB HBM; at 60% usable, about 400 GB. HBM-only placement of FP16 weights needs 8 nodes; with FP32 masters in HBM, 23 nodes. Alternatively, keep FP32 masters and cold rows in host or coherent CPU memory and cache the hot 10-20% in HBM, so the job size is chosen by throughput, not capacity.

**Bottleneck shift.** Adding a sequence transformer over thousands of user events makes the dense side compute-bound: if it costs 5 GFLOP per example for forward and backward, at 1M examples/s that is 5 PFLOP/s, about 10-15 H100-class GPUs at realistic utilisation just for dense compute. The system becomes two-sided: capacity- and bandwidth-bound embeddings plus compute-bound sequence modelling. MFU becomes a real metric again for that half.

**Hardware criteria, ranked.**

1. HBM capacity and bandwidth per dollar (embedding capacity and lookup speed).
2. Size of the NVLink domain: larger domains (rack-scale NVLink) move the all-to-all onto a fabric an order of magnitude faster than scale-out. This is the single biggest architectural lever for all-to-all-heavy models.
3. Coherent CPU memory (Grace-class superchips with high-bandwidth chip-to-chip links) as a warm tier.
4. Scale-out bandwidth per GPU and a non-blocking fabric for all-to-all.
5. Software maturity (fused embedding kernels, collectives) on the platform; a non-GPU accelerator with dedicated sparse units (TPU SparseCore-style) is credible only if the software stack is first-class for your workloads.

**Challenge the premise.** Do 1.5T parameters pay for themselves? Most rows are tail IDs seen a handful of times. Show the quality curve as a function of embedding capacity (hash-size sweeps), and consider compositional or hashed embeddings, frequency-based admission and expiry (Monolith admits IDs only after they recur and expires stale ones), and mixed dimensions by frequency. Often 3-5x of the capacity buys under 0.1% normalised entropy; that money is better spent on the sequence model.

**Software evolution.** A planner aware of tiers and NVLink domains; semi-synchronous embedding updates for tiers far from HBM; incremental and resharding checkpoints; disaggregated preprocessing sized for long sequences; a single foundation model also implies multi-tenant training governance (tasks from three orgs in one job) and cost attribution.

**Procurement strategy.** Benchmark the actual model on candidate hardware, not vendor numbers. Buy in tranches (year one for the known flagship, options for years two and three), keep a fraction of capacity on a second platform as a hedge, and design the software stack so that the planner absorbs hardware differences.

</details>

**Follow-ups:**

- What evidence would make you buy fewer, larger-memory GPUs versus more smaller ones? (Capacity-bound plans with low per-GPU compute utilisation; all-to-all cost growth with world size.)
- How does serving constrain this? (Inference must hold the same embeddings, often quantised in host memory or a remote embedding service; training choices like dimension and hashing propagate to serving cost; see [Efficient inference and serving](./20_efficient_inference_and_serving.md).)

**Red flags:**

- Pure FLOPs-based sizing.
- Never questions whether the parameters are worth it.

#### Q35.24 — Training as a shared service and who pays
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Training infrastructure for ranking now costs a large fraction of the ML budget, shared by a dozen teams and one shared foundation model. Design the operating model: SLOs, capacity allocation, cost attribution, and how you prevent waste without killing experimentation.

**Listen for:**

- Attribution by reserved capacity, plus storage, preprocessing and network
- Shared-model allocation rules and their incentive effects
- Productive-time and queue-time SLOs
- Guardrails: expiry of unowned pipelines, launch reviews with exchange rate
- Separation of production retraining from exploration capacity

<details markdown="1">
<summary>Model answer</summary>

**Service definition.** Two tiers: production retraining (guaranteed capacity, freshness SLOs such as "model updated within 2 hours of data arrival", productive-time fraction above 95%) and exploration (pre-emptible, quota-based, queue-time SLO). Mixing them leads either to production misses or to experimentation starvation.

**Attribution.** Charge per GPU-hour **reserved** (idle reservations are the largest waste), plus preprocessing CPU-hours, storage for datasets and checkpoints (checkpoints of multi-TB models retained daily become petabytes), and amortised network. Publish cost per trained example per model on a dashboard; visibility alone typically cuts 10-20%.

**Shared foundation model.** Options: split by traffic share of each surface; by examples contributed; or by marginal cost (cost with and without the team's task). Marginal cost is economically right but volatile and game-able; traffic share is simple but makes the largest surface subsidise experiments of others. A reasonable compromise: base cost split by traffic share, incremental features or tasks charged at marginal cost estimated by the planner dry-run tool. Revisit annually.

**Waste controls.** Automatic expiry of training pipelines without an owner or a consumer of their outputs; launch reviews that convert metric gains into money at an agreed exchange rate and compare with incremental training and serving cost; periodic cost-down programmes (feature pruning, embedding row expiry, lower precision, smaller hash spaces) tracked as an explicit roadmap item. Mature rankers often carry 30-50% features that contribute nothing measurable.

**Protecting experimentation.** Give each team an exploration quota in GPU-hours, allow borrowing idle production capacity pre-emptibly, and make small-scale proxies (downsampled data, smaller embedding tables) first-class so most ideas are screened cheaply before full-scale runs.

**Governance.** A capacity council with model owners, platform and finance meets quarterly; forecasting of capacity is tied to the product roadmap (see the forecasting chapter for methods). Post-mortems for large wasted runs, without blame, feed platform investments (for example, a run that died after 3 days because of an unvalidated data change motivates pre-flight data checks).

</details>

**Follow-ups:**

- A team argues their 0.05% NE win justifies a 30% training cost increase. How do you decide? (Exchange rate from past launches; online impact with confidence interval; amortisation across model lifetime.)
- How would you detect that attribution rules are distorting behaviour? (Teams avoiding the shared model to escape its cost, or gaming traffic-share metrics.)

**Red flags:**

- Treats cost purely as finance's problem.
- Proposes a single global queue with no production priority.

#### Q35.25 — One training platform for LLMs and recommenders?
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Your company runs a recommendation training stack (embedding-heavy, all-to-all, CPU-heavy input pipelines) and a separate LLM training stack (dense, tensor and pipeline parallel). Leadership asks whether to unify them on one platform. What do you recommend?

**Listen for:**

- Real differences in workload: memory-bound embedding lookups and all-to-all versus compute-bound dense matrix multiplications.
- Converging trends: generative recommenders and LLM-based features blur the line.
- Unify the shared layers (scheduler, storage, checkpointing, observability, evaluation) while keeping specialised parallelism libraries.
- Staged convergence with measurable benefits.

<details markdown="1">
<summary>Model answer</summary>

**Differences that matter.** Recommendation training is dominated by sparse embedding lookups, all-to-all communication and heavy input preprocessing, with low model FLOP utilisation. LLM training is dense, compute-bound, and relies on tensor, pipeline and sequence parallelism. Their ideal hardware balance (memory capacity and network versus raw compute) also differs. Forcing one parallelism library onto both would hurt each.

**Converging trends.** Generative recommenders bring transformer blocks and long sequences into recommendation; LLM-derived item and user features flow into rankers; the same teams increasingly use both. Separate stacks duplicate scheduler work, checkpointing, data access, observability and evaluation.

**Recommendation.** Unify the layers that are common: cluster scheduling and quotas, distributed checkpoint format and storage, data access and lineage, observability, experiment tracking and evaluation services. Keep specialised parallelism libraries for sparse and dense workloads, behind a common job interface, and make it easy to combine them for hybrid models (a sparse embedding module feeding a transformer).

**Staging.** Start with the scheduler and checkpointing, where duplication is most expensive; then shared evaluation; then the hybrid-model path. Measure success by reduced duplicated engineering effort, higher fleet utilisation across both workloads, and time to train the first hybrid model.

</details>

**Follow-ups:**

- How does this affect hardware purchasing? *Buy for the combined demand curve, with some pools optimised for memory and network and others for dense compute.*

**Red flags:**

- "Just use the LLM stack for everything."

#### Q35.26 — Cloud or on-premises for recommendation training?
`Level: Principal` · `Type: Strategy` · `Time: ~12 min`

**Ask:** Your recommendation training fleet is 2,000 GPUs on-premises, running at about 70% utilisation with bursts for retraining. A proposal suggests moving to a cloud provider. How do you evaluate it?

**Listen for:**

- Total cost of ownership, including utilisation, depreciation, power, staff and data egress.
- Workload shape: steady continuous training suits owned capacity; bursts suit cloud.
- Network and data-locality requirements of embedding-heavy training.
- A hybrid answer and the risks (capacity availability, lock-in).

<details markdown="1">
<summary>Model answer</summary>

**Cost model.** Owned GPUs are cheaper per hour when utilisation is high and steady; cloud is cheaper for bursty demand. At 70% average utilisation, owned capacity is usually competitive, especially for continuous training that runs all day. Include depreciation over three to five years, power and cooling, data-centre space, operations staff and the opportunity cost of slow procurement; include cloud egress, storage and committed-use discounts on the other side.

**Workload fit.** Embedding-heavy training needs high-bandwidth interconnects and fast access to large feature datasets. In the cloud, that means specific instance types and co-located storage; moving petabytes of training data out of an on-premises warehouse can be expensive and slow.

**Recommendation.** A hybrid: keep steady continuous training on owned capacity, and burst large retraining, hyperparameter sweeps and research to the cloud with data replicated or federated. Negotiate capacity reservations for burst periods, because high-end GPU availability is not guaranteed. Reassess at each hardware refresh, when the cost of owned capacity resets.

**Risks.** Lock-in to provider-specific services, data governance and residency constraints, and organisational capability: running hybrid infrastructure requires investment in portable tooling (containerised jobs, a common scheduler interface).

</details>

**Follow-ups:**

- What utilisation would change your answer? *If average utilisation fell well below half, owned capacity would struggle to compete without consolidating workloads.*

**Red flags:**

- Comparing list prices per GPU-hour only.

## Case study / design exercise

**Prompt.** You are the technical lead for training infrastructure of an ads ranking model. Today it trains daily on a CPU parameter-server cluster and refreshes serving once per day. The business wants (a) a 4x larger model (more ID features, longer user sequences), (b) freshness of 30 minutes or better, and (c) training cost no higher than today. Design the training system for the next 18 months.

**Numbers to hand out.**

- Traffic: 400k ad impressions per second at peak, 15 billion per day; CTR about 1.5%; conversions arrive up to 7 days later.
- Current model: 400 sparse features, 800 GB of embeddings in FP32 with row-wise Adagrad, 80M dense parameters. Target model: about 3 TB of FP32 embeddings, a 6-layer sequence transformer over the last 1,000 user events (about 1.5 GFLOP per example forward and backward), 300M dense parameters.
- Hardware available: 8-GPU nodes with 80 GB per GPU, NVLink in-node, 400 Gb/s per GPU scale-out, 2 TB host DRAM per node.
- Today's CPU cluster cost is the budget ceiling; a GPU node costs roughly 20x a CPU node per hour.

**Expected phases (30-45 minutes).**

1. Clarify: which labels need 30-minute freshness (clicks yes, conversions no); quality targets; how serving receives updates.
2. Capacity and throughput arithmetic: examples per second needed for daily retrain on 15B examples plus continuous training at 400k/s peak; embedding memory and tiering; dense FLOPs.
3. Architecture: hybrid parallel training, sharding plan, caching, all-to-all budget, input pipeline.
4. Freshness: streaming join, label windows, online training loop, parameter sync to serving.
5. Reliability and checkpointing.
6. Cost model and rollout plan.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Capacity math | Correct memory per table with optimiser state; picks FP16 plus row-wise state; computes node count | Shows capacity vs throughput trade-off, tiered memory with hit-rate reasoning, challenges whether 3 TB is worth it |
| Training step design | Hybrid parallelism, plausible sharding, overlapped all-to-all with byte counts | Topology-aware plan, identifies bottleneck shift from embeddings to sequence model, quantised comms |
| Freshness | Streaming click join with window and dedup; incremental training | Separates click and conversion paths with delayed-feedback correction; offset and checkpoint atomicity; serving delta updates |
| Reliability | Async sharded checkpoints, interval from failure rate | Resharding restore, productive-time SLO, degraded modes when the stream lags |
| Cost and rollout | Cost per example comparison | Phased migration with parity gates, budget envelope, attribution to consumers |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Throughput needed.** Streaming at peak: 400k examples/s (click labels arrive within the window, so the rate tracks impressions). Daily backfill or replay after failure: 15B examples in under 6 hours is about 700k/s. Design for 800k examples/s sustained.

**Memory.** 3 TB FP32 embeddings becomes 1.5 TB in FP16 with FP32 row-wise state (negligible). Usable HBM per node about 400 GB, so 4 nodes for full residency, or 2 nodes with half the rows in host DRAM if skew is high (measure: ads and user IDs typically give 90%+ hit rates at 50% cache). Choose 4 nodes for simplicity and headroom, giving 32 GPUs.

**Dense compute.** 1.5 GFLOP per example times 800k/s is 1.2 PFLOP/s. At 35% utilisation of a roughly 1 PFLOP/s BF16 GPU, each GPU delivers about 350 TFLOP/s, so about 4 GPUs of pure compute; 32 GPUs gives ample margin. The sequence model, not the embeddings, will be the part worth optimising for MFU (fused attention, sequence packing, truncation).

**Communication.** Local batch 4,096 per GPU (131k global), 400 features, $d$ averaging 64, FP16: pooled output about 210 MB per GPU per direction; with dedup and int32 IDs plus pipelining, total network around 400 MB per step, about 12 ms at 35 GB/s achieved. Step time target: 131k / 800k is about 160 ms per step, so communication is comfortably hidden. Place the largest tables TWRW to keep IDs on NVLink. The user-sequence feature (1,000 events) is the biggest ID payload: dedup by user within the batch and consider sending item IDs once per request.

**Input pipeline.** 800k examples/s with long sequences is heavy: a disaggregated preprocessing fleet of a few hundred CPU cores; serve-time feature logging, so the streaming path needs no point-in-time join; sequences stored as references to a user-event store and materialised in preprocessing.

**Freshness loop.** Serving logs features per impression to a partitioned log; a stream join with a 10-minute click window, emitting negatives on close and late-positive corrections; at-least-once with dedup on (impression id, label). The trainer consumes continuously; every 15 minutes it exports updated embedding rows (delta of touched rows, quantised to INT8) and dense weights to serving, which applies deltas atomically per model version. Conversions train a separate CVR head from a long-window join with delayed-feedback correction, updated hourly.

**Reliability.** Async sharded checkpoints every 15-20 minutes to host memory, uploaded in the background; incremental row checkpoints with a full one every 6 hours; logical layout for resharding; Kafka offsets in the checkpoint manifest. If the trainer is down, serving keeps the last model; if downtime exceeds 2 hours, alert, and on recovery replay at 700k/s.

**Cost.** 4 GPU nodes plus a preprocessing fleet and stream processing. At 20x CPU node cost, 4 GPU nodes equal 80 CPU nodes; the current cluster is likely hundreds to thousands of CPU nodes, so cost drops even with a 2x margin for evaluation and experimentation capacity. Present cost per billion examples before and after.

**Rollout.** Phase 1: port the current model to GPU, match quality, run daily. Phase 2: turn on streaming for clicks, A/B freshness. Phase 3: grow embeddings and add the sequence model, gated by measured quality per TB. Decommission CPU capacity in step with each phase.

</details>

## Rapid-fire round

<details markdown="1">
<summary>Answers</summary>

1. **Why are embeddings model-parallel and dense layers data-parallel?** Embeddings are too large to replicate and sparsely accessed; dense layers are small and touched by every example.
2. **How many all-to-alls per step in a basic hybrid-parallel DLRM?** Three: IDs forward, pooled vectors forward, pooled gradients backward.
3. **Row-wise Adagrad state overhead at $d=128$?** One scalar per row: under 1% of weight memory.
4. **When is data-parallel sharding of a table sensible?** Only for tiny tables, because its gradient joins the dense all-reduce.
5. **Zipf $s=1$, cache 1% of $10^9$ rows: hit rate?** About $\ln 10^7 / \ln 10^9 \approx 0.78$.
6. **Young/Daly checkpoint interval?** $\sqrt{2CM}$, with $C$ checkpoint cost and $M$ mean time between failures.
7. **Why store checkpoints in a logical layout?** To restore onto a different world size or sharding plan.
8. **Main BF16 risk for embedding training?** Small updates rounding away on large weights; fix with stochastic rounding or FP16.
9. **Why is recsys MFU low?** Embedding lookups, communication and input handling are memory or network bound with near-zero FLOPs.
10. **Probability a 1,024-rank step hits a straggler if each rank is slow with probability 0.001?** About 64%.
11. **What does fusing the optimiser into backward save?** A full read-write pass of touched rows and the gradient materialisation; roughly 2x on that phase.
12. **What must be committed atomically with an online-training checkpoint?** The stream offsets consumed.
13. **Why log features at serving time?** Removes point-in-time joins and skew for those features; costs log volume and delays new features.
14. **What is DPP?** Meta's disaggregated data preprocessing service that scales preprocessing independently of trainers.
15. **Single biggest hardware lever for all-to-all-heavy models?** Larger NVLink-class domains, which move the exchange onto a much faster fabric.

</details>

## Preparation notes for candidates

- Do the arithmetic until it is reflexive: bytes per row with optimiser state, all-to-all volume per step, hit rate under Zipf, checkpoint interval, straggler probability. Interviewers at this level care more about a correct order-of-magnitude estimate than about naming libraries.
- Read the TorchRec and FBGEMM documentation and run a small sharded model on two GPUs if you can; look at the planner's output and a profiler trace of one step.
- Practise diagnosing step-time breakdowns: input wait, exposed communication, kernel bandwidth, rank imbalance.
- Common traps: importing LLM-scale intuitions (FLOPs, tensor parallelism) wholesale; forgetting the backward all-to-all and optimiser state; ignoring the data pipeline; describing online training without label-join semantics.
- For Principal loops, prepare one story about a migration or a capacity decision with real numbers: what you measured, what you bought, what you would do differently.
- Related chapters: [CTR prediction](./11_ctr_prediction.md) for the models, [Production ML systems](./22_production_ml_systems.md) for lifecycle and skew, [Efficient inference and serving](./20_efficient_inference_and_serving.md) for the serving side of large embeddings, [ML system design cases](./23_ml_system_design_cases.md) for end-to-end practice.

## Further reading

- Naumov et al., 2019, *Deep Learning Recommendation Model for Personalization and Recommendation Systems*: the DLRM reference architecture and hybrid parallelism.
- Mudigere et al., 2022, *Software-Hardware Co-design for Fast and Scalable Training of Deep Learning Recommendation Models*: Meta's ZionEX system; sharding, pipelining, quantised communication and co-design at scale.
- Ivchenko et al., 2022, *TorchRec: a PyTorch Domain Library for Recommendation Systems*: the open-source hybrid-parallel stack and planner.
- Li et al., 2014, *Scaling Distributed Machine Learning with the Parameter Server*: the parameter-server design that preceded GPU collectives.
- Zhao et al., 2020, *Distributed Hierarchical GPU Parameter Server for Massive Scale Deep Learning Ads Systems*: HBM, DRAM and SSD tiers for very large embeddings.
- Lian et al., 2022, *Persia: An Open, Hybrid System Scaling Deep Learning-based Recommenders up to 100 Trillion Parameters*: the argument for asynchronous embeddings with synchronous dense layers.
- Liu et al., 2022, *Monolith: Real Time Recommendation System With Collisionless Embedding Table*: online training, ID admission and expiry, streaming joins.
- Wei et al., 2022, *HugeCTR: GPU-accelerated Recommender System Training and Inference*: GPU embedding caches and model-parallel embeddings in practice.
- Eisenman et al., 2022, *Check-N-Run: a Checkpointing System for Training Deep Learning Recommendation Models*: incremental and quantised checkpoints.
- Zhao et al., 2022, *Understanding Data Storage and Ingestion for Large-Scale Deep Recommendation Model Training*: DPP and why preprocessing can rival trainer power.
- Sethi et al., 2022, *RecShard: Statistical Feature-Based Memory Optimization for Industry-Scale Neural Recommendation*: planning with access statistics.
- Zha et al., 2022, *DreamShard: Generalizable Embedding Table Placement for Recommender Systems*: learned cost models for placement.
- Jouppi et al., 2023, *TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings*: SparseCores as hardware co-design for embeddings.
- Daly, 2006, *A Higher Order Estimate of the Optimum Checkpoint Interval for Restart Dumps*: the checkpoint interval derivation.
- Akidau et al., 2015, *The Dataflow Model*: windowing, watermarks and late data semantics behind streaming joins.
