# 5. Distributed training

**Class material:** [Lecture 7: Parallelism](https://cs336.stanford.edu/lectures/?trace=lecture_07) and [Lecture 8: Parallelism](https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf).

**Recording checkpoints:** [Collectives at 5:46](https://www.youtube.com/watch?v=SzpOcwdIL0Y&t=346s), [timing communication at 46:40](https://www.youtube.com/watch?v=SzpOcwdIL0Y&t=2800s), and [ZeRO and data parallelism at 11:07](https://www.youtube.com/watch?v=6-cXp-aOmdg&t=667s).

## What actually needs to move?

Imagine that one training step no longer fits on one accelerator. Splitting across devices is not a single operation: you can divide the **data**, **weights**, **layers**, or **sequence positions**. Each choice changes when a worker needs data from another worker. A good design names both the memory it saves and the communication it introduces.

Collectives are useful vocabulary for tracing one step:

| Collective | Each worker begins with | Each worker ends with |
| --- | --- | --- |
| All-reduce | A tensor of partial contributions | The same reduced result, for example their sum |
| Reduce-scatter | Partial contributions to the whole tensor | A different shard of the reduced result |
| All-gather | A different shard | The whole tensor, formed by concatenating shards |
| All-to-all | Chunks intended for multiple destinations | Its own designated chunks from all senders |

These are logical outcomes, not claims about the physical algorithm. A ring all-reduce can be implemented as reduce-scatter followed by all-gather. For a tensor of size $S$ bytes on $P$ workers, that ring sends about $2(P-1)S/P$ bytes **per worker**, ignoring protocol overhead and counting sent bytes only. Wall time also depends on message size, link bandwidth and latency.

### Walk a collective with four ranks

Rank 0 starts with partial values `[1, 2, 3, 4]`; ranks 1–3 have `[10, 20, 30, 40]`, `[100, 200, 300, 400]`, and `[1000, 2000, 3000, 4000]`. Reduce-scatter with sum leaves rank 0 holding `1111`, rank 1 `2222`, rank 2 `3333`, and rank 3 `4444`. All-gather of those shards gives every worker `[1111, 2222, 3333, 4444]`, the same result as all-reduce. If you have sharded the parameters and want to update the shards, stop after reduce-scatter; replicating the full gradient offers no benefit for that update.

Bucket size trades latency for overlap. Launching an all-reduce for each scalar incurs overhead you could amortize by grouping gradients. But making the entire model one bucket delays the first collective until the last gradient is ready. Trace an iteration on a timeline: collective events that fit wholly inside remaining backward compute may be hidden, whereas the communication tail after the last useful kernel adds directly to step time.

## Trace the common layouts

**Data parallelism.** Each worker has the same model but sees a different microbatch. After backpropagation, combine gradients so every copy takes the same update. Ordinary replicated data parallelism improves throughput, but does not reduce per-device model-state storage. When accumulating gradients, unnecessary synchronization on every microbatch adds traffic without changing the intended update.

**Fully sharded data parallelism.** Shard parameters, gradients, and optimizer state across workers. Gather parameters before a module needs them, then release the gathered view according to the policy. Reduce-scatter gradients so each rank can update its shard. Persistent storage falls; temporary unsharded modules, prefetch buffers, and activations still count against peak memory. More aggressive freeing can mean another gather for backward.

**Tensor parallelism.** Split a layer's matrices. If an MLP expansion is column-sharded, each worker computes different hidden features. After the local activation, complementary row-sharded output projections produce partial contributions to the same output, which requires a sum. This style of split can put collectives inside layers, so fast links within a node are especially useful.

**Pipeline parallelism.** Place consecutive layer groups on different devices. Send activations forward and their gradients backward; interleave microbatches to reduce idle time. With $P$ balanced stages and $M$ equal-cost microbatches, a forward-only fill-and-drain model has utilization $M/(M+P-1)$. Real training schedules additionally contend with backward work, activation buffers, and stage imbalance.

**Context and expert parallelism.** Context parallelism shards sequence positions. Exact global attention still needs information from remote keys and values; the implementation has to exchange or stream it. Expert parallelism places different experts on different workers, dispatching tokens and collecting outputs, often via all-to-all. Imbalanced routing can dictate step time even when average expert utilization looks good.

### Trace a sharded layer forward and backward

For a simple fully sharded group with four ranks, imagine two consecutive layers, each with a 400 MB low-precision parameter tensor. Every rank persistently owns 100 MB per layer. During layer A's forward, workers all-gather A to compute the local batch; they can release its gathered copy afterward. If they prefetch B before releasing A, the two full buffers can overlap. In backward, gather B if it isn't still materialized, compute local gradients for B, and reduce-scatter them; repeat for A. The optimizer only needs each rank's reduced shards.

The persistent parameter slice is 200 MB per worker for the two layers, but peak bytes do not equal 200 MB. Account for transient full buffers and reuse, optimizer state, activations, and any staging or prefetch workspace. Changing the sharding unit from one layer to two makes messages fewer and larger, but materializes more weights together. It can speed up communication and still cause an out-of-memory error.

For tensor parallelism the intermediate stays partitioned for a different reason. If you split an expansion matrix from width 2 to width 4 over two ranks, each rank produces two of the four intermediate features. A pointwise activation can act independently. For a width-2 output, both rank-local projection results have two coordinates; the final operation adds corresponding coordinates, **not** concatenates the outputs into width 4. In architectures where the next operation accepts sharded activations, a reduce-scatter can replace gathering a replicated result, but only when the downstream layout matches.

## Choose using a bottleneck

Suppose a model fits per device and the goal is higher throughput. Start with data parallelism; first check that the larger global batch still fits the optimization plan. If optimizer state or persistent weights are the problem, try sharding. If a single gathered layer or its compute is too large, tensor parallelism can split that layer itself. If long sequence activations dominate, context parallelism or checkpointing may help rather than splitting more weights.

### Put frequent communication on the fastest links

On two eight-GPU nodes, suppose each node has faster links inside the node than between nodes. Mapping tensor parallel groups inside each node keeps per-layer collectives on the faster links; putting a data-parallel group across nodes moves the less frequent synchronization to the slower link. This is a starting hypothesis, not a universal mapping. When sharded data parallelism itself gathers each layer across nodes, that traffic also becomes frequent. Validate the groups by tracing which ranks speak to each other, not just by reading a three-number parallelism configuration.

With four balanced pipeline stages and eight equal-cost forward microbatches, the idealized forward schedule takes $8+4-1=11$ slots, or about 73% utilization. With 32 microbatches it takes 35 slots, or 91%. If microbatches get smaller at fixed global batch, better overlap can come at the cost of less efficient kernels. If you increase global batch instead, the optimization recipe changes. Report both the step time and number of useful tokens per step.

**Worked check:** Four workers have token counts 100, 100, 50, and 50 and per-token losses 1, 1, 3, and 3. Averaging the rank means gives 2; the actual mean across tokens is $(100+100+150+150)/300=5/3$. All-reducing the per-rank loss numerator and token count recovers the right metric. Training gradients need normalization consistent with the chosen collective as well.

If the gradient reducer **averages** across $P$ ranks, a straightforward recipe is for each rank to differentiate its local *summed* loss multiplied by $P/D$, where $D$ is the globally reduced valid-target count for the optimizer step. Averaging those local gradients cancels $P$. If the reducer sums, omit $P$. Count the tokens across the complete accumulation window. Getting this wrong can make a learning-rate or batch-size change look beneficial for the wrong reason.

### Predict the slope, then measure the collective

In a simple ring model each of reduce-scatter and all-gather has $P-1$ sequential steps; a rank sends $S/P$ bytes per step. If each step pays fixed startup cost $\alpha$ plus transfer time at bandwidth $W$, the estimate is $2(P-1)(\alpha+S/(PW))$. This describes a hypothetical ring, not every algorithm selected by NCCL. For eight ranks, 80 GB/s effective link bandwidth and 3 microseconds per step, an 8 MB tensor takes about 217 microseconds, while a 64 KB tensor takes about 43 microseconds. The small message is predominantly latency; the larger one is much more sensitive to bandwidth. Use decimal units in this example.

Sweep message sizes below and above the expected crossover, both within one node and across two. Warm up all ranks; agree on start conditions, synchronize device work, and summarize the slowest rank per trial rather than timing only rank 0. Compare with a training trace before changing the bucket size. An isolated collective reports its cost without competing kernels; it cannot tell you how much of that cost is hidden during a real backward pass.

**Failure check:** Every rank in a collective group must call collectives in the same order with compatible shapes. If the job hangs only when one batch is short, check conditional execution across ranks first. One rank skipping a synchronization while others enter it can look like a network problem.

**Validate before profiling:** Compare one distributed update against a one-process reference using the same examples, global normalization, and initial weights. Then profile communication overlap and report whether input skew or stragglers change the end-to-end rate.
