---
title: "24 - Tensor, Sequence, and Pipeline Parallelism"
tags: [distributed, parallelism, tensor-parallel, pipeline]
---

# 24. Tensor, sequence, and pipeline parallelism

[Contents](../README.md) | [Previous](./23_fused_optimizers.md) | [Next](./27_capstones_and_mastery.md)

[Chapter 13](./13_distributed_training.md) divided 32 examples between two GPUs. This time, give both GPUs the *same* rows, but ask one to compute the first four hidden features of the classifier's first layer and the other to compute the last four. Neither GPU produces a complete hidden row by itself. The work we split is inside the layer, not across the batch. That's **tensor parallelism** (TP).

We could instead put the first layer on one GPU and the second on another, sending the intermediate values across. That's **pipeline parallelism** (PP), a split between layers. With text, we can also split work across token positions: **sequence parallelism** here splits otherwise replicated regions of the layer, while **context parallelism** splits attention work across the sequence itself. The tiny classifier doesn't need these techniques; it's a way to see the split before scaling it up.

For each approach, draw two boxes, one per **rank** (a participating process, usually with its own GPU). Label which weights and intermediate activations each rank holds, then draw arrows only when data has to cross the boundary. We'll count memory first, name what those arrows do, then use a two-rank MLP and a pipeline timeline to check the consequences for training.

Scope and evidence: APIs were checked against the PyTorch 2.15 documentation and an installed 2.15 CPU build. The four distributed scripts ran on CPU with gloo and two processes, which checks placement, gradient algebra, and debugging behavior but not GPU performance, NCCL, or overlap. The DTensor and pipelining scripts also need NumPy installed (2.15 uses it in `torch.distributed.tensor.debug` and in pipeline metadata exchange). All bandwidths, FLOP rates, and model sizes are hypothetical. DTensor, TP, and pipelining are documented as experimental or alpha, so pin your version.

## When data parallelism stops being enough

Distributed Data Parallel (**DDP**) keeps a full replica on every rank; Fully Sharded Data Parallel (**FSDP**) divides stored training state across ranks but assembles a complete unit of parameters when that unit runs. A **microbatch** is the smallest slice of the batch that goes through a forward/backward unit of work. Even if each rank stores only a fraction of the optimizer state, one assembled layer and its activations still need to fit for that microbatch. Three pressures push training beyond DDP and FSDP.

1. **One layer on one microbatch no longer fits.** FSDP must gather each unit's full parameters for compute, and it leaves activations untouched. Activations grow linearly with sequence length, or quadratically if attention scores are stored. Once one gathered unit plus one microbatch's activations exceed device memory, no FSDP degree helps.
2. **The global batch cannot keep growing.** Each data-parallel rank needs at least one sample, so the global batch is at least `d × microbatch`. Past some size, the model needs more examples to reach the same quality ([time to target quality](./13_distributed_training.md#135-sharding-solves-a-different-memory-problem)). Model parallelism adds devices without enlarging the batch.
3. **Latency and collective scaling.** Data parallelism never makes one sample faster, so latency-bound serving ([Chapter 25](./25_llm_serving_systems.md)) has to split the layers themselves. FSDP's per-rank traffic stays roughly constant in `d`, at about three parameter-sized transfers per step, while per-rank compute at a fixed global batch shrinks like `1/d`. The PyTorch TP tutorial adds that FSDP collectives become latency-dominated at very large world sizes.

### A memory ledger per strategy

Let `P` be the parameter count, at 16 bytes each: BF16 weights and gradients plus FP32 master weights and two Adam moments (`2 + 2 + 12`, the ZeRO paper's accounting). Let `A` be the activation bytes one microbatch saves for backward on an unsplit model. `d`, `t`, `p`, and `c` are the data, tensor, pipeline, and context degrees, and `m` is the number of microbatches per pipeline step. Entries count elements per device (multiply by 2, 2, and 12 bytes for the first three columns) and ignore temporaries and fragmentation ([Chapter 09](./09_memory_and_checkpointing.md)).

| Strategy | Parameters | Gradients | Optimizer state | Saved activations | Communication it adds |
| --- | --- | --- | --- | --- | --- |
| DP (DDP), degree `d` | `P` | `P` | `P` | `A` | all-reduce gradients once per step |
| FSDP (ZeRO-3 style), `d` | `P/d` plus one gathered unit | `P/d` plus one unit while reducing | `P/d` | `A` | all-gather weights in forward and backward; reduce-scatter gradients |
| TP, `t` | `≈ P/t` plus replicated norms and biases | as parameters | as parameters | between `A/t` and `A`: matmul internals split; norm, dropout, residual inputs replicated | all-reduce activations: two per transformer layer forward, two backward |
| TP + SP, `t` | as TP | as TP | as TP | `≈ A/t` | all-gather plus reduce-scatter in place of each all-reduce |
| CP, `c` | `P` (usually combined with FSDP) | `P` | `P` | `≈ A/c` | key/value exchange inside attention; DP-like gradient reduction |
| PP, `p` | `≈ P/p` (embedding and head stages uneven) | `≈ P/p` | `≈ P/p` | `A/p` per microbatch in flight: `m` for GPipe, up to `p` for 1F1B | send/recv of boundary activations and their gradients |
| TP × PP × DP | `P/(tp)` | `P/(tp)` | `P/(tp)` | per stage, `≈ A/(tp)` per microbatch in flight (with SP) | each pattern on its own mesh dimension |
| TP × PP × FSDP | `P/(dtp)` plus unit | `P/(dtp)` | `P/(dtp)` | as above | as above, plus FSDP collectives on the data dimension |

Note the PP row. Under 1F1B, the first stage holds up to `p` microbatches of `A/p` each, about `A` in total, so pipelining alone does not shrink first-stage activations. Korthikanti et al. make the same observation, which is why PP is paired with TP + SP or recomputation.

This standard-library calculator applies the persistent-state columns to a hypothetical 70-billion-parameter model on 64 devices:

<!-- book-test: stdlib -->
```python
import math

GIB = 2**30
PARAMS = 70e9  # hypothetical model size
BYTES_PER_PARAM = {"weights": 2, "grads": 2, "optimizer": 12}  # BF16 + FP32 master/Adam


def persistent_gib(dp=1, tp=1, pp=1, shard_over_dp=False):
    divisor = tp * pp * (dp if shard_over_dp else 1)
    return {k: PARAMS * b / divisor / GIB for k, b in BYTES_PER_PARAM.items()}


layouts = {
    "DP 64": dict(dp=64),
    "FSDP 64": dict(dp=64, shard_over_dp=True),
    "TP 8 x DP 8": dict(tp=8, dp=8),
    "TP 8 x PP 4 x DP 2": dict(tp=8, pp=4, dp=2),
    "TP 8 x PP 4 x FSDP 2": dict(tp=8, pp=4, dp=2, shard_over_dp=True),
}
totals = {}
for name, cfg in layouts.items():
    assert cfg.get("dp", 1) * cfg.get("tp", 1) * cfg.get("pp", 1) == 64
    parts = persistent_gib(**cfg)
    totals[name] = sum(parts.values())
    detail = ", ".join(f"{k} {v:.1f}" for k, v in parts.items())
    print(f"{name:>21}: {totals[name]:7.1f} GiB/device ({detail})")

assert math.isclose(totals["FSDP 64"], totals["TP 8 x PP 4 x FSDP 2"])
```

It prints about 1,043 GiB per device for pure DP and 16.3 GiB for both FSDP 64 and TP 8 × PP 4 × FSDP 2. The assertion is the point: **the persistent-state ledger cannot choose between layouts.** Activation memory, the links each collective uses, and batch constraints decide, and the rest of the chapter builds those arguments.

## Collectives and their cost model

A **collective** is a coordinated communication operation in which every rank of a group participates. Start with two full-size partial vectors: rank 0 has `[1, 2]`, rank 1 has `[3, 5]`. An **all-reduce** sums them and puts `[4, 7]` on both ranks. A **reduce-scatter** computes the same sum but puts only `[4]` on rank 0 and `[7]` on rank 1. **Predict:** If those shards are already the right sums, how can both ranks get `[4, 7]` back? **Check:** An **all-gather** concatenates the shards; another sum is not needed.

The table also includes direct sends and receives, which involve only a pair. Let `n` be the byte size of the full logical tensor and `p` the number of ranks in the group. (In the pipeline section `p` counts stages, one rank per stage.)

| Operation | Before, on each rank | After | Bytes each rank sends (ring) | Typical use |
| --- | --- | --- | --- | --- |
| all-reduce | a full-size partial `x_r` | `Σ x_r` on every rank | `2(p-1)n/p` | DDP gradients; TP `g` forward and `f` backward |
| reduce-scatter | a full-size partial | one `1/p` slice of the sum | `(p-1)n/p` | FSDP gradients; entering an SP region |
| all-gather | one `1/p` shard | the full tensor | `(p-1)n/p` | FSDP weights; leaving an SP region |
| all-to-all | `p` blocks of `n/p`, block `j` for rank `j` | block `i` from each rank `i` | `(p-1)n/p` with full bisection bandwidth | head-to-sequence reshuffles in Ulysses-style CP; mixture-of-experts routing |
| send/recv | `n` bytes on one rank | the same bytes on its peer | `n` from the sender | pipeline stage boundaries; ring attention |

A ring all-reduce is a reduce-scatter followed by an all-gather. Split the vector into `p` chunks. In each of `p-1` steps, every rank sends one chunk to its successor and adds the chunk it receives, after which each rank owns the complete sum of one chunk. Another `p-1` steps circulate the completed chunks: `2(p-1)` steps of `n/p` bytes. With per-step latency `α` and effective per-rank bandwidth `β`, the latency-bandwidth model gives

$$
T_{\text{all-reduce}}(n,p) \approx 2(p-1)\alpha + \frac{2(p-1)}{p}\,\frac{n}{\beta},
\qquad
T_{\text{reduce-scatter}} = T_{\text{all-gather}} \approx (p-1)\alpha + \frac{p-1}{p}\,\frac{n}{\beta}.
$$

The bandwidth term approaches `2n/β`, so per-rank traffic hardly grows with `p`; that is why rings scale. The latency term grows linearly in `p`, so small messages are latency-bound. Libraries therefore choose among ring, tree, and hierarchical algorithms by message size and topology, and DDP buckets small gradients ([Chapter 13](./13_distributed_training.md#134-communication-overlap-and-stragglers)). The same factor defines nccl-tests' "bus bandwidth": for all-reduce, the measured algorithm bandwidth times `2(p-1)/p`, which is comparable to link speed across `p`. This is a model, not a promise about the algorithm your backend selects.

### The bandwidth hierarchy

Links differ by roughly an order of magnitude. Consider a hypothetical server: accelerators inside a node share a switched fabric at about 300 GB/s of effective per-device bandwidth and 5 µs per-step latency, while traffic between nodes crosses a network at about 50 GB/s per device and 15 µs. Real systems vary with hardware generation, topology, network interface count, and contention, so measure your own cluster before trusting any ratio.

<!-- book-test: stdlib -->
```python
MIB = 2**20


def ring_all_reduce(nbytes, p, bandwidth, alpha):
    return 2 * (p - 1) * alpha + 2 * (p - 1) / p * nbytes / bandwidth


def ring_reduce_scatter(nbytes, p, bandwidth, alpha):  # nbytes = full input size
    return (p - 1) * alpha + (p - 1) / p * nbytes / bandwidth


ring_all_gather = ring_reduce_scatter  # nbytes = full output size; same traffic


def send_recv(nbytes, bandwidth, alpha):
    return alpha + nbytes / bandwidth


# Hypothetical layer: one microbatch, 4096 tokens, hidden 8192, BF16 activations.
tokens, hidden, t = 4096, 8192, 8
activation = tokens * hidden * 2
links = {"intra-node": (300e9, 5e-6), "inter-node": (50e9, 15e-6)}  # bytes/s, seconds

layer_flops = 3 * (24 * tokens * hidden**2 + 4 * tokens**2 * hidden)  # fwd + bwd
compute_ms = layer_flops / t / 400e12 * 1e3  # hypothetical sustained FLOP/s per device
print(f"activation {activation / MIB:.0f} MiB; per-layer TP compute {compute_ms:.2f} ms")

for name, (bw, alpha) in links.items():
    one = ring_all_reduce(activation, t, bw, alpha)
    split = ring_reduce_scatter(activation, t, bw, alpha) + ring_all_gather(activation, t, bw, alpha)
    assert abs(one - split) < 1e-12  # all-reduce = reduce-scatter + all-gather
    tp_ms = 4 * one * 1e3  # 2 all-reduces forward + 2 backward per layer
    pp_ms = 2 * send_recv(activation, bw, alpha) * 1e3  # activation forward, grad back
    print(f"{name:>10}: TP {tp_ms:5.2f} ms/layer, PP boundary {pp_ms:4.2f} ms/microbatch")
```

The per-layer forward FLOP count `24bsh² + 4bs²h` is from Narayanan et al. (2021), tripled for forward plus backward. With these hypothetical numbers, each TP rank computes for about 6.7 ms per layer. TP communication costs about 1.85 ms per layer inside a node and 10.2 ms across nodes, more than the compute. TP collectives also sit on the critical path: the next matmul needs the reduced activation, so there is little to overlap them with. A pipeline boundary costs about 2.7 ms per microbatch across nodes, but it occurs once per stage of many layers, and one microbatch's send can overlap the next one's compute. DP gradient reduction happens once per step and overlaps backward. Hence the placement rule that Narayanan et al. state as a takeaway: **TP inside a node, PP and DP across nodes.**

## Tensor parallelism: splitting the matrices inside a layer

### The MLP: column-parallel, then row-parallel

A transformer multilayer perceptron (**MLP**) expands the feature dimension, applies an elementwise nonlinearity (here GeLU), then projects back. It computes `Y = GeLU(XA)` and `Z = YB` with `X ∈ ℝ^{n×h}` (`n` tokens), `A ∈ ℝ^{h×f}`, and `B ∈ ℝ^{f×h}`. Think of one token going from 2 input features to 4 hidden features and back to 2 output features. **Predict:** If each rank owns two distinct hidden features, does it need the other two to apply GeLU? **Check:** No. But each final output feature can depend on all four hidden features, so the two ranks must combine their partial projections. Compare that with splitting the first projection along its summation dimension:

- **Split `A` by rows**, and `X` by columns. Then `XA = Σᵢ XᵢAᵢ`, and the partial sums must be added before GeLU, because `GeLU(a+b) ≠ GeLU(a) + GeLU(b)`. That costs a synchronization point before every nonlinearity.
- **Split `A` by columns**: `A = [A₁, …, A_t]`. Each rank computes `Yᵢ = GeLU(XAᵢ)` exactly, since GeLU is elementwise, and holds an `n × f/t` slice of the MLP's largest activation. Now split `B` by **rows**, `B = [B₁; …; B_t]`, so that

$$
Z \;=\; [Y_1,\dots,Y_t]\begin{bmatrix}B_1\\ \vdots\\ B_t\end{bmatrix} \;=\; \sum_{i=1}^{t} Y_i B_i .
$$

The whole MLP needs one all-reduce. Weights, FLOPs, and the `n × f` intermediate are divided by `t`, while `X` and `Z` stay full size on every rank. A column-parallel bias is sharded with `A`'s columns. A row-parallel bias must be added **once**, after the reduction: adding it on every rank before the all-reduce adds `t` copies. `nn.Linear` stores `weight` as `(out_features, in_features)`, the transpose of `A`, so the column split slices `weight` along dimension 0 and the row split along dimension 1. `ColwiseParallel` and `RowwiseParallel` use the mathematical names.

### Deriving the conjugate collectives

Megatron-LM names two boundary operators. `f` sits where the replicated input enters the parallel region, and `g` sits where the partial outputs leave it:

```mermaid
flowchart LR
    X["X (replicated)"] --> F["f: identity fwd, all-reduce bwd"]
    F --> R0["rank 0: Y1 = GeLU(X A1)"]
    F --> R1["rank 1: Y2 = GeLU(X A2)"]
    R0 --> P0["Y1 B1 (partial)"]
    R1 --> P1["Y2 B2 (partial)"]
    P0 --> G["g: all-reduce fwd, identity bwd"]
    P1 --> G
    G --> Z["Z + b (replicated)"]
```

In forward, every rank already holds `X`, so `f` is the identity, and `g` sums the partials with an all-reduce. The backward follows from the chain rule under one convention: **every rank computes the same loss from the replicated `Z`, and that loss is one objective.** So `G = ∂L/∂Z` is replicated.

- Through `g`: `Z = Σᵢ Zᵢ` gives `∂L/∂Zᵢ = G`, which each rank already has. The backward of `g` is the **identity**.
- Through `f`: `X` feeds every rank's branch, so its total derivative is the sum of the branch contributions, and each rank can compute only its own:

$$
\frac{\partial L}{\partial X} \;=\; \sum_{i=1}^{t}\Big(G B_i^{\top} \odot \operatorname{GeLU}'(XA_i)\Big) A_i^{\top}.
$$

The backward of `f` is an **all-reduce**. So `f` and `g` form a conjugate pair, (identity, all-reduce) and (all-reduce, identity). A transformer layer has two such pairs, for attention and the MLP, which gives the two forward and two backward all-reduces counted earlier. Weight gradients such as `∂L/∂Bᵢ = Yᵢᵀ G` are purely local: TP ranks hold different parameters, so only DP replicas of the same shard average.

The convention matters in code. A general-purpose differentiable all-reduce treats each rank's loss as a separate term of a summed objective, so its backward all-reduces again. In TP, the `t` ranks hold `t` copies of the **same** loss, so that backward scales every upstream gradient by `t`. `torch.distributed.nn.functional.all_reduce` (deprecated in 2.15) has this backward, and in a 2.15 check so did the private functional-collective `all_reduce` its deprecation warning recommends. The example below reproduces both behaviors with explicit autograd functions.

### Attention heads

Multi-head attention is already `a` independent heads. Shard the Q, K, and V projections column-wise **by head**: rank `i` owns the columns for its `a/t` heads and runs attention for them with no communication, since each softmax stays within one head. The output projection is row-parallel and ends with `g`'s all-reduce: the same `f`/`g` pair. Stored attention probabilities shrink by `t`. Constraints: `a` (and the key/value head count) must be divisible by `t`; code that reshapes **local** tensors must use the local head count `a/t`; and with grouped-query attention and fewer key/value heads than `t`, ranks must replicate the key/value heads their query heads use.

### Vocabulary-parallel embedding and cross-entropy

The embedding table `E ∈ ℝ^{V×h}` is often the largest single matrix. Split its rows by vocabulary range, so rank `i` owns token IDs `𝒱ᵢ`. Each rank looks up IDs in its range, writes zeros for the rest, and all-reduces; exactly one rank contributes each row. This is `g` again.

The output projection is column-parallel along the vocabulary, so rank `i` holds `n × V/t` logits. Gathering them would move `n·V` values, with `V` around 10⁵. Instead, compute the loss from three all-reduces of `n`-element vectors:

$$
\ell \;=\; M + \log \sum_{i=1}^{t}\sum_{j\in\mathcal V_i} e^{z_j - M} \;-\; z_y,
\qquad M = \max_i \max_{j\in\mathcal V_i} z_j .
$$

A MAX all-reduce combines local maxima, a SUM all-reduce the shifted exponential sums, and a second SUM supplies `z_y` (zero from every rank but its owner). The backward is local: `softmax_j − 1[j=y]` on each rank's slice. PyTorch's `loss_parallel()` context manager implements this for DTensor logits sharded on the class dimension; in 2.15, `reduction="mean"` is supported only on a one-dimensional mesh. `V` is rarely divisible by `t`, so implementations pad the vocabulary, and padded logits must stay out of the log-sum-exp.

## A manual two-rank tensor-parallel MLP

**Standalone example**, CPU only. Save it as `tp_mlp_manual.py` and run `torchrun --standalone --nproc-per-node 2 tp_mlp_manual.py`. Every rank builds the same FP64 reference MLP from a fixed seed, takes its column slice of the first layer and row slice of the second, runs the sharded forward with autograd-correct `f`/`g`, and checks the output and every gradient against the reference. It then repeats the forward with an all-reduce that also all-reduces in backward and confirms the gradients come out `world` times too large.

```python
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class CopyToTensorParallel(torch.autograd.Function):
    """Megatron's f: identity in forward, all-reduce(sum) in backward."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


class ReduceFromTensorParallel(torch.autograd.Function):
    """Megatron's g: all-reduce(sum) in forward, identity in backward."""

    @staticmethod
    def forward(ctx, partial, group):
        total = partial.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(total, group=group)
        return total

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class AllReduceBothWays(torch.autograd.Function):
    """All-reduce in forward and backward: right only for a sum of distinct per-rank losses."""

    @staticmethod
    def forward(ctx, partial, group):
        ctx.group = group
        total = partial.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(total, group=group)
        return total

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


def tensor_parallel_mlp(x, w1, b1, w2, b2, group, reduce=ReduceFromTensorParallel.apply):
    x = CopyToTensorParallel.apply(x, group)
    hidden = F.gelu(F.linear(x, w1, b1))
    return reduce(F.linear(hidden, w2), group) + b2


def shard_parameters(fc1, fc2, rank, world):
    ffn = fc1.out_features
    if ffn % world:
        raise ValueError(f"ffn={ffn} is not divisible by world size {world}")
    cols = slice(rank * ffn // world, (rank + 1) * ffn // world)
    leaves = (
        fc1.weight[cols],     # column-parallel: own output features
        fc1.bias[cols],
        fc2.weight[:, cols],  # row-parallel: own input features
        fc2.bias,             # replicated; added once, after the reduction
    )
    return cols, [t.detach().clone().requires_grad_() for t in leaves]


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD
    torch.manual_seed(0)
    reference = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8)).double()
    x = torch.randn(4, 8, dtype=torch.float64)
    target = torch.randn(4, 8, dtype=torch.float64)

    x_ref = x.clone().requires_grad_()
    out_ref = reference(x_ref)
    F.mse_loss(out_ref, target).backward()

    fc1, fc2 = reference[0], reference[2]
    cols, (w1, b1, w2, b2) = shard_parameters(fc1, fc2, rank, world)
    x_tp = x.clone().requires_grad_()
    out = tensor_parallel_mlp(x_tp, w1, b1, w2, b2, group)
    F.mse_loss(out, target).backward()

    torch.testing.assert_close(out, out_ref)
    torch.testing.assert_close(x_tp.grad, x_ref.grad)
    torch.testing.assert_close(w1.grad, fc1.weight.grad[cols])
    torch.testing.assert_close(b1.grad, fc1.bias.grad[cols])
    torch.testing.assert_close(w2.grad, fc2.weight.grad[:, cols])
    torch.testing.assert_close(b2.grad, fc2.bias.grad)

    # An all-reduce whose backward also all-reduces differentiates the sum of
    # every rank's (identical) loss, so each weight gradient is world times too big.
    _, (w1_bad, b1_bad, w2_bad, b2_bad) = shard_parameters(fc1, fc2, rank, world)
    out_bad = tensor_parallel_mlp(
        x.clone(), w1_bad, b1_bad, w2_bad, b2_bad, group, reduce=AllReduceBothWays.apply
    )
    F.mse_loss(out_bad, target).backward()
    torch.testing.assert_close(out_bad, out_ref.detach())
    torch.testing.assert_close(w1_bad.grad, world * w1.grad)

    if rank == 0:
        print(f"tensor-parallel MLP matches the reference on {world} ranks")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

Three details carry the lesson. `x_tp.grad` matches only because `f`'s backward sums the partial input gradients. `b2` is added after `g`, so its gradient needs no communication. And the broken variant produces the **correct forward output** with wrong gradients, which a forward-only test would miss. The script uses blocking gloo collectives and shows nothing about overlap, fused kernels, or NCCL.

## PyTorch-native tensor parallelism: DeviceMesh and DTensor

Hand-written `f`/`g` pairs work for one MLP but become error-prone across a model. PyTorch builds TP on two abstractions.

- **`DeviceMesh`**: an n-dimensional array of ranks with named dimensions. `init_device_mesh(device_type, mesh_shape, mesh_dim_names=...)` creates one process group per dimension (and the default group if none exists). `mesh["tp"]` slices a one-dimensional sub-mesh, and `mesh.get_group("tp")` returns its group. The script initializes gloo explicitly so the CPU example does not depend on accelerator detection.
- **`DTensor`**: a `torch.Tensor` subclass holding a local tensor, a mesh, and one **placement** per mesh dimension. `Shard(dim)` follows `torch.chunk` semantics (uneven sharding is documented as experimental), `Replicate()` means every rank holds the full tensor, and `Partial(reduce_op)` means every rank holds a full-size partial pending reduction. `redistribute` turns placement changes into collectives: Shard→Replicate is an all-gather, Partial→Replicate an all-reduce, Partial→Shard a reduce-scatter, and Replicate→Shard a local slice. `distribute_tensor` shards a logical tensor using rank 0's data by default (`src_data_rank=0`), `DTensor.from_local` wraps activations, and `full_tensor()` materializes the logical value.

`parallelize_module(module, mesh_1d, plan)` swaps parameters for DTensors and installs layout conversions; it accepts only a one-dimensional mesh. By default, `ColwiseParallel` takes a replicated input and returns a local output sharded on the last dimension, and `RowwiseParallel` takes last-dimension-sharded input and returns a replicated output. `SequenceParallel` keeps parameters replicated and shards `nn.LayerNorm`, `nn.Dropout`, or a Python RMSNorm along `sequence_dim=1`. `PrepareModuleInput`/`PrepareModuleOutput` change layouts without sharding parameters.

**Standalone example**, CPU only. Save it as `dtensor_tp_sp.py` and run `torchrun --standalone --nproc-per-node 2 dtensor_tp_sp.py`. It checks the placement algebra, then applies a TP plan and a TP + SP plan to a pre-norm residual block and compares outputs and gradients with an FP64 reference. `CommDebugMode` counts the collectives DTensor issues.

```python
import copy

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)


class Block(nn.Module):
    def __init__(self, hidden=8, ffn=16):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, ffn)
        self.fc2 = nn.Linear(ffn, hidden)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


def counts(mode):
    return {str(op).split(".")[-1]: n for op, n in mode.get_comm_counts().items() if n}


def check_grads(reference, parallel):
    for (name, ref), par in zip(reference.named_parameters(), parallel.parameters()):
        grad = par.grad.full_tensor() if isinstance(par.grad, DTensor) else par.grad
        torch.testing.assert_close(grad, ref.grad, msg=name)


def main():
    dist.init_process_group("gloo")
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",))
    rank = mesh.get_local_rank("tp")

    # Placements: the same logical tensor, three physical layouts.
    full = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    rows = distribute_tensor(full, mesh, [Shard(0)])
    assert rows.to_local().shape == (2, 3)
    torch.testing.assert_close(rows.redistribute(mesh, [Replicate()]).to_local(), full)
    partial = DTensor.from_local(torch.full((2, 3), rank + 1.0), mesh, [Partial()])
    assert partial.redistribute(mesh, [Replicate()]).to_local().eq(3.0).all()
    assert partial.redistribute(mesh, [Shard(0)]).to_local().shape == (1, 3)
    uneven = distribute_tensor(torch.zeros(5, 3), mesh, [Shard(0)])
    assert uneven.to_local().shape[0] == (3 if rank == 0 else 2)

    torch.manual_seed(0)
    reference = Block().double()
    x = torch.randn(2, 6, 8, dtype=torch.float64)  # (batch, sequence, hidden)
    x_ref = x.clone().requires_grad_()
    out_ref = reference(x_ref)
    out_ref.square().mean().backward()

    # Tensor parallel MLP: norm and residual stay replicated.
    tp = parallelize_module(
        copy.deepcopy(reference), mesh,
        {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()},
    )
    tp.zero_grad(set_to_none=True)
    x_tp = x.clone().requires_grad_()
    with CommDebugMode() as fwd:
        out = tp(x_tp)
    with CommDebugMode() as bwd:
        out.square().mean().backward()
    torch.testing.assert_close(out, out_ref)
    torch.testing.assert_close(x_tp.grad, x_ref.grad)
    check_grads(reference, tp)
    tp_counts = counts(fwd), counts(bwd)

    # Sequence parallel: norm and residual see only this rank's sequence shard.
    sp = parallelize_module(
        copy.deepcopy(reference), mesh,
        {
            "norm": SequenceParallel(),
            "fc1": ColwiseParallel(input_layouts=Shard(1)),
            "fc2": RowwiseParallel(output_layouts=Shard(1)),
        },
    )
    sp.zero_grad(set_to_none=True)
    x_sp = x.chunk(2, dim=1)[rank].clone().requires_grad_()
    with CommDebugMode() as fwd:
        out_local = sp(x_sp)
    with CommDebugMode() as bwd:
        # Each rank owns a sequence shard; dividing by the global element count
        # makes the sum over ranks equal to the reference mean.
        (out_local.square().sum() / out_ref.numel()).backward()
    torch.testing.assert_close(out_local, out_ref.chunk(2, dim=1)[rank])
    torch.testing.assert_close(x_sp.grad, x_ref.grad.chunk(2, dim=1)[rank])
    check_grads(reference, sp)
    sp_counts = counts(fwd), counts(bwd)

    if rank == 0:
        print("placements, TP, and TP+SP match the reference")
        print("TP    forward/backward collectives:", *tp_counts)
        print("TP+SP forward/backward collectives:", *sp_counts)
        print("norm.weight grad placement:", sp.norm.weight.grad.placements)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

On the validation run, the TP plan issued exactly one `all_reduce` in forward and one in backward: `g` and `f`, the latter because the block input requires a gradient. The TP + SP plan replaced each with an `all_gather_into_tensor` and a `reduce_scatter_tensor`. The SP-region LayerNorm's weight gradient arrived as `Partial(sum)`, because each rank saw only its own tokens; `full_tensor()` performed the pending reduction. A separate two-step SGD check confirmed that the replicated norm weights stayed identical on both ranks and matched the reference. Keep such a check in your own loop, because silently diverging replicas are a classic TP bug. The examples contain no dropout because DTensor's random-number support excludes CPU (see the correctness section).

A full transformer layer uses the same vocabulary. **Integration fragment**, adapted from the PyTorch TP tutorial. It assumes a Llama-style block with modules `attention_norm`, `attention.{wq,wk,wv,wo}`, `ffn_norm`, and `feed_forward.{w1,w2,w3}`, and an attention forward whose second argument (for example rotary frequencies) is replicated. `use_local_output=False` keeps the Q/K/V projections as DTensors with the **global** shape, so attention code should reshape with `view(batch, seq, -1, head_dim)`; local outputs would carry `n_heads // tp_size` heads:

```python
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    RowwiseParallel,
    SequenceParallel,
)

layer_plan = {
    "attention_norm": SequenceParallel(),
    "attention": PrepareModuleInput(
        input_layouts=(Shard(1), Replicate()),
        desired_input_layouts=(Replicate(), Replicate()),
    ),
    "attention.wq": ColwiseParallel(use_local_output=False),
    "attention.wk": ColwiseParallel(use_local_output=False),
    "attention.wv": ColwiseParallel(use_local_output=False),
    "attention.wo": RowwiseParallel(output_layouts=Shard(1)),
    "ffn_norm": SequenceParallel(),
    "feed_forward": PrepareModuleInput(
        input_layouts=(Shard(1),), desired_input_layouts=(Replicate(),)
    ),
    "feed_forward.w1": ColwiseParallel(),
    "feed_forward.w2": RowwiseParallel(output_layouts=Shard(1)),
    "feed_forward.w3": ColwiseParallel(),
}
```

Apply it per block with `parallelize_module(block, tp_mesh, layer_plan)`. A two-process CPU check of this exact plan on a small block matched the reference output and every gradient. It used explicit matmul-softmax attention: in 2.15, DTensor has no sharding rule for the CPU flash-attention kernel that `scaled_dot_product_attention` selects on CPU. The 2.15 source does register rules for the GPU flash, memory-efficient, and cuDNN kernels, which this check did not exercise.

## Sequence and context parallelism

### Sharding the replicated regions

Plain TP leaves LayerNorm, dropout, and the residual add **replicated**: every TP rank stores the full `s × b × h` norm inputs and dropout masks and repeats the same work. These operations act on each token independently, so they can be sharded along the sequence instead. Korthikanti et al. (2022) call this *sequence parallelism*; Li et al. (2021) use the same name for a ring-based attention scheme, so check which one a source means.

The entry operator (Megatron's `f`, called `g` in the SP paper) now needs the full sequence, so it becomes an **all-gather** along the sequence. The exit operator (Megatron's `g`, called `ḡ`) sums partials only for this rank's sequence slice, so it becomes a **reduce-scatter**. The backwards are conjugate as before: an all-gather's backward is a reduce-scatter, and vice versa. Because a ring all-reduce costs exactly one reduce-scatter plus one all-gather, **SP adds no communication volume**; it reorders the same bytes so that the regions between collectives work on `1/t` of the tokens. The DTensor run above showed exactly this replacement.

### Activation memory

Korthikanti et al. count the bytes one transformer layer saves for backward with 16-bit activations and 1-byte dropout masks, for sequence `s`, microbatch `b`, hidden `h`, and `a` heads:

$$
M_{\text{none}} = sbh\left(34 + \frac{5as}{h}\right),\quad
M_{\text{TP}} = sbh\left(10 + \frac{24}{t} + \frac{5as}{ht}\right),\quad
M_{\text{TP+SP}} = sbh\left(\frac{34}{t} + \frac{5as}{ht}\right).
$$

The constant 10 is the replicated part: two norm inputs, the inputs of the QKV and first MLP projections, and two dropout masks. SP divides it by `t`. The `5as/h` term is the per-head `s × s` data: softmax output, its dropout mask, and the dropped-out probabilities. Fused attention kernels that never materialize that matrix ([Chapter 12](./12_inference_attention_and_quantization.md#124-sdpa-preserve-the-mathematics-and-mask-semantics)) remove the term. The paper reaches the same accounting by selectively recomputing that part of attention.

<!-- book-test: stdlib -->
```python
GIB = 2**30


def layer_activation_bytes(s, b, h, a, t=1, sequence_parallel=False, save_scores=True):
    """Korthikanti et al. (2022): 16-bit activations, 1-byte dropout masks."""
    scores = 5 * a * s / h if save_scores else 0.0  # softmax out, dropout mask and out
    if sequence_parallel:
        return s * b * h * (34 / t + scores / t)
    return s * b * h * (10 + 24 / t + scores / t)


shape = dict(s=4096, b=1, h=8192, a=64)
for label, kw in [
    ("no TP", dict(t=1)),
    ("TP 8", dict(t=8)),
    ("TP 8 + SP", dict(t=8, sequence_parallel=True)),
]:
    full = layer_activation_bytes(**shape, **kw) / GIB
    fused = layer_activation_bytes(**shape, **kw, save_scores=False) / GIB
    print(f"{label:>10}: {full:6.3f} GiB/layer with saved scores, {fused:6.3f} without")

assert layer_activation_bytes(**shape, t=1) == layer_activation_bytes(**shape, t=1, sequence_parallel=True)
```

For this hypothetical shape without stored scores, a layer saves about 1.06 GiB unsplit, 0.41 GiB under TP 8, and 0.13 GiB under TP 8 + SP. Multiplied by tens of layers and the microbatches a pipeline keeps in flight, that difference decides whether recomputation ([Chapter 09](./09_memory_and_checkpointing.md#95-checkpointing-changes-what-backward-must-reconstruct)) is needed at all.

### Context parallelism and ring attention

SP shards only the token-wise regions; attention still sees the full sequence on every TP rank. **Context parallelism** shards the sequence across a separate group of `c` ranks in *every* layer, attention included. Each rank keeps its query block but needs all keys and values. **Ring attention** (Liu, Zaharia, and Abbeel, 2023) passes key/value blocks around a ring with send/recv: while one block is in transit, each rank computes blockwise attention against the block it holds and merges partial results with FlashAttention's online-softmax rescaling ([Chapter 17](./17_triton_fusion_and_normalization.md#online-softmax-and-attention-a-route-beyond-whole-row-tiles)). Per-rank activations fall to about `1/c`, and communication hides behind compute when a block's attention takes longer than its transfer. Under a causal mask, contiguous chunks give the rank holding the last chunk far more work than the first, so load-balanced implementations give each rank a pair of chunks from opposite ends. DeepSpeed-Ulysses instead uses two **all-to-alls** to switch between sequence and head sharding around attention, so its degree is bounded by the head count.

PyTorch 2.15 has an experimental `torch.distributed.tensor.experimental.context_parallel(mesh, buffers=..., buffer_seq_dims=...)` context manager that patches `scaled_dot_product_attention` and shards the listed buffers in place along their sequence dimensions. This chapter treats CP conceptually and did not run that API.

## Pipeline parallelism

### Stages, microbatches, and the bubble

Split `L` layers into `p` contiguous **stages**, one per rank, and the batch into `m` **microbatches** that flow forward through the stages and backward in reverse. With one microbatch, only one stage is ever busy. With uniform per-stage times `t_f` and `t_b` and free communication, **GPipe** runs all `m` forwards, then all `m` backwards; a step takes `(m + p - 1)(t_f + t_b)` against ideal busy time `m(t_f + t_b)`. The idle fraction, the **bubble**, is

$$
\text{bubble} \;=\; \frac{p-1}{m+p-1}
\qquad\Big(\text{equivalently } \tfrac{p-1}{m} \text{ relative to ideal compute time}\Big).
$$

A small bubble needs `m ≫ p`, and under GPipe every stage stores activations for all `m` microbatches before its first backward; GPipe itself pairs the schedule with recomputation, keeping only stage-boundary activations.

For two stages and two microbatches `A` and `B`, the forward timeline is:

| Forward slot | 1 | 2 | 3 |
| --- | --- | --- | --- |
| Stage 0 | A | B | idle |
| Stage 1 | idle | A | B |

**Predict:** How much of the available stage time is idle? **Check:** Two of the six cells, or one third. The backward pass mirrors the fill and drain, so the same fraction appears in the idealized GPipe formula. Adding microbatches fills more cells but also means more forward activations must wait for backward.

**1F1B**, from PipeDream and used synchronously as PipeDream-Flush, gives stage `r` (from 0) `p - r - 1` warm-up forwards, then alternates one forward with one backward, then drains. The bubble is **the same** as GPipe's, but stage `r` never holds more than `p - r` microbatches, so `m` can grow to shrink the bubble without growing memory.

**Interleaved 1F1B** (Narayanan et al., 2021) gives each rank `v` non-contiguous model chunks (virtual stages); with 16 layers on 4 ranks and `v = 2`, rank 0 holds layers 0–1 and 8–9 instead of 0–3. Each chunk's work is `1/v` as long, so fill and drain shrink by `v`:

$$
\text{bubble}_{\text{interleaved}} \;=\; \frac{(p-1)/v}{m + (p-1)/v} \;=\; \frac{p-1}{vm + p - 1}.
$$

The price is `v` times as many point-to-point messages and, in the classic ordering, more warm-up activations on early ranks. The original requires `m` divisible by `p`; PyTorch's `ScheduleInterleaved1F1B` relaxes this to `m % max(1, m // p) == 0`. Zero-bubble schedules (Qi et al., 2023) split backward into input-gradient and weight-gradient parts and move weight-gradient work into the bubble; PyTorch ships `ScheduleInterleavedZeroBubble` and `ScheduleZBVZeroBubble`.

### A schedule simulator

This standard-library simulator replays each rank's ordered actions under data dependencies: a forward needs the previous stage's forward, and a backward needs its own forward and the next stage's backward. Time is in hypothetical units with `t_b = 2 t_f` and free communication. It reports step time, bubble, and the peak stage-equivalents of activations in flight per rank, and it asserts the closed-form bubbles above.

<!-- book-test: stdlib -->
```python
from fractions import Fraction


def gpipe(rank, p, m, v):
    return [("F", i, 0) for i in range(m)] + [("B", i, 0) for i in range(m)]


def one_f_one_b(rank, p, m, v):
    warmup = min(p - rank - 1, m)
    order = [("F", i, 0) for i in range(warmup)]
    for i in range(m - warmup):
        order += [("F", warmup + i, 0), ("B", i, 0)]
    return order + [("B", i, 0) for i in range(m - warmup, m)]


def interleaved_1f1b(rank, p, m, v):
    if m % p:
        raise ValueError("this classic ordering needs m divisible by p")

    def action(k, kind):
        chunk = (k // p) % v
        return (kind, (k // (p * v)) * p + k % p, v - 1 - chunk if kind == "B" else chunk)

    total = m * v
    warmup = min((p - rank - 1) * 2 + (v - 1) * p, total)
    order = [action(k, "F") for k in range(warmup)]
    for i in range(total - warmup):
        order += [action(warmup + i, "F"), action(i, "B")]
    return order + [action(k, "B") for k in range(total - warmup, total)]


def simulate(schedule, p, m, v=1, t_f=1, t_b=2):
    """Dependency-driven replay; returns makespan, bubble fraction, peak activations, events."""
    t_f, t_b = Fraction(t_f, v), Fraction(t_b, v)  # a chunk holds 1/v of a stage's layers
    orders = [schedule(r, p, m, v) for r in range(p)]
    finish, cursor, free = {}, [0] * p, [Fraction(0)] * p
    live, peak, events = [Fraction(0)] * p, [Fraction(0)] * p, []
    while any(cursor[r] < len(orders[r]) for r in range(p)):
        progressed = False
        for r in range(p):
            if cursor[r] == len(orders[r]):
                continue
            kind, mb, chunk = orders[r][cursor[r]]
            stage = chunk * p + r  # global (virtual) stage index
            if kind == "F":
                deps = [("F", mb, stage - 1)] if stage > 0 else []
            else:
                deps = [("F", mb, stage)]
                deps += [("B", mb, stage + 1)] if stage < p * v - 1 else []
            if not all(d in finish for d in deps):
                continue
            start = max([free[r]] + [finish[d] for d in deps])
            free[r] = finish[(kind, mb, stage)] = start + (t_f if kind == "F" else t_b)
            live[r] += Fraction(1, v) if kind == "F" else -Fraction(1, v)
            peak[r] = max(peak[r], live[r])
            events.append((r, start, free[r], kind, mb))
            cursor[r] += 1
            progressed = True
        if not progressed:
            raise RuntimeError("deadlock: every rank waits on a dependency")
    makespan = max(free)
    return makespan, 1 - m * (t_f + t_b) * v / makespan, peak, events


def render(events, p, makespan):
    rows = [["."] * int(makespan) for _ in range(p)]
    for r, start, end, kind, mb in events:
        for col in range(int(start), int(end)):
            rows[r][col] = str(mb) if kind == "F" else "abcdefghij"[mb]
    return "\n".join(f"rank {r}: {''.join(row)}" for r, row in enumerate(rows))


p, m = 4, 8
for name, schedule in [("GPipe", gpipe), ("1F1B", one_f_one_b)]:
    span, bubble, peak, events = simulate(schedule, p, m)
    assert span == (m + p - 1) * 3 and bubble == Fraction(p - 1, m + p - 1)
    print(f"{name}: makespan {span}, bubble {float(bubble):.3f}, peak {[int(x) for x in peak]}")
    print(render(events, p, span))

for p, m, v in [(4, 8, 1), (4, 8, 2), (8, 32, 1), (8, 32, 2), (8, 32, 4)]:
    schedule = one_f_one_b if v == 1 else interleaved_1f1b
    span, bubble, peak, _ = simulate(schedule, p, m, v)
    assert bubble == Fraction(p - 1, v * m + p - 1)
    print(f"p={p} m={m} v={v}: bubble {float(bubble):.3f}, rank-0 peak {float(peak[0]):.2f} stages")
```

The timelines show the memory difference at an identical bubble (digits are forward microbatches, letters their two-unit backwards, dots idle time):

```text
GPipe: makespan 33, bubble 0.273, peak [8, 8, 8, 8]
rank 0: 01234567.........aabbccddeeffgghh
rank 1: .01234567......aabbccddeeffgghh..
rank 2: ..01234567...aabbccddeeffgghh....
rank 3: ...01234567aabbccddeeffgghh......
1F1B: makespan 33, bubble 0.273, peak [4, 3, 2, 1]
rank 0: 0123......aa4bb5cc6dd7ee.ff.gg.hh
rank 1: .012....aa3bb4cc5dd6ee7ff.gg.hh..
rank 2: ..01..aa2bb3cc4dd5ee6ff7gg.hh....
rank 3: ...0aa1bb2cc3dd4ee5ff6gg7hh......
```

The second loop reports bubbles of 0.179, 0.099, and 0.052 for `p = 8`, `m = 32`, `v = 1, 2, 4`, while the rank-0 activation peak goes from 8 stage-equivalents to 11.5 and 9.75 under this classic interleaved ordering. Real schedules add communication latency, unequal stage times (embedding and loss stages are rarely average), and optimizer time, so treat these as lower bounds on idle time.

### `torch.distributed.pipelining`

A **stage**, `PipelineStage(submodule, stage_index, num_stages, device, group=None)`, wraps one stage's `nn.Module`, owns communication buffers, and infers input/output metadata from the first microbatch unless you pass example `input_args`/`output_args`; shapes must stay static between steps. A **schedule** (`ScheduleGPipe(stage, n_microbatches, loss_fn=...)`, `Schedule1F1B`, or `ScheduleInterleaved1F1B(stages, ...)`) drives microbatch splitting, send/recv, and backward. The first stage calls `schedule.step(x)` with the whole batch; the last calls `schedule.step(target=y, losses=[])`. Schedules accept `scale_grads` (default `True`, present since PyTorch 2.7), which divides gradients by `n_microbatches` to match a per-microbatch mean loss; use `False` with summed losses. Stage modules can be built by hand from a model written for splitting, as here, or by the `pipeline(module, mb_args, split_spec={"layers.4": SplitPoint.BEGINNING})` frontend, which traces with `torch.export` and returns a `Pipe` whose `build_stage(...)` creates stages. That frontend needs a model that exports as a full graph; a small CPU check split a four-layer model into two `GraphModule` stages this way.

**Standalone example**, CPU only. Save it as `pipeline_schedules.py` and run `torchrun --standalone --nproc-per-node 2 pipeline_schedules.py`. It runs GPipe and 1F1B with one two-layer stage per rank, then interleaved 1F1B with two one-layer virtual stages per rank (rank 0 owns layers 0 and 2), comparing every stage's gradients with a single-process FP64 reference.

```python
import copy

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.pipelining import (
    PipelineStage,
    Schedule1F1B,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
)


def build_layers():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Sequential(nn.Linear(8, 16), nn.Tanh()),
        nn.Sequential(nn.Linear(16, 16), nn.Tanh()),
        nn.Sequential(nn.Linear(16, 16), nn.Tanh()),
        nn.Linear(16, 4),
    ).double()


def loss_fn(output, target):
    return F.mse_loss(output, target)  # mean over one microbatch


def run(schedule_cls, placement, x, target, n_microbatches=4):
    """placement maps this rank's stage indices to the layer indices they own."""
    rank, world = dist.get_rank(), dist.get_world_size()
    reference = build_layers()
    num_stages = world * len(placement)
    modules = {s: copy.deepcopy(reference[ids[0] : ids[-1] + 1]) for s, ids in placement.items()}
    stages = [
        PipelineStage(m, stage_index=s, num_stages=num_stages, device=torch.device("cpu"))
        for s, m in modules.items()
    ]
    schedule = schedule_cls(
        stages if len(stages) > 1 else stages[0],
        n_microbatches,
        loss_fn=loss_fn,
        scale_grads=True,  # divide by n_microbatches: matches a per-microbatch mean loss
    )
    losses = []
    if rank == 0:
        schedule.step(x)  # the first stage receives the whole batch and splits it
    else:
        schedule.step(target=target, losses=losses)  # the last stage owns the loss

    # Equal-size microbatches + scale_grads=True reproduce the full-batch mean loss.
    loss_fn(reference(x), target).backward()
    for s, ids in placement.items():
        expected = reference[ids[0] : ids[-1] + 1]
        for ref, got in zip(expected.parameters(), modules[s].parameters()):
            torch.testing.assert_close(got.grad, ref.grad)
    return losses


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 2:
        raise RuntimeError("launch with --nproc-per-node 2")
    torch.manual_seed(1)
    x = torch.randn(8, 8, dtype=torch.float64)
    target = torch.randn(8, 4, dtype=torch.float64)

    contiguous = {rank: [2 * rank, 2 * rank + 1]}         # one stage per rank
    looped = {rank: [rank], rank + world: [rank + world]}  # two virtual stages per rank
    for schedule_cls, placement in [
        (ScheduleGPipe, contiguous),
        (Schedule1F1B, contiguous),
        (ScheduleInterleaved1F1B, looped),
    ]:
        losses = run(schedule_cls, placement, x, target)
        if rank == world - 1:
            print(f"{schedule_cls.__name__}: grads match; {len(losses)} microbatch losses")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

The comparison relies on equal-size microbatches (so the mean of per-microbatch means is the full-batch mean) and on `scale_grads=True` supplying the `1/m`. With a short final microbatch or padded token-level losses, the normalization argument from [Chapter 13](./13_distributed_training.md#131-what-ddp-averages) applies again. PyTorch before 2.7 rejects `scale_grads`, and its schedules sum microbatch gradients, so this comparison would be off by a factor of `m`. `TORCH_LOGS=+pp` enables pipelining debug logs.

## Composing 2D and 3D parallelism

Large runs put one strategy on each dimension of a `DeviceMesh`. `init_device_mesh(..., (pp, dp, tp), mesh_dim_names=("pp", "dp", "tp"))` lays ranks out row-major, so the **last** dimension holds consecutive global ranks: TP group `k` is ranks `k·tp … k·tp + tp - 1`. With `torchrun` on homogeneous nodes, node `j` holds ranks `j·D … j·D + D - 1`, where `D` is the number of devices per node. Putting `"tp"` last keeps every TP group inside one node **only if the groups align with node boundaries**, that is, `D % tp == 0`. `tp ≤ D` is not enough: with `D = 8` and `tp = 6`, the second TP group is ranks 6–11 and spans two nodes. Do not rely on the arithmetic alone, because launchers, schedulers, and elastic restarts can change the rank mapping. Validate the topology the job actually received, as the fragment below does. DP/FSDP traffic (once per step, overlappable) and PP traffic (point-to-point, overlappable across microbatches) can then cross nodes.

This standard-library check lists the TP groups under the row-major, contiguous-node mapping and confirms that they stay inside nodes exactly when `D % tp == 0`:

<!-- book-test: stdlib -->
```python
def tp_groups_cross_nodes(world, tp, devices_per_node):
    groups = [range(start, start + tp) for start in range(0, world, tp)]
    return [list(g) for g in groups if len({rank // devices_per_node for rank in g}) > 1]


for tp in (2, 4, 6, 8):
    world = 3 * 8 * tp  # several 8-device nodes; divisible by tp
    crossing = tp_groups_cross_nodes(world, tp, devices_per_node=8)
    assert bool(crossing) == (8 % tp != 0)
    print(f"tp={tp}: {'aligned' if not crossing else f'first crossing group {crossing[0]}'}")
```

**Integration fragment**, following the PyTorch TP tutorial and TorchTitan's ordering. It assumes a `torchrun` launch (which sets `LOCAL_WORLD_SIZE`), that `init_process_group` has run with one rank per accelerator and the current device set, that `build_stage_model(stage_index)` returns this stage's layers named as in `layer_plan`, and that stage output shapes are static. The function first checks that every TP group sits on one host, then applies TP on the `tp` sub-mesh **before** FSDP on the `dp` sub-mesh, then wraps the stage for the `pp` group:

```python
import os
import socket

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.pipelining import PipelineStage
from torch.distributed.tensor.parallel import parallelize_module


def check_tp_within_node(mesh, tp):
    devices_per_node = int(os.environ["LOCAL_WORLD_SIZE"])  # set by torchrun
    if devices_per_node % tp:
        raise ValueError(f"tp={tp} must divide devices per node ({devices_per_node})")
    hosts = [None] * tp
    dist.all_gather_object(hosts, socket.gethostname(), group=mesh.get_group("tp"))
    if len(set(hosts)) != 1:  # the rank mapping did not match the assumption
        raise RuntimeError(f"TP group spans hosts {sorted(set(hosts))}")


def build_3d_stage(build_stage_model, layer_plan, pp, dp, tp, device):
    mesh = init_device_mesh(device.type, (pp, dp, tp), mesh_dim_names=("pp", "dp", "tp"))
    check_tp_within_node(mesh, tp)
    stage_index = mesh.get_local_rank("pp")
    model = build_stage_model(stage_index)
    for block in model.layers.values():
        parallelize_module(block, mesh["tp"], layer_plan)
        fully_shard(block, mesh=mesh["dp"])
    fully_shard(model, mesh=mesh["dp"])
    stage = PipelineStage(model, stage_index, pp, device, group=mesh.get_group("pp"))
    return mesh, model, stage
```

This function, including the topology check, also ran one `Schedule1F1B` step on eight CPU gloo processes on one host (`pp = dp = tp = 2`). A single host cannot exercise the cross-host failure, so the hostname check passed trivially. The `tp` groups were `{0,1}, {2,3}, …`, the `dp` groups `{0,2}, {1,3}, …`, and the `pp` groups `{0,4}, {1,5}, …`, confirming the row-major layout; the run checked composition and layout, not numerical equivalence or speed. `parallelize_module` makes TP ranks agree on initial weights by scattering from rank 0 (`src_data_rank=0`), but do not assume every wrapper broadcasts: seed model construction identically on all ranks, or load a checkpoint.

The batch arithmetic constrains everything. TP and PP ranks process the **same** samples, so only the data dimension multiplies the batch:

$$
B_{\text{global}} = d \cdot b \cdot m \;(\times\text{ gradient-accumulation steps}),\qquad N_{\text{devices}} = d\cdot t\cdot p .
$$

Hypothetically, take `B = 1024` sequences, `b = 1`, and `t = p = 8` on 512 devices: `d = 8`, `m = 128`, and the 1F1B bubble is `7/135 ≈ 5%`. At 2,048 devices and the same global batch, `d = 32` forces `m = 32`, and the bubble rises to `7/39 ≈ 18%`. Interleaving (`v = 2` gives about 10%), raising `t` or `p` instead of `d`, or accepting a larger global batch (an optimization decision, not a systems one) can recover it. Smaller microbatches also make matmuls skinnier and less efficient ([Chapter 02](./02_hardware_and_cost_models.md#arithmetic-intensity-and-the-roofline)), and layer counts must divide evenly into `p·v` chunks, or the slowest stage sets the pace.

**Distributed checkpointing.** `torch.save` on rank 0 would capture only rank 0's DTensor shards or force a full gather. `torch.distributed.checkpoint` (DCP) has every rank write its own shards in parallel (at least one file per rank), loads in place into allocated state, and **reshards at load time**, so a checkpoint saved under one mesh loads under another. **Integration fragment**, assuming every rank calls it with a parallelized `model`/`optimizer` and a shared `path`:

```python
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict


def save_checkpoint(model, optimizer, path):
    model_sd, optim_sd = get_state_dict(model, optimizer)
    dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=path)


def load_checkpoint(model, optimizer, path):
    model_sd, optim_sd = get_state_dict(model, optimizer)
    state = {"model": model_sd, "optim": optim_sd}
    dcp.load(state, checkpoint_id=path)  # fills the existing shards in place
    set_state_dict(
        model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"]
    )
```

A two-process CPU check saved a TP model with its AdamW state, restored it exactly into a freshly initialized TP model, and loaded the same checkpoint into an unparallelized model (the resharding case). DCP documents no backward compatibility of saved state dicts across PyTorch versions, so keep a conversion path for long-lived artifacts.

## Correctness and debugging

**Compare against a single-device reference.** Use fixed seeds, FP64 on CPU where possible, and weights built once and then sliced, as the scripts do. Compare outputs, input gradients, and every parameter shard's gradient, then a few optimizer steps. A forward-only match proves nothing about gradients: the broken `f`/`g` variant passed it. With reduced precision, compare against FP32 with a tolerance justified by reduction order ([Appendix B](../appendices/b_correctness_and_benchmark_recipes.md)).

**Random streams must follow placement.** Dropout on a **replicated** activation, such as the residual stream after `g` in plain TP, must draw the **same** mask on every TP rank, or replicas silently diverge. Dropout on a **sharded** activation (an attention-head shard, an SP sequence shard) must draw **different** masks, or the shards are correlated. Megatron-LM keeps separate generator states for the two cases. DTensor's random operators use offset-based Philox streams to get both right, provided all ranks start from the same generator state; its documentation also asks for distinct seeds per pipeline stage and states that this infrastructure does not support CPU, which is why the CPU scripts contain no dropout. Test with dropout disabled first, then check the masks themselves.

**Hangs come from mismatched collective sequences.** Every rank in a group must issue the same collectives in the same order with compatible shapes. Common causes:

- a collective inside a rank-dependent branch, such as logging a reduced metric only on rank 0;
- data-dependent early exits, such as skipping a step on a NaN that only one rank observed;
- different microbatch counts per rank, or pipeline shapes that change between steps;
- two ranks that both issue a blocking `send` before their `recv`. Use `irecv`/`isend`, or `batch_isend_irecv`, for exchanges.

Set an explicit `timeout=` in `init_process_group` so that a hang becomes an error. `TORCH_DISTRIBUTED_DEBUG=DETAIL` wraps every process group with checks that compare collective type and tensor shapes across ranks before dispatch, turning a mismatch into a descriptive error (add `TORCH_CPP_LOG_LEVEL=INFO` for the C++ logs). The checks add synchronization, so use them for debugging, not production.

**Standalone example, deliberately buggy.** Save it as `collective_mismatch.py` and run `TORCH_DISTRIBUTED_DEBUG=DETAIL torchrun --standalone --nproc-per-node 2 collective_mismatch.py`:

```python
import datetime
import re

import torch
import torch.distributed as dist


def main():
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=60))
    if dist.get_debug_level() != dist.DebugLevel.DETAIL:
        raise SystemExit("set TORCH_DISTRIBUTED_DEBUG=DETAIL; without it this bug may hang or abort")
    rank = dist.get_rank()
    value = torch.ones(4)
    try:
        if rank == 0:  # BUG: the ranks issue different collectives at the same point
            dist.all_reduce(value)
        else:
            dist.broadcast(value, src=0)
    except RuntimeError as err:
        ops = re.findall(r"OpType=(\w+)", str(err))
        print(f"rank {rank}: mismatch detected, this rank vs peer: {ops}")
    else:
        raise AssertionError("the mismatch was not detected")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

In the validation run, each rank raised a `RuntimeError` naming both fingerprints (rank 0 reported `['ALLREDUCE', 'BROADCAST']`, rank 1 the reverse). In a separate check without `DETAIL`, a shape-mismatched `all_reduce` made both gloo workers abort with `SIGABRT`; the PyTorch documentation says the NCCL equivalent would likely hang. On GPUs, `NCCL_DEBUG=INFO` prints NCCL initialization and failure information and `NCCL_DEBUG_SUBSYS=COLL` logs collective calls; neither could be exercised here. For DTensor, `CommDebugMode` counts collectives, and `TORCH_LOGS=+dtensor` (or `+pp`) enables debug logs.

**Uneven shards are a correctness question first.** `Shard` follows `torch.chunk`: 5 rows over 2 ranks become 3 and 2, as the DTensor script asserts, and shards can be empty. Hand-written `all_gather_into_tensor` and `reduce_scatter_tensor` expect equal pieces, so uneven data must be padded and the padding excluded from reductions and losses. Reject head counts, widths, vocabulary sizes, and layer counts that do not divide by `t`, `p`, or `p·v` at configuration time, as `shard_parameters` does, rather than meeting them as a shape error deep inside a reshape.

## The engineering contract

Before running a TP, SP, or PP layout at scale, write down and check:

1. **Placements:** each parameter's and boundary activation's placement per mesh dimension, and every collective, forward and backward.
2. **Loss normalization:** the summed objective across DP ranks, microbatches, sequence shards, and padding, applied exactly once (`scale_grads` or manual).
3. **Topology:** TP groups aligned to node boundaries (`devices_per_node % tp == 0` under the assumed mapping, verified at startup); predicted per-dimension communication compared with measured traces.
4. **Batch arithmetic:** `B = d·b·m`, the resulting bubble, and microbatch matmul efficiency.
5. **Reference tests:** outputs and gradients against a single-device model, replica consistency after optimizer steps, and checkpoint load under a different mesh.
6. **Failure handling:** timeouts, a `TORCH_DISTRIBUTED_DEBUG=DETAIL` reproduction path, and no rank-conditional collectives.

## Exercises

1. Using the ring model, a TP group of `t = 8` all-reduces a 64 MiB activation over a hypothetical 300 GB/s fabric with 5 µs of per-step latency. Estimate the time. How much of it is latency? What changes for an 8 KiB message?
2. A pipeline has `p = 8` stages. (a) What is the 1F1B bubble for `m = 32`? (b) What minimum `m` keeps the bubble at or below 5%? (c) What does interleaving with `v = 2` give at `m = 32`, and what does it cost?
3. In a row-parallel linear layer, a colleague adds the bias on every TP rank before the all-reduce, and another replaces `g` with a differentiable all-reduce whose backward also all-reduces. Describe the observable symptoms of each bug, and which test catches each.
4. Derive the backward of SP's entry (all-gather along the sequence) and exit (reduce-scatter along the sequence) operators, and show that TP + SP moves the same number of bytes per layer as plain TP in the ring model.
5. You have 4 nodes × 8 accelerators and want TP 8, PP 2, and DP 2. Give the mesh shape and dimension order, state which dimensions cross nodes, and compute the global batch with microbatch size 2 and `m = 16`.
6. A TP job hangs on step 1,812. Only rank 3 logged "skipping step: non-finite gradient". Explain the hang, and propose both a fix and a debugging configuration that would have produced an error instead.

### Solutions

1. Bandwidth: `2·(7/8)·64 MiB / 300 GB/s ≈ 117.4 MB / 300 GB/s ≈ 0.39 ms`. Latency: `2·7·5 µs = 0.07 ms`, about 15% of the 0.46 ms total. For 8 KiB the bandwidth term is about 0.05 µs, so the 70 µs latency term dominates. Small TP messages (decoding at small batch, for example) are latency-bound: tree or one-shot algorithms and fewer, larger collectives help more than extra bandwidth.
2. (a) `7/(32+7) = 7/39 ≈ 17.9%`. (b) `7/(m+7) ≤ 0.05` gives `m ≥ 133`. (c) `7/(2·32+7) = 7/71 ≈ 9.9%`, at the cost of twice the point-to-point transfers, a divisibility rule on `m`, and, in the simulated classic ordering, a higher rank-0 activation peak (11.5 rather than 8 stage-equivalents).
3. The per-rank bias makes the output carry `t·b` instead of `b`, so the first output comparison against a reference fails. The differentiable all-reduce gives a **correct forward** while multiplying upstream gradients by `t`, compounding at each such reduction in a deep model (`t`, `t²`, …). Only a gradient comparison catches it (`w1_bad.grad == world * w1.grad` in the script). Adam-style per-element normalization hides much of a constant per-tensor scale, so training may look merely unstable or oddly sensitive to clipping and weight decay.
4. Let the SP entry be `Y = [X₁; …; X_t]`, an all-gather of sequence shards. Shard `Xᵢ` affects only block `i` of `Y`, and each rank's downstream branch holds a partial gradient for all of `Y`, so `∂L/∂Xᵢ = Σ_r (∂L/∂Y)^{(r)}_i`: sum over ranks, keep block `i`, which is a reduce-scatter. Symmetrically, the exit reduce-scatter's backward is an all-gather. Per layer, plain TP moves `4 × 2(t-1)n/t` (two all-reduces each way); TP + SP moves `8 × (t-1)n/t` (two all-gathers and two reduce-scatters each way). They are equal.
5. Mesh `(pp, dp, tp) = (2, 2, 8)` with names `("pp", "dp", "tp")`. Because `8 % 8 == 0`, row-major layout with contiguous ranks per node makes each node exactly one TP group (ranks `8k … 8k+7`), which the hostname check should confirm at startup; DP pairs are 8 ranks apart and PP pairs 16 apart, so both cross nodes. Global batch: `d·b·m = 2·2·16 = 64` sequences per step.
6. Rank 3 skipped collectives its peers issued after the check (a global-norm all-reduce for clipping, or the DP gradient reduction), so its next collective, a TP all-reduce in the following forward, paired with a different call on its peers. Depending on backend and sizes, the job hangs or exchanges garbage; even without a hang, rank 3's shard misses an update. Fix: decide collectively by all-reducing a non-finite flag (MAX) so every rank skips or steps together, as AMP-style skipping also requires ([Chapter 07](./07_precision_and_amp.md)). Debug with a finite `timeout` and `TORCH_DISTRIBUTED_DEBUG=DETAIL`, which reports the mismatched collective instead of hanging; on GPUs add `NCCL_DEBUG=INFO`.

## Summary

Tensor parallelism splits each layer's matrices: a column-parallel then row-parallel pair needs one all-reduce per block in each direction, through conjugate operator pairs that are correct only under the replicated-loss convention. Sequence parallelism turns each all-reduce into a reduce-scatter plus all-gather at equal volume and divides the remaining replicated activations by `t`; context parallelism shards attention itself. Pipeline parallelism splits the layer stack, with a bubble `(p-1)/(m+p-1)` set by the microbatch count and activation memory set by the schedule (`m` microbatches in flight for GPipe, at most `p` for 1F1B; interleaving trades messages for bubble). The collective cost model places TP on the fastest links and PP and DP across nodes, and `B = d·b·m` ties data parallelism to the bubble. Verify every layout against a single-device reference: gradients, RNG placement, and identical collective sequences on every rank.

## Official reading

- [PyTorch 2.15: Tensor Parallelism (`torch.distributed.tensor.parallel`)](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html): `parallelize_module`, parallel styles, `loss_parallel`.
- [PyTorch 2.15: DTensor (`torch.distributed.tensor`)](https://docs.pytorch.org/docs/2.15/distributed.tensor.html): placements, redistribution, random operations, `CommDebugMode`, experimental `context_parallel`.
- [PyTorch 2.15: Pipeline Parallelism (`torch.distributed.pipelining`)](https://docs.pytorch.org/docs/2.15/distributed.pipelining.html): `PipelineStage`, `pipeline`/`SplitPoint`, schedules.
- [PyTorch 2.15: Distributed communication package](https://docs.pytorch.org/docs/2.15/distributed.html): collectives, backend support table, `init_device_mesh`, `TORCH_DISTRIBUTED_DEBUG`.
- [PyTorch 2.15: Distributed Checkpoint](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html).
- [PyTorch tutorial: Large-scale Transformer training with Tensor Parallel](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html) and [Getting started with DeviceMesh](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html).
- [TorchTitan](https://github.com/pytorch/torchtitan): PyTorch's reference composition of FSDP, TP, PP, and CP.
- Shoeybi et al., [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) (2019).
- Narayanan et al., [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) (2021): PTD-P composition and the interleaved schedule.
- Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022): sequence parallelism and the activation formulas.
- Huang et al., [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965) (2019).
- Narayanan et al., [PipeDream: Fast and Efficient Pipeline Parallel DNN Training](https://arxiv.org/abs/1806.03377) (2018), and [Memory-Efficient Pipeline-Parallel DNN Training](https://arxiv.org/abs/2006.09503) (2021): 1F1B and PipeDream-Flush.
- Qi et al., [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241) (2023).
- Liu, Zaharia, and Abbeel, [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) (2023).
- Li et al., [Sequence Parallelism: Long Sequence Training from System Perspective](https://arxiv.org/abs/2105.13120) (2021), and Jacobs et al., [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509) (2023): alternative sequence/context designs.
- Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (2019): the 16-bytes-per-parameter accounting.
- NVIDIA, [nccl-tests performance notes](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) (algorithm vs. bus bandwidth) and [NCCL environment variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html).
