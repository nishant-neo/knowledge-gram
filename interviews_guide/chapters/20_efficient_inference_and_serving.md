---
title: "20 - Efficient Inference and Serving"
tags: [interviews, inference, serving, latency, quantization, llm-serving, kv-cache, speculative-decoding, recsys]
---

# 20. Efficient inference and serving

[Contents](../README.md) | [Previous: LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md) | [Next: Evaluation and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md)

> *Every model is fast at p50. Architects are paid for p99 and the invoice.*

## Why this matters at Staff and Principal level

A ranking model that is 0.3% better offline and 2x more expensive to serve is, in most businesses, a worse model. Serving efficiency is where modelling ambition meets physics and finance: memory bandwidth, network hops, queueing, and the cost of a GPU-hour. Staff and Principal engineers in search, recommendation and ads are expected to reason fluently across that boundary — to know why a ranking service's p99 is dominated by feature fetch rather than the model, why LLM decode is memory-bound at small batch, what INT8 actually buys on a given layer, and what a proposed feature will cost per thousand queries before anyone trains it.

The interview signal in this area is unusually clean. Senior candidates know the vocabulary: quantisation, batching, KV cache, distillation. Staff candidates can do the arithmetic — arithmetic intensity, KV cache bytes per token, expected accepted tokens in speculative decoding, the probability that a 100-way fan-out hits a slow shard — and use it to make design decisions. Principal candidates connect those numbers to fleet-level economics: capacity planning across peak and trough, utilisation targets, hardware bets, degradation policies that protect revenue during incidents, and the organisational mechanisms that keep a hundred teams from each wasting a third of their GPUs.

The plateau we see most often is candidates who treat latency as a single number and cost as somebody else's problem. The thing nobody tells you is that most serving wins come from not doing work: caching, early exits, smaller candidate sets, precomputation, and refusing to put a model in the request path when a lookup would do. The second most common source is batching. Clever kernels come third.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Latency reasoning | Profiles a service and optimises the slowest component | Decomposes p99 across fan-out, queueing and dependencies; designs budgets per stage; uses hedging and timeouts correctly | Sets latency SLO policy across an org; trades latency against revenue with data; designs degradation tiers |
| Hardware model | Knows GPUs are faster for big matmuls | Uses roofline and arithmetic intensity with real numbers to predict whether a workload is compute or memory bound | Makes multi-year hardware and vendor bets; understands supply, pricing and portability risk |
| Compression | Applies post-training INT8 quantisation | Chooses per-channel vs per-group, weight-only vs weight-activation, explains outliers and GPTQ/AWQ/SmoothQuant; validates calibration-aware | Establishes org-wide quality gates and rollout policy for compressed models; owns the cost-quality frontier |
| LLM serving | Knows KV cache and batching exist | Sizes KV cache, explains paging, continuous batching, prefix caching, speculative decoding and tensor parallelism; tunes TTFT vs TPOT | Designs multi-tenant LLM platforms, capacity models, and build-vs-buy for serving stacks |
| Cost | Reports GPU count | Builds cost per 1K queries models including headroom and redundancy | Drives fleet utilisation and cost accountability; decides which workloads deserve accelerators |

## Primer: what you must own

### 1. Latency anatomy of a ranking service

A typical recommendation or search ranking request looks like this:

```mermaid
flowchart LR
  A[Frontend] --> B[Ranking service]
  B --> C[Candidate retrieval fan-out]
  B --> D[Feature fetch user and item]
  C --> E[Merge and dedup]
  D --> F[Feature assembly]
  E --> F
  F --> G[Model inference]
  G --> H[Business rules and blending]
  H --> A
```

A realistic p99 budget for a 150 ms ranking stage might break down as: retrieval fan-out 30-40 ms, feature fetch 25-40 ms (often the largest and the most variable, because it fans out to a feature store for hundreds of candidates), model inference 15-30 ms, serialisation and network 10-20 ms, business logic 5 ms, and the remainder queueing. Three observations do most of the work in interviews:

1. **The model is rarely the long pole at p99.** Feature fetch and fan-out tail latencies usually are. Optimising the model by 30% may not move end-to-end p99 at all.
2. **Serialisation is not free.** Moving 500 candidates by 300 features as protobuf can cost several milliseconds of CPU on each side. Columnar or zero-copy formats and keeping features co-located with the model reduce this.
3. **Latencies along a critical path add; latencies in parallel take the max.** Fan-outs therefore convert per-shard tails into request-level medians (Section 9).

User-side computation (user tower, sequence encoder) should run once per request and be broadcast to all candidates; item-side computation that does not depend on the user should be precomputed and cached. Candidates who restructure the computation graph this way often save more than any compression technique.

### 2. Throughput, latency and batching

**Little's law**: in steady state, mean concurrency $L$ equals arrival rate $\lambda$ times mean time in system $W$:

$$
L = \lambda W
$$

At 2,000 QPS and 50 ms per request, 100 requests are in flight on average; this sizes thread pools, connection pools and GPU queue depth.

**Why batching helps.** Accelerators have a fixed overhead per launch (kernel launch, weight reads) and near-linear marginal cost per item until compute saturates. If a batch of size $b$ takes $S(b) \approx a + c\,b$, throughput is $b/(a + c\,b)$, which approaches $1/c$ as $b$ grows. For small models on GPU, $a$ dominates at $b=1$, so batching can increase throughput 10-50x.

**Dynamic batching** collects requests until either a maximum batch size $B_{\max}$ or a maximum wait $T_{\max}$ is reached. With Poisson arrivals at rate $\lambda$, the expected batch formed under the timeout is about $\min(B_{\max}, 1 + \lambda T_{\max})$, and every request pays up to $T_{\max}$ extra queueing plus the batch service time. Rules of thumb:

- Set $T_{\max}$ to a small fraction of the latency budget (for example 2-5 ms for a 30 ms model budget).
- Choose $B_{\max}$ near the knee of the throughput curve, where doubling batch no longer increases throughput much but does increase service time.
- Ranking requests are already batches (hundreds of candidates). Cross-request batching matters most for small per-request work, such as query encoders.

**Utilisation and queueing.** In an M/M/1 approximation the mean time in system is $W = \frac{1}{\mu - \lambda} = \frac{1/\mu}{1-\rho}$ with utilisation $\rho = \lambda/\mu$. Waiting time blows up as $\rho \to 1$; tail latency blows up earlier. This is why latency-sensitive serving fleets run at 40-60% average utilisation, and why "the GPUs are only 50% utilised" is not automatically waste.

### 3. CPU versus GPU serving for recommendation

Classic recommendation models (DLRM-style, Naumov et al., 2019) are dominated by sparse embedding lookups (memory capacity and random-access bandwidth) and comparatively small MLPs. For years, CPU serving was cheaper: embeddings live in large DRAM, MLPs at batch 500 run acceptably on AVX-512 or AMX, and there is no PCIe transfer. Studies of production recommendation inference (Gupta et al., 2020) found wide variation in where the time goes across model classes.

The calculus shifts toward GPUs when:

- The dense part grows: sequence transformers over user histories, large cross networks, multi-task towers with many experts.
- Candidates per request grow (thousands), making large batched matmuls natural.
- Embedding tables fit in GPU memory after quantisation or with hot-row caching.

Hybrid designs are common: embeddings on CPU hosts or a parameter server tier, dense compute on GPUs, or hot embeddings cached in GPU HBM with cold rows fetched from host memory. The honest answer in an interview is "measure cost per 1K requests at the p99 SLO on both," since CPU serving often wins for small models and GPUs win decisively for transformer-heavy rankers.

### 4. Embedding serving and caching

Embedding tables dominate model size: $10^9$ rows at 128 dimensions in FP32 is 512 GB. Levers:

- **Row-wise quantisation.** INT8 per row with an FP16 or FP32 scale and offset: $128 + 8 = 136$ bytes per row instead of 512, about 3.8x smaller, typically with negligible quality loss. INT4 row-wise ($64 + 8$ bytes) is often viable for long-tail rows. Quality is usually more sensitive to quantising hot rows.
- **Caching hot rows.** Access frequencies are roughly Zipfian. For Zipf exponent near 1 over $N$ rows, caching the top $k$ gives hit rate about $H_k/H_N \approx \ln k/\ln N$. With $N = 10^9$ and $k = 10^7$ (1% of rows), the hit rate is about $16.1/20.7 \approx 78\%$; real distributions are often more skewed, giving 90%+.
- **Sharding.** Table-wise, row-wise or column-wise sharding across hosts; the lookup becomes a distributed fan-out, inheriting tail-latency issues.
- **Precomputation.** For two-tower retrieval, item embeddings are precomputed and indexed; only the query tower runs online.
- **Pruning and hashing.** Drop rows with too few occurrences, use hashing tricks or mixed-dimension embeddings for the tail.

### 5. Roofline reasoning

A kernel with $F$ floating-point operations that moves $Q$ bytes from memory has **arithmetic intensity** $I = F/Q$ (FLOPs per byte). Achievable performance is

$$
P \le \min\left(P_{\text{peak}},\; I \cdot B_{\text{mem}}\right)
$$

(Williams et al., 2009). The ridge point $I^* = P_{\text{peak}}/B_{\text{mem}}$ separates memory-bound ($I < I^*$) from compute-bound kernels. Approximate numbers (dense, no sparsity):

| Accelerator | BF16 peak | HBM bandwidth | Ridge point |
|---|---|---|---|
| A100 80GB SXM | ~312 TFLOPS | ~2.0 TB/s | ~150 FLOP/byte |
| H100 SXM | ~990 TFLOPS | ~3.35 TB/s | ~295 FLOP/byte |

**Matrix multiply.** For $Y = XW$ with $X \in \mathbb{R}^{M\times K}$ and $W \in \mathbb{R}^{K \times N}$ in 2-byte types:

$$
I = \frac{2MKN}{2(MK + KN + MN)}
$$

When $M$ is small (decode, batch size $b$ tokens) and $K = N = d \gg b$, $I \approx \frac{2bd^2}{2d^2} = b$. So **decode arithmetic intensity is roughly the batch size**. On an H100, you need about 300 concurrent sequences before the linear layers become compute-bound — and attention over the KV cache stays memory-bound regardless, because each sequence reads its own cache.

**Worked example: decode for an 8B model** (32 layers, grouped-query attention with 8 KV heads of dimension 128, BF16):

- Weights: about 16 GB, read once per decode step regardless of batch.
- KV cache per token: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes, about 128 KB.
- Batch 64 sequences at 4K context each: $64 \times 4{,}096 \times 128\text{ KB} \approx 32$ GB of KV cache, also read every step.
- Bytes per step: about 48 GB. At 3.35 TB/s: at least about 14 ms per step.
- FLOPs per step: about $2 \times 8\times10^9 \times 64 \approx 10^{12}$, about 1 ms at peak.

The step is memory-bound by more than an order of magnitude, and the KV cache, not the weights, dominates at long context. Throughput is about $64/0.014 \approx 4{,}500$ tokens/s per GPU at best. This single calculation motivates grouped-query attention, KV cache quantisation, paging, and speculative decoding.

**Prefill** processes the whole prompt at once: $M$ equals the prompt length (thousands), so intensity is high and prefill is compute-bound. Prefill determines time to first token; decode determines time per output token.

### 6. Quantisation

**Affine quantisation** maps a real tensor to integers:

$$
x_q = \mathrm{clamp}\left(\mathrm{round}(x/s) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat x = s\,(x_q - z)
$$

Symmetric quantisation sets $z = 0$ and $s = \max\lvert x\rvert / 127$ for INT8. Rounding error for step $s$ is approximately uniform with variance $s^2/12$, so a single outlier that inflates $\max\lvert x\rvert$ inflates error for every other value in the group. That is the entire story of granularity:

- **Per-tensor**: one scale; cheap; fragile to outliers.
- **Per-channel** (per output row of $W$): standard for weights.
- **Per-group** (for example 128 consecutive weights share a scale): standard for INT4 weight-only LLM quantisation.
- **Per-token** for activations: handles varying token magnitudes.

```python
import torch

def quantize_per_channel_int8(w: torch.Tensor):
    # w: [out_features, in_features]; symmetric, one scale per output row
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    return q, scale

def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale

w = torch.randn(1024, 4096)
q, s = quantize_per_channel_int8(w)
rel_err = (dequantize(q, s) - w).norm() / w.norm()
print(f"relative error: {rel_err:.4f}")
```

**What each format buys.**

- *Weight-only INT8/INT4* cuts weight bytes 2x/4x. For memory-bound decode, that is close to a 2x/4x speed-up of the weight-reading part; compute still happens in BF16 after on-the-fly dequantisation.
- *Weight-and-activation INT8 or FP8* also uses faster tensor-core math (2x peak over BF16 on H100), which matters for compute-bound prefill and large-batch ranking.
- *FP8* (E4M3 for weights and activations, E5M2 more often for gradients; Micikevicius et al., 2022) has a floating exponent, so it tolerates dynamic range better than INT8 with a per-tensor scale.

**Why LLM activations are hard.** Beyond a few billion parameters, transformers develop a small number of activation channels with magnitudes 10-100x larger than the rest (Dettmers et al., 2022, LLM.int8()). Per-tensor activation quantisation then crushes the normal channels. Responses:

- **LLM.int8()**: keep outlier feature dimensions in FP16 and quantise the rest — accurate but slower due to mixed computation.
- **SmoothQuant** (Xiao et al., 2022): migrate difficulty from activations to weights with a per-channel scale $s_j$, using the identity $XW = (X\,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\,W)$ and $s_j = \max\lvert X_j\rvert^{\alpha} / \max\lvert W_j\rvert^{1-\alpha}$ with $\alpha \approx 0.5$. Activations become smoother, weights absorb the scale, and both quantise well to INT8. The scale is folded into the preceding layer offline, so it is free at inference.
- **GPTQ** (Frantar et al., 2022): weight-only, layer-wise. Minimise $\lVert WX - \hat W X\rVert_F^2$ over quantised $\hat W$ by quantising columns one at a time and updating the not-yet-quantised columns to compensate, using the inverse of the Hessian $H = 2XX^\top$ from a calibration set. This second-order error compensation is what makes 4-bit (and sometimes 3-bit) weights usable.
- **AWQ** (Lin et al., 2023): a small fraction of weight channels matter disproportionately — those multiplied by large activations. Scale those channels up before quantisation (and the activations down correspondingly) so their relative rounding error shrinks; no backpropagation or reconstruction needed, and it generalises well across domains.

**KV cache quantisation** (INT8 or FP8 per head or per token) halves the dominant memory term of long-context decode; quality is usually robust at 8 bits and more delicate at 4.

**Recsys specifics.** For ranking models, embedding-table quantisation is the big win; MLP quantisation to INT8 is generally safe but must be validated on *calibration* (predicted CTR vs observed), not just AUC — a 1% shift in mean predicted CTR moves ad auction prices and spend.

### 7. Pruning and distillation

- **Unstructured pruning** zeroes individual weights; it rarely speeds up dense hardware unless sparsity patterns are supported.
- **Semi-structured 2:4 sparsity** (two non-zeros in every four) is supported by recent NVIDIA tensor cores for up to about 2x math throughput; requires fine-tuning to recover quality.
- **Structured pruning** removes heads, layers, channels or experts; delivers real speed-ups and is the practical form in production.
- **Distillation** (Hinton et al., 2015) trains a smaller student to match a teacher's soft outputs. For rankers, use a teacher with expensive features or bigger towers, distil on large volumes of unlabelled or logged traffic, and match both the ranking (listwise KL over candidates) and the calibrated probability (pointwise loss on teacher logits). Students in production routinely recover most of the teacher's lift at a fraction of the cost.

### 8. LLM serving

**Prefill vs decode.** Prefill is compute-bound and parallel over prompt tokens; decode is memory-bound and sequential. Key metrics:

- **TTFT** (time to first token): queueing plus prefill.
- **TPOT** (time per output token) or inter-token latency: decode step time.
- **Throughput**: total tokens/s per GPU at the SLO.
- End-to-end latency $\approx \text{TTFT} + (n_{\text{out}} - 1)\cdot\text{TPOT}$.

**KV cache sizing.**

$$
\text{bytes per token} = 2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times \text{bytes per element}
$$

Examples in 16-bit: a 7B model with full multi-head attention (32 layers, 32 heads, $d_{\text{head}}=128$) needs 512 KB/token; a 70B model with 8 KV heads (80 layers) needs 320 KB/token. A 70B model in BF16 is 140 GB of weights alone, before cache.

**PagedAttention** (Kwon et al., 2023, vLLM) stores the KV cache in fixed-size blocks (for example 16 tokens) with a per-sequence block table, like virtual memory. It removes the need to reserve contiguous memory for the maximum sequence length, nearly eliminating fragmentation and over-reservation, and enables sharing blocks across sequences (copy-on-write for parallel sampling and shared prefixes). More resident sequences means a larger decode batch, which is directly more throughput.

**Continuous (iteration-level) batching** (Yu et al., 2022, Orca): schedule at the granularity of decode steps; finished sequences leave and new ones join every iteration, rather than waiting for the whole batch to finish. This removes the head-of-line blocking of static batching where short responses wait for long ones.

**Chunked prefill** (for example Sarathi-Serve, Agrawal et al., 2024) splits long prompts into chunks interleaved with decode steps, so a 30K-token prompt does not stall every other user's token stream. **Disaggregated serving** (for example DistServe, Zhong et al., 2024) runs prefill and decode on separate GPU pools sized independently and transfers the KV cache between them, decoupling TTFT and TPOT tuning.

**Prefix caching.** Reuse KV blocks for shared prefixes (system prompts, instructions, few-shot examples, conversation history). SGLang's RadixAttention (Zheng et al., 2023) organises cached prefixes in a radix tree. For RAG and LLM reranking with a long shared instruction, prefix caching can cut prefill work by a large fraction.

**Speculative decoding** (Leviathan et al., 2023; Chen et al., 2023). A cheap draft model proposes $\gamma$ tokens; the target model scores all of them in one forward pass (which costs about the same as one decode step, because decode is memory-bound); tokens are accepted left to right with probability $\min(1, p(x)/q(x))$, and on the first rejection a replacement is sampled from the normalised residual $\max(0, p - q)$. This procedure provably samples from the target distribution $p$. With per-token acceptance rate $\alpha$ (equal to $1 - \mathrm{TV}(p, q) = \sum_x \min(p(x), q(x))$ in expectation), the expected number of tokens produced per target forward pass is

$$
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
$$

and if a draft step costs a fraction $c$ of a target step, the expected speed-up is $\frac{1 - \alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}$. With $\alpha = 0.8$, $\gamma = 4$, $c = 0.05$: $3.36/1.2 = 2.8\times$. Variants replace the draft model with extra decoding heads (Medusa, Cai et al., 2024) or n-gram lookup from the prompt (very effective when outputs copy from the context, as in RAG). Speculation helps at low batch sizes; at high batch the target is closer to compute-bound and the extra verification work competes with useful work.

**Tensor parallelism** (Shoeybi et al., 2019, Megatron-LM) splits each weight matrix across $t$ GPUs; for a transformer layer this costs two all-reduces per layer in the forward pass (after attention and after the MLP). For decode it divides the weight and KV bytes read per GPU by $t$, cutting per-token latency nearly linearly until the all-reduce latency (small messages, latency-bound) dominates — hence tensor parallelism within an NVLink domain (typically up to 8 GPUs) and pipeline or data parallelism across nodes. Pope et al. (2022) give a thorough analysis of partitioning choices for inference.

### 9. Tail latency

If a request fans out to $N$ shards and each independently exceeds its own p99 with probability 0.01, the request is slow with probability

$$
1 - 0.99^N
$$

which is 9.6% for $N=10$ and 63% for $N=100$ (Dean and Barroso, 2013, *The Tail at Scale*). Per-shard p99 becomes request p37. Remedies:

- **Hedged requests**: send a second copy to another replica after the p95 latency has elapsed; costs about 5% extra load and cuts the tail dramatically if slowness is uncorrelated across replicas.
- **Tied requests**: enqueue on two replicas and cancel the other when one starts.
- **Partial results with deadlines**: merge whatever shards answered by the deadline; for retrieval, missing one of 100 shards costs about 1% recall for that request, which is better than a timeout.
- **Reduce variance at the source**: GC pauses, noisy neighbours, compaction, cold caches, and long-prompt head-of-line blocking in LLM servers.
- **Admission control and load shedding** before queues grow unbounded.

### 10. Graceful degradation

Design explicit degradation tiers, triggered by latency, error rate or load:

1. Drop optional expensive features (for example the real-time sequence features) and use a model variant trained with feature dropout so it remains calibrated without them.
2. Shrink candidate sets (rank 300 instead of 1,000).
3. Fall back to a cheaper model (distilled student) or to a cached ranking for the user or the query.
4. Serve popularity or non-personalised results.

Each tier must be tested regularly in production (game days), must preserve calibration for ads, and must be observable (a dashboard that shows what fraction of traffic is served at each tier). A fallback that has never run in production is not a fallback.

### 11. Cost per 1K queries

The core formula:

$$
\text{Cost per 1K} = \frac{1000 \times C_{\text{hour}}}{3600 \times \text{QPS per instance at SLO}} \times \frac{1}{u}
$$

where $C_{\text{hour}}$ is the instance cost per hour and $u$ is the average utilisation you can actually run at (accounting for diurnal peaks, redundancy and SLO headroom). If peak-to-average is 2x and you hold 30% headroom at peak, $u \approx 0.5/1.3 \approx 0.38$. Ignoring $u$ is the most common error: a benchmark QPS at 100% utilisation understates real cost by 2-3x.

### 12. GPU utilisation

"GPU utilisation" in common monitoring tools reports the fraction of time *any* kernel was running, not how much of the chip was used; a GPU can show 100% while achieving 5% of peak FLOPs. Use model FLOPs utilisation (MFU, achieved model FLOPs divided by peak) for compute-bound work and achieved memory bandwidth for memory-bound work. Fleet-level waste usually comes from over-provisioned latency-critical services, idle reserved capacity, small models on large GPUs, and lack of multiplexing — not from kernels.

## Question bank

Eighteen questions. Interviewers: insist on numbers; most of the signal in this chapter is whether the candidate can turn hardware facts into design decisions. Candidates: say your assumptions out loud, then compute.

### Foundations

#### Q20.1 — Where did the p99 go?
`Level: Foundations` · `Type: Debugging` · `Time: ~12 min`

**Ask:** Your recommendation ranking service has a p99 of 180 ms against a 120 ms SLO. The model team says inference takes 20 ms. Walk me through how you find and fix the rest.

**Listen for:**

- Per-stage tracing with percentiles per stage, not averages; distinguishes critical path from parallel branches.
- Suspects feature fetch fan-out, serialisation, queueing and GC before the model.
- Checks queueing: utilisation, thread pools, batch formation delays.
- Proposes concrete fixes: caching, co-location, request-level deadlines, hedging, fewer candidates, precomputation.

<details markdown="1">
<summary>Model answer</summary>

"Inference takes 20 ms" is a p50 of one component measured in isolation; the question is what is on the critical path at p99 in production. I would start with distributed tracing on a sample of slow requests and build a per-stage breakdown at p50, p99 and p99.9: retrieval, feature fetch, feature assembly, queue wait before inference, inference, post-processing, serialisation and network.

Typical findings, in the order I have seen them most often:

1. **Feature fetch fan-out.** 500 candidates times several feature groups means many key-value lookups across shards. The request waits for the slowest. If each of 50 shard calls has a 1% chance of exceeding 40 ms, about 40% of requests hit at least one slow call. Fixes: batch lookups per shard, cache hot item features in-process (item features change slowly), hedge requests after the p95, set per-call deadlines and impute defaults for missing features (with the model trained to handle missing values).
2. **Queueing before inference.** At high utilisation, queue wait dominates the tail even if service time is stable. Check utilisation at peak; if above about 70%, add capacity or shed load. Also check the dynamic batcher's maximum wait setting.
3. **Serialisation.** Converting hundreds of candidates by hundreds of features into protobuf and back can cost 5-15 ms of CPU at p99, especially with GC pressure. Use columnar tensors, avoid copies, co-locate feature assembly with the model.
4. **Runtime pauses.** JVM or Go GC, Python GIL contention in pre-processing, CPU throttling from container limits. These appear as bimodal latency histograms.
5. **Model tail itself.** Variable candidate counts producing variable batch shapes, recompilation on new shapes, or GPU contention from co-located models.

Fixes are then prioritised by contribution to p99 on the critical path. I would also introduce a latency budget per stage with enforced deadlines so a slow dependency degrades quality slightly (missing features, fewer candidates) rather than blowing the SLO.

</details>

**Follow-ups:**

- The p99 spikes only at the top of each hour. What do you suspect? — Batch jobs, cache expiry storms, feature store compaction, cron-based model reloads.
- How do you set the per-call deadline for feature fetch? — From the stage budget minus downstream needs; propagate deadlines through the call graph.

**Red flags:**

- Jumps to quantising the model.
- Uses averages instead of percentiles.

#### Q20.2 — Dynamic batching
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** A query encoder runs on a GPU. At batch 1 it takes 4 ms; at batch 32 it takes 6 ms; at batch 128 it takes 14 ms. Traffic is 3,000 QPS and the p99 budget for this stage is 20 ms. How would you configure dynamic batching, and how many GPUs do you need?

**Listen for:**

- Fits a service-time model $S(b) \approx a + cb$ and computes throughput per batch size.
- Relates max wait to expected batch size via arrival rate.
- Checks stability and leaves utilisation headroom for p99.
- Considers splitting traffic across replicas reduces per-replica arrival rate and batch size.

<details markdown="1">
<summary>Model answer</summary>

Service time is roughly $S(b) \approx 4 + 0.08\,(b-1)$ ms (from the 1 and 128 points: $(14-4)/127 \approx 0.08$ ms per extra item; the 32 point gives $4 + 2.5 = 6.5$, close to 6). Throughput:

- $b=1$: 250 QPS per GPU.
- $b=32$: $32/0.006 \approx 5{,}300$ QPS.
- $b=128$: $128/0.014 \approx 9{,}100$ QPS.

Latency for a request is queue wait plus batch service time. With a timeout $T$ and arrival rate $\lambda$ at one replica, the batch formed is about $\lambda T$ requests (capped by $B_{\max}$).

**Option A: one GPU at 3,000 QPS.** With $T = 8$ ms, batches of about 24 form, service time is about 5.8 ms, and the GPU is busy roughly 5.8 ms of every 8 ms cycle — about 73% utilisation. Worst-case latency is about $8 + 5.8 \approx 14$ ms in steady state, but a Poisson burst that arrives while a batch is running waits for it, so p99 creeps towards the 20 ms budget. No margin and no redundancy.

**Option B: two GPUs at 1,500 QPS each.** Smaller per-replica arrival rate means smaller batches for the same timeout, so lengthen the timeout slightly. With $T = 10$ ms, batches of about 15, service about 5.1 ms, utilisation about 51%, latency about $10 + 5 = 15$ ms plus jitter — comfortably under 20 ms at p99, and if one GPU fails the survivor can still carry 3,000 QPS at larger batches (it reaches about 5,000 QPS at batch 32) with degraded but acceptable latency.

So: $B_{\max} = 64$, $T_{\max} \approx 8$-10 ms, at least 2 GPUs for redundancy and headroom, sized so a single-GPU failure still serves 3,000 QPS at degraded latency (one GPU can do it at batch 24-32). In practice I would load-test because Poisson bursts make the analytic estimate optimistic, and I would consider running the encoder on CPU if it is small: 4 ms at batch 1 on GPU is mostly launch overhead.

</details>

**Follow-ups:**

- What happens at 2x traffic during a spike? — Batches grow, throughput rises sub-linearly in latency; the timeout path becomes rarely used; check that $B_{\max}$ does not cap throughput.
- Why not just set $T_{\max} = 0$? — Batch 1 throughput is 250 QPS per GPU; you would need 12+ GPUs.

**Red flags:**

- Ignores queue wait in latency.
- Sizes to 100% utilisation.

#### Q20.3 — Quantisation fundamentals
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Explain symmetric versus asymmetric quantisation and per-tensor versus per-channel scales. Why does INT8 post-training quantisation usually "just work" for a ranking MLP but break for activations in a large LLM?

**Listen for:**

- The affine map, scale and zero-point; when asymmetric helps (one-sided distributions such as post-ReLU).
- Rounding error variance $s^2/12$ and how outliers inflate $s$.
- Weights are well-behaved and use per-channel scales; LLM activations have systematic outlier channels.
- Validation on calibration for rankers, not only AUC.

<details markdown="1">
<summary>Model answer</summary>

Affine quantisation maps $x$ to $x_q = \mathrm{round}(x/s) + z$ clamped to the integer range, with dequantisation $\hat x = s(x_q - z)$. **Symmetric** uses $z = 0$ and a range $[-\max\lvert x\rvert, \max\lvert x\rvert]$; it is simpler and makes integer matmuls cheaper (no zero-point cross terms). **Asymmetric** uses a zero-point to fit $[\min x, \max x]$; it wastes no codes when the distribution is one-sided, such as post-ReLU activations, where symmetric would waste half the range.

Rounding error is roughly uniform in $[-s/2, s/2]$, variance $s^2/12$. The scale is set by the largest magnitude in the group, so one outlier 50x larger than typical values makes the step 50x larger for everyone. **Per-tensor** scales are therefore fragile; **per-channel** scales (one per output channel of a weight matrix) isolate channels with different ranges at negligible cost, and are standard for weights.

Ranking MLPs: weights are roughly Gaussian with per-channel ranges that per-channel scales handle well; activations after normalisation are bounded; the network is small and its errors are averaged in the final logit. INT8 typically costs a negligible amount of AUC. But for ads and any calibrated model, verify the *mean predicted CTR and calibration curve* per segment: small systematic biases move auctions and budgets even when AUC is unchanged.

Large LLMs: beyond a few billion parameters, a handful of hidden dimensions carry activations 10-100x larger than the rest, consistently across tokens. Per-tensor or per-token activation quantisation then assigns a huge step to all channels, crushing the information in normal channels. Solutions: keep outliers in higher precision (LLM.int8()), migrate the scale into weights (SmoothQuant), quantise only weights (GPTQ, AWQ) and keep activations in BF16, or use FP8 whose exponent handles dynamic range better.

</details>

**Follow-ups:**

- Why is per-channel scaling free for weights but awkward for activations in a matmul? — A per-input-channel activation scale cannot be factored out of the sum over the reduction dimension; per-output-channel weight scales can.
- When would you use quantisation-aware training? — When post-training quantisation loses too much, especially at 4 bits or for small sensitive models.

**Red flags:**

- Thinks INT8 halves latency of any model.
- No mention of outliers.

#### Q20.4 — CPU or GPU for a ranker
`Level: Foundations` · `Type: Design` · `Time: ~10 min`

**Ask:** Your team is deciding whether to serve a new ranking model on CPUs or GPUs. The model has 200 GB of embedding tables, a 50M-parameter dense part including a small transformer over the last 100 user actions, and scores 800 candidates per request at 20K QPS. What do you consider and what would you guess?

**Listen for:**

- Separates embedding memory (capacity, random access) from dense compute (FLOPs per request).
- Computes FLOPs: user-side vs candidate-side; recognises user sequence computation happens once per request.
- Considers hybrid placement: embeddings on CPU or in host memory, dense on GPU; hot-row caching.
- Decides by cost per 1K requests at the p99 SLO, measured.

<details markdown="1">
<summary>Model answer</summary>

**Memory.** 200 GB of embeddings does not fit one GPU's HBM (80 GB) without sharding across several GPUs or quantising (INT8 row-wise brings it to about 55 GB; plus caching cold rows in host memory). On CPU hosts with 512 GB-1 TB of DRAM it fits trivially.

**Compute.** Split the dense part:

- User-side: a transformer over 100 actions, say 10M parameters, about $2 \times 10^7 \times 100 = 2\times10^9$ FLOPs per request, computed once.
- Candidate-side: say 40M parameters applied per candidate: $2 \times 4\times10^7 \times 800 = 6.4\times10^{10}$ FLOPs per request.

Total about $6.6\times10^{10}$ FLOPs per request; at 20K QPS, $1.3\times10^{15}$ FLOP/s. A modern CPU socket achieves perhaps 1-3 TFLOPS of useful BF16/INT8 matmul throughput with AMX-class instructions in practice for this shape, so on the order of 500-1,000 sockets. A single H100 at 30-40% MFU delivers about 300-400 TFLOPS, so 4-5 GPUs for compute, perhaps 10-20 with headroom and redundancy across regions. The dense part strongly favours GPUs.

**Proposal.** Hybrid: embeddings sharded on CPU parameter-server hosts (or in host memory on GPU servers) with a hot-row cache in HBM (Zipf means a few GB covers most lookups), dense compute on GPUs with the user tower run once and broadcast across 800 candidates. Then benchmark cost per 1K requests at the p99 SLO for (a) all-CPU and (b) hybrid. My guess is hybrid wins by several times on cost due to the transformer and the candidate-side MLP; all-CPU would win only if the dense part were a few million parameters.

Also: reduce candidate-side cost by moving expensive features to the user side (late fusion), or using a cheaper pre-ranker to cut 800 to 200.

</details>

**Follow-ups:**

- PCIe transfer of embeddings to GPU becomes the bottleneck. What now? — Pooling on CPU before transfer, caching hot rows in HBM, or co-locating embeddings in GPU memory with sharding.
- What changes for a pure DLRM with a 2M-parameter MLP? — CPU likely wins; the workload is lookup-bound.

**Red flags:**

- Decides by intuition with no FLOPs or memory estimate.
- Forgets that user-side computation can be shared across candidates.

#### Q20.5 — Little's law and sizing a serving fleet
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** A ranking service must handle 40,000 QPS at peak. Each request takes 25 ms of service time on one worker slot, and each host runs 16 concurrent slots. How many hosts do you need? Now tell me why the answer you just computed is wrong for production, and what number you would actually provision.

**Listen for:**

- Little's law $L = \lambda W$ applied correctly to get in-flight concurrency.
- Recognition that running at 100% utilisation makes queueing delay explode; a target utilisation well below 1.
- Headroom for peak-to-average, failure of a zone or rack, deploys and retries, kept as separate multiplicative factors.
- Awareness that the latency $W$ itself rises with utilisation, so the calculation is circular and must be closed with a queueing model or a load test.

<details markdown="1">
<summary>Model answer</summary>

**Step 1: raw concurrency.** Little's law says the average number of requests in the system equals arrival rate times time in system:

$$
L = \lambda W = 40{,}000 \times 0.025 = 1{,}000 \text{ in-flight requests.}
$$

With 16 slots per host, the naive answer is $1{,}000 / 16 = 62.5$, so 63 hosts.

**Step 2: why that is wrong.** 63 hosts means every slot is busy 100% of the time. For any queue with variability in arrivals or service time, waiting time diverges as utilisation $\rho \to 1$. For an M/M/1 queue the mean time in system is $W = S/(1-\rho)$; at $\rho = 0.9$ a 25 ms service becomes 250 ms mean, and the tail is far worse. Multi-server queues (M/M/c) are kinder because pooling absorbs bursts, so a 16-slot host can run hotter than a single server, but the cliff is still there. The practical rule for latency-sensitive ranking is to target 50-70% steady-state utilisation of the bottleneck resource.

**Step 3: provisioned number.** Stack the factors explicitly, because each has a different owner:

- Target utilisation 0.6: $1{,}000 / 0.6 \approx 1{,}667$ slots, about 105 hosts.
- Zone failure: with 3 zones, survive losing one, so multiply by $3/2$: about 157 hosts.
- Deploy surge and retry storm headroom, say 10%: about 173 hosts.

So the honest answer is roughly 170 hosts, not 63: close to a 3x gap, which is typical and is exactly where most capacity budget arguments live.

**Step 4: close the loop.** The 25 ms was measured at some load. Under contention (memory bandwidth, cache misses, GC) service time rises with utilisation, so you validate with a load test that sweeps QPS on one host and finds the knee where p99 crosses the SLO. You then provision so the per-host peak load sits safely left of that knee. Little's law also works in reverse as a debugging tool: if a dashboard shows 3,000 in-flight requests at 40,000 QPS, mean latency must be 75 ms regardless of what the latency histogram claims, which catches instrumentation bugs.

The thing nobody tells you: the utilisation target should be set on the bottleneck resource (often memory bandwidth or a downstream feature store connection pool), not on CPU percentage, which can look healthy while the real queue is elsewhere.

</details>

**Follow-ups:**

- How does the answer change if the service is a GPU model server with dynamic batching, where service time depends on batch size?
- Why do M/M/c queues tolerate higher utilisation than M/M/1, and what does that imply about many small versus few large hosts?
- Where do you put the zone-failure headroom if you autoscale?

**Red flags:**

- Provisions at 100% utilisation or treats 63 as the answer.
- Adds headroom as one vague "2x buffer" with no decomposition.
- Never mentions that latency depends on load.

#### Q20.6 — Prefix caching for RAG and chat prompts
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Your LLM-powered search assistant sends every request a 3,000-token system prompt plus instructions, then 2,000 tokens of retrieved passages, then a 50-token user query. Explain what prefix caching is, how much it saves here, and how you would order the prompt to get the most out of it.

**Listen for:**

- Prefix caching reuses the KV cache of an identical token prefix across requests, skipping that part of prefill.
- Exact-match semantics: the cache key is the token sequence from position 0; any difference earlier invalidates everything after.
- Ordering: stable content first, volatile content last.
- Savings mostly in TTFT and prefill FLOPs, not in decode cost per token.
- Memory and eviction trade-off, plus routing affinity across replicas.

<details markdown="1">
<summary>Model answer</summary>

**What it is.** During prefill the model computes keys and values for every prompt token at every layer. Because attention is causal, the KV for token $i$ depends only on tokens $0..i$. So if two requests share an identical prefix, the KV blocks for that prefix are bit-for-bit reusable. Servers such as vLLM (automatic prefix caching on hashed KV blocks) and SGLang (RadixAttention, a radix tree over token sequences) keep these blocks resident and look them up by hash of the token prefix. Hosted APIs expose the same idea as discounted "cached input tokens".

**How much it saves.** Prefill cost is roughly $2 N_{\text{params}}$ FLOPs per token plus attention terms that grow with context. Here the prompt is 5,050 tokens. The 3,000-token system prompt is identical across all users, so with a warm cache only 2,050 tokens need prefill: about a 60% cut in prefill compute, and TTFT drops roughly proportionally when prefill dominates TTFT (it usually does at this length). Decode cost per output token is unchanged, because decode still attends over the full 5,050-token KV; caching saves compute, not attention memory traffic.

**Ordering matters.** Because the match is a strict prefix, put content in order of decreasing stability:

1. System prompt and tool definitions (global).
2. Per-tenant or per-locale instructions.
3. Conversation history (stable within a session, so multi-turn chat gets near-free re-prefill of earlier turns).
4. Retrieved passages.
5. The user query.

A classic bug is injecting a timestamp, a request ID or a randomly shuffled few-shot set at the top of the system prompt: hit rate goes to zero and nobody notices because outputs look fine. Retrieved passages can sometimes be cached too if popular queries retrieve the same documents in the same order, but treat that as a bonus.

**Operational costs.** Cached blocks occupy HBM that could otherwise hold KV for more concurrent sequences, so the cache needs LRU-style eviction and you should monitor hit rate per prefix. With many replicas, a round-robin load balancer scatters a session across GPUs and destroys hit rate; use prefix-aware or session-affinity routing, balanced against load skew. Finally, cache keys must include anything that changes the KV: model version, adapter (LoRA) ID, and tokenizer, or you will serve subtly wrong outputs after a deploy.

</details>

**Follow-ups:**

- Why does prefix caching not help a bi-encoder or cross-encoder reranker in the same way? When could it?
- How would you measure the TTFT win in production, given cache hit rate varies by traffic mix?
- What are the privacy implications of sharing cached prefixes across tenants?

**Red flags:**

- Thinks prefix caching caches outputs or responses.
- Puts the user query or per-request metadata first.
- Claims it reduces decode latency per token substantially.

### Depth

#### Q20.7 — Roofline for decode
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Using roofline reasoning, show me why LLM decode at batch size 1 is memory-bound on an H100, estimate the best-case tokens per second for a 70B model in BF16 on 8 GPUs with tensor parallelism, and tell me what batch size makes the linear layers compute-bound.

**Listen for:**

- Arithmetic intensity of a matrix-vector product is about 1 FLOP/byte in BF16; ridge point about 300.
- Lower bound on step time = bytes read / bandwidth; weights plus KV cache.
- Tensor parallelism divides bytes per GPU; adds all-reduce latency.
- Intensity of linear layers scales with batch $b$; compute-bound near $b \approx 300$; attention stays memory-bound.

<details markdown="1">
<summary>Model answer</summary>

**Intensity.** For a linear layer $d_{\text{in}} \times d_{\text{out}}$ in BF16 applied to $b$ tokens, FLOPs are $2b\,d_{\text{in}} d_{\text{out}}$ and bytes are dominated by the weights, $2\,d_{\text{in}} d_{\text{out}}$ (activations are tiny when $b \ll d$). So

$$
I \approx \frac{2b\,d_{\text{in}} d_{\text{out}}}{2\,d_{\text{in}} d_{\text{out}}} = b
$$

At $b=1$, $I \approx 1$ FLOP/byte. The H100's ridge point is about $990/3.35 \approx 295$ FLOP/byte, so decode at batch 1 uses well under 1% of the chip's compute. Time is set by memory traffic.

**70B on 8 GPUs, batch 1.** Weights: $70\times10^9 \times 2 = 140$ GB, split 8 ways: 17.5 GB per GPU per step. At 3.35 TB/s, $17.5/3350 \approx 5.2$ ms. KV cache at batch 1 is small (for 4K tokens at 320 KB/token, 1.3 GB in total, 0.16 GB per GPU), adding about 0.05 ms. Each layer needs two all-reduces of a $b \times d$ activation (8,192 values, 16 KB) — latency-bound, perhaps 10-20 µs each on NVLink, so $80 \times 2 \times 15\,\mu\text{s} \approx 2.4$ ms. Plus kernel launch overheads (mitigated with CUDA graphs). Best case is roughly 7-8 ms per token, about 130 tokens/s for a single stream; real systems achieve somewhat less because achieved bandwidth is 70-85% of peak.

Note the communication term: at batch 1, all-reduce latency is a significant fraction of the step, which is why going from TP=8 to TP=16 across nodes does not help latency.

**Compute-bound batch.** Linear layers become compute-bound when $b \gtrsim 295$. But each sequence's attention reads its own KV cache, intensity about 1 for multi-head attention (or about the group size, for example 8, with grouped-query attention because 8 query heads share one KV head). So at long contexts and large batch, attention's memory traffic dominates and the overall step stays memory-bound well past $b = 300$. In practice, the KV cache memory limit caps the batch before compute saturates: with 80 GB per GPU, 17.5 GB of weights leaves about 60 GB for KV per GPU, 480 GB in total, enough for about $480\text{ GB}/320\text{ KB} \approx 1.5$M tokens — 375 sequences at 4K context.

**Implications.** Batch up (continuous batching), shrink bytes (weight quantisation helps decode nearly proportionally; KV quantisation helps at long context; GQA/MQA helps), and convert sequential work into parallel work (speculative decoding).

</details>

**Follow-ups:**

- With INT4 weight-only quantisation, what is the new batch-1 bound? — Weights about 35 GB total, 4.4 GB per GPU, about 1.3 ms plus communication; communication now dominates.
- Why is prefill compute-bound? — $b$ is replaced by the prompt length (thousands of tokens), so intensity is in the thousands.

**Red flags:**

- Computes latency from FLOPs at batch 1.
- Ignores KV cache in the memory traffic.

#### Q20.8 — KV cache, paging and continuous batching
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** For a 13B-class model with 40 layers, 40 heads of dimension 128, full multi-head attention, served in FP16 on a single 80 GB GPU: how much KV cache per token, how many concurrent 2K-token sequences can you hold, and how do PagedAttention and continuous batching change the achievable throughput?

**Listen for:**

- Correct formula: $2 \times L \times H_{kv} \times d_h \times$ bytes.
- Memory accounting: weights, activation workspace, KV cache.
- Static allocation for max length wastes memory; paging allocates on demand in blocks.
- Continuous batching eliminates waiting for the longest sequence; throughput scales with resident batch.

<details markdown="1">
<summary>Model answer</summary>

**Per token:** $2 \times 40 \times 40 \times 128 \times 2 = 819{,}200$ bytes, about 800 KB per token.

**Memory budget:** weights about $13\times10^9 \times 2 = 26$ GB. Reserve a few GB for activations and runtime workspace, say 4 GB. That leaves about 50 GB for KV cache: $50\text{ GB} / 0.8\text{ MB} \approx 62{,}500$ tokens, about 30 concurrent sequences at 2K tokens each.

**Without paging**, a naive server reserves contiguous memory for each sequence's *maximum* length (prompt plus max new tokens, say 2K) at admission. If actual sequences average 600 tokens total, about 70% of reserved memory sits idle, and fragmentation wastes more. The effective batch drops to the number of max-length reservations that fit — about 30 — even though actual usage would allow about 100.

**With PagedAttention**, the cache is split into blocks (for example 16 tokens each), allocated on demand as sequences grow, and tracked through a per-sequence block table. Waste is limited to the last partially filled block per sequence. Resident sequences now track *actual* lengths: about $62{,}500/600 \approx 100$ sequences. Since decode is memory-bound and per-step time grows slowly with batch (weights are read once per step), throughput roughly scales with the resident batch, until KV reads dominate. Shared prefixes can also share blocks.

**Continuous batching** decides admissions every decode iteration. Under static batching, a batch of 30 runs until its longest sequence finishes; short sequences sit idle, and new requests wait. Under continuous batching, a finished sequence's slot is refilled at the next step. With output lengths varying from 20 to 1,000 tokens, static batching can leave most slots idle most of the time; continuous batching keeps the batch full.

Together these typically improve throughput by several times over naive serving at the same latency target. The scheduler also needs a preemption policy (swap blocks to host memory or recompute) for when memory runs out as sequences grow.

**Bonus:** if this model used grouped-query attention with 8 KV heads, the per-token cache would be 5x smaller (160 KB), and resident sequences would rise accordingly — which is why most modern models use GQA.

</details>

**Follow-ups:**

- What does the scheduler do when the cache is full and a running sequence needs a new block? — Preempt lowest-priority sequences: swap their blocks to CPU or drop and recompute later.
- How does the block size trade off? — Smaller blocks mean less waste but larger block tables and less efficient attention kernels.

**Red flags:**

- Forgets the factor of 2 for keys and values.
- Thinks paging speeds up the attention math itself.

#### Q20.9 — Speculative decoding: acceptance math
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Derive the expected number of tokens generated per target-model forward pass in speculative decoding, given a per-token acceptance rate $\alpha$ and draft length $\gamma$. Then tell me the speed-up for $\alpha = 0.7$, $\gamma = 5$, draft cost 10% of target, and when speculation stops paying off.

**Listen for:**

- Geometric series derivation including the bonus token.
- Acceptance probability $\alpha = \sum_x \min(p(x), q(x))$; correctness of the accept/reject rule.
- Speed-up formula with draft cost; optimal $\gamma$ depends on $\alpha$ and $c$.
- Loses value at large batch (target becomes compute-bound) and when draft is poorly aligned.

<details markdown="1">
<summary>Model answer</summary>

**Derivation.** Assume each drafted token is accepted independently with probability $\alpha$. The procedure accepts tokens left to right until the first rejection. If the first $k$ tokens are accepted and the $(k+1)$-th is rejected ($k < \gamma$), we emit $k$ accepted tokens plus one corrected token: $k+1$ tokens. If all $\gamma$ are accepted, we emit $\gamma$ plus one bonus token sampled from the target's distribution at the next position (already computed in the same forward pass): $\gamma+1$ tokens.

The number of tokens emitted is at least $j$ for $j = 1, \dots, \gamma+1$ exactly when the first $j-1$ drafted tokens are all accepted, which has probability $\alpha^{j-1}$. So

$$
\mathbb{E}[N] = \sum_{j=1}^{\gamma+1} P(N \ge j) = \sum_{j=1}^{\gamma+1} \alpha^{j-1} = \frac{1-\alpha^{\gamma+1}}{1-\alpha}
$$

**Why the output is exactly the target distribution.** For a drafted token $x \sim q$, accept with probability $\min(1, p(x)/q(x))$; otherwise sample from $r(x) \propto \max(0, p(x) - q(x))$. The probability of emitting $x$ is $q(x)\min(1, p(x)/q(x)) + (1-\alpha)\,r(x) = \min(q(x), p(x)) + \max(0, p(x)-q(x)) = p(x)$, using $1 - \alpha = \sum_x \max(0, p(x) - q(x))$. So the acceptance rate is $\alpha = \sum_x \min(p(x), q(x)) = 1 - \mathrm{TV}(p, q)$.

**Speed-up.** Per iteration we pay $\gamma$ draft steps (each costing $c$ target steps) plus one target verification pass (about the cost of one decode step, since decode is memory-bound and scoring $\gamma+1$ tokens reads the weights once):

$$
\text{speed-up} = \frac{1-\alpha^{\gamma+1}}{(1-\alpha)(1 + \gamma c)}
$$

With $\alpha = 0.7$, $\gamma = 5$: $\alpha^6 = 0.1176$, so $\mathbb{E}[N] = 0.8824/0.3 = 2.94$. Cost $1 + 5 \times 0.1 = 1.5$. Speed-up about $1.96\times$. Compare $\gamma = 3$: $\mathbb{E}[N] = (1 - 0.2401)/0.3 = 2.53$, cost 1.3, speed-up $1.95\times$; $\gamma = 4$: $(1-0.168)/0.3 = 2.77$, cost 1.4, speed-up $1.98\times$. The optimum is flat around $\gamma = 4$; with lower $\alpha$ the optimum $\gamma$ shrinks.

**When it stops paying.**

- *Large batch*: the target pass over $b(\gamma+1)$ tokens is no longer "free"; as the target approaches compute-bound, verifying rejected tokens wastes real FLOPs. Gains shrink and can go negative at high load. Many servers disable or shorten speculation under load.
- *Low acceptance*: domain mismatch between draft and target (fine-tuned target, generic draft), high sampling temperature, or creative tasks.
- *Draft overhead*: if the draft is not much cheaper (large $c$), or adds memory pressure for its own KV cache.
- It helps a lot in RAG and code editing, where outputs copy from the prompt — prompt-lookup or n-gram drafting gets high $\alpha$ for nearly zero cost.

</details>

**Follow-ups:**

- Does speculative decoding change the output distribution with greedy decoding? — No; with greedy, accept if the draft token equals the target argmax.
- How would you measure $\alpha$ in production? — Log accepted lengths per iteration; $\alpha$ estimated from the mean accepted length.

**Red flags:**

- Believes speculative decoding is an approximation that changes outputs.
- Forgets the bonus token or the draft cost.

#### Q20.10 — Implement the speculative sampling verification step
`Level: Senior` · `Type: Coding` · `Time: ~20 min`

**Ask:** Write a PyTorch function that, given target probabilities at $\gamma+1$ positions, draft probabilities at $\gamma$ positions, and the $\gamma$ drafted tokens, returns the tokens to emit. Then show how you would test that it samples from the target distribution.

**Listen for:**

- Left-to-right acceptance with $\min(1, p/q)$, residual resampling on first rejection, bonus token on full acceptance.
- Correct handling of normalisation and edge cases ($q(x) > 0$ because $x$ was drafted from $q$).
- A statistical test comparing empirical frequencies to $p$.
- Awareness that production implementations are batched and vectorised.

<details markdown="1">
<summary>Model answer</summary>

```python
import torch

def speculative_verify(p_target: torch.Tensor,
                       q_draft: torch.Tensor,
                       draft_tokens: torch.Tensor,
                       generator: torch.Generator | None = None) -> list[int]:
    """
    p_target:     [gamma + 1, V] target probabilities; row i is the target
                  distribution for the position of draft token i, and row gamma
                  is the distribution for the bonus position.
    q_draft:      [gamma, V] draft probabilities used to sample draft_tokens.
    draft_tokens: [gamma] int64 drafted tokens.
    Returns the list of emitted tokens (length between 1 and gamma + 1).
    """
    gamma = draft_tokens.shape[0]
    out: list[int] = []
    for i in range(gamma):
        x = int(draft_tokens[i])
        p_x = p_target[i, x]
        q_x = q_draft[i, x]  # > 0 because x was sampled from q
        u = torch.rand((), generator=generator)
        if u < torch.clamp(p_x / q_x, max=1.0):
            out.append(x)
            continue
        residual = torch.clamp(p_target[i] - q_draft[i], min=0.0)
        residual = residual / residual.sum()
        out.append(int(torch.multinomial(residual, 1, generator=generator)))
        return out
    out.append(int(torch.multinomial(p_target[gamma], 1, generator=generator)))
    return out


def test_first_token_matches_target(trials: int = 200_000, V: int = 6, gamma: int = 3):
    g = torch.Generator().manual_seed(0)
    p = torch.softmax(torch.randn(gamma + 1, V, generator=g), dim=-1)
    q = torch.softmax(torch.randn(gamma, V, generator=g), dim=-1)
    counts = torch.zeros(V)
    for _ in range(trials):
        drafts = torch.stack([torch.multinomial(q[i], 1, generator=g)[0] for i in range(gamma)])
        emitted = speculative_verify(p, q, drafts, generator=g)
        counts[emitted[0]] += 1
    empirical = counts / trials
    max_abs_err = (empirical - p[0]).abs().max().item()
    assert max_abs_err < 0.005, (empirical, p[0])
    return max_abs_err
```

Notes:

- If the residual sums to zero, then $p = q$ at that position, in which case acceptance probability is 1 everywhere and the rejection branch is unreachable; in floating point, a production implementation guards with an epsilon.
- The test checks the first emitted token's marginal against $p_0$. With 200K trials, the standard error per category is at most about $\sqrt{0.25/200{,}000} \approx 0.0011$, so a 0.005 tolerance is about 4.5 standard errors. A chi-squared test over categories is more principled. Checking later positions requires conditioning on the prefix, since $p$ at position $i$ in a real model depends on the tokens before it; with fixed rows as here, each emitted position's marginal should still equal the corresponding $p_i$ when conditioned on reaching it.
- Production implementations vectorise across the batch: compute acceptance for all positions at once, find the first rejection per sequence via a cumulative product of accept flags, and gather residual samples.

</details>

**Follow-ups:**

- How do you vectorise across a batch with different accepted lengths? — Mask with cumulative products; pad; update KV caches per sequence by truncating rejected positions.
- What KV cache bookkeeping is needed after rejection? — Roll back both draft and target caches to the last accepted position.

**Red flags:**

- Accepts when $p(x) > q(x)$ deterministically and otherwise rejects (wrong distribution).
- Resamples from $p$ instead of the residual.

#### Q20.11 — GPTQ, AWQ and SmoothQuant
`Level: Senior` · `Type: Concept` · `Time: ~15 min`

**Ask:** You need to serve a 70B model on fewer GPUs. Compare GPTQ, AWQ and SmoothQuant: what problem each solves, what it optimises, and which you would pick for (a) low-latency single-stream chat and (b) high-throughput batch scoring.

**Listen for:**

- GPTQ: weight-only, second-order error compensation layer by layer using calibration activations.
- AWQ: activation-aware scaling to protect salient channels; weight-only, simple, robust.
- SmoothQuant: enables W8A8 by migrating activation outliers into weights via per-channel scales.
- Matching method to regime: weight-only low-bit for memory-bound decode; W8A8 or FP8 for compute-bound throughput.

<details markdown="1">
<summary>Model answer</summary>

**GPTQ** solves "how to round weights to 3-4 bits without destroying the layer's output." For each linear layer with calibration inputs $X$, it minimises $\lVert WX - \hat W X\rVert_F^2$. It quantises one column (input dimension) at a time and distributes the resulting error over the remaining unquantised columns using the inverse Hessian $H^{-1}$ with $H = 2XX^\top$ — the Optimal Brain Surgeon update applied greedily, made efficient with Cholesky factorisation and lazy batched updates. Output: INT4 (or INT3) weights with group-wise scales. Weight-only; activations stay in FP16/BF16.

**AWQ** starts from the observation that a small fraction of weight channels — those that multiply large-magnitude activations — dominate the quantisation error's effect on outputs. Rather than keep them in high precision (hardware-unfriendly), it scales those input channels of $W$ up by a factor $s$ and divides the corresponding activations by $s$, so they occupy more of the quantisation range and suffer less relative error. The per-channel scales are chosen by a small grid search on calibration data. Weight-only, no reconstruction, less prone to overfitting the calibration set, generalises across domains.

**SmoothQuant** solves a different problem: making *activations* quantisable to INT8 so that matmuls can use INT8 tensor cores. It applies $XW = (X\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)W)$ with $s_j = \max\lvert X_j\rvert^\alpha / \max\lvert W_j\rvert^{1-\alpha}$, flattening activation outlier channels by moving their scale into weights, which tolerate it better. The scales fold into the preceding LayerNorm or linear layer. Result: W8A8 with per-tensor or per-token activation scales.

**Choice.**

- *(a) Low-latency single-stream chat.* Decode at small batch is memory-bound, so bytes of weights matter most. INT4 weight-only (AWQ or GPTQ) cuts weight bytes 4x versus BF16, allowing the 70B model on 2 GPUs instead of 4-8, or the same GPUs with much lower per-token latency. AWQ is my default for robustness; GPTQ is a strong alternative, sometimes slightly better at lower bits. Validate on task-specific evals, not only perplexity.
- *(b) High-throughput batch scoring.* Large batches make the linear layers compute-bound, so faster math matters. W8A8 (SmoothQuant) or FP8 on hardware that supports it doubles peak throughput over BF16. INT4 weight-only can actually be slower at large batch because of dequantisation overhead in compute-bound kernels.

In both cases, also quantise the KV cache to 8 bits for long contexts, and run an evaluation suite with regression thresholds on the tasks that matter, sliced by language and domain — quantisation damage is often concentrated in specific capabilities (arithmetic, rare languages, long context).

</details>

**Follow-ups:**

- Why might GPTQ overfit the calibration set? — Reconstruction is fitted to calibration activations; domain-shifted inputs see larger errors.
- How would FP8 change the picture? — Floating exponent handles outliers better, often enabling W8A8 with simple per-tensor scaling and minimal loss.

**Red flags:**

- Conflates the three as "ways to make INT4."
- Picks INT4 weight-only for compute-bound batch throughput without discussing dequantisation cost.

#### Q20.12 — Serving billion-row embedding tables
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Your ranking model has 2 billion embedding rows of dimension 64 across all sparse features, and serves 50K QPS with about 1,000 lookups per request. Design the embedding serving layer: memory, quantisation, caching, sharding, and how you keep it consistent with model updates.

**Listen for:**

- Memory arithmetic in FP32, FP16, INT8, INT4 with scale overhead.
- Lookup bandwidth: requests times lookups times bytes.
- Zipfian caching with hit-rate estimate; tiered storage.
- Sharding and fan-out tail; batching lookups per shard.
- Versioning and atomic swap of tables with dense weights.

<details markdown="1">
<summary>Model answer</summary>

**Memory.** FP32: $2\times10^9 \times 64 \times 4 = 512$ GB. FP16: 256 GB. INT8 row-wise with an FP16 scale and offset per row: $64 + 4 = 68$ bytes per row, 136 GB. INT4 row-wise: $32 + 4 = 36$ bytes, 72 GB. I would start with INT8 for all and INT4 for rows below a frequency threshold, after verifying offline AUC and calibration (usually a negligible delta for INT8).

**Bandwidth.** $5\times10^4 \times 10^3 = 5\times10^7$ lookups per second, at 68 bytes each, about 3.4 GB/s of random reads — modest bandwidth but very high random-access rates; the challenge is latency and request count, not bytes.

**Caching.** With a Zipf-like distribution, a small hot set covers most lookups. A local in-process cache of the top 1% of rows (20M rows, about 1.4 GB in INT8) on each ranking host could plausibly serve 80-90% of lookups. Item-side features are the most cacheable; user-side rows are less skewed but are only looked up once per request.

**Sharding.** Store the full tables in a sharded in-memory service (row-wise sharding by hash, replicated), for example 8 shards of about 17 GB each, with 3+ replicas each. Each request groups its cache misses by shard and issues one batched RPC per shard, with a deadline and hedging. A missing row past the deadline uses a learned default embedding; the model should be trained with occasional missing-row dropout so this is benign.

**Alternative placement.** If the dense model runs on GPUs, put the hot cache in HBM and do lookups on the GPU; cold rows come from host memory or the remote tier.

**Consistency with model updates.** Embedding tables and dense weights are trained together and must be served as a matched version. Publish a versioned snapshot; load the new version alongside the old (double-buffering memory, or rolling per replica group); route requests to replica groups by version; flip atomically per request so no request mixes versions. For online-learning systems that update embeddings continuously, accept bounded staleness and push deltas, but keep the dense part compatible (train the dense part to be robust to small embedding drift).

**Monitoring.** Cache hit rate, per-shard latency percentiles, missing-row rate, and a canary comparing predictions from quantised versus full-precision tables on live traffic.

</details>

**Follow-ups:**

- New IDs appear constantly. How do they get embeddings at serving time? — Default or hashed embeddings until the next update; content-based initialisation.
- Would you prune rarely-used rows? — Yes, with frequency thresholds and hashing for the tail; measure effect on cold items.

**Red flags:**

- No version consistency story.
- One RPC per lookup.

#### Q20.13 — Distilling and pruning a ranker
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your new ranking model improves NDCG by 1.5% but triples inference cost. Leadership will fund at most a 20% cost increase. How do you capture as much of the gain as possible?

**Listen for:**

- Attribution of cost: which components (sequence encoder, cross features, candidate count) drive it.
- Distillation into a cheaper student using the teacher's scores on large logged traffic; matching ranking and calibration.
- Structured pruning, quantisation, and architecture changes such as moving work to the user side or precomputing.
- Cascade: apply the expensive model only on the top-k after a cheaper stage.

<details markdown="1">
<summary>Model answer</summary>

First, profile where the 3x comes from. Commonly: a bigger sequence encoder over user history (user-side, once per request), heavier candidate-side cross layers (scales with candidate count), and more features to fetch.

Levers, roughly in order of payoff:

1. **Restructure.** Run user-side components once and broadcast; cache user-side outputs across requests for a few minutes (user histories change slowly between requests); precompute item-side towers offline. This alone can remove most of the cost if the new gain comes from the sequence encoder.
2. **Cascade.** Apply the new model only to the top 100-200 candidates from the existing model, not to all 1,000. Gains concentrate at the top of the list; the cost drops proportionally.
3. **Distil.** Train a student with the old model's cost profile (or slightly larger) to match the new model's outputs on billions of logged impressions. Loss combines a listwise KL over the candidate set (to transfer ranking) with a pointwise loss on teacher logits (to keep calibration), plus the original label loss. Students commonly retain a large share of the gain.
4. **Compress.** INT8 or FP8 the dense layers; prune attention heads or experts with low importance; reduce embedding dimension for low-value features. Validate calibration per segment.
5. **Feature diet.** Remove features with low marginal importance; each removed feature also saves fetch latency.

Then evaluate the cost-quality frontier: plot NDCG lift against cost for each combination and pick the best point under 1.2x. Confirm online, since offline NDCG lift and online gains do not map one-to-one.

</details>

**Follow-ups:**

- The student matches teacher AUC offline but loses half the gain online. Why? — Distillation data distribution differs from serving (exposure bias), or calibration shift; distil on serving-distribution candidates including those the teacher would demote.
- When is pruning better than distillation? — When the architecture has clear redundant structure (heads, experts) and retraining a student is expensive.

**Red flags:**

- Only proposes quantisation.
- Forgets calibration for ads.

#### Q20.14 — Decode stalls when long prompts arrive
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** You run a vLLM-style server with continuous batching for a chat product. A new enterprise customer starts sending 30,000-token document prompts. Within an hour, every other user sees TPOT p99 jump from 40 ms to 600 ms, tokens per second per GPU falls, and logs show frequent "preempted sequences". Walk me through the diagnosis and the fixes.

**Listen for:**

- Two distinct mechanisms: prefill interference (long prefills stall decode iterations) and KV cache exhaustion (preemption with recompute or swap).
- Knowing that a single scheduler step mixing a huge prefill with decodes makes that step as slow as the prefill.
- Chunked prefill with a per-step token budget as the main fix for interference.
- Admission control, per-tenant KV quotas, and possibly a separate pool or disaggregated prefill for the long-context tenant.
- Metrics that separate the two causes.

<details markdown="1">
<summary>Model answer</summary>

**Mechanism 1: prefill interference.** Continuous batching runs one forward pass per iteration over all active sequences. Decode tokens are cheap (memory-bound), but a 30,000-token prefill is a large compute-bound pass. For an 8B model, prefill FLOPs are roughly $2 \times 8 \times 10^9 \times 3 \times 10^4 \approx 4.8 \times 10^{14}$, plus quadratic attention. At a realistic 400 TFLOP/s achieved, that is over a second. If the scheduler puts the whole prefill in one step, every decoding user in that batch waits for it: a TPOT spike exactly on the steps where a big prompt arrives. The signature is TPOT p99 spiking while p50 is fine, correlated with long-prompt arrivals.

**Mechanism 2: KV exhaustion and preemption.** KV per token for an 8B Llama-style model with GQA (32 layers, 8 KV heads, head dim 128, FP16) is $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes, about 128 KB. One 30K-token sequence holds about 3.9 GB of KV. A few of them consume most of the free HBM on an 80 GB card after weights. When the block pool runs out, the scheduler preempts sequences: either swapping their KV to CPU or discarding and recomputing it later. Recompute means re-running prefill, which feeds mechanism 1 again: a feedback loop. Signature: preemption counter rising, KV utilisation pinned near 100%, running batch size dropping, so throughput falls.

**Diagnosis order.** Plot per-step latency against tokens-in-step, KV block utilisation, number of running versus waiting sequences, and preemption count, split by tenant. If step latency tracks prefill tokens, it is interference; if preemptions dominate, it is capacity.

**Fixes, in order of cost:**

1. **Chunked prefill**: cap tokens per scheduler step (for example 2,048) and split long prefills across steps, interleaved with decodes. Decode TPOT is bounded; the long prompt's TTFT grows a little. This is the default in recent vLLM and SGLang versions for this reason.
2. **Admission control and quotas**: limit concurrent long-context sequences per tenant, or cap total KV reserved per tenant, so one customer cannot preempt everyone.
3. **Prefix caching** if the 30K documents repeat across queries.
4. **FP8 KV cache** roughly halves KV memory with small quality cost; validate on the long-document task.
5. **Separate pool or disaggregation**: route long-context traffic to dedicated replicas, or split prefill and decode onto different GPUs, if the tenant is large enough to justify it.
6. Tune preemption mode: swap is better than recompute when PCIe bandwidth is available and prompts are long.

The thing nobody tells you: the default "max_num_batched_tokens" and context-length settings were chosen for short chat; a contract change with one customer is a capacity event and needs a review, not just an API key.

</details>

**Follow-ups:**

- How does chunked prefill change TTFT for the long prompt, and how would you choose the chunk size?
- Why can preemption with recompute make total throughput worse than simply rejecting requests?
- What SLO would you write for the enterprise tenant versus everyone else?

**Red flags:**

- Blames "the GPU is overloaded" and proposes only adding replicas.
- Cannot estimate KV size per token.
- Does not distinguish TTFT from TPOT effects.

#### Q20.15 — Implement group-wise INT4 weight quantisation
`Level: Senior` · `Type: Coding` · `Time: ~20 min`

**Ask:** Write a PyTorch function that quantises a linear layer's weight matrix to 4-bit integers with one scale and zero-point per group of 128 input channels, plus the dequantisation. Then tell me how much memory you save for a 7B model, and why group size matters.

**Listen for:**

- Asymmetric min/max quantisation per group: scale $s = (\max - \min)/(2^b - 1)$, zero-point $z = \text{round}(-\min / s)$, clamping to $[0, 2^b - 1]$.
- Correct reshaping so groups run along the input dimension (the reduction axis of the matmul).
- Guarding against zero range.
- Memory accounting including scale and zero-point overhead.
- Why smaller groups reduce error from outliers, and the cost of that.

<details markdown="1">
<summary>Model answer</summary>

```python
import torch

def quantize_groupwise(w: torch.Tensor, bits: int = 4, group: int = 128):
    """w: [out_features, in_features]. Returns uint8 codes, scales, zeros."""
    out_f, in_f = w.shape
    assert in_f % group == 0
    qmax = 2 ** bits - 1
    wg = w.float().reshape(out_f, in_f // group, group)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    scale = (wmax - wmin).clamp(min=1e-8) / qmax
    zero = torch.round(-wmin / scale).clamp(0, qmax)
    q = torch.clamp(torch.round(wg / scale) + zero, 0, qmax).to(torch.uint8)
    return q, scale.half(), zero.to(torch.uint8)

def dequantize_groupwise(q, scale, zero, shape):
    w = (q.float() - zero.float()) * scale.float()
    return w.reshape(shape)

# quick check
w = torch.randn(4096, 4096) * 0.02
q, s, z = quantize_groupwise(w)
w_hat = dequantize_groupwise(q, s, z, w.shape)
rel_err = (w - w_hat).norm() / w.norm()
print(f"relative error {rel_err:.4f}")
```

Codes are stored in a `uint8` here for clarity; a real kernel packs two 4-bit values per byte and dequantises on the fly inside the matmul so the full-precision weight never touches HBM. That is the whole point: decode is memory-bandwidth bound, so moving 4-bit weights gives close to 4x fewer bytes per token than FP16.

**Memory for a 7B model.** FP16 weights: $7 \times 10^9 \times 2 = 14$ GB. INT4 codes: $7 \times 10^9 \times 0.5 = 3.5$ GB. Overhead per group of 128: one FP16 scale (2 bytes) plus a 4- or 8-bit zero; call it about 3 bytes per 128 weights, roughly 0.19 bits per weight, so about 0.16 GB. Total around 3.7 GB, an effective 4.2 bits per weight. Embedding and output layers are often kept in higher precision, which adds a few hundred MB.

**Why group size matters.** The scale is set by the extreme values in the group. LLM weight matrices have some large-magnitude input channels; with per-row (per-output-channel) scaling across all 4,096 inputs, one outlier stretches the range and the other weights collapse onto a handful of levels. Groups of 128 localise the damage. Going to 64 or 32 lowers error further but increases metadata overhead and makes kernels slightly slower. 128 is the common compromise.

**What this naive version is missing.** Round-to-nearest ignores which weights matter. GPTQ uses second-order (Hessian) information from calibration activations to compensate rounding error column by column; AWQ rescales salient channels identified from activation magnitudes before quantising. On 7B-class models at 4 bits, plain RTN with group 128 is often usable but loses measurably more perplexity than GPTQ or AWQ, and the gap widens at 3 bits.

</details>

**Follow-ups:**

- Why quantise along the input dimension rather than the output dimension?
- How would you evaluate whether INT4 is acceptable for a search reranking LLM, beyond perplexity?
- Why is weight-only INT4 a big win for decode but a small one for large-batch prefill?

**Red flags:**

- Forgets the zero-point or clamping, producing wraparound.
- Counts savings without metadata overhead or claims exactly 4x end-to-end speedup.
- Quantises the whole tensor with one scale and does not see the outlier problem.

### Staff

#### Q20.16 — Fan-out and the tail
`Level: Staff` · `Type: Math` · `Time: ~15 min`

**Ask:** A retrieval request fans out to 200 index shards. Each shard has p50 of 8 ms and p99 of 40 ms. What is the request-level latency distribution like, and how do you get request p99 under 30 ms without buying 5x the hardware?

**Listen for:**

- $1 - 0.99^{200} \approx 87\%$ of requests wait for at least one shard above its p99; request latency is governed by per-shard extreme quantiles.
- Per-shard p99.99-level latency needed for request-level p99.
- Hedged or tied requests with cost estimate; partial results with deadlines; reducing per-shard variance.
- Fewer, larger shards or replication trade-offs; correlation of slowness.

<details markdown="1">
<summary>Model answer</summary>

The request completes when the slowest of 200 shards responds. If shard latencies are independent, $P(\text{request} \le t) = F(t)^{200}$. At $t = 40$ ms, $0.99^{200} \approx 0.134$, so about 87% of requests exceed 40 ms. For the request p99 to be below $t$ we need $F(t)^{200} \ge 0.99$, that is $F(t) \ge 0.99^{1/200} \approx 0.99995$: each shard must meet $t$ at its p99.995. The per-shard tail, not the median, sets the request latency.

Levers:

1. **Hedged requests.** After a shard has not answered within, say, its p95 (perhaps 15 ms), send the same sub-request to another replica and take the first response. If slowness is mostly transient and uncorrelated across replicas (GC, queueing spikes, noisy neighbours), the probability that both are slow is roughly the product. Extra load: about 5% of sub-requests are duplicated. This alone often collapses the tail dramatically.
2. **Tied requests.** Enqueue on two replicas simultaneously with cross-cancellation when one starts executing; avoids the hedge delay at the cost of some extra queue operations.
3. **Deadlines and partial results.** Set the request deadline at, say, 28 ms; merge whatever shards answered. Missing 1 of 200 shards loses about 0.5% of candidates for that request; with hedging, missing shards become rare. Record the "shards missed" metric and alert on it.
4. **Reduce per-shard variance.** Find the source of the 40 ms tail: GC pauses (tune or move off-heap), index merges and compactions (schedule them, or take replicas out of rotation during merges), cold page cache after deploys (pre-warm), CPU contention (isolate cores), uneven shard sizes (rebalance).
5. **Topology.** Fewer, larger shards reduce fan-out but increase per-shard latency; two-level aggregation trees reduce the aggregator's work but add a hop. Replicating hot shards more helps load-induced slowness.

Correlated slowness (a whole rack, a deploy) defeats hedging, so pair it with spreading replicas across failure domains and canary deploys.

I would expect hedging plus variance reduction to get request p99 under 30 ms with less than 10% extra capacity.

</details>

**Follow-ups:**

- Hedging doubles load during an overload incident. How do you prevent a retry storm? — Budget hedges (for example at most 5% of traffic), disable under high load, cancel losers.
- How would you test that partial results do not hurt quality? — Offline recall at simulated missing-shard rates; online experiment with forced shard drops.

**Red flags:**

- Thinks request p99 equals shard p99.
- Unbounded retries.

#### Q20.17 — Cost per thousand queries
`Level: Staff` · `Type: Math` · `Time: ~20 min`

**Ask:** Build a cost per 1,000 queries model for a search ranking service, then extend it with a proposed LLM query-rewriting step for tail queries. Tell me which assumptions dominate the result.

**Listen for:**

- Formula with per-instance throughput at the SLO, instance price, utilisation factor including diurnal peak and redundancy.
- Separate line items: retrieval, feature fetch, ranker, rewriter; cache hit rates.
- Converts to annual cost and to cost per incremental business metric.
- Sensitivity analysis: utilisation and cache hit rate dominate; vendor list prices vary.

<details markdown="1">
<summary>Model answer</summary>

**General formula.**

$$
\text{Cost per 1K} = \frac{1000 \cdot C_{\text{hour}}}{3600 \cdot Q_{\text{SLO}} \cdot u}
$$

where $Q_{\text{SLO}}$ is the QPS one instance sustains at the latency SLO under load test, and $u$ the average utilisation achievable given diurnal peak-to-average ratio, redundancy (N+1 per region, multi-region failover) and headroom. Example: peak/average 2, 30% peak headroom, N+1 across 3 regions sized so 2 regions can carry the peak, giving $u \approx 0.5 \times (1/1.3) \times (2/3) \approx 0.26$. Real fleets often land between 0.25 and 0.5.

**Baseline ranking service** (illustrative numbers):

- GPU ranker: instance \$3/h, $Q_{\text{SLO}} = 2{,}500$ QPS. Cost per 1K at $u = 0.3$: $1000 \times 3 / (3600 \times 2{,}500 \times 0.3) \approx \$0.0011$.
- Feature fetch and retrieval on CPU: say 40 cores per 1,000 QPS at \$0.04 per core-hour: \$1.6/h per 1,000 QPS. Per 1K queries at $u=0.3$: $1000 \times 1.6/(3600 \times 1{,}000 \times 0.3) \approx \$0.0015$.
- Total about \$0.003 per 1K queries. At 10K QPS average, 864M queries/day, about \$2,600 per day, about \$0.95M per year.

**Add LLM rewriting for tail queries.** Assume 30% of queries are tail; an offline cache of rewrites for previously seen queries covers half of them, so 15% of traffic hits the online rewriter. The rewriter is a 1B model: 80 input tokens, 25 output tokens.

- Prefill: $2 \times 10^9 \times 80 = 1.6\times10^{11}$ FLOPs, negligible.
- Decode: memory-bound. With continuous batching at 64 concurrent sequences, one step reads about 2 GB of weights plus a small KV cache: about 1 ms on an H100-class GPU. 25 steps per request across 64 concurrent requests: about $25/64 \approx 0.4$ ms of GPU time per request, so $Q_{\text{SLO}}$ is about 2,500 per GPU in theory; latency per request is about 25-30 ms, acceptable.
- Realistically, account for scheduler overhead and use $Q_{\text{SLO}} = 1{,}500$: per rewritten query, $3/(3600 \times 1{,}500 \times 0.3) \times 1000 \approx \$0.0019$ per 1K rewrites; per 1K total queries, multiply by 0.15: about \$0.0003.

So the rewriter adds about 10% to the serving cost of ranking. If it lifts tail conversion measurably, it pays. Doing the same with a 70B model through a hosted API at, say, \$1 per million input tokens and \$3 per million output tokens costs $0.15 \times (80 \times 1 + 25 \times 3)/10^6 \times 1000 \approx \$0.023$ per 1K queries — about 8x the entire ranking stack. Prices vary widely and change quickly; the structure of the calculation matters more than the numbers.

**Dominant assumptions.** (1) Utilisation $u$ — a factor of 2 either way; (2) cache hit rate on rewrites — it determines the fraction of traffic paying at all; (3) $Q_{\text{SLO}}$, which depends on latency target and batching; (4) instance price (reserved vs on-demand vs owned hardware amortisation). Present the answer as a range with these sensitivities, and convert to cost per incremental conversion once the A/B result is known.

</details>

**Follow-ups:**

- How does the answer change if the rewriter must run before retrieval on the critical path? — Latency budget forces lower batching and lower $Q_{\text{SLO}}$; consider asynchronous rewrite for next-page or cached reuse.
- How would you amortise owned hardware? — Capex over 3-5 years plus power, cooling and operations, divided by usable hours.

**Red flags:**

- Uses peak benchmark throughput with no utilisation factor.
- Ignores cache hit rate.

#### Q20.18 — Designing an LLM serving tier for TTFT and TPOT
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** You run a shared LLM serving tier for three internal workloads: an interactive shopping assistant (TTFT p95 under 500 ms, TPOT under 50 ms), a RAG answer module with 6K-token prompts, and an offline enrichment batch job. Design the serving configuration: batching, scheduling, caching, parallelism and isolation.

**Listen for:**

- Different SLOs need different scheduling: priority classes, admission control, preemption.
- Long prompts hurt everyone's TPOT without chunked prefill; consider disaggregated prefill/decode.
- Prefix caching for shared system prompts and RAG instructions.
- Parallelism choice by model size and latency; quantisation; batch job uses spare capacity.
- Metrics and autoscaling on queue depth and SLO attainment, not GPU utilisation.

<details markdown="1">
<summary>Model answer</summary>

**Separate the regimes.** Interactive chat and RAG are latency-bound; enrichment is throughput-bound and deadline-tolerant. Put them on the same model weights if possible (fewer models to maintain) but schedule them differently:

- **Priority classes.** Interactive > RAG > batch. The scheduler admits batch requests only when interactive and RAG queues are short, and preempts batch sequences (swap or recompute) when latency-class traffic arrives. Batch fills troughs: overnight and off-peak, it can consume most of the fleet.
- **Admission control.** Admit a new interactive request only if projected TTFT and TPOT stay within SLO; otherwise queue briefly or shed to a fallback (smaller model or non-LLM response).

**Prefill interference.** A 6K-token RAG prefill on a GPU that is also decoding 100 chat streams stalls those streams for the duration of the prefill (tens to hundreds of ms), violating TPOT. Options:

- **Chunked prefill**: split prefills into, say, 512-token chunks and interleave them with decode steps, bounding the TPOT impact per step.
- **Disaggregation**: a prefill pool and a decode pool, with KV cache transferred over fast interconnect. Each pool is sized for its bottleneck (compute for prefill, memory bandwidth and capacity for decode), and TTFT and TPOT are tuned independently. Worth it at scale; adds operational complexity.

**Prefix caching.** The assistant's system prompt and the RAG instruction template are identical across requests; cache their KV blocks so only the user-specific part is prefilled. For RAG, retrieved documents that recur (popular products) also hit the cache if prompts are constructed with stable ordering — put static content first, variable content last.

**Parallelism and precision.** For an 8B-class model, one GPU per replica with FP8 or INT8 weights, many replicas; for a 70B model, tensor parallel 4-8 within a node for interactive latency, with weight-only INT4 or FP8 to free memory for KV cache. Larger TP lowers TPOT but costs more GPUs per replica.

**Speculative decoding** for the interactive class at low batch; prompt-lookup drafting for RAG where answers copy from context; disabled for batch.

**Metrics and autoscaling.** Track TTFT and TPOT percentiles per class, queue depth, KV cache utilisation, preemption rate, prefix cache hit rate, and goodput (requests completed within SLO per second). Autoscale on queue depth and SLO attainment. GPU "utilisation" is not a useful scaling signal for LLM servers.

</details>

**Follow-ups:**

- The batch job starves at peak and misses its daily deadline. What do you do? — Reserve a minimum share, or shift the job's window; compute required GPU-hours versus trough capacity.
- How do you choose chunk size for chunked prefill? — Trade TTFT (bigger chunks finish prefill sooner) against TPOT impact per step; tune against SLOs.

**Red flags:**

- A single FIFO queue for all workloads.
- No awareness of prefill-decode interference.

#### Q20.19 — Graceful degradation for an ads ranking stack
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Design the degradation and fallback strategy for an ads ranking service that must answer within 100 ms at p99, during events like a feature store outage, a 3x traffic spike, or a bad model push.

**Listen for:**

- Tiered degradation with explicit triggers and quality/cost per tier.
- Models trained to tolerate missing features; calibration preserved in fallbacks because prices depend on predicted CTR.
- Load shedding and admission control; protect the core path.
- Fast rollback for model pushes, canaries, and regular game days.

<details markdown="1">
<summary>Model answer</summary>

**Principles.** Fail partial, not total; keep fallbacks calibrated (ads auctions charge based on predicted CTR and quality, so a miscalibrated fallback silently mis-prices inventory); make every tier observable and regularly exercised.

**Tiers.**

1. *Full*: all features, full candidate set, main model.
2. *Reduced features*: drop real-time or expensive feature groups when their fetch misses the deadline. The model is trained with feature-group dropout so its predictions remain calibrated with those groups missing; optionally serve a sibling model trained explicitly without them.
3. *Reduced candidates*: shrink candidates from 2,000 to 500 using the pre-ranker score; small revenue loss, large latency gain.
4. *Fallback model*: a distilled, cheaper model with calibrated outputs, run on CPU pool capacity separate from the main GPU fleet.
5. *Static*: cached per-segment rankings or reserve-price-only auctions; last resort to keep serving.

**Triggers.** Per-request: deadline-driven (if feature fetch exceeds its budget, proceed without). Fleet-level: a controller watches error rate, p99 and queue depth and moves traffic down tiers, with hysteresis to avoid flapping.

**Traffic spikes.** Autoscaling is too slow for sudden 3x spikes; degrade tiers immediately, shed lowest-value traffic (for example, low-bid or bot-suspected requests) before high-value traffic, and scale up behind it.

**Bad model push.** Canary new models on a small traffic slice with automated checks on prediction distribution (mean pCTR, calibration against early clicks), latency and error rate; automatic rollback on breach; keep the previous model loaded (or loadable within seconds) for instant rollback. Pin feature and model versions together.

**Exercise.** Monthly game days that force each tier in production on a slice of traffic, measuring revenue and latency impact, so the business knows the cost of each tier and on-call knows the controls work.

</details>

**Follow-ups:**

- How do you know the reduced-feature model is still calibrated? — Monitor calibration per tier with delayed click labels; run continuous small-traffic shadows at each tier.
- What do you tell finance about revenue impact of each tier? — Measured cost per minute per tier from game days.

**Red flags:**

- Fallback is "return an error."
- Ignores calibration for ads.

#### Q20.20 — Should we disaggregate prefill and decode?
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Your team serves a 70B model for an LLM search assistant on 8-GPU H100 nodes with colocated prefill and decode. Someone proposes moving to a disaggregated architecture, with separate prefill and decode pools and KV cache transferred between them, citing recent papers. Make the decision: when is it worth it, what does the KV transfer cost, and what would you measure first?

**Listen for:**

- Clear statement of the problem disaggregation solves: prefill and decode have different bottlenecks and interfere, forcing one parallelism and batching configuration to serve both.
- Back-of-envelope KV transfer size and time versus prefill time.
- Goodput under joint TTFT and TPOT SLOs as the decision metric, not raw throughput.
- Costs: network fabric, scheduling complexity, ratio tuning, failure modes.
- Alternatives that capture much of the benefit: chunked prefill, prefix caching.

<details markdown="1">
<summary>Model answer</summary>

**What it solves.** Prefill is compute-bound and wants large token batches; decode is memory-bandwidth bound and wants many concurrent sequences with lots of KV memory. Colocated, they fight: prefills inflate TPOT for decoders, and the deployment must pick one tensor-parallel degree and batch policy for both. Disaggregation (DistServe and Splitwise in 2024, Mooncake at Moonshot, and the disaggregated modes now in vLLM, SGLang and NVIDIA Dynamo) runs prefill on one pool and decode on another, each sized and parallelised for its own phase, so TTFT and TPOT can be tuned independently.

**KV transfer cost.** For a Llama-70B-style model (80 layers, 8 KV heads with GQA, head dimension 128, FP16), KV per token is

$$
2 \times 80 \times 8 \times 128 \times 2 \text{ bytes} \approx 327 \text{ KB}.
$$

A 4,000-token prompt produces about 1.3 GB of KV. Over 400 Gb/s RDMA (about 50 GB/s) that is roughly 26 ms; within an NVLink domain it is a few ms. Compare with prefill: $2 \times 70 \times 10^9 \times 4{,}000 \approx 5.6 \times 10^{14}$ FLOPs; on 8 H100s achieving perhaps 40% of dense BF16 peak, around 3 PFLOP/s aggregate, that is about 180 ms. So transfer is roughly 15% of prefill and can be pipelined layer by layer to overlap almost entirely. For short prompts (a few hundred tokens) the fixed overheads matter more and the win shrinks. Without RDMA-class networking, the transfer can dominate and disaggregation loses.

**When it is worth it.**

- Tight SLOs on both TTFT and TPOT at the same time, where colocated serving must run at low load to meet both.
- Long prompts with relatively short outputs (RAG, search summaries), so prefill load is heavy and bursty.
- Enough scale to keep two pools well utilised; at a handful of nodes, the pool-ratio quantisation error eats the gain.
- Fabric already in place (InfiniBand or RoCE between nodes).

**When it is not.** Short prompts, long generations (reasoning-style outputs), small fleets, or a single loose SLO. There, chunked prefill plus prefix caching in a colocated setup gets most of the interference benefit at a fraction of the complexity.

**What to measure first.** Goodput: requests per second per GPU that meet both TTFT p99 and TPOT p99 SLOs, on a replay of real traffic with the real prompt-length distribution. Run the best-tuned colocated baseline (chunked prefill on, prefix cache on) against a disaggregated prototype with a few prefill:decode ratios. Also record KV transfer latency distribution and what happens when the ratio is wrong for an hour, because traffic mix drifts during the day.

**Operational costs.** A new failure domain (decode node dies holding KV; transfer fails mid-stream), a ratio controller that must react to mix shifts, harder capacity planning, and debugging that now spans two pools. I would approve it only with a measured goodput gain of at least 1.3-1.5x at the target SLOs and a team that owns the scheduler long term.

</details>

**Follow-ups:**

- How would you set the prefill-to-decode GPU ratio, and how would you adapt it through the day?
- What changes if prefix caching hit rate is 70%?
- Could the prefill pool use cheaper or different hardware from the decode pool?

**Red flags:**

- Approves it because "the papers show 2x" without baseline tuning.
- Ignores KV transfer size or assumes it is free.
- Uses throughput at unbounded latency as the metric.

#### Q20.21 — Serving hundreds of fine-tuned variants
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Product teams have produced 400 LoRA fine-tunes of the same 8B base model: per-market query rewriters, per-vertical ad copy generators, a few per-large-advertiser variants. Traffic is heavily skewed: the top 10 adapters take 80% of requests, the long tail gets a few QPS or less. Today each variant is a merged model on its own GPU. Design the serving tier and estimate the savings.

**Listen for:**

- Multi-LoRA serving on a shared base: one copy of base weights, adapters applied per request in the same batch (S-LoRA, Punica-style batched kernels, now built into vLLM, SGLang and TensorRT-LLM).
- Adapter memory arithmetic and a tiered adapter cache (HBM, host RAM, object storage).
- Treatment of the hot head versus the long tail: hot adapters may deserve merged dedicated replicas.
- Routing for adapter locality, cold-load latency, and isolation and governance concerns.
- Release process: versioning, eval gates and rollback per adapter.

<details markdown="1">
<summary>Model answer</summary>

**Why the current setup is wasteful.** 400 merged 8B models at 16 GB each in FP16 need at least 400 GPUs if each lives on its own, and most of the tail GPUs sit idle at a few QPS. Decode is memory-bound, so a GPU serving one adapter at low batch wastes nearly all its compute.

**Adapter size.** LoRA on all linear layers of a Llama-3-8B-style model with rank 16 adds $r(d_{in} + d_{out})$ parameters per matrix. Per layer: q and o about 131K each, k and v about 82K each (GQA projections to 1,024), gate, up and down about 295K each, roughly 1.3M per layer, about 42M across 32 layers: around 84 MB in FP16. 400 adapters total about 34 GB: too much to pin all in HBM alongside weights and KV, trivial in host RAM.

**Architecture.**

- A pool of replicas each holding the base model once, with a multi-LoRA runtime. A batch can mix requests for different adapters: the base matmul $xW$ is shared, and the low-rank term $x A_i B_i$ is computed per adapter with segmented or gathered kernels (Punica's SGMV, S-LoRA's unified paging of adapters and KV).
- Adapter cache tiers: hot adapters resident in HBM; warm in host memory (loading 84 MB over PCIe at about 25 GB/s takes a few ms); cold in object storage (hundreds of ms to seconds). Evict by LRU weighted by traffic.
- Adapter-aware routing: consistent hashing of adapter ID to a subset of replicas, so each replica sees a bounded working set, with spillover under load. Without this, every replica thrashes on the long tail.
- The hot head: for the top few adapters with high QPS, merging the adapter into the weights on dedicated replicas removes the LoRA overhead (typically 5-20% extra latency at modest batch from the extra kernels) and simplifies them. Make this a policy driven by QPS, not a one-off.

**Savings estimate.** Suppose total traffic needs 40 GPUs of decode capacity at target utilisation if served from one model. Shared multi-LoRA serving needs roughly that plus 10-20% for LoRA overhead and adapter cache memory, say 48 GPUs, against 400+ for one-GPU-per-variant: close to an order of magnitude. The real number depends on how many tail adapters had SLOs that previously forced dedicated capacity.

**Constraints to design for.**

- All adapters must share the base model version; a base upgrade means retraining or re-validating 400 adapters. That is the long-term cost, so own a base-model upgrade programme with automated retrain and eval.
- Rank and target modules should be standardised (for example rank up to 64) so kernels and memory planning stay predictable.
- Cold-start TTFT for tail adapters: publish an SLO that admits it, or pre-warm on a schedule.
- Isolation: a per-advertiser adapter must never be served to another advertiser's request; adapter ID is part of the auth context, and prefix-cache keys must include it.
- Per-adapter eval gates, canaries and one-click rollback, since 400 owners will ship at different cadences.

</details>

**Follow-ups:**

- When would you choose full fine-tunes over LoRA despite the serving cost?
- How does quantising the base model interact with LoRA adapters trained on FP16 weights?
- How would you charge back cost to the 400 owning teams?

**Red flags:**

- Proposes merging every adapter and serving 400 models.
- Ignores the routing and adapter-cache thrash problem.
- No plan for base-model upgrades.

### Principal

#### Q20.22 — Fleet utilisation and capacity strategy
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Your company spends a large and fast-growing amount on GPUs for search, recommendations, ads and LLM features. Average fleet utilisation by real work is estimated at 25%. The CFO asks you for a plan to cut cost per unit of business value by 40% over two years without slowing product velocity. What do you do?

**Listen for:**

- Measurement first: per-team cost attribution, real utilisation metrics (MFU, bandwidth, goodput), cost per 1K requests per service.
- Structural levers: pooling and multiplexing, trough-filling with batch and training, right-sizing hardware per workload, autoscaling on SLO signals.
- Model-level levers: distillation, quantisation, cascades, caching, removing low-value models.
- Organisational mechanisms: chargeback or showback, efficiency reviews in launch process, platform team ownership, incentives.
- Risk management: reliability and latency guardrails; avoids cost cuts that silently lose revenue.

<details markdown="1">
<summary>Model answer</summary>

**Step 1: make cost visible (quarter 1).** Attribute every GPU-hour to a service and team; publish cost per 1K requests, utilisation (MFU for compute-bound work, achieved bandwidth for memory-bound work, goodput at SLO for LLM serving) and cost per unit of business value where measurable (for example GPU cost per incremental conversion of a model launch). Showback first, then chargeback. Visibility alone typically reclaims capacity, because teams discover forgotten replicas, over-provisioned canaries and dead experiments.

**Step 2: structural fleet changes (quarters 1-4).**

- *Pooling.* Move from per-team dedicated clusters to a shared serving platform with bin-packing, so headroom is shared rather than duplicated. Independent peaks rarely align, so pooled headroom is much smaller than the sum of per-team headroom.
- *Trough filling.* Diurnal traffic leaves 40-60% of latency-serving capacity idle at night. Run preemptible batch work — embedding refreshes, LLM enrichment, teacher labeling, evaluation, some training — in the troughs with fast preemption.
- *Right-sizing hardware.* Small models on large GPUs waste most of the chip; use GPU partitioning or smaller accelerators, or move to CPU where cost per 1K is lower. Memory-bound LLM decode favours high-bandwidth parts; compute-bound training favours flagship parts.
- *Autoscaling on SLO signals* (queue depth, goodput) instead of static provisioning for peak.

**Step 3: model-level efficiency (continuous).**

- Make efficiency part of every launch review: a model launch states its cost per 1K and its value; a model that adds 3x cost for marginal gain must distil or cascade first.
- Standard toolkit as a platform service: INT8/FP8 quantisation with automatic calibration checks, distillation pipelines, prefix and result caching, speculative decoding for LLMs.
- Retire low-value models: inventory everything served; many models exist because nobody turned them off.

**Step 4: commercial levers.** Reserved and committed-use pricing for the base load, spot or preemptible for batch, multi-vendor and multi-generation hardware to avoid lock-in and to buy older parts where they are sufficient.

**Targets.** 40% reduction in cost per unit value decomposes roughly into: utilisation from 25% to 40% (about a 38% cost reduction at constant work), plus model-level efficiency (quantisation and distillation often 1.5-2x on targeted services), net of growth. Track a fleet dashboard monthly.

**Guardrails.** Every efficiency change is treated like a model launch: A/B or canary with revenue, latency and calibration guardrails. The fastest way to lose the CFO's trust is a cost cut that silently costs more revenue than it saves.

**Organisation.** A small efficiency platform team owns the shared serving platform, tooling and dashboards; product teams own their models' efficiency targets. Incentives: teams keep a share of the savings for their own roadmap, which changes behaviour faster than mandates.

</details>

**Follow-ups:**

- A team argues their p99 SLO requires dedicated GPUs. How do you respond? — Isolation guarantees on shared platforms (priority, reserved slices); demonstrate with data; allow exceptions with explicit cost.
- What is your plan if GPU supply is constrained next year? — Prioritise by value per GPU-hour, accelerate efficiency work, defer low-value launches.

**Red flags:**

- Only proposes quantisation.
- No measurement or organisational mechanism.

#### Q20.23 — Post-mortem: a quantised model and a revenue drop
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your team rolled out an INT8-quantised ads CTR model to 100% after an offline check showed AUC unchanged. Over the next week, revenue fell 1.8% and advertiser complaints about overspend rose in one market. Run the post-mortem: likely technical cause, why the process missed it, and what changes.

**Listen for:**

- Calibration shift, not ranking quality: auction pricing and pacing depend on absolute pCTR; AUC is invariant to monotone transformations.
- Segment-specific effects: a market or feature range with distribution different from the calibration set; outliers in some feature crushing scales.
- Process gaps: wrong offline metric, no calibration gate, no staged rollout with business guardrails, insufficient segment monitoring.
- Fixes: calibration gates per segment, per-channel or mixed precision, recalibration layer, canary with revenue guardrails, rollback automation.

<details markdown="1">
<summary>Model answer</summary>

**Likely technical cause.** AUC is invariant to any monotone transformation of scores, so it cannot detect a calibration shift. In ads, predicted CTR enters the auction directly (expected value per impression = bid times pCTR, and pricing and pacing depend on it). A systematic over-prediction in one market raises effective bids there, winning more expensive impressions and overspending budgets; a systematic under-prediction elsewhere loses auctions. Both reduce revenue or efficiency while AUC stays flat.

Why quantisation could cause a segment-specific shift: the calibration data for activation scales came from a global sample dominated by large markets. A feature with a different range in the smaller market (currency-denominated prices, a market-specific ID space, different session lengths) was clipped by per-tensor activation scales, systematically biasing the logit. Alternatively, the final layers or the calibration layer were quantised, where small absolute logit errors translate directly into pCTR bias.

**Why the process missed it.**

- The offline gate measured AUC only; no calibration metric (expected calibration error, predicted-over-observed ratio) per segment.
- The quantisation calibration set was not representative across markets.
- Rollout went to 100% without a canary that monitored business metrics (spend, revenue per mille, advertiser cost per conversion) per market.
- Monitoring aggregated globally; a 1.8% global drop concentrated in one market was visible only after a week.

**Changes.**

1. **Offline gates.** For any model change, including "free" ones like quantisation, require predicted/observed ratio within tolerance per major segment (market, device, ad format) and calibration curves, in addition to AUC and log loss.
2. **Quantisation practice.** Calibration data stratified across markets; per-channel weight scales and per-token or FP8 activations; keep the final layers and calibration head in higher precision; compare quantised and full-precision predictions on shadow traffic, alerting on mean shift per segment.
3. **Rollout.** Canary at 1-5% with automated guardrails on revenue per mille, spend pacing and pCTR/CTR ratio per market; staged ramp; automatic rollback.
4. **Monitoring.** Segment-level calibration dashboards with alerting; advertiser-side metrics wired into the model monitoring stack, not just the business intelligence stack.
5. **Remediation.** Roll back; quantify advertiser overspend in the affected market and work with the business on make-goods; then relaunch with fixes.

**Organisational lesson.** "Efficiency changes" were treated as infrastructure rather than model launches. Any change that can alter predictions — quantisation, compiler upgrades, hardware migrations, feature pipeline refactors — goes through the same launch process as a new model.

</details>

**Follow-ups:**

- How would you design the shadow comparison to detect this in a day? — Run both models on mirrored traffic; compare mean pCTR per segment with confidence intervals; alert on shifts beyond tolerance.
- Could a post-hoc calibration layer fix quantisation bias? — Yes, per-segment isotonic or Platt scaling trained on recent data, but it must also be monitored.

**Red flags:**

- Accepts "AUC unchanged" as evidence of no impact.
- Blames the market rather than the process.

#### Q20.24 — Serving stack and hardware bets
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Over the next three years your organisation will serve classic recommendation models, increasingly large sequence models for ranking, and LLMs for RAG and enrichment. Do you build your own serving stack or adopt open-source and vendor solutions? How do you think about hardware — one GPU vendor, multiple vendors, custom accelerators, CPUs?

**Listen for:**

- Separates layers: kernels and compilers, model servers, schedulers and routing, platform and observability; build where it differentiates.
- Embraces open-source LLM serving engines for standard architectures, builds integration and recsys-specific pieces (embedding serving, feature fetch, cascades).
- Hardware portfolio reasoning: workload characteristics (memory-bound vs compute-bound), supply risk, software ecosystem maturity, total cost of ownership, portability cost.
- Abstraction layers to preserve optionality; staffing implications.
- Decision cadence and exit criteria.

<details markdown="1">
<summary>Model answer</summary>

**Build vs adopt, by layer.**

- *Kernels and compilers.* Adopt vendor libraries and open compilers; build only targeted kernels where your models are unusual (for example, fused embedding-bag plus interaction kernels, or attention variants in sequence rankers). A small kernel team pays for itself many times over, but a large one competes with the ecosystem and loses.
- *LLM model servers.* Adopt open-source engines (paged KV cache, continuous batching, prefix caching, speculative decoding are now commodity) and contribute fixes upstream. Building your own LLM server from scratch is rarely differentiating and it ties a team to chasing the frontier.
- *Recsys serving.* Build or heavily customise. Embedding serving at billions of rows, feature fetch co-location, multi-stage cascades with per-stage budgets, calibrated fallbacks and auction integration are specific to your business and where generic tools are weakest.
- *Platform.* Build the routing, multi-tenancy, autoscaling on goodput, cost attribution, model registry and launch gates. This is where efficiency and reliability are won.

**Hardware.** Map workloads to their bottleneck:

- Classic DLRM-style models: memory capacity and random access; CPUs with large memory, or GPUs with embedding caches.
- Large sequence rankers and prefill: compute-bound; flagship accelerators with high matmul throughput and FP8 support.
- LLM decode: memory-bandwidth- and capacity-bound; high-bandwidth parts, large HBM, fast interconnect for tensor parallelism.
- Batch enrichment and labeling: price per token; older-generation or preemptible capacity.

A single vendor maximises software maturity and minimises engineering cost but concentrates supply and pricing risk. A credible second source for a subset of workloads (often inference of stable, high-volume models, where portability cost is paid once) creates negotiating leverage and resilience. Custom accelerators make sense only at very large scale with stable workloads, and only if you can sustain the compiler and software investment for years — the software, not the silicon, is usually where such efforts struggle.

**Optionality.** Keep models in a portable representation with a compiler path to more than one target; keep the serving platform's interface hardware-agnostic; benchmark new hardware on your own workloads with cost per 1K at SLO, not vendor peak numbers.

**Decision cadence.** Re-evaluate annually against measured cost per 1K for the top workloads; set explicit exit criteria for any in-house component (if open source matches it on our benchmarks, migrate).

**Staffing.** A platform team with kernel, systems and ML expertise; embedded performance engineers in the largest model teams; a hardware evaluation function that runs real workloads.

My position: adopt for commodity LLM serving, build for recsys-specific serving and the platform, a primary GPU vendor with a deliberately funded second source for stable inference workloads, and no custom silicon unless the scale justifies a multi-year, multi-hundred-engineer commitment.

</details>

**Follow-ups:**

- An open-source engine lacks a feature you need. Fork or contribute? — Contribute upstream when possible; forks accumulate merge debt quickly.
- How do you quantify portability cost? — Engineering months per model family to port and validate, times the number of families, against expected savings.

**Red flags:**

- Builds everything in-house by default.
- Chooses hardware by peak FLOPs.

#### Q20.25 — Self-host open weights or buy an API?
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** The company has five LLM-backed features in search and ads (query rewriting, ad copy generation, result summaries, a support agent, offline catalogue enrichment), all on a third-party API. Spend is growing 3x a year and the CFO asks whether to build an internal inference platform on open-weight models. Give me your recommendation, the cost model behind it, and how it evolves over three years.

**Listen for:**

- A cost model with both variable cost (per token) and fixed cost (platform team, on-call, evals, reserved capacity), and the utilisation term that drives the crossover.
- Segmentation by workload rather than one global answer: latency-critical high-volume narrow tasks versus frontier-quality low-volume tasks versus batch.
- Non-cost factors: quality gap and its trajectory, data governance, latency control, vendor price trends, lock-in, talent.
- A staged plan with reversible steps and explicit exit criteria.
- Portability layer so the decision stays revisable.

<details markdown="1">
<summary>Model answer</summary>

**Recommendation in one line:** hybrid. Self-host distilled or fine-tuned small and mid-size open-weight models for the high-volume, narrow, latency-sensitive tasks; keep frontier APIs for low-volume, open-ended, quality-critical tasks; run offline enrichment on whichever is cheapest per token in batch mode, including vendor batch tiers. Revisit yearly.

**Cost model.** Self-hosted cost per million output tokens is

$$
c_{\text{self}} = \frac{C_{\text{node-hour}}}{3600 \cdot T_{\text{peak}} \cdot u} + \frac{F}{V},
$$

where $T_{\text{peak}}$ is node tokens per second at SLO, $u$ is average utilisation, $F$ is annual fixed cost and $V$ is annual volume. Illustrative numbers: an 8-GPU node at USD 20 per hour delivering 3,000 output tokens per second at SLO for a 70B-class model, at 40% average utilisation (diurnal traffic plus failure headroom), gives about USD 4.6 per million tokens in hardware alone. For an 8B fine-tuned model on one GPU doing a few thousand tokens per second, the same arithmetic gives well under USD 0.5. The fixed term is a platform team of 6-8 engineers plus eval and on-call, a few million USD a year; at low volume it dominates, at high volume it vanishes. Compare against the API's per-token price for the quality tier you actually need, and note that API prices for a given capability level have historically fallen quickly, so the crossover moves every year.

**Segment the five features.**

- Query rewriting: very high volume, short outputs, tight latency, narrow task. Strong case to distil into a 1-8B model and self-host; latency control alone justifies it.
- Ad copy generation: high volume, brand-safety and policy constraints, per-vertical adapters. Self-host with multi-LoRA once quality matches on human eval.
- Result summaries: moderate volume, quality-visible. Start on API; move once a fine-tuned open model passes side-by-side eval.
- Support agent: low volume, open-ended, tool use, quality-critical. Stay on frontier API.
- Catalogue enrichment: offline, huge volume, latency-free. Batch on self-hosted capacity in off-peak hours (which raises $u$ for the whole fleet) or vendor batch pricing, whichever wins.

**Non-cost factors.** Data governance and residency (advertiser data in prompts), tail latency control, ability to fine-tune and distil, freedom from rate limits during peaks, versus loss of access to the frontier's rapid quality improvements and the real operating burden of GPUs.

**Three-year arc.**

- Year 1: build a thin gateway that every feature calls (routing, logging, eval hooks, cost attribution) so models are swappable. Self-host query rewriting with an inference engine you do not write yourself (vLLM, SGLang or TensorRT-LLM). Exit criterion: cost per thousand queries and quality at parity or better.
- Year 2: move ad copy and summaries if evals pass; add batch enrichment to fill troughs; negotiate API commitments for what remains.
- Year 3: reassess. If open-weight quality has caught up for the agent, consider moving it; if API prices have dropped below self-hosted marginal cost for some tiers, move back. The gateway makes both directions cheap.

The trap to avoid is a binary "build the platform" decision justified by aggregate spend: the volume that justifies self-hosting is concentrated in one or two features, and building for all five front-loads fixed cost against a moving target.

</details>

**Follow-ups:**

- What utilisation would you need for self-hosting the 70B tier to beat the API, and how would you get there?
- How do you prevent the gateway from becoming a bottleneck team?
- What would make you reverse the decision in year 2?

**Red flags:**

- Compares GPU-hour price to API price with no utilisation or fixed-cost term.
- One answer for all workloads.
- Plans to write a custom inference engine from scratch.

#### Q20.26 — Serving strategy in the era of test-time compute
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Reasoning models that "think" for thousands of tokens before answering are now measurably better on your hardest search tasks: complex shopping research queries and agentic comparisons. Leadership wants them in the product. Explain how this changes the economics and architecture of your serving fleet, and what you would put in the two-year plan.

**Listen for:**

- The shift from prefill-heavy to decode-heavy workloads, and what that does to cost, KV memory and latency.
- Order-of-magnitude arithmetic on tokens per query and cost per query.
- Adaptive compute: routing by difficulty, explicit thinking budgets, and only paying for reasoning where it moves the metric.
- Product and SLO redesign: asynchronous or streamed experiences instead of a 300 ms search page.
- Long-term bets: distilling reasoning into smaller models, decode-optimised hardware and serving techniques, evaluation of value per unit of compute.

<details markdown="1">
<summary>Model answer</summary>

**What changes.** A classic RAG answer is maybe 3,000 prompt tokens and 200 output tokens: prefill-dominated, and prefill is compute-bound and efficient. A reasoning query may generate 3,000-10,000 hidden thinking tokens plus the answer. Output tokens cost far more than input tokens to serve, because decode is memory-bandwidth bound and each token re-reads weights and a growing KV cache. Rough comparison on the same model: if a decode token costs about 5-10x an input token in GPU time, the classic query costs about $3{,}000 + 200 \times 7 \approx 4{,}400$ input-token equivalents, while a reasoning query with 5,000 thinking tokens costs about $3{,}000 + 5{,}200 \times 7 \approx 39{,}000$: close to 10x per query, before any multi-step tool use. Latency also moves from hundreds of ms to tens of seconds. And because sequences stay alive longer with growing KV, concurrency per GPU falls, so capacity planning shifts from QPS to concurrent long-lived sequences and KV-gigabytes.

**Principle: buy reasoning only where it pays.** Fewer than a few percent of search queries are hard enough to benefit. The plan is a compute ladder:

1. Cheap path: retrieval, ranking and a small model summary for the vast majority.
2. A difficulty or intent router (itself a small model trained on outcome data) that escalates to reasoning only for queries where offline evaluation shows a lift.
3. Explicit thinking budgets per tier, with early exit when confidence is high; most reasoning models and APIs now expose a budget or effort control.
4. Cache aggressively: popular hard queries (for example "best laptop for video editing under some budget") repeat, so cache final answers and intermediate research with freshness rules.

The decision metric is value per GPU-second: incremental conversion, satisfaction or revenue from the reasoning tier divided by its compute, measured with experiments, not benchmark scores.

**Product and SLO redesign.** Reasoning does not fit a synchronous search results page. Design it as a separate surface: streamed progress, an asynchronous "research this for me" mode, or precomputed answers for head queries generated offline in off-peak hours. Write separate SLOs: time to first visible progress, total completion time, and cost ceiling per session.

**Fleet and architecture bets.**

- Decode efficiency becomes the main lever: speculative decoding (thinking traces are often predictable, so acceptance rates are high), FP8 or lower KV caches, GQA or MLA-style architectures with smaller KV, and disaggregated serving so long decodes do not share GPUs with latency-critical prefill.
- Hardware mix: favour memory bandwidth and capacity per dollar for the reasoning pool; consider a separate pool with its own scheduler and preemption policy.
- Distillation: use the large reasoning model offline to generate traces and train smaller task-specific reasoners. Over two years this is usually the biggest cost lever, often bigger than any kernel optimisation.

**Two-year plan.**

- Months 0-6: experiment with an API or existing open reasoning model on a small slice behind the router; build the value-per-compute measurement and the cost attribution.
- Months 6-12: in-house reasoning pool for the proven use cases, with budgets, caching and speculative decoding; offline precompute for head queries.
- Year 2: distilled small reasoners for the top use cases, retire most large-model online traffic, keep the large model for the long tail and as a teacher.

**Org implications.** Finance needs a cost-per-query budget per surface, not a GPU count; product owns the escalation policy jointly with the inference team; and the evaluation team must measure quality at matched compute, because "better with 10x compute" is not a launch criterion on its own.

</details>

**Follow-ups:**

- How would you train the difficulty router, and how do you avoid it simply learning query length?
- What guardrails stop a runaway agentic loop from burning a large compute budget on one session?
- How do you compare a reasoning model against a non-reasoning model fairly in an A/B test?

**Red flags:**

- Assumes reasoning cost scales like prompt length or treats input and output tokens as equal cost.
- Proposes reasoning for every query on the main search page.
- No measurement of incremental value per unit of compute.

## Case study / design exercise

**Prompt.** Design the serving architecture for a new "semantic search plus answer" feature for a marketplace: a bi-encoder query tower, ANN retrieval over 200M items, a cross-encoder reranker on the top 100, and an optional 8B LLM that writes a grounded 120-token answer for about 10% of queries. Traffic: 6K QPS average, 15K peak. Latency: results p99 under 250 ms; answer TTFT p95 under 800 ms, streaming thereafter. Budget pressure is high: leadership wants a cost per 1K queries number and a plan to halve it within a year.

**Constraints and numbers.**

- Cross-encoder: 110M parameters, 160 tokens per (query, item) pair.
- LLM prompt: about 2,500 tokens (instructions 500, retrieved context 2,000).
- GPU instance cost \$3/hour per H100-class GPU; CPU core \$0.04/hour.
- Query frequency is Zipfian; top 10% of distinct queries cover about 60% of traffic.

**Expected phases.**

1. Latency budget per stage (5 min).
2. Compute and cost estimates per stage (10-15 min).
3. Serving design: batching, caching, placement, LLM tier (10 min).
4. Tail latency and degradation (5 min).
5. Cost-halving plan (5-10 min).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Latency budgeting | Allocates p99 per stage and identifies the critical path | Designs deadlines, hedging and partial results; separates results and answer paths with streaming |
| Cost modelling | Correct FLOPs and GPU counts per stage with utilisation | Sensitivity analysis on cache hit rate, utilisation and LLM traffic share; cost per incremental metric |
| LLM serving | Continuous batching, prefix caching, quantisation | Chunked prefill or disaggregation for interference, speculative or prompt-lookup decoding, admission control and fallbacks |
| Efficiency plan | Distillation and quantisation of the cross-encoder | Cascade redesign, caching strategy, hardware right-sizing, organisational tracking of cost per 1K |
| Reliability | Fallbacks for each stage | Tested degradation tiers with quality and revenue impact quantified |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Latency budget (results path, p99 250 ms).** Query encoding 10 ms; ANN retrieval 25 ms (sharded, hedged); feature and metadata fetch 30 ms; cross-encoder 40 ms; blending and rendering 20 ms; network and slack about 100 ms. The answer path runs asynchronously after reranking and streams into the page, so it does not block results.

**Cross-encoder cost.** $100 \times 160 = 16{,}000$ tokens per query; FLOPs $\approx 2 \times 1.1\times10^8 \times 1.6\times10^4 \approx 3.5\times10^{12}$. At about 350 TFLOPS achieved with FP16/FP8 on H100-class hardware, about 10 ms of GPU time per query, so about 100 QPS per GPU. At 15K peak: 150 GPUs for the reranker alone, plus headroom. Cost per 1K queries at $u \approx 0.4$: $1000 \times 3/(3600 \times 100 \times 0.4) \approx \$0.021$.

**LLM cost.** 600 QPS average answers (10%). Prefill: $2 \times 8\times10^9 \times 2{,}500 = 4\times10^{13}$ FLOPs, about 0.1 GPU-s at 400 TFLOPS. With prefix caching of the 500-token instruction, about 0.08 GPU-s. Decode: 120 tokens; batched at about 64 streams, each step about 10-15 ms (16 GB weights plus KV), so per-answer decode GPU time is roughly $120 \times 12\text{ ms}/64 \approx 0.023$ GPU-s. Total about 0.1 GPU-s per answer, so about 10 answers per GPU-second; 600 QPS average needs about 60 GPUs busy, about 150 with peak and headroom. Per 1K total queries: $0.1 \times 0.1 \times \$3/3600 \times 1000/0.4 \approx \$0.021$, similar to the reranker.

**Other stages.** Query tower on GPU or CPU, ANN on CPU shards: on the order of \$0.003-0.005 per 1K combined.

**Total** about \$0.045-0.05 per 1K queries; at 6K QPS average, about 518M queries/day, about \$25K per day.

**Design details.** Dynamic batching for the query tower; the cross-encoder runs as one batch of 100 pairs per request, with a result cache keyed on (normalised query, item ID, model version) — with 60% of traffic on head queries and a one-hour TTL, cache hit rates of 50%+ are plausible. LLM tier: an open-source engine with paged KV cache, continuous batching, prefix caching, chunked prefill to protect TPOT, FP8 weights, prompt-lookup speculative decoding (answers copy from context). Admission control: if the LLM queue exceeds its budget, skip the answer module for that query. Answers cached for head queries with a freshness TTL.

**Tail and degradation.** ANN shard hedging and partial results; reranker deadline with fallback to bi-encoder order; answer module is optional by design.

**Halving cost in a year.**

1. Result caching for the reranker and answers on head queries: perhaps 30-40% of the reranker and LLM cost.
2. Distil the cross-encoder to a 30-60M model or rerank only the top 50 after a cheaper pre-ranker: about 2x on the remaining reranker cost.
3. Answer routing: a classifier trained on engagement to trigger answers only where users use them, perhaps cutting LLM traffic from 10% to 6%.
4. Smaller fine-tuned LLM (3-4B) for answers if quality holds on the golden set.
5. Fill overnight troughs with batch work to raise fleet utilisation.

Combined, these plausibly bring cost per 1K to about \$0.02, with each step validated by A/B guardrails.

</details>

## Rapid-fire round

1. What is the arithmetic intensity of a BF16 matrix-vector product, roughly?
2. Approximate ridge point of an H100 in BF16?
3. KV cache bytes per token formula?
4. Why does continuous batching beat static batching for LLMs?
5. Expected tokens per target pass in speculative decoding with $\alpha = 0.5$, $\gamma = 3$?
6. Which is usually compute-bound: prefill or decode?
7. What does PagedAttention eliminate?
8. Probability a 50-way fan-out hits at least one shard above its p99?
9. Why can "100% GPU utilisation" be misleading?
10. Which quantisation method folds activation scale into weights?
11. Why is AUC insufficient to validate a quantised ads model?
12. What is the typical extra load from hedging at the p95?
13. Row-wise INT8 embedding size for a 128-d row with FP16 scale and bias?
14. Why is tensor parallelism usually kept within a node?
15. What is Little's law?

<details markdown="1">
<summary>Answers</summary>

1. About 1 FLOP per byte (2 FLOPs per weight, 2 bytes per weight).
2. About 300 FLOP/byte (roughly 990 TFLOPS over 3.35 TB/s).
3. $2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times$ bytes per element.
4. It refills finished slots every decode step, avoiding idle slots and head-of-line blocking by long sequences.
5. $(1 - 0.5^4)/(1 - 0.5) = 1.875$.
6. Prefill.
7. Contiguous max-length reservation of KV memory and the resulting fragmentation and over-allocation.
8. $1 - 0.99^{50} \approx 39\%$.
9. It measures the fraction of time a kernel is running, not the fraction of compute or bandwidth used.
10. SmoothQuant.
11. AUC is invariant to monotone transformations; auctions depend on absolute calibrated pCTR.
12. About 5% of requests are duplicated.
13. $128 + 4 = 132$ bytes (versus 512 in FP32).
14. It needs two all-reduces per layer on the critical path; only high-bandwidth, low-latency intra-node links keep that cheap.
15. Mean concurrency equals arrival rate times mean time in system, $L = \lambda W$.

</details>

## Preparation notes for candidates

- Memorise a handful of hardware numbers (peak BF16 and FP8 FLOPs, HBM bandwidth, HBM capacity, NVLink vs network bandwidth for one or two accelerator generations) and practise turning them into latency and throughput bounds. The roofline and KV cache calculations should take you under two minutes.
- Practise cost per 1K queries with explicit utilisation. Interviewers will ask "what dominates?" and the answer is rarely the model's FLOPs.
- Profile a real service, even a toy one: trace a request through feature fetch, inference and serialisation, and look at p99 rather than means.
- Run an open-source LLM server locally with a small model; vary batch size, prompt length and output length, and watch TTFT and TPOT respond. Try prefix caching and speculative decoding and measure acceptance rates.
- Common traps: optimising the model when the tail is in feature fetch; reporting benchmark throughput at 100% utilisation; validating compression on AUC alone; forgetting that speculative decoding's gains shrink at high batch.

## Further reading

- Williams, Waterman and Patterson, 2009, *Roofline: An Insightful Visual Performance Model for Multicore Architectures* — the mental model behind every compute-versus-memory argument.
- Dean and Barroso, 2013, *The Tail at Scale* — fan-out tail latency, hedged and tied requests.
- Naumov et al., 2019, *Deep Learning Recommendation Model for Personalization and Recommendation Systems* — DLRM and the embedding-dominated recsys workload.
- Gupta et al., 2020, *The Architectural Implications of Facebook's DNN-based Personalized Recommendation* — characterisation of production recommendation inference.
- Hinton, Vinyals and Dean, 2015, *Distilling the Knowledge in a Neural Network* — the distillation objective.
- Dettmers et al., 2022, *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* — emergent activation outliers.
- Xiao et al., 2022, *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* — W8A8 via outlier migration.
- Frantar et al., 2022, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* — second-order weight quantisation.
- Lin et al., 2023, *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* — protecting salient channels.
- Micikevicius et al., 2022, *FP8 Formats for Deep Learning* — E4M3 and E5M2.
- Shoeybi et al., 2019, *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* — tensor parallel partitioning.
- Pope et al., 2022, *Efficiently Scaling Transformer Inference* — partitioning, latency and cost analysis for large-model inference.
- Yu et al., 2022, *Orca: A Distributed Serving System for Transformer-Based Generative Models* — iteration-level scheduling.
- Kwon et al., 2023, *Efficient Memory Management for Large Language Model Serving with PagedAttention* — vLLM.
- Leviathan, Kalman and Matias, 2023, *Fast Inference from Transformers via Speculative Decoding* — speculative decoding and its analysis.
- Chen et al., 2023, *Accelerating Large Language Model Decoding with Speculative Sampling* — the concurrent speculative sampling formulation.
- Cai et al., 2024, *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* — draft-free speculation.
- Zheng et al., 2023, *SGLang: Efficient Execution of Structured Language Model Programs* — RadixAttention prefix caching.
- Agrawal et al., 2024, *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* — chunked prefill.
- Zhong et al., 2024, *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving* — disaggregated serving.
- Dao et al., 2022, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* — IO-aware attention kernels.
