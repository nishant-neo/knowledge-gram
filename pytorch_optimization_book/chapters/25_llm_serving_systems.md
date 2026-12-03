---
title: "25 - LLM Serving Systems"
tags: [inference, serving, kv-cache, llm]
---

# 25. LLM serving systems

[Contents](../README.md) | [Previous: Inference basics](./12_inference_attention_and_quantization.md) | [Next: Production performance](./14_production_performance.md)

If this is your first serving chapter, start by [following one prompt and two generated tokens](./34_inference_optimization_path.md#2-follow-one-prompt-and-two-generated-tokens).

[Chapter 12](./12_inference_attention_and_quantization.md) optimized a model invocation. Now imagine two people sending prompts to the same GPU. One has already received a token and is waiting for the next. The other just arrived with a long prompt. If we finish the long prompt first, we might generate a lot of tokens per second while leaving the first person staring at a stalled response.

The **scheduler** decides which requests get GPU work next. It also has to fit their **key/value (KV) caches** in memory: these hold information about earlier tokens so the model needn't recompute it on every new token. First read a request's timeline to see where delays appear. Then budget cache memory, use that budget to decide which requests can run together, and test the schedule under load. **Goodput** ties the useful rate of serving requests to latency targets, not simply the number of tokens the GPU can emit. Below we use DistServe's per-GPU definition.

This chapter derives the mechanisms modern engines share and gives each a small reference implementation that checks its correctness contract. The references are test oracles, not production engines.

**Validation boundary.** Standard-library blocks run with plain Python 3.9 or newer. PyTorch examples ran with a CPU build of PyTorch 2.15.0 in a Linux VM; the CUDA-only fragment was syntax-checked only. Framework behavior was checked against vLLM, SGLang, and TensorRT-LLM documentation and sources on 2026-12-01; recheck defaults before depending on them. Every latency and throughput number is hypothetical or simulator output, never a measurement.

## The request lifecycle and its metrics

A request is tokenized, queued, admitted, and **prefilled**: one pass over the whole prompt populates its KV cache and produces the first output token. **Decode** iterations then emit one token per running sequence until an end-of-sequence token, a length limit, a stop string, or cancellation. Finishing releases cache memory, but only after device work still reading it has completed ([chapter 11](./11_transfers_streams_and_graphs.md) lifetime rules).

```mermaid
stateDiagram-v2
    [*] --> Waiting: arrival
    Waiting --> Running: admitted, KV blocks available
    Running --> Running: one iteration (prefill chunk or decode token)
    Running --> Preempted: blocks reclaimed under memory pressure
    Preempted --> Waiting: requeued for swap-in or recomputation
    Running --> Finished: EOS, length limit, stop string, or cancel
    Finished --> [*]: blocks released
```

For a request arriving at time $a$ whose $n$ output tokens are emitted at times $t_1,\dots,t_n$:

- **Time to first token**, `TTFT = t_1 - a`, includes queueing and admission, not only prefill.
- **Inter-token latency (ITL)** is the distribution of gaps `t_{i+1} - t_i`, pooled across requests for tail analysis.
- **Time per output token**, `TPOT = (t_n - t_1)/(n - 1)`, is one request's mean gap, so end-to-end latency is `t_n - a = TTFT + (n - 1) TPOT`.
- **Throughput** is completed output tokens or requests per second at a *stated* offered load and length distribution.
- **Goodput**: DistServe defines per-GPU goodput as the maximum request rate served while meeting an SLO-attainment goal (for example, 90% of requests within both TTFT and TPOT objectives), per GPU provisioned.

Put a request on a clock: it arrives at 0 ms and emits at 30, 40, 90, and 100 ms. **Predict:** Is a mean gap below 25 ms enough to rule out a pause over 40 ms? **Check:** TTFT is 30 ms, the gaps are 10, 50, and 10 ms, and TPOT is about 23.3 ms. It meets that mean objective despite the 50 ms stall. Also report ITL percentiles and the maximum gap. A latency **service-level objective** (SLO) states the threshold and how often it must be met. [Chapter 14](./14_production_performance.md) still applies: count rejections and timeouts, condition on lengths, and use open-loop arrivals (send at the planned times rather than waiting for earlier requests to finish).

### Why prefill and decode stress different resources

Apply the [roofline model from chapter 02](./02_hardware_and_cost_models.md#arithmetic-intensity-and-the-roofline). A linear layer with a `K x N` weight stored in `b` bytes per element, processing `T` tokens in one iteration, has arithmetic intensity

$$
I_{\mathrm{linear}}=\frac{2TKN}{b\,(KN+TK+TN)}\approx\frac{2T}{b}\qquad (T\ll K,N).
$$

The weight is read once per iteration regardless of `T`. A 2,000-token BF16 prefill reaches roughly 2,000 FLOP/byte, above the ridge of a **hypothetical** 400 TFLOP/s, 2 TB/s accelerator (200 FLOP/byte), so prefill is typically compute-bound. Decode contributes one token per running sequence, so `T` is the decode batch `B` and intensity is about `B` FLOP/byte: the linear layers need roughly 200 sequences per iteration before compute rather than weight bandwidth limits them. Below that, extra sequences add little time, which is why batching raises decode throughput so effectively.

Decode attention differs because each sequence reads its *own* cache. For context `S`, roughly `4 S H_q d` FLOPs consume `2 S H_kv d b` bytes:

$$
I_{\mathrm{decode\,attn}}\approx\frac{2}{b}\cdot\frac{H_q}{H_{kv}}.
$$

This is independent of batch size and context length: batching amortizes weight reads, not cache reads. In BF16, multi-head attention gives about 1 FLOP/byte and eight query heads per KV head about 8, so decode attention stays bandwidth-bound and its time grows with the cached tokens read per iteration. Prefill attention's intensity grows with `S`.

These are tendencies, not laws: short prompts at small batch can make prefill bandwidth-bound, and huge decode batches approach compute limits. Confirm the regime with a profiler ([chapter 04](./04_profiling_and_diagnosis.md)).

## KV-cache memory is the capacity limit

Each layer stores a key and a value vector per KV head for every cached token:

$$
\text{bytes per token}=2\cdot L\cdot H_{kv}\cdot d_{\mathrm{head}}\cdot b.
$$

Multiply by the tokens resident across running sequences. Unlike weights, this grows with concurrency and context, and it usually decides how many requests can run at once. Tensor parallelism splits attention heads across devices ([chapter 24](./24_tensor_and_pipeline_parallelism.md#attention-heads)), dividing per-device KV bytes as long as there are at least as many KV heads as ranks.

**Multi-head attention (MHA)** has `H_kv = H_q`; **multi-query attention (MQA)** shares one KV head across all query heads; **grouped-query attention (GQA)** shares each KV head within a group. These are training-time decisions (the GQA paper converts MHA checkpoints by uptraining), not serving options.

**KV quantization** stores K and V in fewer bits plus scale metadata, buying capacity and fewer bytes per decode step. It costs representation error aggregated over long contexts, metadata, in-kernel dequantization, and kernel-support dependence. Keys and values have different statistics: KIVI quantizes keys per channel and values per token, and KVQuant adds pre-RoPE key quantization. Validate on long-context tasks, not only perplexity ([chapter 12](./12_inference_attention_and_quantization.md#125-quantization-exchanges-representation-error-for-resource-savings)).

**Standalone standard-library example - hypothetical model and budget.** 40 layers, 40 query heads, head dimension 128; 24 GiB left for KV after weights and workspace; 4,096-token contexts; 16-token blocks.

<!-- book-test: stdlib -->
```python
import math


def kv_bytes_per_token(layers, kv_heads, head_dim, bits, group=None, meta_bytes=0):
    """K and V bytes for one token across all layers, including per-group metadata."""
    if min(layers, kv_heads, head_dim, bits) <= 0 or meta_bytes < 0:
        raise ValueError("shape, bit width, and metadata size must be valid")
    if (head_dim * bits) % 8:
        raise ValueError("this calculator assumes byte-aligned head vectors")
    groups = math.ceil(head_dim / group) if group else 0
    vector_bytes = head_dim * bits // 8 + groups * meta_bytes
    return 2 * layers * kv_heads * vector_bytes


def resident_sequences(budget_bytes, per_token, context, block_size):
    """Whole sequences of `context` tokens that fit when storage is allocated in blocks."""
    blocks_per_sequence = math.ceil(context / block_size)
    total_blocks = budget_bytes // (per_token * block_size)
    return total_blocks // blocks_per_sequence


if __name__ == "__main__":
    GiB, MiB, KiB = 2**30, 2**20, 2**10
    layers, query_heads, head_dim = 40, 40, 128  # hypothetical model
    context, block_size, budget = 4096, 16, 24 * GiB  # hypothetical deployment
    rows = [
        ("MHA bf16", 40, 16, None, 0),
        ("GQA-8 bf16", 8, 16, None, 0),
        ("MQA bf16", 1, 16, None, 0),
        ("GQA-8 fp8 + fp32 scale/vector", 8, 8, head_dim, 4),
        ("GQA-8 int4 + fp16 scale,zero/32", 8, 4, 32, 4),
    ]
    assert kv_bytes_per_token(layers, 40, head_dim, 16) == 2 * 5120 * 40 * 2
    print(f"{'layout':34s} {'KiB/token':>9s} {'MiB/seq':>8s} {'seqs':>5s}")
    for name, kv_heads, bits, group, meta in rows:
        if query_heads % kv_heads:
            raise ValueError("query heads must be a multiple of KV heads")
        per_token = kv_bytes_per_token(layers, kv_heads, head_dim, bits, group, meta)
        fits = resident_sequences(budget, per_token, context, block_size)
        print(
            f"{name:34s} {per_token / KiB:9.2f} "
            f"{per_token * context / MiB:8.1f} {fits:5d}"
        )
```

MHA, GQA-8, and MQA need 800, 160, and 20 KiB per token, so 7, 38, and 307 full-length sequences fit; the MHA figure matches the PagedAttention paper's 13B-model calculation. FP8 with one FP32 scale per vector needs 82.5 KiB (74 sequences). INT4 with a 4-byte scale and zero point per 32 elements needs 50 KiB (122 sequences), not the 40 KiB its bit width suggests. Real sequences are shorter than the maximum and grow, which is why reserving full-length storage wastes memory.

## Paged KV cache

Picture three requests keeping their caches in one memory pool. If each reserves its maximum length, much of that memory may be held for tokens that never arrive. A region can have space inside it that nobody else can use (**internal fragmentation**). And free space may be scattered into holes even when its total size would fit a new reservation (**external fragmentation**). PagedAttention avoids requiring one contiguous region per request; vLLM borrows virtual memory's idea of mapping logical positions to fixed-size physical blocks:

- A **physical pool** of fixed-size blocks, each holding `block_size` tokens of K and V.
- A per-sequence **block table** maps logical block `i` to a physical block; position `p` lives in `table[p // block_size]`, slot `p % block_size`.
- **On-demand allocation** from a **free list** when a sequence's last block fills. Only that last block can be partly empty, so waste is under `block_size` slots per sequence, and equal-sized blocks eliminate external fragmentation.
- **Reference counts** let several tables map one physical block (parallel samples, beam candidates, cached prefixes); a block returns to the free list at count zero.
- **Copy-on-write (COW)**: before writing a shared block, allocate a private one, copy the filled slots, and release the shared reference. Only last blocks are ever written, so full blocks stay shared.

Try a block size of four and a sequence of five cached tokens with block table `[4, 1]`: positions 0–3 use physical block 4, position 4 uses the first slot of physical block 1. **Predict:** After two requests share that sequence, can both write their different next cached token at position 5 into physical block 1, slot 1? **Check:** No. A writer must first copy the shared tail block into a private block and update its own table. The other table still refers to block 1, and the full block 4 need not be copied.

Larger blocks waste more tail slots and share less; smaller blocks lengthen tables and fragment kernel reads. The paper measured this trade-off and chose 16 tokens as vLLM's default at the time.

The attention kernel must now gather K and V through the block table, so PagedAttention is both a memory manager and a kernel. FlashAttention's `flash_attn_with_kvcache` accepts a `block_table` for the same reason; [chapter 22](./22_triton_fused_attention.md) develops fused attention kernels.

**Standalone example - CPU PyTorch, float64, one attention layer with GQA.** A shuffled free list scatters physical blocks. Six sequences with lengths straddling block boundaries receive interleaved writes; decode attention gathers through a padded block table and is compared with SDPA over contiguous caches. A fork plus divergent appends exercises COW; then everything is freed and a tiny pool is exhausted.

```python
import math
import random

import torch
import torch.nn.functional as F


class BlockAllocator:
    """Free list plus reference counts for fixed-size KV-cache blocks."""

    def __init__(self, num_blocks, seed=0):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.free = list(range(num_blocks))
        random.Random(seed).shuffle(self.free)  # scatter physical blocks on purpose
        self.refs = [0] * num_blocks

    def allocate(self):
        if not self.free:
            raise MemoryError("no free KV blocks: preempt, swap, or reject work")
        block = self.free.pop()
        self.refs[block] = 1
        return block

    def share(self, block):
        if self.refs[block] <= 0:
            raise RuntimeError(f"block {block} is not allocated")
        self.refs[block] += 1

    def release(self, block):
        if self.refs[block] <= 0:
            raise RuntimeError(f"double free of block {block}")
        self.refs[block] -= 1
        if self.refs[block] == 0:
            self.free.append(block)


class PagedKVCache:
    """One layer's K/V pool shaped [num_blocks, block_size, kv_heads, head_dim]."""

    def __init__(self, num_blocks, block_size, kv_heads, head_dim, dtype=torch.float64):
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        shape = (num_blocks, block_size, kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype)  # zero-filled: masked reads stay finite
        self.v = torch.zeros(shape, dtype=dtype)
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self.tables = {}
        self.lengths = {}

    def add(self, seq):
        if seq in self.tables:
            raise KeyError(f"sequence {seq!r} already exists")
        self.tables[seq], self.lengths[seq] = [], 0

    def fork(self, parent, child):
        """Share all parent blocks, e.g. for parallel sampling from one prompt."""
        self.add(child)
        for block in self.tables[parent]:
            self.allocator.share(block)
        self.tables[child] = list(self.tables[parent])
        self.lengths[child] = self.lengths[parent]

    def free(self, seq):
        for block in self.tables.pop(seq):
            self.allocator.release(block)
        del self.lengths[seq]

    def append(self, seq, k_token, v_token):
        """Write one token's [kv_heads, head_dim] key/value at the next position."""
        table, position = self.tables[seq], self.lengths[seq]
        slot = position % self.block_size
        if slot == 0:
            table.append(self.allocator.allocate())
        elif self.allocator.refs[table[-1]] > 1:
            shared, private = table[-1], self.allocator.allocate()  # copy-on-write
            self.k[private, :slot] = self.k[shared, :slot]
            self.v[private, :slot] = self.v[shared, :slot]
            self.allocator.release(shared)
            table[-1] = private
        self.k[table[-1], slot] = k_token
        self.v[table[-1], slot] = v_token
        self.lengths[seq] = position + 1


def paged_decode_attention(cache, q, seqs):
    """One query token per sequence: q is [batch, q_heads, head_dim]."""
    batch, q_heads, head_dim = q.shape
    kv_heads = cache.k.shape[2]
    if q_heads % kv_heads or len(seqs) != batch:
        raise ValueError("need q_heads divisible by kv_heads and one query per sequence")
    lengths = torch.tensor([cache.lengths[s] for s in seqs])
    if bool((lengths == 0).any()):
        raise ValueError("every sequence needs at least one cached token")
    max_blocks = max(len(cache.tables[s]) for s in seqs)
    block_table = torch.zeros(batch, max_blocks, dtype=torch.long)  # pads point at block 0
    for row, seq in enumerate(seqs):
        block_table[row, : len(cache.tables[seq])] = torch.tensor(cache.tables[seq])
    span = max_blocks * cache.block_size
    k = cache.k[block_table].reshape(batch, span, kv_heads, head_dim)
    v = cache.v[block_table].reshape(batch, span, kv_heads, head_dim)
    group = q_heads // kv_heads
    k = k.repeat_interleave(group, dim=2)  # query head h reads KV head h // group
    v = v.repeat_interleave(group, dim=2)
    scores = torch.einsum("bhd,bthd->bht", q, k) / math.sqrt(head_dim)
    valid = torch.arange(span)[None, :] < lengths[:, None]
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    return torch.einsum("bht,bthd->bhd", scores.softmax(dim=-1), v)


def contiguous_reference(q_row, keys, values):
    """SDPA over an ordinary contiguous cache for one sequence."""
    group = q_row.shape[0] // keys.shape[1]
    k = keys.repeat_interleave(group, dim=1).transpose(0, 1)[None]
    v = values.repeat_interleave(group, dim=1).transpose(0, 1)[None]
    out = F.scaled_dot_product_attention(q_row[None, :, None, :], k, v, dropout_p=0.0)
    return out[0, :, 0, :]


def check(cache, truth, seqs, q):
    actual = paged_decode_attention(cache, q, seqs)
    for row, seq in enumerate(seqs):
        keys = torch.stack(truth[seq][0])
        values = torch.stack(truth[seq][1])
        expected = contiguous_reference(q[row], keys, values)
        torch.testing.assert_close(actual[row], expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    torch.manual_seed(0)
    block_size, kv_heads, q_heads, head_dim = 4, 2, 4, 8
    cache = PagedKVCache(64, block_size, kv_heads, head_dim)
    targets = {"a": 1, "b": 4, "c": 5, "d": 13, "e": 32, "f": 37}
    truth = {seq: ([], []) for seq in targets}
    for seq in targets:
        cache.add(seq)
    for step in range(max(targets.values())):  # interleaved writes, like decode steps
        for seq, length in targets.items():
            if step < length:
                k_tok = torch.randn(kv_heads, head_dim, dtype=torch.float64)
                v_tok = torch.randn(kv_heads, head_dim, dtype=torch.float64)
                cache.append(seq, k_tok, v_tok)
                truth[seq][0].append(k_tok)
                truth[seq][1].append(v_tok)
    seqs = list(targets)
    check(cache, truth, seqs, torch.randn(len(seqs), q_heads, head_dim, dtype=torch.float64))
    for seq in seqs:  # internal fragmentation is confined to the last block
        waste = len(cache.tables[seq]) * block_size - cache.lengths[seq]
        assert 0 <= waste < block_size

    cache.fork("d", "d2")  # 13 tokens: three full shared blocks plus one partial block
    truth["d2"] = (list(truth["d"][0]), list(truth["d"][1]))
    shared_tail = cache.tables["d"][-1]
    for seq in ("d", "d2"):
        k_tok = torch.randn(kv_heads, head_dim, dtype=torch.float64)
        v_tok = torch.randn(kv_heads, head_dim, dtype=torch.float64)
        cache.append(seq, k_tok, v_tok)
        truth[seq][0].append(k_tok)
        truth[seq][1].append(v_tok)
    assert cache.tables["d"][:3] == cache.tables["d2"][:3]
    assert all(cache.allocator.refs[b] == 2 for b in cache.tables["d"][:3])
    assert cache.tables["d"][-1] != cache.tables["d2"][-1]
    assert shared_tail in (cache.tables["d"][-1], cache.tables["d2"][-1])
    seqs = ["d", "d2", "a", "f"]
    check(cache, truth, seqs, torch.randn(len(seqs), q_heads, head_dim, dtype=torch.float64))

    for seq in list(cache.tables):
        cache.free(seq)
    assert sorted(cache.allocator.free) == list(range(64))
    assert not any(cache.allocator.refs)

    tiny = PagedKVCache(2, 2, kv_heads, head_dim)
    tiny.add("x")
    token = torch.zeros(kv_heads, head_dim, dtype=torch.float64)
    for _ in range(4):
        tiny.append("x", token, token)
    try:
        tiny.append("x", token, token)
    except MemoryError:
        assert tiny.lengths["x"] == 4 and len(tiny.tables["x"]) == 2
    else:
        raise AssertionError("expected the full cache to refuse a fifth token")
    print("paged KV cache matches contiguous SDPA; COW and frees are consistent")
```

This establishes indexing, masking, GQA head mapping, COW, reference-count, and free-list invariants to `1e-12` in float64, not kernel performance. A production kernel streams blocks through on-chip memory instead of materializing the gathered tensor, and never dereferences padded table entries. Here padding points at block 0 and is masked, which is safe only because the pool is zero-initialized: `0 * NaN` would still poison the output.

Typical failure modes are **leaks** (a missed release on cancellation or preemption; assert that every block is free at drain), **use-after-free** (releasing blocks that an in-flight kernel still reads), **stale tables** (the device copy must reflect COW and new allocations before the next kernel), and **wrong positions** (rotary embeddings use logical positions, never physical slots).

## Batching: from requests to iterations

**Static batching** waits for a fixed number of requests; **dynamic batching** ([chapter 12](./12_inference_attention_and_quantization.md#122-batching-improves-utilization-but-can-worsen-tails)) dispatches whatever queued within a maximum wait. Both are *request-level*: membership is fixed until the longest member finishes, so finished sequences idle in their slots and new arrivals wait for the whole batch to drain.

Orca introduced **iteration-level scheduling**: the engine runs one iteration at a time, admitting and retiring requests between iterations. Because requests sit at different positions, Orca's **selective batching** batches token-wise operations such as linear layers over the flattened tokens and handles attention per request; current engines use variable-length, paged attention kernels for the ragged part. vLLM calls this continuous batching; TensorRT-LLM calls it in-flight batching.

Suppose request A finishes in this iteration but B still has five tokens to generate. A queued request C cannot enter a fixed batch with B. At an iteration boundary, a continuous batch can switch from `{A, B}` to `{B, C}` instead—but only if C fits the token and memory budgets. The simulator isolates the scheduling effect before we add that memory constraint.

**Standalone standard-library example - discrete-event simulation, hypothetical step costs.** An iteration costs 8 ms fixed (weight streaming and launches) plus 0.05 ms per prefill token, 0.1 ms per decoding sequence, and 0.06 ms per thousand cached tokens read. Poisson arrivals carry 64-512-token prompts (80%) or 1,024-4,096-token prompts (20%) and 16-256 output tokens. Objectives: TTFT at most 2 s and TPOT at most 50 ms. KV capacity, networking, and preemption are omitted.

<!-- book-test: stdlib -->
```python
import math
import random
from dataclasses import dataclass, field


@dataclass
class Request:
    arrival: float
    prompt: int
    output: int
    prefilled: int = 0
    token_times: list = field(default_factory=list)


@dataclass(frozen=True)
class StepCost:
    """Hypothetical milliseconds for one engine iteration."""

    base: float = 8.0  # weight streaming and launch overhead per iteration
    per_prefill_token: float = 0.05
    per_decode_seq: float = 0.1
    per_1k_context: float = 0.06  # reading cached K/V during decode

    def __call__(self, prefill_tokens, decode_seqs, context_tokens):
        return (
            self.base
            + self.per_prefill_token * prefill_tokens
            + self.per_decode_seq * decode_seqs
            + self.per_1k_context * context_tokens / 1000
        ) / 1000


def workload(rate, count, seed):
    rng, t, requests = random.Random(seed), 0.0, []
    for _ in range(count):
        t += rng.expovariate(rate)
        prompt = rng.randint(1024, 4096) if rng.random() < 0.2 else rng.randint(64, 512)
        requests.append(Request(t, prompt, rng.randint(16, 256)))
    return requests


def request_level(requests, cost, max_batch):
    """Static/dynamic batching: membership is fixed until the longest member ends."""
    t, i = 0.0, 0
    while i < len(requests):
        t = max(t, requests[i].arrival)
        batch = []
        while i < len(requests) and requests[i].arrival <= t and len(batch) < max_batch:
            batch.append(requests[i])
            i += 1
        width = max(r.prompt for r in batch)  # padded rectangular prefill
        t += cost(len(batch) * width, 0, 0)
        for r in batch:
            r.token_times.append(t)
        for step in range(1, max(r.output for r in batch)):
            t += cost(0, len(batch), len(batch) * (width + step))  # finished rows still occupy slots
            for r in batch:
                if len(r.token_times) < r.output:
                    r.token_times.append(t)


def iteration_level(requests, cost, max_seqs, token_budget=None):
    """Continuous batching; with a token budget, long prompts are chunked."""
    t, i, running = 0.0, 0, []
    while i < len(requests) or running:
        while i < len(requests) and requests[i].arrival <= t and len(running) < max_seqs:
            running.append(requests[i])
            i += 1
        if not running:
            t = requests[i].arrival
            continue
        decodes = [r for r in running if r.prefilled == r.prompt]
        budget = math.inf if token_budget is None else token_budget - len(decodes)
        chunks = []
        for r in running:
            if r.prefilled < r.prompt and budget > 0:
                take = min(r.prompt - r.prefilled, budget)
                chunks.append((r, take))
                budget -= take
        context = sum(r.prompt + len(r.token_times) for r in decodes)
        t += cost(sum(take for _, take in chunks), len(decodes), context)
        for r in decodes:
            r.token_times.append(t)
        for r, take in chunks:
            r.prefilled += take
            if r.prefilled == r.prompt:
                r.token_times.append(t)  # the final prefill chunk yields token one
        running = [r for r in running if len(r.token_times) < r.output]


def nearest_rank(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def report(name, requests, ttft_slo, tpot_slo):
    ttft = [r.token_times[0] - r.arrival for r in requests]
    tpot = [(r.token_times[-1] - r.token_times[0]) / max(1, r.output - 1) for r in requests]
    gaps = [b - a for r in requests for a, b in zip(r.token_times, r.token_times[1:])]
    good = sum(f <= ttft_slo and t <= tpot_slo for f, t in zip(ttft, tpot))
    span = max(r.token_times[-1] for r in requests) - min(r.arrival for r in requests)
    tokens = sum(r.output for r in requests)
    print(
        f"{name:22s} {tokens / span:7.0f} {1000 * nearest_rank(ttft, 0.5):7.0f} "
        f"{1000 * nearest_rank(ttft, 0.99):7.0f} {1000 * nearest_rank(tpot, 0.5):6.1f} "
        f"{1000 * nearest_rank(gaps, 0.99):6.1f} {1000 * max(gaps):6.1f} "
        f"{100 * good / len(requests):5.1f}%"
    )


if __name__ == "__main__":
    cost = StepCost()
    print(f"{'policy':22s} {'tok/s':>7s} {'TTFT50':>7s} {'TTFT99':>7s} "
          f"{'TPOT50':>6s} {'ITL99':>6s} {'ITLmax':>6s} {'SLO':>6s}")
    for rate in (2.0, 6.0):
        print(f"-- offered load {rate} requests/s (hypothetical cost model; times in ms)")
        policies = {
            "request-level, B<=16": lambda rs: request_level(rs, cost, 16),
            "continuous, no chunk": lambda rs: iteration_level(rs, cost, 64),
            "continuous, chunk 512": lambda rs: iteration_level(rs, cost, 64, 512),
        }
        for name, run in policies.items():
            requests = workload(rate, 600, seed=7)
            run(requests)
            assert all(len(r.token_times) == r.output for r in requests)
            report(name, requests, ttft_slo=2.0, tpot_slo=0.05)
```

The deterministic output is:

```text
policy                   tok/s  TTFT50  TTFT99 TPOT50  ITL99 ITLmax    SLO
-- offered load 2.0 requests/s (hypothetical cost model; times in ms)
request-level, B<=16       256    1984    4721    9.3   11.2   11.3  50.3%
continuous, no chunk       257      31     287    8.9   25.4  273.4 100.0%
continuous, chunk 512      257      32     386    8.9   34.0   35.0 100.0%
-- offered load 6.0 requests/s (hypothetical cost model; times in ms)
request-level, B<=16       363   59882  113402   13.1   13.6   13.7   1.0%
continuous, no chunk       762      38     492   12.2  122.1  452.9 100.0%
continuous, chunk 512      762      41     486   12.3   35.4   36.1 100.0%
```

These are consequences of the stated model, not predictions. At 2 requests/s every policy keeps up, yet request-level batching has a median TTFT near 2 s, because arrivals wait for the running batch's longest member, and only half the requests meet the objectives. At 6 requests/s it saturates: its queue grows all run, so its TTFT measures instability. Continuous batching sustains both loads.

Unchunked continuous batching hides a cost in ITLmax: an iteration that prefills a 4,096-token prompt stalls every decoding request, for up to 453 ms here, while mean TPOT and the TPOT-based SLO column barely notice.

### Chunked prefill and prefill/decode interference

SARATHI splits prompts into chunks and builds *decode-maximal* batches, one prefill chunk plus as many decodes as fit, so decodes piggyback on compute-bound prefill work. Sarathi-Serve generalizes this into *stall-free* scheduling under a per-iteration token budget: ongoing decodes first, prefill chunks in the remainder. vLLM's V1 tuning guide describes the same policy with its `max_num_batched_tokens` budget (smaller favors ITL, larger favors TTFT); TensorRT-LLM calls the feature chunked context.

In the simulation a 512-token budget bounds the worst gap near 35 ms, at the cost of longer TTFT for long prompts (p99 386 versus 287 ms at the lighter load) and more frequent moderate slowdowns. Real chunking also rereads earlier chunks' KV and runs smaller, less efficient GEMMs. The budget is a dial between TTFT and ITL ([Exercise 4](#exercises)).

### Prefill/decode disaggregation

**DistServe** and **Splitwise** run prefill and decode on separate instances. This removes interference and lets each phase choose its own parallelism, hardware, and pool size; Splitwise argues token generation does not need the newest compute-heavy GPUs, and DistServe optimizes goodput under TTFT and TPOT constraints. The price is moving the cache: a 4,096-token prompt on the GQA-8 model carries 640 MiB of KV, about 27 ms over a **hypothetical** 25 GB/s link unless overlapped with prefill layer by layer. The pools must also be rebalanced as length mixes drift. Disaggregation pays when interference dominates SLO violations and interconnects are fast; at small scale, colocated chunked prefill is simpler.

## Scheduling under memory pressure

Every iteration, the scheduler decides which requests run, how many tokens each processes, and what happens when KV blocks run out. Admission uses budgets:

- **Sequences**: concurrently running sequences (vLLM `max_num_seqs`, TensorRT-LLM `max_batch_size`).
- **Tokens**: tokens processed per iteration (vLLM `max_num_batched_tokens`, TensorRT-LLM `max_num_tokens`).
- **Memory**: free blocks for the new prompt, minus prefix-cache hits, with headroom for running sequences to grow.
- **Queue and deadlines**: shed work whose predicted wait already exceeds the TTFT objective ([chapter 14](./14_production_performance.md#142-why-utilization-amplifies-tails) explains why queues explode near saturation).

*Conservative* admission reserves blocks for the maximum output and never preempts, but strands memory when outputs end early. *Optimistic* admission allocates on demand and relies on preemption when the pool fills.

The fact that a prompt fits now does not mean all admitted requests can grow together. In the four-token example, appending to a private, full tail needs a new block; appending to a shared, partially full tail can also need a block. Count those next writes when choosing headroom, not just how many request slots look empty.

**Preemption** happens when a running sequence needs a block and none is free. The PagedAttention paper serves FCFS and preempts the most recently arrived requests first, evicting all-or-nothing (a partly evicted sequence holds memory it cannot use) and gang-scheduling sequences that may share blocks, such as beam candidates. Recovery takes one of two forms:

- **Swapping** copies blocks to host memory and back: a 2,000-token GQA-8 sequence is 312.5 MiB, about 13 ms each way at a hypothetical 25 GB/s, competing with other transfers.
- **Recomputation** keeps only token ids and later prefills prompt plus generated tokens as one prompt, which the paper notes can be much faster than the original token-by-token decode: about 100 ms for 2,000 tokens under the simulator's hypothetical costs, with no host memory or link traffic. vLLM's V1 documentation names recomputation as the default.

Either way, preserve state outside the cache: generated ids, stop-condition progress, logprob accumulators, and per-request random state if reproducibility matters.

**Fairness and head-of-line blocking.** Under FCFS a long prompt at the head delays many short ones; chunking bounds that delay. Shortest-job-first lowers mean latency but needs length predictions and can starve long requests. Priority classes and per-tenant quotas protect interactive traffic. Preemption can thrash, so monitor preemption counts, which vLLM exposes through metrics and logs.

**Little's law bounds throughput by memory.** Mean occupancy equals throughput times residence time ([chapter 14](./14_production_performance.md#141-latency-is-an-end-to-end-distribution)). With 38 full-length GQA-8 sequences resident and 8 s average residence, completed throughput cannot exceed about `38 / 8 = 4.75` requests/s for that length mix, however fast the kernels are. Faster decode or more resident sequences (GQA, KV quantization, less fragmentation) raise the bound; this is how memory techniques become throughput.

## Prefix caching

Requests often share prefixes: system prompts, few-shot examples, chat history, and agent loops that resend a growing transcript. **Prefix caching** retains processed prompts' KV blocks and maps them into new requests' block tables, skipping that prefill.

vLLM's design document hashes each *full* block from the parent block's hash, the block's token ids, and extra keys such as LoRA identifiers, multimodal input hashes, and an optional cache salt. Chaining matters because K and V at position `p` depend on every earlier token, so identical block tokens after a different prefix are different entries. Lookup walks a request's blocks from the start and stops at the first miss.

**Standalone standard-library example - chain hashing.** Hits require identical tokens, identical positions, and identical extra keys.

<!-- book-test: stdlib -->
```python
import hashlib


def block_hashes(tokens, block_size, extra=()):
    """Chain hashes for full blocks: each covers the parent hash, its tokens, and extras."""
    hashes, parent = [], ""
    for start in range(0, len(tokens) - block_size + 1, block_size):
        block = tuple(tokens[start : start + block_size])
        parent = hashlib.sha256(repr((parent, block, tuple(extra))).encode()).hexdigest()
        hashes.append(parent)
    return hashes


def cached_prefix_blocks(cache, request_hashes):
    """Walk from the first block and stop at the first miss."""
    hits = 0
    for block_hash in request_hashes:
        if block_hash not in cache:
            break
        hits += 1
    return hits


if __name__ == "__main__":
    size = 16
    system = list(range(1000, 1040))  # a hypothetical 40-token shared system prompt
    cache = set(block_hashes(system + [1, 2, 3, 4, 5, 6, 7, 8, 9], size))
    same_prefix = system + [9, 8, 7, 6, 5, 4, 3, 2, 1]
    shifted = [7] + system  # identical tokens at different positions
    edited = system[:3] + [0] + system[4:]  # one token differs inside block zero
    with_adapter = system + [1, 2]
    assert cached_prefix_blocks(cache, block_hashes(same_prefix, size)) == 2
    assert cached_prefix_blocks(cache, block_hashes(shifted, size)) == 0
    assert cached_prefix_blocks(cache, block_hashes(edited, size)) == 0
    assert cached_prefix_blocks(cache, block_hashes(with_adapter, size, ("lora-7",))) == 0
    tail_only = block_hashes(system, size)[1]
    assert tail_only != block_hashes(system[size:], size)[0]  # same tokens, different parent
    print("chain hashing reuses only identical, identically positioned prefixes")
```

**Eviction.** A block whose reference count reaches zero keeps its hash in an LRU free queue, so a later request can revive it; allocation pops the least recently used block and drops its cache entry. vLLM frees a finished request's blocks in reverse order, so a prefix's tail, least likely to be shared, is evicted before its ancestors. SGLang's RadixAttention keeps prefixes in a radix tree and evicts least-recently-used leaves first.

**Correctness conditions.** Reuse is valid only if recomputation would produce the same K and V, up to the numerical caveats under batch invariance:

1. **Identical token ids** through the end of the block. Identical text is not enough: a changed chat template, BOS policy, or tokenizer version changes the ids.
2. **Identical positions.** The same tokens at another offset get different positional encodings; the chain hash enforces this.
3. **Identical K/V producers.** Weights and revision, adapter, KV dtype and scales, and non-text inputs must match; anything that changes K or V belongs in the key.
4. **Sampling independence.** Prompt K/V do not depend on temperature, top-p, or seed, so one prefix serves any sampling settings. The final prompt position's logits are still needed for the first token, so even a full hit runs at least that position.
5. **Isolation and integrity.** Hits are observable through latency, so vLLM offers a per-request cache salt restricting reuse to a trust group. A hash collision would silently return another prefix's KV; vLLM's design note says SHA-256 became the default in v0.11.

## Speculative decoding

A small-batch decode step is limited by reading weights, so scoring several positions in one target pass costs about as much as scoring one. **Speculative decoding** (Leviathan et al.) and **speculative sampling** (Chen et al.) exploit this: a cheap draft model proposes `γ` tokens, the target scores all `γ + 1` positions in one pass, and an acceptance rule keeps a prefix of the proposals plus one token from the target.

Write `p` for the target and `q` for the draft, each conditioned on the prefix plus accepted tokens (Leviathan's letters; Chen et al. swap them):

1. For `i = 1..γ`, accept draft `x_i` with probability `min(1, p(x_i) / q(x_i))`.
2. At the first rejection, sample from `p'(x) = max(0, p(x) - q(x)) / Σ_y max(0, p(y) - q(y))` and stop.
3. If all `γ` drafts are accepted, sample a bonus token from `p`.

**Why the distribution is exact.** At one position, let `β = Σ_y min(p(y), q(y))`. The rejection probability `Σ_y [q(y) - min(p(y), q(y))]` and the normalizer of `p'` both equal `1 - β`, so

$$
P(\text{emit }x)=q(x)\min\!\left(1,\tfrac{p(x)}{q(x)}\right)+(1-\beta)\,p'(x)=\min(p(x),q(x))+\max(0,p(x)-q(x))=p(x).
$$

Induction over positions gives the joint distribution. This is equality in distribution, not sample-for-sample agreement with ordinary sampling, and Chen et al. qualify it as holding "within hardware numerics".

**Expected tokens per verification.** Assuming, as Leviathan et al. do, i.i.d. acceptance with mean rate `α`, accepted drafts form a geometric count capped at `γ`, plus one always-emitted token:

$$
\mathbb{E}[\text{tokens per target pass}]=\sum_{i=0}^{\gamma}\alpha^i=\frac{1-\alpha^{\gamma+1}}{1-\alpha}.
$$

**A cost model.** With `c` the cost of a draft step and `v` the cost of the verification pass, both relative to one ordinary target decode step:

$$
\text{speedup}\approx\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c+v)}.
$$

With `v = 1` this is Leviathan et al.'s walltime improvement factor, valid while the target step is memory-bound. In a busy server, `γ + 1` verification tokens per sequence can make iterations compute-bound, so `v` grows and the benefit shrinks or reverses. Speculation spends spare compute on latency; continuous batching spends it on throughput.

**Greedy variant.** At temperature zero, accept a draft exactly when it equals the target's argmax, and emit the target's argmax at the first mismatch. In exact arithmetic this reproduces greedy decoding; in floating point the multi-position verification kernel can flip near-ties (see batch invariance).

**Standalone standard-library example - exact enumeration with rational arithmetic.** A three-token vocabulary and context-dependent toy models make every draft/accept/reject path enumerable. The script checks exact equality of the first four tokens' distribution for `γ = 1, 2, 3`, checks the expected-token formula where the i.i.d. assumption holds exactly, confirms greedy equivalence, and evaluates the cost model.

<!-- book-test: stdlib -->
```python
from collections import defaultdict
from fractions import Fraction

VOCAB = range(3)


def normalize(weights):
    total = sum(weights)
    return [Fraction(w) / total for w in weights]


def target(prefix):  # p(. | prefix): an arbitrary context-dependent toy model
    h = sum((i + 1) * (t + 2) for i, t in enumerate(prefix))
    return normalize([1 + (h + 2 * x) % 5 for x in VOCAB])


def draft(prefix):  # q(. | prefix): a cheaper, different toy model
    return normalize([1 + (len(prefix) + x * x) % 4 for x in VOCAB])


def speculative_step(prefix, gamma, p_model, q_model):
    """Exact distribution of the tokens emitted by one draft-then-verify step."""
    emitted = defaultdict(Fraction)

    def visit(context, depth, prob):
        new = tuple(context[len(prefix):])
        p = p_model(context)
        if depth == gamma:  # every draft accepted: one bonus token from the target
            for y in VOCAB:
                emitted[new + (y,)] += prob * p[y]
            return
        q = q_model(context)
        residual = [max(Fraction(0), p[y] - q[y]) for y in VOCAB]
        residual_mass = sum(residual)
        for x in VOCAB:
            if q[x] == 0:
                continue
            accept = min(Fraction(1), p[x] / q[x])
            visit(context + (x,), depth + 1, prob * q[x] * accept)
            if accept < 1:  # rejection: resample from norm(max(0, p - q))
                for y in VOCAB:
                    emitted[new + (y,)] += prob * q[x] * (1 - accept) * residual[y] / residual_mass

    visit(tuple(prefix), 0, Fraction(1))
    return emitted


def first_n_tokens_speculative(n, gamma):
    done, frontier = defaultdict(Fraction), {(): Fraction(1)}
    while frontier:
        following = defaultdict(Fraction)
        for seq, prob in frontier.items():
            for tokens, p_step in speculative_step(seq, gamma, target, draft).items():
                longer = seq + tokens
                bucket = done if len(longer) >= n else following
                bucket[longer[:n]] += prob * p_step
        frontier = following
    return dict(done)


def first_n_tokens_target(n):
    dist = {(): Fraction(1)}
    for _ in range(n):
        dist = {s + (y,): pr * target(s)[y] for s, pr in dist.items() for y in VOCAB}
    return dist


def greedy_speculative(n, gamma):
    out, verify_passes = [], 0
    while len(out) < n:
        proposal = []
        for _ in range(gamma):
            q = draft(out + proposal)
            proposal.append(max(VOCAB, key=lambda y: (q[y], -y)))
        verify_passes += 1  # one target pass scores all gamma + 1 positions
        for i in range(gamma + 1):
            p = target(out + proposal[:i])
            best = max(VOCAB, key=lambda y: (p[y], -y))
            if i == gamma or proposal[i] != best:
                out += proposal[:i] + [best]
                break
    return out[:n], verify_passes


def greedy_target(n):
    out = []
    for _ in range(n):
        p = target(out)
        out.append(max(VOCAB, key=lambda y: (p[y], -y)))
    return out


def speedup(alpha, gamma, draft_cost, verify_cost=1.0):
    """Expected tokens per step over step cost, in units of one target decode step."""
    tokens = gamma + 1 if alpha == 1 else (1 - alpha ** (gamma + 1)) / (1 - alpha)
    return tokens / (gamma * draft_cost + verify_cost)


if __name__ == "__main__":
    for gamma in (1, 2, 3):
        assert first_n_tokens_speculative(4, gamma) == first_n_tokens_target(4)
    p_fixed = normalize([5, 3, 2])  # context-independent: acceptance is i.i.d.
    q_fixed = normalize([2, 3, 5])
    alpha = sum(min(a, b) for a, b in zip(p_fixed, q_fixed))
    for gamma in range(1, 6):
        step = speculative_step((), gamma, lambda _: p_fixed, lambda _: q_fixed)
        expected = sum(len(tokens) * pr for tokens, pr in step.items())
        assert expected == (1 - alpha ** (gamma + 1)) / (1 - alpha)
    tokens, passes = greedy_speculative(40, gamma=3)
    assert tokens == greedy_target(40)
    print(f"exact target distribution preserved; alpha={alpha}; greedy used {passes} target passes for 40 tokens")
    for a, g, c, v in [(0.8, 4, 0.05, 1.0), (0.8, 4, 0.05, 1.5), (0.5, 4, 0.05, 1.0), (0.5, 8, 0.2, 1.0)]:
        print(f"alpha={a} gamma={g} draft={c} verify={v}: modeled speedup {speedup(a, g, c, v):.2f}")
```

The greedy run needs 25 target passes for 40 tokens. Modeled speedups are 2.80 for `α = 0.8, γ = 4, c = 0.05`; 1.98 if verification costs 1.5 decode steps; 1.61 at `α = 0.5`; and 0.77, a slowdown, for `α = 0.5, γ = 8, c = 0.2`. The check discriminates: resampling from `p` instead of `p'` breaks equality, and dropping the bonus token, which preserves the distribution, fails the expected-token assertion.

**Self-drafting variants** avoid a separate draft model. **Medusa** adds decoding heads that predict several future tokens and verifies candidate continuations together with tree-structured attention; its optional *typical acceptance* raises acceptance but no longer reproduces the target distribution exactly, so know which rule a deployment uses. **EAGLE** drafts at the target's second-to-top-layer feature level, also fed the token sequence advanced by one step, and preserves the target distribution. vLLM also lists n-gram drafting, which copies continuations from the context.

Speculation complicates serving: rejected positions' KV must be discarded (shorten the length, release blocks beyond it), accepted counts make iterations ragged, graph capture must cover verification shapes, and acceptance rates depend on domain and temperature, so measure them on real traffic.

## Decode-time kernels and runtime overhead

### Split-KV attention for long contexts

A decode kernel with one program per (sequence, query head) launches only `B x H_q` programs, possibly too few to occupy the device while each streams a long cache serially. **Split-KV** (flash-decoding) partitions the cache length into chunks processed in parallel, each producing a partial output and log-sum-exp, then merges them. The FlashAttention README describes this under "Optimize for inference": KV loading is split across thread blocks, and a separate kernel combines results. It pays off when batch times heads is small relative to the device's parallelism and contexts are long; with large decode batches the ordinary grid already fills the device, and partial writes plus the combine pass become overhead. [Chapter 22](./22_triton_fused_attention.md#variants-and-their-index-changes) gives the kernel-side index changes; here we check only the merge algebra and its numerical consequence. With chunk-normalized outputs $o_j$ and log-sum-exp values $\ell_j$:

$$
o=\sum_j\frac{e^{\ell_j}}{\sum_k e^{\ell_k}}\,o_j.
$$

**Standalone example - CPU PyTorch.** Split-KV merging is checked against unsplit attention in float64, float32 results for different split counts are compared bitwise, and a host-synchronization-free sampler is checked statistically.

```python
import math

import torch


def attention_reference(q, k, v):
    """q: [heads, d]; k, v: [tokens, heads, d]."""
    scores = torch.einsum("hd,thd->ht", q, k) / math.sqrt(q.shape[-1])
    return torch.einsum("ht,thd->hd", scores.softmax(dim=-1), v)


def split_kv_attention(q, k, v, num_splits):
    """Attend to KV chunks independently, then merge with log-sum-exp weights."""
    if not 1 <= num_splits <= k.shape[0]:
        raise ValueError("need between one split and one split per cached token")
    scale = 1 / math.sqrt(q.shape[-1])
    partial_out, partial_lse = [], []
    for k_chunk, v_chunk in zip(k.tensor_split(num_splits), v.tensor_split(num_splits)):
        scores = torch.einsum("hd,thd->ht", q, k_chunk) * scale
        row_max = scores.amax(dim=-1, keepdim=True)
        weights = (scores - row_max).exp()
        denom = weights.sum(dim=-1, keepdim=True)
        partial_out.append(torch.einsum("ht,thd->hd", weights, v_chunk) / denom)
        partial_lse.append(row_max + denom.log())
    lse = torch.cat(partial_lse, dim=-1)  # [heads, splits]
    merge = (lse - lse.logsumexp(dim=-1, keepdim=True)).exp()
    return torch.einsum("hs,shd->hd", merge, torch.stack(partial_out))


def sample_without_host_sync(probs, generator=None):
    """Exponential race: argmax(p_i / E_i) selects i with probability p_i."""
    noise = torch.empty_like(probs).exponential_(1, generator=generator)
    return (probs / noise).argmax(dim=-1)


if __name__ == "__main__":
    torch.manual_seed(0)
    q = torch.randn(8, 64, dtype=torch.float64)
    k = torch.randn(1000, 8, 64, dtype=torch.float64)
    v = torch.randn(1000, 8, 64, dtype=torch.float64)
    expected = attention_reference(q, k, v)
    for splits in (1, 2, 3, 7, 64):
        actual = split_kv_attention(q, k, v, splits)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    q32, k32, v32 = q.float(), k.float(), v.float()
    one_split = split_kv_attention(q32, k32, v32, 1)
    for splits in (4, 16, 64):
        other = split_kv_attention(q32, k32, v32, splits)
        torch.testing.assert_close(other, one_split, rtol=1e-5, atol=1e-6)
        diff = (other - one_split).abs().max().item()
        print(f"fp32 splits={splits:2d}: bitwise equal={torch.equal(other, one_split)}, max |diff|={diff:.2e}")

    probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    generator = torch.Generator().manual_seed(1)
    draws = sample_without_host_sync(probs.expand(200_000, 4).contiguous(), generator)
    freq = torch.bincount(draws, minlength=4).double() / draws.numel()
    torch.testing.assert_close(freq, probs.double(), rtol=0, atol=5e-3)
    print("split-KV merge matches; exponential-race sampler frequencies", freq.tolist())
```

On the validation VM, every float32 split count agreed with the one-split result to about `1e-7` but not bitwise. That is the mechanism behind batch variance: a kernel that chooses its split count from batch size and occupancy can return different bits for the same request depending on what else is running.

### CUDA graphs and torch.compile for decode

A decode iteration launches many small kernels, and at small batch their CPU launch cost can rival GPU time. CUDA graphs replay a captured launch sequence ([chapter 11](./11_transfers_streams_and_graphs.md#114-cuda-graphs-replay-an-execution-not-python)) but need fixed shapes and stable addresses. Engines therefore allocate the KV pool once, so cache growth is data in block tables rather than new allocations; keep token ids, positions, block tables, and lengths in static device buffers updated in place; capture graphs for a set of batch-size buckets; and pad each running batch to the next captured size. Padding wastes compute, and more buckets cost capture time and graph-pool memory. vLLM's README lists both piecewise and full CUDA-graph execution.

`torch.compile` ([chapter 08](./08_torch_compile.md)) fuses elementwise chains such as normalization, rotary embedding, activations, and sampling arithmetic. `mode="reduce-overhead"` *requests* CUDA graphs through CUDAGraph Trees; it does not guarantee them. In the inspected PyTorch 2.15 source, Inductor skips graphs for a compiled function that mutates an ordinary eager tensor input, logging "skipping cudagraphs due to mutated inputs", and the step silently runs with normal launches. A preallocated cache passed as an argument, as a tensor or a list of tensors, falls into exactly this trap, because every decode step writes into it. Inputs that Dynamo treats as static are exempt: parameters and buffers of an `nn.Module`, and tensors marked with `torch._dynamo.mark_static_address`. PyTorch's gpt-fast reference registers its cache as module buffers and compiles its one-token decode function with `mode="reduce-overhead", fullgraph=True`. Python scalars such as temperature can become guards that trigger recompilation, so pass them as tensors and bucket shapes deliberately ([chapter 08](./08_torch_compile.md#85-dynamic-shapes-and-bucketing-are-competing-resource-policies)).

**Integration fragment - CUDA only, not executed here.** It assumes that `model.decode_step(tokens, positions, block_tables, seq_lens)` writes new K/V into `model.kv_cache.k` and `model.kv_cache.v` in place and returns `[batch, vocab]` logits. The cache module is attached to the model before compilation. All arguments live in device buffers for one batch bucket and are refilled with `copy_` between steps, outside the compiled function, and `temperature` is a `[batch]` tensor.

```python
import torch


class PagedKVPool(torch.nn.Module):
    """Owns the preallocated pool, so Dynamo treats it as a static input."""

    def __init__(self, layers, num_blocks, block_size, kv_heads, head_dim, dtype, device):
        super().__init__()
        shape = (layers, num_blocks, block_size, kv_heads, head_dim)
        self.register_buffer("k", torch.zeros(shape, dtype=dtype, device=device))
        self.register_buffer("v", torch.zeros(shape, dtype=dtype, device=device))


def decode_step(model, tokens, positions, block_tables, seq_lens, temperature, is_greedy):
    logits = model.decode_step(tokens, positions, block_tables, seq_lens).float()
    probs = torch.softmax(logits / temperature.clamp_min(1e-5)[:, None], dim=-1)
    noise = torch.empty_like(probs).exponential_(1)
    sampled = (probs / noise).argmax(dim=-1)
    return torch.where(is_greedy, logits.argmax(dim=-1), sampled)


# Before compiling: model.kv_cache = PagedKVPool(...). If the cache must stay a plain
# tensor argument, call torch._dynamo.mark_static_address(t) on each cache tensor instead.
compiled_decode = torch.compile(decode_step, mode="reduce-overhead", fullgraph=True)
```

Verify replay; do not assume it. Run warmup and a few steps with `TORCH_LOGS="perf_hints,cudagraphs"`, and treat any "skipping cudagraphs due to ..." line as a failure. In 2.15 that message comes from the `cudagraphs` log artifact, and naming both artifacts keeps it visible. Then confirm graph launches in a profiler trace ([chapter 04](./04_profiling_and_diagnosis.md)). Validate as in chapter 11: compare with eager execution for every bucket, clone outputs before the next replay overwrites them, and time capture and compilation separately from steady-state steps.

### Sample on the device

Host-side sampling forces a device-to-host synchronization (`.item()`, `.tolist()`) every iteration, serializing CPU scheduling with GPU execution. Keep temperature, top-k/top-p filtering, penalties, and sampling on the device, and copy only token ids asynchronously into a pinned buffer for streaming. The exponential race above samples exactly without the host: for independent `E_i ~ Exp(1)`, `argmax_i p_i / E_i = argmin_i E_i / p_i`, and `E_i / p_i` is exponential with rate `p_i`, so index `i` wins with probability `p_i / Σ p` (equivalent to Gumbel-max; gpt-fast uses this form). Reproducible per-request sampling needs a random stream per request, not one global generator.

### Batch invariance: why outputs change with batch composition

PyTorch's numerical-accuracy notes warn that a batched computation need not be bitwise identical to the same computation on a slice. Servers change batch composition every iteration, so one prompt with one seed can produce different logits depending on its neighbors: GEMM tiling and split-K choices depend on token count, split-KV choices on batch size and context, chunk boundaries and prefix-cache hits change computation order, and speculative verification scores several positions per kernel. The differences are tiny, but greedy decoding amplifies them at near-ties: once one token differs, the continuation diverges.

Either accept batch variance and test for it properly (next section), or use *batch-invariant* kernels whose per-row reduction order does not depend on batch size, for example a fixed split *size* instead of an occupancy-chosen split count, and pay their performance cost. Determinism ([chapter 14](./14_production_performance.md#145-correctness-determinism-is-not-measurement-reproducibility)) is a different property: it gives the same bits for the same inputs *and* batch, while invariance gives a row the same bits regardless of its batch.

## Build or adopt a serving engine

At a stable conceptual level, current documentation describes:

- **vLLM**: PagedAttention-based KV management, continuous batching, chunked prefill, prefix caching, CUDA graphs and `torch.compile` integration, weight and KV quantization, speculative decoding, tensor/pipeline/data/expert parallelism, prefill/decode disaggregation, and an OpenAI-compatible server.
- **SGLang**: a runtime with RadixAttention prefix reuse and a frontend language for multi-call LLM programs (its paper also introduces compressed finite-state machines for structured output); its documentation covers speculative decoding, structured outputs, quantization, LoRA, expert and pipeline parallelism, and prefill/decode disaggregation.
- **TensorRT-LLM**: NVIDIA's GPU-specific library with custom attention/GEMM/MoE kernels, in-flight batching, paged KV cache, chunked context, quantization, speculative decoding, and prefill/decode disaggregation behind a PyTorch-based Python LLM API, integrating with Triton Inference Server and Dynamo.

Build your own for research on scheduling or memory management, unsupported architectures, a minimal embedded decoder, or reference oracles like this chapter's. A production engine means owning per-accelerator kernels, a memory manager, a scheduler, streaming, cancellation, metrics, model loaders, and support for each new model family; most teams should adopt and invest in evaluation.

**Evaluation checklist.**

1. **Output equivalence.** Compare teacher-forced logits with a trusted reference on fixed prompts, using tolerances chosen in advance for the dtype ([chapter 07](./07_precision_and_amp.md)). Measure greedy agreement and the top-1 margin at each first divergence. Run task evaluations including long-context slices, and evaluate quantization as a separate intervention.
2. **Determinism caveats.** Expect variation with batch composition, chunk size, prefix-cache state, and speculation. If the product needs batch invariance, test that mode under load. Per-request seeds do not imply bitwise reproducibility.
3. **SLO-based load testing.** Use open-loop arrivals ([chapter 14](./14_production_performance.md#143-reproduce-arrivals-not-just-average-requests-per-second)) with realistic length distributions and prefix sharing. Report TTFT, ITL, and end-to-end percentiles, maximum ITL, rejections, and preemptions, and sweep offered load to find the goodput knee instead of quoting peak throughput.
4. **Capacity.** Record KV capacity in tokens, memory left after weights, graphs, and workspace, and behavior at exhaustion.
5. **Operations.** Measure cold start (loading, compilation, capture), cancellation, failure and tenant isolation, metrics, upgrade cadence, hardware coverage, and licensing.
6. **Provenance.** Record the engine version and every scheduler, cache, compile, and quantization setting in the deployment manifest ([chapter 14](./14_production_performance.md#146-turn-an-experiment-into-a-guarded-deployment)).

## Exercises

1. A model has 32 layers, 8 KV heads, and head dimension 128, with an FP8 KV cache and negligible scale metadata. How many tokens fit in 10 GiB? With 16-token blocks, how many 3,000-token sequences fit, and how many slots does each waste?
2. A modified `append` skips COW: after `fork`, both sequences write directly into their shared partial last block. Which sequence produces wrong attention outputs, and would the chapter's check detect it?
3. For `α = 0.6` and draft cost `c = 0.1`, compute the modeled speedup for `γ = 2, 3, 4, 8` with `v = 1`. Which `γ` is best? What happens to the best case if verification costs `v = 1.6` because the server is already compute-bound?
4. Run the simulator's continuous policy with token budgets 128 and 2,048 at 6 requests/s. Predict the direction of TTFT p99 and ITLmax before running, then explain the results.
5. Two requests share a 1,000-token system prompt. Request A uses LoRA adapter `x`. Request B uses no adapter, but its chat template inserts one extra whitespace token at position 3. How many prefix blocks can each reuse from a cache populated by an adapter-free request with the original template?
6. A release test compares greedy outputs at batch size 1 with outputs under continuous batching and finds that 3% of prompts diverge. Is the engine broken? Design the investigation.

### Solutions

<details markdown="1">
<summary>Solution 1</summary>

Per token: `2 x 32 x 8 x 128 x 1 = 65,536` bytes (64 KiB), so 10 GiB holds 163,840 tokens, or 10,240 blocks. Each 3,000-token sequence needs `ceil(3000 / 16) = 188` blocks, so 54 sequences fit, each wasting `188 x 16 - 3,000 = 8` slots. Reserving an 8,192-token maximum per request would admit only 20.

</details>

<details markdown="1">
<summary>Solution 2</summary>

Both sequences write slot `13 % 4 = 1` of the same physical block, so the second write overwrites the first. The first writer now attends to the other sequence's newest key and value and is wrong; the last writer looks correct. The chapter's script catches it twice: the assertion that the two last blocks differ fails, and `check` against independent contiguous caches fails for the first writer.

</details>

<details markdown="1">
<summary>Solution 3</summary>

Expected tokens are 1.96, 2.176, 2.3056, and about 2.4748. Dividing by `γ c + 1` gives 1.63, 1.67, 1.65, and 1.37, so `γ = 3` is narrowly best. With `v = 1.6` they fall to 1.09, 1.15, 1.15, and 1.03: most of the benefit disappears once verification is not nearly free. Holding `v` fixed is itself optimistic when compute-bound, so measure `v` as a function of `γ` at the production batch size.

</details>

<details markdown="1">
<summary>Solution 4</summary>

Smaller budgets spread prefills over more iterations: ITLmax falls and long-prompt TTFT rises; larger budgets do the reverse. In this hypothetical model, 128 tokens gives TTFT p50/p99 of about 266/1,370 ms and ITLmax about 17 ms; 2,048 gives 38/414 ms and about 113 ms; 512 sits between (41/486 ms, about 36 ms). Real per-chunk overheads, omitted here, shift the optimum.

</details>

<details markdown="1">
<summary>Solution 5</summary>

Neither reuses anything. The adapter identifier is part of request A's keys because an adapter can change K and V, even though its tokens match. In request B, block 0 differs and the chain hash propagates that to every later block; the rest of the prompt is also shifted by one position. Make templates token-identical across clients and put variable content after the shared prefix. A cache populated by adapter-`x` requests would serve A.

</details>

<details markdown="1">
<summary>Solution 6</summary>

Not necessarily. Compare teacher-forced logits from both configurations on the same token sequences. If differences are at numerical-noise level and each first divergence occurs at a tiny top-two margin, this is batch variance: judge it with task metrics, or adopt batch-invariant kernels if bitwise stability is required. A divergence at a large margin, or grossly different logits, indicates a bug such as a wrong block table, position offset, mask, stale cache entry, or missed COW. Bisect by disabling prefix caching, chunking, and speculation one at a time.

</details>

## Summary

LLM serving is memory management and scheduling wrapped around a model. Prefill is usually compute-bound; decode is usually bandwidth-bound, and its attention stays so at any batch size. The KV cache, `2 L H_kv d b` bytes per token, bounds concurrency and, through Little's law, throughput. Paging with reference counts and copy-on-write makes that memory usable and shareable; iteration-level scheduling, chunked prefill, admission budgets, and preemption turn it into goodput. Prefix caching and speculative decoding skip work only under precise correctness conditions, which this chapter's oracles check exactly. Split-KV, CUDA graphs, compilation, and device-side sampling remove overhead but make outputs depend on batch composition. Judge any engine by equivalence tests and SLO-based load tests, not peak throughput.

## Official reading

- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023.
- Yu et al., [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), OSDI 2022.
- Agrawal et al., [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369), and [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310), OSDI 2024.
- Zhong et al., [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670), OSDI 2024; Patel et al., [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/abs/2311.18677), ISCA 2024.
- Leviathan, Kalman, and Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), ICML 2023; Chen et al., [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318).
- Cai et al., [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774); Li et al., [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077).
- Shazeer, [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150); Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), EMNLP 2023.
- Liu et al., [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750), ICML 2024; Hooper et al., [KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/abs/2401.18079), NeurIPS 2024.
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) and Dao, [FlashAttention-2](https://arxiv.org/abs/2307.08691); the [FlashAttention repository README](https://github.com/Dao-AILab/flash-attention/blob/main/README.md) documents split-KV inference ("Optimize for inference"), `flash_attn_with_kvcache`, and paged KV support.
- Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104), and the [SGLang documentation](https://docs.sglang.io/).
- vLLM documentation sources: [automatic prefix caching design](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md) and [optimization and tuning](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md) (preemption, chunked prefill); the [vLLM repository](https://github.com/vllm-project/vllm).
- TensorRT-LLM: [paged attention, in-flight batching, and scheduling](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/paged-attention-ifb-scheduler.md).
- PyTorch: [numerical accuracy notes, v2.9.0](https://github.com/pytorch/pytorch/blob/v2.9.0/docs/source/notes/numerical_accuracy.rst) (batched versus sliced computation) and the [gpt-fast reference decoder](https://github.com/meta-pytorch/gpt-fast/blob/main/generate.py) (compiled decode step, synchronization-free sampling, speculative decoding).
