---
title: "17 - Transformers and LLM Internals"
tags: [interviews, transformers, llm, attention, positional-encoding, kv-cache, flashattention, moe, scaling-laws, ssm]
---

# 17. Transformers and LLM internals

[Contents](../README.md) | [Previous: Search query understanding and relevance](./16_search_query_understanding_and_relevance.md) | [Next: LLM training and alignment](./18_llm_training_and_alignment.md)

> *Every architectural trick in a transformer is a receipt for a bill someone else paid in memory bandwidth.*

## Why this matters at Staff and Principal level

Every system this team builds now has a transformer somewhere in its critical path: the bi-encoder that embeds queries, the cross-encoder that reranks, the generative retriever that decodes document identifiers, the sequence model that turns a user's last thousand actions into an embedding, and increasingly a decoder LLM that rewrites queries or judges relevance. A Staff engineer cannot treat that block as an opaque `AutoModel.from_pretrained`. When p99 latency doubles after a context-length bump, when an embedding model silently degrades on SKUs, when a "7B" model will not fit the batch you budgeted, the root cause lives in the internals: attention's quadratic term, KV-cache bytes, the tokenizer's fertility on your catalogue, the RoPE base frequency.

What this chapter really tests is whether a candidate can move fluidly between three altitudes: the *equation* (why $\sqrt{d_k}$, why RoPE gives relative position, why online softmax is exact), the *hardware* (bytes moved per FLOP, HBM versus SRAM, what decode is bound by), and the *system* (which backbone to pick for an embedding model, whether to bet on MoE or SSMs, what a context-length promise costs the serving fleet). Senior candidates usually own one altitude. Staff candidates connect two. Principal candidates make decisions at the third altitude that remain correct because they are grounded in the first two.

The plateau we see most often: candidates who can recite "attention is $O(n^2)$" and "Chinchilla says 20 tokens per parameter" but cannot compute the KV cache of a model they deploy, cannot explain why FlashAttention is faster despite doing *more* FLOPs, and cannot say why the industry abandoned Chinchilla-optimal training for production models within eighteen months of the paper. Those are not trivia gaps; they are the gaps that produce mis-sized clusters and missed launch dates.

The thing nobody tells you is that most "model quality" incidents in retrieval stacks that use transformers are actually *interface* incidents: tokenizer mismatches, truncation at a token limit nobody measured, pooling choices that disagree between training and serving, position-encoding extrapolation beyond the trained range. Internals knowledge is how you find those in an hour instead of a quarter.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Depth of mechanism | Explains attention, multi-head, residual stream, LayerNorm; knows RoPE exists | Derives $\sqrt{d_k}$ scaling, RoPE relativity, online softmax, KV-cache formula; counts parameters of a Llama-style block by hand | Reasons about which mechanisms are load-bearing versus incidental and predicts how they interact with new hardware and objectives |
| Quantitative fluency | Knows "training is about 6N FLOPs per token" | Computes training budget, KV bytes, attention-versus-MLP FLOP share at a given context, and MFU from first principles | Turns those numbers into fleet, roadmap and cost decisions; spots when a vendor or paper number is implausible |
| Trade-off reasoning | Picks a known architecture for a task | Chooses MHA versus GQA versus MLA, dense versus MoE, encoder versus decoder for a retrieval task with explicit cost and quality arguments | Sets multi-year architectural bets (SSM hybrids, MoE, in-house foundation model) with exit criteria and hedges |
| Production judgement | Fine-tunes and deploys a model | Anticipates tokenizer, truncation, pooling and context-extension failure modes; designs evals that catch them | Builds org-level guardrails: tokenizer governance, context-length SLAs, architecture review standards |
| Influence | Owns a model | Owns a model family used by several teams | Shapes how the company consumes and builds foundation models across search, recommendation and ads |

## Primer: what you must own

This primer walks through the inside of a modern large language model, from a single decoder block up to scaling laws and the choice of architecture for retrieval. It starts with the block itself (attention, positions, normalisation, the feed-forward layer), then moves to the numbers you must be able to compute on a whiteboard (KV cache size, parameters, FLOPs), then to efficiency and long context (FlashAttention, sparse and sliding attention, mixture of experts, state space models), and ends with scaling, in-context learning, tokenisation and encoder-versus-decoder choices for search. Every section opens with the idea in one sentence and a small worked example before any formula appears. If a formula looks dense, read the plain-language text around it first; every symbol is defined where it is introduced.

### 1. The block, in one picture

**The idea in one sentence.** A modern decoder block reads from a shared "residual stream" vector, lets attention mix information across positions and a feed-forward network transform information within each position, and adds both results back into that stream.

**Building intuition.** Think of the residual stream as a shared whiteboard, one per token position. Every layer walks up to the whiteboard, reads a normalised copy of what is there, does some work, and writes its result back by *adding* to the board. Nothing ever erases the board; layers only add notes. Attention is the layer that can look at other tokens' whiteboards and copy useful notes across. The feed-forward network (FFN) only looks at its own token's board and rewrites what is written there.

A tiny worked example. Suppose for one token the stream holds $x = (1.0, 2.0)$. Attention reads a normalised copy and produces the update $(0.5, -0.5)$, so the stream becomes $h = (1.5, 1.5)$. The FFN then reads a normalised copy of $h$ and produces $(0.2, 0.1)$, giving $y = (1.7, 1.6)$. The original $x$ is still "inside" $y$; each sublayer only nudged it. This additive structure is what lets gradients flow straight from the loss back to the first layer.

**The formula.** A modern decoder block (Llama-family, Mistral, Qwen, DeepSeek dense layers) is:

$$
h = x + \mathrm{Attn}(\mathrm{RMSNorm}(x)), \qquad y = h + \mathrm{FFN}_{\mathrm{SwiGLU}}(\mathrm{RMSNorm}(h))
$$

Here $x$ is the residual stream entering the block, $h$ is the stream after the attention sublayer, $y$ is the stream leaving the block, $\mathrm{RMSNorm}$ is the normalisation in Section 8, $\mathrm{Attn}$ is causal attention (Sections 2 and 3) and $\mathrm{FFN}_{\mathrm{SwiGLU}}$ is the gated feed-forward network in Section 9.

The diagram below shows the same block as a data flow. Note the two "add to residual" nodes: both have a direct line from the stream that skips the sublayer.

```mermaid
flowchart TD
    X[residual stream x] --> N1[RMSNorm]
    N1 --> QKV[Q K V projections]
    QKV --> R[RoPE on Q and K]
    R --> A[causal attention with GQA]
    A --> O[output projection]
    O --> P1[add to residual]
    X --> P1
    P1 --> N2[RMSNorm]
    N2 --> F[SwiGLU FFN]
    F --> P2[add to residual]
    P1 --> P2
    P2 --> Y[next block]
```

**Why this framing matters.** The residual stream is the central object. Every sublayer reads from it through a normalisation and writes back by addition. That framing makes most design choices obvious:

- **Normalisation placement** controls gradient flow along the residual path (Section 8).
- **Attention** moves information *between positions*: it is the only place where token 5 can learn anything about token 2.
- **The FFN** transforms information *within a position* and is where most parameters and most factual recall live (Section 10 shows the FFN holds over 80% of non-embedding parameters).

**A common confusion.** People sometimes describe a transformer as "a stack of attention layers". In parameter terms it is mostly a stack of FFNs, with attention acting as the routing layer that moves information between positions so the FFNs have something to work on.

### 2. Scaled dot-product attention and why $\sqrt{d_k}$

**The idea in one sentence.** Attention scores each earlier token by the dot product of a query and a key, turns the scores into weights with softmax, and averages the value vectors; dividing scores by $\sqrt{d_k}$ keeps the softmax from saturating at initialisation.

**Building intuition.** Think of attention as a soft lookup table. Each position asks a question (the query $q$), every position advertises what it contains (the key $k$), and every position offers content to copy (the value $v$). A good match between question and advertisement gives a high score, and the output is a weighted blend of the values.

Now look at the size of those scores. If each of the $d_k$ components of $q$ and $k$ is roughly a random number with mean 0 and variance 1, the dot product is a sum of $d_k$ such products. Sums of independent terms add their variances, so the score has variance $d_k$ and standard deviation $\sqrt{d_k}$. For $d_k = 128$, that is about 11.3.

A worked example. Suppose one query sees three keys whose raw scores are $(22, 11, 0)$, which is a typical spread of about one standard deviation apart when $d_k = 128$.

- **Without scaling.** Softmax gives weights proportional to $e^{22}, e^{11}, e^{0}$. Relative to the largest, the others are $e^{-11} \approx 0.0000167$ and $e^{-22} \approx 0$. The output is essentially one-hot on the first key, and the other keys receive almost no gradient.
- **With scaling.** Divide by $\sqrt{128} \approx 11.31$ to get $(1.94, 0.97, 0)$. Then $e^{1.94} = 6.96$, $e^{0.97} = 2.64$, $e^{0} = 1$, summing to $10.6$, so the weights are about $(0.66, 0.25, 0.09)$. Every key now gets a useful share of the gradient.

**The formula.**

$$
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

Here $Q$, $K$ and $V$ are matrices whose rows are the query, key and value vectors of every position, $d_k$ is the dimension of each query and key, $QK^\top$ is the matrix of all pairwise scores, and $M$ is the mask ($0$ or $-\infty$). In a causal decoder, $M$ is $-\infty$ wherever a query would look at a future key, so after softmax those weights become exactly 0.

**The variance argument, step by step.** If the components of $q$ and $k$ are independent with mean $0$ and variance $1$, then:

1. Each product $q_i k_i$ has mean $0$ and variance $1$.
2. The score $q^\top k = \sum_{i=1}^{d_k} q_i k_i$ is a sum of $d_k$ independent such terms, so it has mean $0$ and variance $d_k$.
3. Without scaling, logits have standard deviation $\sqrt{d_k}$ (about 11 for $d_k=128$), and the softmax saturates to near one-hot.

Saturation kills learning because of the softmax Jacobian, the matrix of derivatives of the output probabilities $p$ with respect to the logits:

$$
\frac{\partial p}{\partial s} = \mathrm{diag}(p) - pp^\top
$$

Here $p$ is the vector of softmax outputs and $s$ the vector of logits. When $p$ is nearly one-hot, say $p = (1, 0, 0)$, every entry of $\mathrm{diag}(p) - pp^\top$ is close to zero, so gradients vanish for every key except the argmax, and even that one gets almost nothing. Dividing by $\sqrt{d_k}$ restores unit variance at initialisation.

**A common confusion.** The $\sqrt{d_k}$ fix is an initialisation-time argument. Nothing stops trained logits from growing as the weights in $W_Q$ and $W_K$ grow. That is why large models add **QK-norm** (normalising queries and keys before the dot product) or **logit soft-capping** (passing logits through a scaled $\tanh$ so they cannot exceed a bound) to prevent **attention-entropy collapse**, where attention becomes nearly one-hot during training and the run destabilises.

### 3. Multi-head, MQA, GQA, MLA

**The idea in one sentence.** Splitting attention into many heads lets the model track several relationships at once, and the variants MQA, GQA and MLA share or compress the keys and values across heads to shrink the memory that dominates decoding cost.

**Building intuition.** Multi-head attention (MHA) splits $d_{\text{model}} = n_h d_h$ into $n_h$ heads, each with its own $W_Q, W_K, W_V$ slices, so different heads can attend to different relations (one might track syntax, another the previous mention of a name) at the same FLOP cost as one wide head. With $d_{\text{model}} = 8192$ and $n_h = 64$, each head works in $d_h = 128$ dimensions.

During autoregressive decoding, the model generates one token at a time. For each new token it must re-read the stored keys and values of every previous token: the **KV cache**. The dominant cost is not FLOPs but reading the KV cache from HBM (high-bandwidth memory, the GPU's main memory). So the question becomes: how many key and value vectors must we store per token?

A worked example with $n_h = 64$ query heads and $d_h = 128$, counting elements stored per token per layer (one key plus one value per KV head):

| Variant | KV heads stored | Elements per token per layer | Reduction vs MHA |
| --- | --- | --- | --- |
| MHA | 64 | $2 \times 64 \times 128 = 16{,}384$ | 1x |
| GQA, $n_{kv} = 8$ | 8 | $2 \times 8 \times 128 = 2{,}048$ | 8x |
| MQA | 1 | $2 \times 1 \times 128 = 256$ | 64x |

The diagram below shows how GQA groups query heads around shared KV heads. With 64 query heads and 8 KV groups, each KV head serves 8 query heads.

```mermaid
flowchart LR
    subgraph Group1
        Q1[query heads 1 to 8] --> KV1[shared K and V head 1]
    end
    subgraph Group2
        Q2[query heads 9 to 16] --> KV2[shared K and V head 2]
    end
    subgraph GroupN
        Q8[query heads 57 to 64] --> KV8[shared K and V head 8]
    end
    KV1 --> C[KV cache: 8 heads instead of 64]
    KV2 --> C
    KV8 --> C
```

**The variants in detail.** Variants shrink that cache:

- **MQA** (multi-query attention, Shazeer, 2019): all query heads share one K and one V head. Cache shrinks by $n_h$; quality degrades measurably and training can be less stable.
- **GQA** (grouped-query attention, Ainslie et al., 2023): $n_{kv}$ groups, each shared by $n_h / n_{kv}$ query heads. Llama-2-70B and Llama-3 use $n_{kv}=8$ with $n_h=64$: 8x cache reduction with near-MHA quality. GQA can be "uptrained" from an MHA checkpoint by mean-pooling K/V heads (averaging the 8 original K heads of a group into one, and likewise for V) and continuing training on a small fraction of the original compute.
- **MLA** (multi-head latent attention, DeepSeek-V2, 2024): compress K and V jointly into a low-rank latent vector and cache only that latent plus a small position key.

**MLA, step by step.** For token $t$ with residual vector $x_t$, MLA computes

$$
c^{KV}_t = W^{DKV} x_t
$$

Here $c^{KV}_t$ is the compressed latent of width $d_c$ (512 in DeepSeek-V2), and $W^{DKV}$ is a down-projection matrix. Keys and values for every head are later recovered by up-projections $W^{UK}$ and $W^{UV}$ applied to the latent.

1. **Cache the latent, not the heads.** Only $c^{KV}_t$ (512 elements) and a small decoupled RoPE key (64 dims, written $d_h^R$) are stored per token per layer.
2. **Absorb the up-projections.** Because a query-key score is $q^\top W^{UK} c$, the product of $W_Q$ and $W^{UK}$ can be pre-multiplied into one matrix. Likewise $W^{UV}$ can be absorbed into the output projection $W_O$. So at inference attention runs directly against the latent, and full keys and values are never materialised.
3. **Why the decoupled RoPE key exists.** RoPE (Section 6) applies a position-dependent rotation to the key. That rotation sits between $W_Q$ and $W^{UK}$, and because it differs for every position it would block the absorption trick. So position is carried by a separate small key of 64 dims that does get RoPE, while the latent stays position-free.

The numbers: cache per token per layer is $d_c + d_h^R = 512 + 64 = 576$ elements versus $2 n_h d_h = 2 \times 128 \times 128 = 32{,}768$ for the equivalent MHA (DeepSeek-V2 uses 128 heads of width 128). That is about 57x smaller, roughly GQA with 2.25 groups (since $2 \times 2.25 \times 128 = 576$), while the paper reports quality at or above MHA.

**Trade-offs.**

| Variant | Cache size | Quality | Notes |
| --- | --- | --- | --- |
| MHA | Largest | Baseline | Fine for encoders and training-only use |
| MQA | Smallest | Measurably worse, less stable | Good when cache dominates everything |
| GQA | Middle, tunable by $n_{kv}$ | Near MHA | Industry default for dense models |
| MLA | About GQA-2.25 | At or above MHA, per paper | Extra projection complexity, decoupled RoPE |

### 4. KV cache: the formula you must be able to write

**The idea in one sentence.** Every generated or prompt token leaves behind one key and one value vector per KV head in every layer, and the total size of that cache decides how many sequences fit on a GPU, and therefore what each token costs to serve.

**Building intuition.** Picture a library where each new token must glance at an index card for every earlier token. The cards cannot be thrown away while the sequence is alive, so the stack grows linearly with sequence length and with the number of sequences you serve at once. GPU memory left over after the weights is the shelf space for those stacks.

A small worked example before the big one. A Llama-3-8B-shaped model has 32 layers, 8 KV heads and $d_h = 128$, stored in bf16 (2 bytes per element). Per token it stores $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes, or 128 KiB. A 4,000-token conversation therefore holds about 500 MiB of cache.

**The formula.** Per token, each layer stores one key and one value vector per KV head:

$$
\text{bytes per token} = 2 \times n_{\text{layers}} \times n_{kv} \times d_h \times b
$$

Here the leading 2 counts one key and one value, $n_{\text{layers}}$ is the number of layers, $n_{kv}$ is the number of KV heads (equal to $n_h$ for MHA, smaller for GQA, 1 for MQA), $d_h$ is the head dimension, and $b$ is bytes per element (2 for bf16, 1 for fp8).

**The 70B worked example.** For a Llama-3-70B-shaped model ($n_{\text{layers}}=80$, $n_{kv}=8$, $d_h=128$, bf16):

$$
2 \times 80 \times 8 \times 128 \times 2 = 327{,}680 \text{ bytes} = 320 \text{ KiB per token}
$$

Scaling that up:

- An 8K-token sequence holds 2.5 GiB of cache.
- A 128K-token sequence holds 40 GiB.
- A batch of 32 sequences at 8K holds 80 GiB, a full H100 by itself, before the 140 GB of bf16 weights.

The same model with full MHA ($n_{kv}=64$) would need 2.5 MiB per token, eight times more.

The chain below shows why this one formula ends up setting the price of every token.

```mermaid
flowchart LR
    A[model shape: layers, KV heads, head dim, dtype] --> B[bytes per token]
    B --> C[cache per sequence = bytes per token x length]
    C --> D[max batch that fits in GPU memory]
    D --> E[decode throughput]
    E --> F[cost per token]
```

**Why it matters in practice.** This single formula decides max batch size, hence decode throughput, hence cost per token. Decoding is memory-bandwidth-bound: each step reads all weights and all cached keys and values once, so a larger batch amortises the weight reads over more tokens. If the cache is so large that only a few sequences fit, throughput collapses. Every lever in this chapter that shrinks the cache (GQA, MLA, fp8 cache, sliding windows) is ultimately a cost lever. [Chapter 20](./20_efficient_inference_and_serving.md) covers paging, quantisation and batching of the cache in serving systems.

**A common confusion.** The cache grows with tokens, not with parameters. A model with fewer parameters but MHA can need more cache per token than a bigger GQA model: Llama-2-7B (32 layers, 32 MHA heads, $d_h=128$) needs $2 \times 32 \times 32 \times 128 \times 2 = 524{,}288$ bytes, or 512 KiB per token, which is more than the 320 KiB of the 70B GQA model.

### 5. Positional information

**The idea in one sentence.** Attention by itself cannot tell word order apart, so position must be injected, either by adding a position vector to each token, by rotating queries and keys, or by biasing attention scores by distance.

**Building intuition.** Attention is **permutation-equivariant**: if you shuffle the input tokens, the outputs are shuffled the same way but otherwise unchanged. "Dog bites man" and "man bites dog" would produce the same set of vectors. Position must be injected.

Four families of solution, each with a small example:

- **Sinusoidal absolute** (Vaswani et al., 2017): add a fixed vector of sines and cosines to each embedding.

$$
PE_{(p,2i)} = \sin(p/10000^{2i/d}), \qquad PE_{(p,2i+1)} = \cos(p/10000^{2i/d})
$$

Here $p$ is the position, $i$ indexes pairs of dimensions, and $d$ is the model width. For position $p = 1$ and the first pair ($i = 0$), the encoding is $(\sin 1, \cos 1) = (0.841, 0.540)$; later pairs use slower frequencies. These vectors are added to embeddings. A fixed offset is a linear map of the encoding (shifting position by $k$ rotates each sine-cosine pair by a fixed angle), but relative position is only *indirectly* available after the dot product mixes content and position terms.

- **Learned absolute** (BERT, GPT-2): a table of $L_{\max}$ vectors, one per position, learned like word embeddings. Simple, cannot extrapolate past $L_{\max}$ at all: there is simply no row for position 513 in a 512-row table. This is why BERT-family embedders have a hard 512-token ceiling.
- **RoPE** (rotary position embedding, Su et al., 2021): rotate each 2-D pair of $q$ and $k$ by an angle proportional to position. The derivation is in Section 6.
- **ALiBi** (attention with linear biases, Press et al., 2022): no embedding at all; add a static bias $-m_h \cdot (i - j)$ to the attention logit for query $i$, key $j$, with head-specific slopes $m_h$ in a geometric sequence ($2^{-8/n_h}, 2^{-16/n_h}, \dots$). With $n_h = 8$ heads the slopes are $1/2, 1/4, \dots, 1/256$. For the head with slope $0.5$, a key 10 tokens back gets a bias of $-5$, which multiplies its softmax weight by $e^{-5} \approx 0.007$ relative to an identical key at the current position.

**Trade-offs.** ALiBi extrapolates gracefully in perplexity because it is a recency prior: far tokens are always penalised, so longer inputs look much like shorter ones. But that same prior hurts long-range retrieval inside the context, because a fact 50,000 tokens back is pushed down regardless of how relevant it is. ALiBi has been largely displaced by RoPE plus scaling tricks (Section 7).

| Method | Where position enters | Extrapolation past training length | Main weakness |
| --- | --- | --- | --- |
| Sinusoidal absolute | Added to embeddings | Weak in practice | Relative position only indirect |
| Learned absolute | Added to embeddings | None, hard ceiling at $L_{\max}$ | 512-token limit in BERT-family |
| RoPE | Rotation of q and k | Needs scaling tricks | Out-of-range angles for slow pairs |
| ALiBi | Bias on attention logits | Graceful in perplexity | Recency prior hurts long-range retrieval |

### 6. RoPE derivation

**The idea in one sentence.** RoPE rotates each pair of query and key dimensions by an angle proportional to the token's position, so that when a query and a key are compared, only the *difference* in their positions survives.

**Building intuition.** Picture two clock hands. The query's hand is turned by an amount set by its position; so is the key's. When you compare the two hands, what matters is the angle *between* them, and that angle depends only on how far apart the positions are, not on where both sit in the document. Moving both tokens 100 places later turns both hands by the same extra amount and leaves the angle between them unchanged.

A worked example in 2-D. Let $q = k = (1, 0)$ and use a rotation rate of $\theta = 0.5$ radians per position.

- Query at position $m = 3$, key at $n = 1$: the query is rotated by $1.5$ rad and the key by $0.5$ rad. Their dot product is $\cos(1.5 - 0.5) = \cos(1.0) = 0.540$.
- Query at $m = 10$, key at $n = 8$: rotations of $5.0$ and $4.0$ rad. Dot product $\cos(1.0) = 0.540$ again.

Same offset of 2 positions, same score, even though the absolute positions differ.

**The derivation.** We want functions $f_q(x, m)$ and $f_k(x, n)$ such that the inner product depends only on content and the offset $m-n$:

$$
\langle f_q(q, m), f_k(k, n) \rangle = g(q, k, m-n)
$$

Here $f_q$ and $f_k$ inject position into the query and key, $m$ and $n$ are the positions of query and key, and $g$ is some function that sees only the content vectors and the offset.

Step 1: in 2-D, identify a vector with a complex number. Take $f(q, m) = q\, e^{i m \theta}$, which rotates $q$ by angle $m\theta$. Step 2: the real inner product of two 2-D vectors equals the real part of one complex number times the conjugate of the other. So

$$
\mathrm{Re}\!\left[f(q,m)\, \overline{f(k,n)}\right] = \mathrm{Re}\!\left[q \bar{k}\, e^{i(m-n)\theta}\right]
$$

which depends on $m-n$ only. Here $\bar{k}$ is the complex conjugate of $k$, and the positional factors $e^{im\theta}$ and $e^{-in\theta}$ combine into $e^{i(m-n)\theta}$.

Step 3: as a real matrix this is a rotation $R_{m\theta}$, and $R_{m\theta}^\top R_{n\theta} = R_{(n-m)\theta}$. So $(R_{m\theta} q)^\top (R_{n\theta} k) = q^\top R_{(n-m)\theta} k$, a function of the offset only.

Step 4: for $d_h$ dimensions, split into $d_h/2$ pairs and give pair $i$ its own frequency

$$
\theta_i = b^{-2i/d_h}, \quad i = 0, \dots, d_h/2 - 1
$$

Here $b$ is the base, $b = 10000$ originally (Llama 3 uses $500{,}000$), and $\theta_i$ is the angle pair $i$ turns per position.

**Fast and slow pairs.** Pair $i$ has wavelength

$$
\lambda_i = 2\pi b^{2i/d_h}
$$

which is the number of tokens it takes to complete one full turn. For $b=10^4$ and $d_h=128$:

- The first pair ($i=0$) has $\theta_0 = 1$ and wavelength $2\pi \approx 6$ tokens: it rotates quickly, encoding fine local order.
- The last pair ($i=63$) has wavelength $2\pi \times 10^{4 \times 126/128} \approx 2\pi \times 8{,}660 \approx 54{,}000$ tokens: it rotates slowly, acting almost like absolute position.

Like the hands of a clock, the fast pairs tell you the seconds and the slow pairs tell you the hours.

**Useful properties.**

- RoPE is applied to $q$ and $k$ only, never $v$, and it is multiplicative, so it does not pollute the residual stream with position vectors.
- Summed over pairs, the expected magnitude of the logit's position-dependent part decays with $\lvert m-n \rvert$, giving a soft long-range decay: far tokens are mildly harder to attend to, without ALiBi's hard penalty.

**A common confusion.** RoPE does not make a model work at any length. Positions beyond the training length produce rotation angles the slow pairs never saw. Section 7 is about exactly this problem.

### 7. Context extension

**The idea in one sentence.** To run a RoPE model beyond its training length, you rescale positions or frequencies so that the slow-rotating pairs stay within the angles they saw in training, ideally while leaving the fast pairs untouched.

**Building intuition.** A model trained to length $L$ sees out-of-distribution rotation angles beyond $L$ for its low-frequency pairs: those pairs never completed a full period during training. Take $b = 10^4$, $d_h = 128$, $L = 8{,}192$. The slowest pair has a wavelength of about 54,000 tokens, so in training it only ever turned through about $8{,}192 / 54{,}000 \approx 15\%$ of a circle. At position 30,000 it would be at 55% of a circle, an angle the model has never seen. The fast pairs, with wavelengths of a few tokens, have seen every angle thousands of times and are fine.

**The methods, in historical order.**

- **Position Interpolation (PI)** (Chen et al., 2023): replace position $m$ with $m \cdot L / L'$ for target length $L' = sL$, where $s$ is the extension factor. Example: $L = 4{,}096$, $L' = 16{,}384$, so $s = 4$, and token 10,000 is treated as position 2,500. All angles stay in the trained range. Cost: high-frequency pairs get squeezed too, so adjacent tokens become harder to distinguish (neighbours now differ by a quarter of the angle they used to); needs about 1,000 fine-tuning steps to recover.
- **NTK-aware scaling** (community, 2023): instead of scaling positions, raise the base so that the lowest frequency is interpolated by $s$ and the highest is untouched:

$$
b' = b \cdot s^{d_h/(d_h-2)}
$$

Here $b'$ is the new base. Check: $\theta'_{d_h/2-1} = b'^{-(d_h-2)/d_h} = \theta_{d_h/2-1}/s$, so the slowest pair now rotates $s$ times more slowly, while $\theta_0 = b'^0 = 1$ is unchanged. Example: $b = 10^4$, $d_h = 128$, $s = 4$ gives $b' = 10^4 \times 4^{1.016} \approx 40{,}900$. NTK-aware scaling works zero-shot better than PI; it slightly over-extrapolates intermediate frequencies.

- **NTK-by-parts and YaRN** (Peng et al., 2023): treat each pair by its wavelength relative to $L$. If $\lambda_i \ll L$ (many full rotations seen) leave it alone; if $\lambda_i > L$ interpolate fully by $s$; ramp linearly in between. YaRN adds an attention temperature, scaling logits by $1/t$ with

$$
\sqrt{1/t} = 0.1 \ln s + 1
$$

because interpolation raises attention entropy over longer contexts (more keys compete, so the distribution flattens). For $s = 4$, $\sqrt{1/t} = 0.1 \times 1.386 + 1 = 1.139$, so logits are multiplied by about $1.30$. Llama 3.1's "llama3" rope scaling is a by-parts scheme in the same family.

- **Base-frequency increase plus long-context continued training**: the production default now. Pretrain at 8K with a large base, then a dedicated long-context phase at 32K to 128K with upweighted long documents.

The decision rule used by NTK-by-parts and YaRN for each frequency pair looks like this.

```mermaid
flowchart TD
    A[RoPE pair i with wavelength lambda] --> B[compare wavelength with training length L]
    B -->|much shorter than L| C[leave frequency unchanged]
    B -->|longer than L| D[interpolate fully by factor s]
    B -->|in between| E[ramp linearly between the two]
    C --> F[apply attention temperature]
    D --> F
    E --> F
    F --> G[extended context model]
```

**Trade-offs.**

| Method | What changes | Fine-tuning needed | Weakness |
| --- | --- | --- | --- |
| PI | All positions divided by $s$ | About 1,000 steps | Squeezes fast pairs, blurs local order |
| NTK-aware | Base raised to $b'$ | Works zero-shot | Over-extrapolates middle frequencies |
| NTK-by-parts, YaRN | Per-pair treatment plus temperature | Little | More hyperparameters |
| Larger base plus long-context training | Base and data | Dedicated training phase | Costs compute, but production default |

**The catch.** Perplexity is a terrible proxy for long-context *use*. A model can have flat perplexity at 128K and still fail needle-retrieval or multi-hop questions past 32K, because perplexity is dominated by local next-token prediction that never needs distant tokens. Evaluate with retrieval-style probes (needle variants, RULER by Hsieh et al., 2024) at the lengths you will serve.

### 8. Normalisation: pre-LN, post-LN, RMSNorm

**The idea in one sentence.** Where you put the normalisation decides whether gradients have a clean highway from the loss to every layer, and RMSNorm shows that rescaling, not re-centring, is the part of LayerNorm that matters.

**Building intuition.** The two placements differ in one detail: whether the normalisation sits *on* the residual path or *beside* it.

- **Post-LN** (original transformer, BERT): $x_{l+1} = \mathrm{LN}(x_l + F(x_l))$. The sum is normalised, so every layer's output passes through a LayerNorm before reaching the next layer. There is no untouched path from the loss to early layers.
- **Pre-LN** (GPT-2 onward): $x_{l+1} = x_l + F(\mathrm{LN}(x_l))$, plus a final LN before the output head. Only the sublayer's *input* is normalised; the residual addition is untouched.

Here $x_l$ is the residual stream entering layer $l$, $F$ is the sublayer (attention or FFN), and $\mathrm{LN}$ is LayerNorm.

The diagram contrasts the two layouts.

```mermaid
flowchart LR
    subgraph PostLN
        A1[x] --> B1[sublayer]
        A1 --> C1[add]
        B1 --> C1
        C1 --> D1[LayerNorm on the main path]
        D1 --> E1[next layer]
    end
    subgraph PreLN
        A2[x] --> N2[LayerNorm on a side branch]
        N2 --> B2[sublayer]
        A2 --> C2[add]
        B2 --> C2
        C2 --> E2[next layer with clean identity path]
    end
```

**What the theory says.** Xiong et al. (2020, *On Layer Normalization in the Transformer Architecture*) showed that at initialisation post-LN has large expected gradients near the output layers, which is why it needs learning-rate warmup and is fragile at depth. Pre-LN keeps an un-normalised identity path from every layer to the loss, so gradients are well-scaled and warmup can be short.

**Trade-offs.** The price of pre-LN: the residual stream's norm grows with depth, since every layer adds to it and nothing shrinks it, so later layers contribute relatively less (their update is a smaller fraction of a bigger vector). Some studies find post-LN reaches slightly better final quality when it trains at all. Fixes on top of pre-LN include DeepNorm-style residual scaling, sandwich norms (a norm both before and after the sublayer), and QK-norm (Section 2).

**RMSNorm.** RMSNorm (Zhang and Sennrich, 2019) drops mean-centering and bias:

$$
\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \odot g
$$

Here $x$ is the input vector of width $d$, $\epsilon$ is a small constant for numerical safety, $g$ is a learned per-dimension gain, and $\odot$ is element-wise multiplication.

A worked example with $x = (3, 4)$ and $g = (1, 1)$. The mean of squares is $(9 + 16)/2 = 12.5$, its square root is $3.54$, so the output is $(0.85, 1.13)$. The direction is kept and the scale is fixed. LayerNorm would first subtract the mean 3.5 to get $(-0.5, 0.5)$, then divide by the standard deviation 0.5 to get $(-1, 1)$, which throws away the fact that both entries were positive.

**Why it matters in practice.** RMSNorm gives the same quality in practice, with one fewer reduction (no mean to compute) and fewer parameters (no bias). Re-centering turned out not to be what made LayerNorm useful; re-scaling was.

### 9. SwiGLU FFN

**The idea in one sentence.** SwiGLU replaces the plain "expand, apply ReLU, project back" feed-forward layer with two parallel expansions, one of which acts as a soft gate on the other.

**Building intuition.** In a classic FFN, each hidden unit computes a feature and a fixed nonlinearity decides how much of it passes. In a gated FFN, one projection computes a *candidate* feature and a second projection decides, per token, how much of that candidate to let through. It is the difference between a fixed filter and a dimmer switch that the input itself controls.

The gate uses SiLU (also called Swish), defined as $\mathrm{SiLU}(z) = z \cdot \sigma(z)$ where $\sigma$ is the logistic sigmoid. A worked example for one hidden unit:

- If the gate pre-activation is $z = 2$, then $\mathrm{SiLU}(2) = 2 \times 0.881 = 1.76$. With a candidate value of $3$ from the other projection, the unit outputs $1.76 \times 3 = 5.29$.
- If $z = -2$, then $\mathrm{SiLU}(-2) = -2 \times 0.119 = -0.24$, and the same candidate gives $-0.71$: the gate mostly shuts the unit off.

The output depends on the *product* of two learned projections of the input, which is the "multiplicative interaction" a plain ReLU FFN lacks.

**The formula.**

$$
\mathrm{FFN}(x) = W_2\left(\mathrm{SiLU}(W_1 x) \odot W_3 x\right)
$$

Here $x$ is the normalised input of width $d$, $W_1$ (gate) and $W_3$ (up projection) map it to width $d_{ff}$, $\odot$ multiplies element by element, and $W_2$ projects back down to width $d$.

This is a gated linear unit (Shazeer, 2020, *GLU Variants Improve Transformer*) with three matrices instead of two.

**Keeping the parameter count fair.** A classic ReLU FFN with hidden width $4d$ has two matrices of size $d \times 4d$, so $8d^2$ parameters. SwiGLU has three matrices of size $d \times d_{ff}$, so $3 d\, d_{ff}$ parameters. Setting $3 d\, d_{ff} = 8 d^2$ gives

$$
d_{ff} \approx \tfrac{8}{3} d
$$

For Llama-7B, $d=4096$ gives $\tfrac{8}{3} \times 4096 \approx 10{,}923$, which Llama rounds up to $d_{ff}=11008$ (a multiple of 256, friendlier to GPU kernels).

**Why it matters in practice.** The gate gives multiplicative interactions that consistently improve perplexity at fixed compute. Nobody has a fully satisfying theory for why; take the empirical win.

### 10. Parameters and FLOPs

**The idea in one sentence.** You can count a transformer's parameters from its shape in a few lines, and from that count estimate the compute for a forward pass ($2N$ per token), a training step ($6N$ per token), and an entire training run ($6ND$).

**Building intuition.** Every weight in a matrix multiply is used once per token: one multiply and one add. So a model with $N$ weights does about $2N$ floating-point operations (FLOPs) per token on the forward pass. A 7B model does about 14 billion FLOPs to produce one token. The backward pass must compute two things per weight, the gradient with respect to the layer's input (to keep backpropagating) and the gradient with respect to the weight itself (to update it), so it costs about twice the forward. Forward plus backward is therefore about $2N + 4N = 6N$ per training token.

**Counting parameters per layer.** Per Llama-style layer with GQA:

$$
P_{\text{attn}} = 2 d \cdot n_h d_h + 2 d \cdot n_{kv} d_h, \qquad P_{\text{ffn}} = 3 d\, d_{ff}
$$

Here $d$ is the model width, $n_h$ and $n_{kv}$ are the numbers of query and KV heads, $d_h$ is the head dimension and $d_{ff}$ is the FFN hidden width. The first attention term covers $W_Q$ and $W_O$ (each $d \times n_h d_h$); the second covers $W_K$ and $W_V$ (each $d \times n_{kv} d_h$). The FFN term covers the three SwiGLU matrices.

**Worked example: a 70B-shaped model.** Take $d = 8192$, $n_h = 64$, $n_{kv}=8$, $d_h=128$, $d_{ff}=28672$, 80 layers.

1. Attention: $2 \times 8192 \times 8192 + 2 \times 8192 \times 1024 = 134.2\text{M} + 16.8\text{M} \approx 151\text{M}$.
2. FFN: $3 \times 8192 \times 28672 \approx 705\text{M}$.
3. Per layer: about $856\text{M}$; across 80 layers, about $68.5\text{B}$.
4. Embeddings and untied head add $2 \times V \times d$, where $V$ is the vocabulary size: 0.5B for $V=32\text{K}$, 2.1B for $V=128\text{K}$.

Note the FFN holds over 80% of non-embedding parameters ($705 / 856 \approx 82\%$).

**Forward FLOPs and the attention term.** Forward FLOPs per token $\approx 2N$ (one multiply and one add per weight), plus attention-score FLOPs that Kaplan et al. estimate as $2\, n_{\text{layers}}\, n_{\text{ctx}}\, d_{\text{attn}}$. Here $n_{\text{ctx}}$ is the context length and $d_{\text{attn}} = n_h d_h$ is the total attention width. This term covers computing $QK^\top$ and multiplying by $V$, which have no weights and so are not counted in $2N$.

**Training cost.** Backward costs about twice the forward (gradients with respect to activations and to weights), so training is $\approx 6N$ per token, and a full run costs

$$
C \approx 6 N D
$$

Here $C$ is total training FLOPs, $N$ is the parameter count and $D$ is the number of training tokens.

Example: 70B parameters on 2T tokens is $6 \times 7 \times 10^{10} \times 2 \times 10^{12} = 8.4 \times 10^{23}$ FLOPs. On A100s (312 TFLOP/s bf16 peak) at 45% MFU (model FLOPs utilisation, the fraction of peak you actually achieve), each GPU delivers about $1.4 \times 10^{14}$ FLOP/s, so the run takes about $6 \times 10^{9}$ GPU-seconds, or about $1.7$M GPU-hours, consistent with what Meta reported for Llama-2-70B.

**When attention FLOPs matter.** The attention term matters at long context. For the 70B shape at $n_{\text{ctx}} = 8192$ it is $2 \times 80 \times 8192 \times 8192 \approx 1.1 \times 10^{10}$ per token versus $2N = 1.4 \times 10^{11}$ (8%); at 128K it is about $1.7 \times 10^{11}$, which exceeds the parameter FLOPs.

The flow below summarises how you go from a model's shape to the cost of a training run.

```mermaid
flowchart LR
    A[model shape] --> B[parameters per layer]
    B --> C[total parameters N]
    C --> D[forward: 2N per token]
    D --> E[training: 6N per token]
    E --> F[run cost: 6 N D]
    F --> G[GPU-hours at peak times MFU]
    H[context length] --> I[attention FLOPs per token]
    I --> D
```

**A common confusion.** $6ND$ ignores the attention-score term, which is fine at short context but wrong by a large factor at 128K. When an interviewer asks for the cost of long-context training, add the attention term explicitly.

### 11. Attention complexity and FlashAttention

**The idea in one sentence.** Standard attention is slow mainly because it writes and re-reads a huge $N \times N$ score matrix in GPU main memory, and FlashAttention computes the exact same result in small tiles that never leave fast on-chip memory.

**Building intuition.** A GPU has a small, very fast scratchpad on each compute unit (SRAM, tens to a couple of hundred KB per unit) and a large, much slower main memory (HBM, tens of GB). Think of a chef with a tiny counter and a big pantry down the hall. Standard attention is a chef who chops all the vegetables, walks every bowl to the pantry, walks back to fetch them for seasoning, then walks them to the pantry again. FlashAttention is a chef who works one bowl at a time on the counter and only walks the finished dish to the pantry.

A worked example of the size involved. With $N = 8192$ tokens, one head's score matrix has $8192^2 \approx 67$ million entries; in bf16 that is about 134 MB, for one head in one layer. Writing it, reading it back for softmax, writing the probabilities, and reading them again for the multiply by $V$ moves several times that through HBM, while the actual arithmetic is cheap by comparison.

**The cost of standard attention.** Standard attention materialises $S = QK^\top \in \mathbb{R}^{N \times N}$ and $P = \mathrm{softmax}(S)$ in HBM.

- FLOPs are $O(N^2 d)$.
- Memory is $O(N^2)$.
- Crucially, the HBM traffic is $\Theta(Nd + N^2)$.

Here $N$ is the sequence length and $d$ the head dimension. On a GPU with roughly 3 TB/s HBM and roughly 1,000 TFLOP/s of tensor-core compute, the softmax and masking steps are memory-bound: the matmuls finish and then the chip waits on reads and writes of $N^2$ matrices.

**What FlashAttention does.** FlashAttention (Dao et al., 2022) is *IO-aware*, meaning it is designed around the cost of moving data rather than the count of arithmetic operations:

1. Tile $Q$, $K$, $V$ into blocks that fit in on-chip SRAM.
2. For each block, compute the block of scores.
3. Apply softmax incrementally using the online softmax in Section 12.
4. Accumulate the output without ever writing $S$ or $P$ to HBM.

HBM accesses drop to $\Theta(N^2 d^2 / M)$ for SRAM size $M$, a large constant-factor saving because $d^2 \ll M$ (for $d = 128$, $d^2 = 16{,}384$ elements, well under typical SRAM sizes).

The diagram below shows the tiled loop.

```mermaid
flowchart TD
    A[Q, K, V in HBM] --> B[load one Q block into SRAM]
    B --> C[load next K and V block into SRAM]
    C --> D[compute block of scores]
    D --> E[update running max, normaliser, output]
    E -->|more K V blocks| C
    E -->|all blocks done| F[divide output by normaliser]
    F --> G[write output block to HBM]
    G -->|next Q block| B
```

**The backward pass.** In the backward pass FlashAttention *recomputes* $S$ and $P$ blockwise from saved $Q$, $K$, $V$ and per-row statistics (the running max and normaliser) instead of storing them: more FLOPs, fewer bytes, faster wall clock. Memory becomes $O(N)$.

**A common confusion.** FlashAttention is exact, not an approximation. It returns the same numbers as standard attention up to floating-point rounding. It also does not change the $O(N^2 d)$ FLOP count; it removes the $O(N^2)$ memory and most of the HBM traffic.

**Later versions.** FlashAttention-2 reorders loops to parallelise over sequence blocks and defers the division to the end; FlashAttention-3 exploits Hopper asynchrony (overlapping data movement with tensor-core work on H100-class GPUs) and fp8.

### 12. Online softmax derivation

**The idea in one sentence.** You can compute a softmax-weighted average one block of keys at a time by keeping a running maximum, a running sum of exponentials and a running weighted sum, and rescaling the old totals whenever a new, larger maximum appears.

**Building intuition.** Softmax needs the sum of all exponentials before it can normalise anything, which seems to require seeing every score first. The trick is to keep partial sums measured relative to "the biggest score seen so far". When a bigger score shows up, every old partial sum is simply multiplied by a correction factor to re-express it relative to the new maximum. Nothing has to be recomputed.

A worked example for one query, with scalar values for clarity. Scores and values arrive in two blocks:

- Block 1: scores $(1, 2)$, values $(10, 20)$.
- Block 2: scores $(3, 0)$, values $(30, 40)$.

Start with $m = -\infty$, $\ell = 0$, $o = 0$.

1. After block 1: the max is $m = 2$. Then $\ell = e^{1-2} + e^{2-2} = 0.368 + 1 = 1.368$, and $o = 0.368 \times 10 + 1 \times 20 = 23.68$.
2. Block 2 brings a new max $m' = 3$. The correction factor is $e^{m - m'} = e^{-1} = 0.368$. Then $\ell' = 0.368 \times 1.368 + e^{0} + e^{-3} = 0.503 + 1 + 0.050 = 1.553$, and $o' = 0.368 \times 23.68 + 1 \times 30 + 0.050 \times 40 = 8.71 + 30 + 1.99 = 40.70$.
3. Output: $o' / \ell' = 40.70 / 1.553 \approx 26.21$.

Computing the softmax directly over all four scores gives weights $e^{-2}, e^{-1}, e^{0}, e^{-3}$ relative to the max 3, a normaliser of $1.553$, and the same weighted average of $26.21$. The block-by-block answer is exact.

**The update rules.** For one query row, keys arrive in blocks. Maintain the running max $m$, running normaliser $\ell$, and un-normalised output $o$. Initially $m = -\infty$, $\ell = 0$, $o = 0$. For block $j$ with scores $s^{(j)}$ and values $V_j$:

$$
m' = \max\!\left(m, \max_k s^{(j)}_k\right)
$$

$$
\ell' = e^{m - m'}\,\ell + \sum_k e^{s^{(j)}_k - m'}
$$

$$
o' = e^{m - m'}\, o + \sum_k e^{s^{(j)}_k - m'}\, v^{(j)}_k
$$

Here $s^{(j)}_k$ is the score of the $k$-th key in block $j$, $v^{(j)}_k$ is its value vector, $m'$, $\ell'$ and $o'$ are the updated statistics, and $e^{m - m'}$ is the correction factor (equal to 1 when the max does not change). At the end, output $o / \ell$.

**Why it is correct.** By induction: after processing blocks $1..j$, $\ell = \sum_{k \le j} e^{s_k - m}$ and $o = \sum_{k \le j} e^{s_k - m} v_k$ with $m$ the max so far. The rescaling factor $e^{m - m'}$ converts both sums to the new reference max, because $e^{s_k - m} \cdot e^{m - m'} = e^{s_k - m'}$. Dividing $o$ by $\ell$ at the end cancels the common reference, giving exactly the softmax-weighted average.

**Why it is stable.** Subtracting the max keeps every exponent non-positive, so no exponential can overflow; this is the same log-sum-exp trick explained in [Chapter 2](./02_linear_algebra_optimization_and_information_theory.md), applied incrementally.

**Why it matters in practice.** The same three running statistics make FlashAttention (Section 11), ring attention (Section 13) and blockwise decoding kernels possible: any time keys are split across tiles or devices, partial results can be merged exactly.

### 13. Long context beyond dense attention

**The idea in one sentence.** To go past what dense attention can afford, you either restrict which tokens each token attends to, keep a few special tokens around, or split the sequence across devices, but in practice data and training recipes mattered more than any attention variant.

**Building intuition.** Dense causal attention over $N$ tokens computes about $N^2/2$ scores. Restricting each token to its last $w$ neighbours computes about $Nw$. A worked example: at $N = 32{,}768$ and $w = 4{,}096$, dense attention needs roughly 537 million scores per head per layer, while the sliding window needs about 134 million, about 4x fewer, and the gap grows linearly with $N$. Information can still travel further than $w$ because each layer can pass it one window along: with 32 layers and $w = 4{,}096$, the theoretical receptive field is $32 \times 4{,}096 \approx 131{,}000$ tokens.

**The main options.**

- **Sliding window / local attention**: each token attends to the last $w$ tokens; cost $O(Nw)$, and stacking $L$ layers gives a receptive field of $Lw$. Mistral 7B used $w=4096$. Hybrid layouts (some global layers, most local) are common, e.g. Gemma 2 alternates local and global layers. A bonus: local layers only need to cache the last $w$ tokens, which caps their share of the KV cache.
- **Sparse patterns**: Longformer (Beltagy et al., 2020) and BigBird (Zaheer et al., 2020) combine local windows, a few global tokens (which attend to and are attended by everything) and random links. Good for encoders over long documents.
- **Attention sinks** (Xiao et al., 2023): models dump attention mass on the first tokens, using them as a place to "park" attention when nothing else is relevant, since softmax weights must sum to 1. If a rolling cache evicts those first tokens, generation breaks down. Keeping them in a rolling cache makes streaming generation stable.
- **Ring attention / context parallelism** (Liu et al., 2023, *Ring Attention with Blockwise Transformers*): shard the sequence across devices; each device holds a query block and passes K/V blocks around a ring, overlapping communication with blockwise (online-softmax, Section 12) compute. It makes million-token *training* possible; it does not reduce FLOPs.

The diagram below shows ring attention with four devices. Each device keeps its query block and, at each step, computes against the K and V block it currently holds, then passes that block to the next device.

```mermaid
flowchart LR
    D1[device 1: query block 1] -->|pass K V block| D2[device 2: query block 2]
    D2 -->|pass K V block| D3[device 3: query block 3]
    D3 -->|pass K V block| D4[device 4: query block 4]
    D4 -->|pass K V block| D1
```

After four steps every query block has seen every K and V block, and the online-softmax statistics merge the partial results exactly.

**Trade-offs.**

| Approach | Reduces FLOPs | Reduces KV memory | Main cost |
| --- | --- | --- | --- |
| Sliding window | Yes, to $O(Nw)$ | Yes, for local layers | Long-range recall relies on stacking |
| Sparse patterns | Yes | Partly | Custom kernels, mostly encoders |
| Attention sinks | No | Enables a bounded rolling cache | Old content is forgotten |
| Ring attention | No | Splits it across devices | Communication, many devices |

**The honest view.** Most long-context capability gains came from data and training recipes, not attention variants. And long context competes with retrieval: for corpora larger than the window, RAG (retrieval-augmented generation) remains cheaper and more controllable. Liu et al. (2023, *Lost in the Middle*) showed utilisation is U-shaped across position: models use information at the start and end of a long context far better than information in the middle. [Chapter 19](./19_llms_for_search_and_recommendation.md) covers the RAG side of that trade-off.

### 14. Mixture of Experts

**The idea in one sentence.** A mixture-of-experts (MoE) layer replaces one big FFN with many smaller expert FFNs and a router that sends each token to only a few of them, so total parameters grow without the per-token compute growing with them.

**Building intuition.** Think of a hospital. Instead of one generalist doctor seeing every patient, a triage nurse (the router) sends each patient to the two most relevant specialists out of eight. The hospital employs eight doctors' worth of knowledge, but each patient only takes up two doctors' time. The hard parts are the same as in a real hospital: keeping some specialists from being swamped while others sit idle, and moving patients between buildings.

**The formula.** Replace the dense FFN with $E$ expert FFNs and a router

$$
G(x) = \mathrm{softmax}(W_r x)
$$

Here $x$ is the token's normalised residual vector, $W_r$ is a learned matrix with one row per expert, and $G(x)$ is a probability over the $E$ experts. Each token goes to its top-$k$ experts, and the output is the gate-weighted sum of those experts' outputs.

- Switch Transformer: $k=1$.
- Mixtral: $k=2$ of 8.
- DeepSeek-V3: 8 of 256 routed experts plus 1 shared expert that every token uses.

Total parameters grow with $E$; active parameters and FLOPs per token grow with $k$. Mixtral 8x7B has about 47B total and 13B active (not 56B, because attention and embeddings are shared across experts); DeepSeek-V3 has 671B total and 37B active.

The diagram shows one MoE layer with expert parallelism.

```mermaid
flowchart LR
    T[token vectors] --> R[router: top-k experts per token]
    R -->|all-to-all dispatch| E1[expert 1 on GPU 1]
    R -->|all-to-all dispatch| E2[expert 2 on GPU 2]
    R -->|all-to-all dispatch| E3[expert E on GPU N]
    E1 -->|all-to-all combine| C[gate-weighted sum]
    E2 -->|all-to-all combine| C
    E3 -->|all-to-all combine| C
    C --> O[add to residual stream]
```

**Problems and fixes.**

- **Load imbalance / expert collapse**: a router that favours a few experts starves the rest, which then never learn and are never chosen. Switch Transformer's auxiliary loss is

$$
\mathcal{L}_{\text{aux}} = \alpha E \sum_{i=1}^{E} f_i P_i
$$

Here $f_i$ is the fraction of tokens dispatched to expert $i$, $P_i$ the mean router probability for $i$, and $\alpha$ a small weight. It is minimised by uniform routing. Worked example with $E = 4$: uniform routing has $f_i = P_i = 0.25$, so the sum is $4 \times 0.0625 = 0.25$ and the loss is $\alpha \times 4 \times 0.25 = \alpha$. If all tokens go to expert 1 ($f = (1, 0, 0, 0)$) with $P = (0.7, 0.1, 0.1, 0.1)$, the sum is $0.7$ and the loss is $2.8\alpha$. $f_i$ is non-differentiable (it comes from a hard top-$k$); gradients flow through $P_i$. DeepSeek-V3 replaces most of this with an auxiliary-loss-free scheme: a per-expert bias added to router scores only for top-$k$ selection, nudged up or down depending on observed load.

- **Capacity factor**: with static shapes each expert processes at most

$$
C = \mathrm{CF} \cdot k T / E
$$

tokens per batch of $T$, where $\mathrm{CF}$ is the capacity factor. Example: $T = 4096$, $k = 2$, $E = 8$, $\mathrm{CF} = 1.25$ gives $C = 1.25 \times 2 \times 4096 / 8 = 1{,}280$ token slots per expert, versus 1,024 under perfect balance. Overflow tokens are dropped (they ride the residual, skipping the FFN for that layer). $\mathrm{CF}=1.0$ to $1.25$ in training is typical; dropless implementations (MegaBlocks-style grouped GEMMs) avoid it.

- **Router instability**: router z-loss (ST-MoE, Zoph et al., 2022), $\frac{1}{T}\sum_t (\log \sum_i e^{z_{t,i}})^2$, keeps logits small, where $z_{t,i}$ is token $t$'s router logit for expert $i$; compute the router in fp32.
- **Expert parallelism (EP)**: place experts on different devices; each MoE layer does an all-to-all to dispatch tokens and another to combine. All-to-all bandwidth, not FLOPs, is usually the bottleneck, which is why topology-aware routing (limit each token to experts on a few nodes) matters.

**Serving reality.** MoE saves FLOPs, not memory. You must hold all experts in memory. At small batch, decode is bound by reading active weights; at large batch, nearly all experts get hit anyway, so you read nearly all weights each step. MoE pays off for high-throughput serving with EP across many GPUs, less so for latency-critical small-batch serving.

### 15. Scaling laws

**The idea in one sentence.** Loss falls as a smooth power law in model size and data, and for a fixed training budget there is an optimal split between the two, about 20 tokens per parameter, but models that will serve a lot of traffic should be smaller and trained on far more data than that.

**Building intuition.** With a fixed compute budget $C \approx 6ND$ (Section 10), making the model bigger means feeding it fewer tokens, and vice versa. Too big a model on too little data is undertrained; too small a model on too much data has hit its capacity. Somewhere in the middle is the lowest loss.

A worked example with the Chinchilla rule of about 20 tokens per parameter. Set $D = 20N$, so $C = 6N \times 20N = 120 N^2$. For Chinchilla's budget of about $5.76 \times 10^{23}$ FLOPs, $N = \sqrt{5.76 \times 10^{23} / 120} \approx 69\text{B}$ parameters and $D \approx 1.4\text{T}$ tokens, which is the actual Chinchilla configuration (70B, 1.4T tokens).

**Kaplan versus Chinchilla.** Kaplan et al. (2020) fit $L(N) \propto N^{-0.076}$, $L(D) \propto D^{-0.095}$ and concluded that for fixed compute, $N_{\text{opt}} \propto C^{0.73}$: grow models much faster than data. Here $L$ is the loss, $N$ the parameter count and $D$ the number of tokens. Hoffmann et al. (2022, Chinchilla) fit

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

Here $E$ is the irreducible loss (the entropy of text itself, which no model can beat), $A/N^{\alpha}$ is the penalty for a finite model, and $B/D^{\beta}$ the penalty for finite data. Their parametric fit gives $E \approx 1.69$, $\alpha \approx 0.34$, $\beta \approx 0.28$. Minimising this loss under $C = 6ND$, they found $N_{\text{opt}} \propto C^{a}$, $D_{\text{opt}} \propto C^{b}$ with $a \approx b \approx 0.5$, i.e. about 20 tokens per parameter: double the compute, and you should grow both model and data by about $\sqrt{2}$.

Chinchilla (70B, 1.4T tokens) beat Gopher (280B, 300B tokens) at equal compute.

**Why Kaplan was off.** Differences in Kaplan's setup that explain the discrepancy include a learning-rate schedule not tuned to each run's length (so shorter runs looked worse than they should), small models, and counting non-embedding parameters only (Porian et al., 2024, reconcile the two).

**Training-optimal is not serving-optimal.** Compute-optimal is optimal for *training* compute only. A model that will serve trillions of tokens should be smaller and over-trained (Sardana et al., 2023, *Beyond Chinchilla-Optimal*): extra training compute is paid once, while a smaller model saves inference compute on every request forever. Llama 3 8B saw about 15T tokens, nearly 2,000 tokens per parameter, about 100 times the Chinchilla ratio.

The decision below summarises how to pick the ratio for a model on our team.

```mermaid
flowchart TD
    A[new model to train] --> B[how often will it run?]
    B -->|every query, online| C[over-train a small model far beyond 20 tokens per parameter]
    B -->|once, offline labelling| D[stay close to compute-optimal]
    C --> E[lower serving cost per query]
    D --> F[lowest training cost for a given quality]
```

**Why it matters in practice.** For our team: the embedding or ranking model that runs on every query should be over-trained far beyond Chinchilla; the offline teacher that labels data once can be closer to compute-optimal. [Chapter 18](./18_llm_training_and_alignment.md) covers the training recipes and [Chapter 8](./08_cross_encoders_late_interaction_and_distillation.md) the teacher-student distillation that uses those offline teachers.

### 16. Emergence and in-context learning

**The idea in one sentence.** Abilities that seem to switch on suddenly at some scale often reflect all-or-nothing metrics laid over smooth underlying improvement, and in-context learning is partly explained by specific circuits such as induction heads, though no single theory covers it.

**Building intuition.** Suppose a task is graded by exact match on a 10-token answer, and the model gets each token right independently with probability $p$. The chance of a perfect answer is $p^{10}$:

| Per-token accuracy $p$ | Exact-match rate $p^{10}$ |
| --- | --- |
| 0.80 | 0.11 |
| 0.90 | 0.35 |
| 0.95 | 0.60 |
| 0.99 | 0.90 |

Per-token accuracy climbs gently from 0.80 to 0.99, but the task metric jumps from 11% to 90%. Plotted against model size on a log axis, that looks like an ability "emerging", even though nothing sudden happened inside the model.

**The debate.** Wei et al. (2022) catalogued abilities that appear abruptly with scale. Schaeffer et al. (2023, *Are Emergent Abilities of Large Language Models a Mirage?*) argued much of that abruptness comes from discontinuous metrics like exact match; under continuous metrics (token edit distance, log-likelihood of the correct answer) improvement is smooth.

The defensible position:

- Per-token loss scales smoothly.
- Task metrics that require many tokens to be simultaneously right can look sharp.
- Some genuine threshold behaviour may exist.
- You should forecast with continuous proxies.

**In-context learning mechanisms.** In-context learning (ICL) is a model's ability to pick up a task from examples in the prompt, with no weight updates. Olsson et al. (2022, *In-context Learning and Induction Heads*) identified **induction heads**, a two-head circuit:

1. A **previous-token head** in an earlier layer writes into each position "the token before me was X".
2. An **induction head** in a later layer matches the current token to earlier occurrences of that same token and copies what followed.

So given "... Harry Potter ... Harry", the induction head finds the earlier "Harry", sees that "Potter" came next, and boosts "Potter". These heads form during a sharp phase change in training, coinciding with the jump in ICL ability.

The diagram traces the circuit on that example.

```mermaid
flowchart LR
    A[earlier tokens: Harry Potter] --> B[previous-token head tags Potter as following Harry]
    C[current token: Harry] --> D[induction head searches for earlier Harry]
    B --> D
    D --> E[copy what followed: Potter]
    E --> F[raise the logit for Potter]
```

**Other lenses.**

- ICL as implicit Bayesian inference over latent concepts (Xie et al., 2022): the prompt narrows down which "document type" the model thinks it is continuing.
- ICL as gradient descent implemented in the forward pass for linear regression (von Oswald et al., 2023).
- The empirical finding that demonstration *format* and label space matter more than label correctness (Min et al., 2022): random labels on the demonstrations hurt surprisingly little.

None is a complete theory.

**Why it matters in practice.** When you plan a model-size step-up for a search or ranking task, do not wait for a capability to "emerge". Track a continuous proxy such as the log-likelihood of the correct answer across sizes and extrapolate it.

### 17. State space models versus attention

**The idea in one sentence.** A state space model (SSM) summarises the whole past in a fixed-size state that it updates token by token, which makes inference cheap but means it cannot recall arbitrary earlier tokens exactly the way attention can.

**Building intuition.** Attention keeps a full transcript (the KV cache) and re-reads it for every new token. An SSM keeps running notes of fixed length and rewrites them as each token arrives. Notes are cheap to carry, but anything not written into them is gone.

A worked example with a 1-D state. Take $\bar{A} = 0.9$, $\bar{B} = 1$, $C = 1$, and inputs $x = (1, 0, 0)$. Then $h_1 = 1$, $h_2 = 0.9$, $h_3 = 0.81$: the first token's influence fades by 10% per step. After 50 steps it is $0.9^{50} \approx 0.005$, nearly gone. A real SSM has a much larger state and learned decay rates, but the principle is the same: memory is a decaying, compressed summary.

**The formula.** An SSM layer maps a sequence through a linear recurrence:

$$
h_t = \bar{A} h_{t-1} + \bar{B} x_t, \qquad y_t = C h_t
$$

Here $x_t$ is the input at step $t$, $h_t$ is the hidden state, $y_t$ is the output, $\bar{A}$ controls how the state decays and mixes, $\bar{B}$ controls how input is written into the state, and $C$ reads the output from the state. The bars indicate that $\bar{A}$ and $\bar{B}$ are discretised from continuous-time parameters using a step size $\Delta$.

**From S4 to Mamba.**

- S4-style models use time-invariant $\bar{A}, \bar{B}, C$, so the layer is a long convolution trainable in parallel.
- Mamba (Gu and Dao, 2023) makes $\Delta$, $B$, $C$ functions of the input (selection), so the model can decide per token what to write and what to forget. This breaks the convolution view, but it is trained with a hardware-aware parallel scan.
- Inference is $O(1)$ memory per token: a fixed-size state instead of a growing KV cache.
- Mamba-2 (Dao and Gu, 2024) shows a duality between a restricted SSM and a form of linear attention, enabling matmul-friendly kernels.

**The fundamental weakness.** A fixed-size state is a lossy compression of the past. Tasks that require exact retrieval of arbitrary earlier tokens (associative recall, copying long strings) favour attention; Jelassi et al. (2024, *Repeat After Me*) prove and show transformers copy far better.

**Trade-offs.**

| Property | Attention | SSM such as Mamba |
| --- | --- | --- |
| Inference memory per sequence | Grows with length (KV cache) | Fixed-size state |
| Compute per new token | Grows with context length | Constant |
| Exact recall and copying | Strong | Weak, lossy state |
| Training parallelism | Native | Parallel scan or convolution |

**What the industry does.** The industry answer is hybrids: mostly SSM or linear-attention layers with a few full-attention layers (Jamba, several 2024 to 2025 models). For user-sequence modelling, where sequences are long, recency-weighted and noisy, SSM-style or linear-attention encoders are genuinely competitive (see [Chapter 13](./13_user_modeling_and_embeddings.md)); for retrieval-augmented generation, where exact lookup in context is the job, keep attention.

### 18. Tokenisation

**The idea in one sentence.** A tokenizer splits text into subword pieces from a fixed vocabulary, and its choices silently shape what retrieval models can match, how much text fits in a context window, and how much every call costs.

**Building intuition.** A worked BPE example. Take a toy corpus with word counts: "hug" 10, "pug" 5, "pun" 12, "bun" 4, "hugs" 5. Start from characters and count adjacent pairs:

- u+g appears in hug, pug and hugs: $10 + 5 + 5 = 20$.
- p+u: $5 + 12 = 17$. u+n: $12 + 4 = 16$. h+u: $10 + 5 = 15$.

The most frequent pair is u+g, so merge it into a new symbol "ug". Recount: u+n is now top with 16 (h+ug is 15, p+u is 12), so merge "un" next. Repeat until the vocabulary reaches its target size. Encoding new text applies the learned merges in the same order.

**The main algorithms.**

- **BPE** (byte-pair encoding, Sennrich et al., 2016): start from characters, repeatedly merge the most frequent adjacent pair. Deterministic greedy encoding by merge order.
- **Byte-level BPE** (GPT-2 onward): base alphabet is the 256 bytes, so there is no unknown token and any string round-trips; Unicode-heavy scripts pay in length, because one character can be several bytes.
- **WordPiece** (BERT): like BPE but merges chosen by likelihood gain rather than raw frequency.
- **Unigram LM** (Kudo, 2018): start from a large vocabulary, fit a unigram model by EM, prune pieces that least reduce likelihood; encoding is Viterbi over segmentations (picking the most probable split); supports sampling segmentations (subword regularisation). SentencePiece implements both BPE and unigram on raw text with whitespace as a symbol.

| Method | How the vocabulary is built | Encoding | Notable property |
| --- | --- | --- | --- |
| BPE | Greedy merges by frequency | Apply merges in order | Deterministic |
| Byte-level BPE | Same, over 256 bytes | Same | No unknown token |
| WordPiece | Merges by likelihood gain | Greedy longest match | BERT family |
| Unigram LM | Prune a large vocabulary by EM | Viterbi | Can sample segmentations |

**Effects on retrieval that you will actually hit.**

- **Identifiers and numbers**: SKUs, model numbers, phone numbers and prices fragment into arbitrary pieces ("B07XJ8C8F5" becomes six or more tokens whose boundaries shift with neighbours). Dense embedders blur them; exact-match intents need a lexical path or character-aware features (see [Chapter 5](./05_lexical_and_learned_sparse_retrieval.md)).
- **Fertility and truncation**: fertility is the average number of tokens per word. Limits are in tokens, not characters. A 512-token limit covers about 380 English words (about 1.35 tokens per word) but far fewer words in Thai, Hindi or Amharic under an English-heavy vocabulary; multilingual tail languages are silently truncated and pay more for every API call and cross-encoder pass.
- **Late interaction storage**: ColBERT-style indexes store one vector per token, so tokenizer fertility directly multiplies index size.
- **Generative retrieval**: docid tokens (semantic IDs) are added to the vocabulary; their embedding initialisation and how they interact with BPE of the original text matter (see [Chapter 9](./09_generative_retrieval.md)).
- **Train/serve skew**: a different normaliser (lowercasing, NFKC, accent stripping) at serving than training is a classic silent regression: the model sees token sequences it never trained on, and nothing errors out.

**A common confusion.** "Context length" and "document length" are measured in different units. Always convert with the fertility of *your* tokenizer on *your* languages before promising that a document fits.

### 19. Encoder, decoder, encoder-decoder for retrieval

**The idea in one sentence.** Encoders see the whole input in both directions and are cheap, decoders see only the past and are expensive but strong, and encoder-decoders sit between, so the right choice depends on your latency budget and task.

**Building intuition.** Take the input "bank of the river". In an encoder, the vector for "bank" has already seen "river", so it can mean the riverbank. In a decoder with causal attention, the vector for "bank" was computed before "river" existed and could mean a financial bank. Only the last token's vector has read the whole input. That single fact drives the pooling choices below.

**The three families.**

- **Encoder-only** (BERT, RoBERTa, XLM-R, ModernBERT): bidirectional attention, natural pooling (CLS or mean), cheap per token. Default for bi-encoders and cross-encoders under tight latency.
- **Decoder-only** (Llama, Mistral, Qwen): causal attention means early tokens never see later ones, so mean pooling under-represents the end and the first-token state knows nothing about the rest. Use last-token (EOS) pooling, or convert to bidirectional attention with a short adaptation phase (LLM2Vec, BehnamGhader et al., 2024). Decoder embedders (E5-Mistral, NV-Embed) top MTEB but cost 10x to 50x more per token than a base-size encoder. As rerankers, decoders work pointwise (score from a token logit, e.g. RankLLaMA), pairwise, or listwise (RankGPT-style permutation generation).
- **Encoder-decoder** (T5): natural for generative retrieval (DSI: encode query, decode docid), and for monoT5-style rerankers that score via the probability of a "true" token. The encoder alone (Sentence-T5, GTR) makes strong embedders.

| Family | Attention | Pooling for embeddings | Typical retrieval role | Relative cost |
| --- | --- | --- | --- | --- |
| Encoder-only | Bidirectional | CLS or mean | Bi-encoders, cross-encoders under tight latency | Lowest |
| Decoder-only | Causal | Last token, or adapt to bidirectional | Top MTEB embedders, pointwise, pairwise, listwise rerankers | 10x to 50x a base encoder |
| Encoder-decoder | Bidirectional encoder, causal decoder | Encoder mean | Generative retrieval, monoT5 rerankers, GTR embedders | Middle |

The decision tree below is a reasonable starting point.

```mermaid
flowchart TD
    A[retrieval component to build] --> B[what is the job?]
    B -->|embed queries and documents| C[latency budget tight?]
    C -->|yes| D[encoder-only bi-encoder]
    C -->|no, quality first| E[decoder embedder with last-token pooling]
    B -->|rerank a short list| F[encoder cross-encoder or decoder pointwise or listwise reranker]
    B -->|map query to docid| G[encoder-decoder generative retrieval]
```

**Why it matters in practice.** The choice is a cost-quality frontier, not a fashion statement. A common pattern is a decoder model as the offline teacher and an encoder as the online student (see [Chapter 6](./06_bi_encoders_and_contrastive_learning.md) and [Chapter 8](./08_cross_encoders_late_interaction_and_distillation.md)). More in Q17.15.

### Key takeaways

- The residual stream is the central object: attention moves information between positions, the FFN transforms it within a position and holds over 80% of non-embedding parameters, and pre-norm keeps a clean gradient path.
- Dividing attention logits by $\sqrt{d_k}$ keeps softmax out of saturation at initialisation only; QK-norm or soft-capping handle growth during training.
- KV cache bytes per token $= 2 \times n_{\text{layers}} \times n_{kv} \times d_h \times b$, which is 320 KiB for a 70B GQA model; it sets max batch, throughput and cost, which is why GQA and MLA exist.
- RoPE encodes relative position through rotations; extending context means rescaling the slow pairs (PI, NTK, YaRN) plus long-context training, and must be checked with retrieval probes such as RULER, not perplexity.
- Training costs about $6ND$ FLOPs; Chinchilla-optimal is about 20 tokens per parameter, but models served on every query should be far over-trained.
- FlashAttention is exact and IO-aware: tiling plus online softmax removes the $N^2$ memory and most HBM traffic without changing FLOPs.
- MoE saves FLOPs, not memory, and lives or dies on load balancing and all-to-all bandwidth; SSMs save memory but lose exact recall, so hybrids keep some attention.
- Tokenisation and architecture family quietly shape retrieval quality and cost: identifiers fragment, fertility varies by language, and decoders cost 10x to 50x more than encoders per token.

## Question bank

Seventeen questions, escalating from mechanism to architecture strategy. Interviewers: pick two or three per level and use the follow-ups to find the ceiling; the model answers are deliberately more complete than any candidate needs to be.

### Foundations

#### Q17.1 — Why divide by the square root of d_k
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** In scaled dot-product attention we divide the logits by $\sqrt{d_k}$. Derive why, and tell me what goes wrong in a large trained model even with that scaling.

**Listen for:**

- Variance of a sum of $d_k$ products of unit-variance independent terms is $d_k$.
- Connects saturation of softmax to the Jacobian $\mathrm{diag}(p) - pp^\top$ going to zero.
- Recognises this is an initialisation argument; trained logits can still blow up.
- Names a mitigation for trained-model logit growth: QK-norm, logit soft-capping, or lower LR on attention.

<details markdown="1">
<summary>Model answer</summary>

Assume at initialisation that components $q_i, k_i$ are independent with mean $0$ and variance $1$. Then $\mathbb{E}[q_i k_i] = 0$ and $\mathrm{Var}(q_i k_i) = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] = 1$, so

$$
\mathrm{Var}(q^\top k) = \sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i) = d_k
$$

With $d_k = 128$ the logits have standard deviation about $11.3$. Differences of that size between logits make softmax essentially one-hot. The softmax Jacobian is $\partial p / \partial s = \mathrm{diag}(p) - pp^\top$; when $p$ is one-hot every entry is zero, so no gradient reaches the queries and keys, and learning which tokens to attend to stalls. Dividing by $\sqrt{d_k}$ restores unit variance and a softmax with useful entropy at the start of training.

Why not divide by $d_k$? That would shrink logit variance to $1/d_k$, making attention nearly uniform and also killing signal; $\sqrt{d_k}$ is the variance-preserving choice. (Some parametrisations such as $\mu$P actually use $1/d_k$ for theoretical reasons about feature learning as width grows; that is a deliberate scaling-law choice, not a contradiction.)

What goes wrong later: the argument says nothing about trained weights. In large models the norms of $W_Q$ and $W_K$ grow, logits reach hundreds, attention entropy collapses to a few tokens, and training shows loss spikes or divergence (documented in work on scaling ViTs to 22B parameters and in several LLM reports). Mitigations: QK-norm (LayerNorm or RMSNorm applied to $q$ and $k$ before the dot product), tanh soft-capping of logits (Gemma 2), z-loss on output logits for the analogous problem at the softmax head, and keeping attention softmax in fp32.

</details>

**Follow-ups:**

- If you apply QK-norm, is $\sqrt{d_k}$ still needed? Expected: norms are now fixed so logits are bounded by the learned gain; a learnable temperature replaces the fixed scale.
- Does the same argument apply to the output softmax over the vocabulary? Expected: yes in spirit; that is what z-loss and tied-embedding scaling address.
- How does logit scale interact with retrieval embeddings trained with InfoNCE? Expected: the temperature $\tau$ plays exactly this role; too small saturates, too large blurs.

**Red flags:**

- "It is for numerical overflow." Overflow is handled by subtracting the max; the reason is gradient saturation.
- Cannot compute the variance of a dot product.

#### Q17.2 — Pre-LN, post-LN and RMSNorm
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Every modern LLM uses pre-norm with RMSNorm. BERT used post-norm with LayerNorm. Explain what changed, why, and what pre-norm costs you.

**Listen for:**

- Writes both equations correctly and notes the extra final norm in pre-LN.
- Identity residual path in pre-LN gives well-scaled gradients and removes the dependence on long warmup.
- Names the cost: residual stream norm grows with depth; deeper layers contribute proportionally less.
- RMSNorm drops mean-centering; re-scaling is what matters; cheaper.

<details markdown="1">
<summary>Model answer</summary>

Post-LN: $x_{l+1} = \mathrm{LN}(x_l + F_l(x_l))$. Pre-LN: $x_{l+1} = x_l + F_l(\mathrm{LN}(x_l))$, with a final $\mathrm{LN}$ before the output head.

In pre-LN, unrolling gives $x_L = x_0 + \sum_l F_l(\mathrm{LN}(x_l))$: the loss has a direct additive path to every layer, so $\partial \mathcal{L} / \partial x_l$ contains an identity term and does not shrink or explode multiplicatively with depth. In post-LN every residual sum is renormalised, so the identity path passes through $L$ normalisation Jacobians. Xiong et al. (2020) showed the expected gradient at the last layers in post-LN is large at initialisation, so a large LR without warmup diverges. That is why BERT needed careful warmup and why scaling depth with post-LN is fragile.

Pre-LN's cost: because each layer *adds* to an un-normalised stream, $\lVert x_l \rVert$ grows roughly like $\sqrt{l}$ or faster; a fixed-scale update from layer $l$ moves the stream less as $l$ grows, so later layers are under-utilised (some papers show you can drop many late layers with small loss). Empirically post-LN, when it trains, can edge pre-LN on final quality. Remedies include DeepNorm (scale the residual and init for post-LN to make it stable at 1,000 layers), sandwich norm (normalise the sublayer output too), and QK-norm for attention logits.

RMSNorm removes mean subtraction and the bias: $x / \mathrm{RMS}(x) \odot g$. Zhang and Sennrich found equal quality and 7% to 64% speedups of the norm op depending on implementation. In a modern fused kernel the saving is modest, but it is one fewer reduction and fewer parameters, and there is no evidence centering helps. Production note: compute norms in fp32 even under bf16 training; bf16 sums of squares over $d=8192$ lose precision.

</details>

**Follow-ups:**

- Why might a retrieval encoder fine-tuned from a post-LN BERT be more sensitive to learning-rate choice than one from a pre-LN model? Expected: same gradient-scale story; warmup and lower LR matter.
- Where else does normalisation placement show up? Expected: final norm before pooling in embedders; whether you L2-normalise embeddings.

**Red flags:**

- Thinks pre-LN means normalising the input once at the start.
- Says RMSNorm is "LayerNorm without a learnable scale."

#### Q17.3 — Tokenisers and what they do to retrieval
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Compare BPE, unigram and byte-level BPE. Then tell me three concrete ways the tokeniser choice can hurt a product-search retrieval system.

**Listen for:**

- BPE as greedy frequency merges; unigram as likelihood-pruned vocabulary with Viterbi decoding; byte-level base alphabet with no unknown tokens.
- Identifier fragmentation (SKUs, model numbers, sizes) and its effect on dense similarity.
- Token-denominated limits causing silent truncation and multilingual fertility costs.
- Normaliser train/serve skew.
- Proposes measurement: fertility per locale, truncation rate, exact-match recall slice.

<details markdown="1">
<summary>Model answer</summary>

**BPE** builds a vocabulary bottom-up: start from characters (or bytes), count adjacent pairs in the corpus, merge the most frequent into a new symbol, repeat until the vocabulary hits the target size. Encoding replays merges in learned order. **WordPiece** is the same skeleton with merges chosen by likelihood gain rather than raw frequency. **Unigram LM** goes top-down: start with a large candidate set, model a string as a product of independent piece probabilities, fit by EM, and prune the pieces whose removal costs the least likelihood. Encoding is Viterbi over all segmentations, and you can *sample* segmentations for robustness (subword regularisation). **Byte-level BPE** runs BPE over UTF-8 bytes: any string is representable, no unknown token, but non-Latin scripts start from multi-byte characters and need many merges to become efficient.

Three ways it hurts product search:

1. **Identifier fragmentation.** "SM-G991B" or "B07XJ8C8F5" splits into several arbitrary pieces whose boundaries change with context. Contrastive training never sees enough of each specific ID for the embedding to preserve exact identity, so "SM-G991B" and "SM-G996B" (different phones) land nearly on top of each other. Fix: keep a lexical or exact-match retrieval path for identifier-shaped queries, add character n-gram features, or pre-normalise identifiers into a canonical spaced form.
2. **Silent truncation and fertility.** Model limits are tokens. Titles plus descriptions plus attributes at 512 tokens fits English but in Thai or Hindi with an English-centric vocabulary fertility can be 3x to 5x higher, so the most informative later attributes are cut, and every cross-encoder or LLM call costs proportionally more. Measure tokens per character by locale and truncation rate per field, and order fields by importance before truncating.
3. **Normalisation skew.** The training pipeline lowercased and NFKC-normalised; the serving tokenizer did not, or vice versa. Fullwidth digits, curly quotes, or accented characters produce different token sequences and drift embeddings. Unit-test the exact tokenizer artefact and normaliser version end to end, and hash it into the model version.

Bonus effects: numbers ("128GB" versus "128 GB") tokenise differently, so attribute matching on sizes is fragile; for ColBERT-style late interaction, index size is proportional to token count; for generative retrieval, new docid tokens need sensible initialisation.

</details>

**Follow-ups:**

- Would you train a custom tokenizer for a domain embedding model? Expected: rarely worth it if starting from a pretrained model (you lose embedding alignment); extend vocabulary selectively, or handle at the feature layer.
- How would you detect a tokenizer regression before launch? Expected: golden-set tokenisation diffs, per-locale fertility dashboards, exact-match slice recall.

**Red flags:**

- Thinks dense embeddings "handle typos and IDs automatically."
- Ignores that limits are in tokens.

#### Q17.4 — FLOPs per token and a training budget
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Why is the forward pass about $2N$ FLOPs per token and training about $6N$? Estimate GPU-hours to train a 7B model on 2T tokens on H100s, and tell me when the $6N$ rule breaks.

**Listen for:**

- One multiply plus one add per weight per token gives $2N$.
- Backward is about $2\times$ forward: gradients for activations and for weights.
- Clean arithmetic with an explicit MFU assumption.
- Rule breaks when attention FLOPs (proportional to context) are comparable to $2N$, with activation recomputation, or with MoE (use active parameters).

<details markdown="1">
<summary>Model answer</summary>

A linear layer $y = Wx$ with $W \in \mathbb{R}^{m \times n}$ costs $mn$ multiplies and about $mn$ adds per token, so $2 \times$ parameters. Summed over all matmuls, the forward pass is $\approx 2N$ FLOPs per token (embedding lookups are not matmuls, so non-embedding $N$ is the more precise count). Backward computes $\partial \mathcal{L}/\partial x = W^\top \delta$ and $\partial \mathcal{L}/\partial W = \delta x^\top$, two matmuls of the same size, so $\approx 4N$. Total training $\approx 6N$ per token, $C \approx 6ND$.

Budget: $C = 6 \times 7 \times 10^9 \times 2 \times 10^{12} = 8.4 \times 10^{22}$ FLOPs. H100 SXM dense bf16 peak is about $989$ TFLOP/s; a well-tuned run achieves 40% to 50% MFU, say $0.4 \times 989 \approx 400$ TFLOP/s effective. Time $= 8.4 \times 10^{22} / 4 \times 10^{14} = 2.1 \times 10^{8}$ GPU-seconds $\approx 58{,}000$ GPU-hours. On 512 GPUs that is about 4.8 days; on 1,024 about 2.4 days, plus 10% to 20% for restarts and evals.

When it breaks:

- **Long context.** Attention score and weighted-sum FLOPs are about $2\, n_{\text{layers}}\, n_{\text{ctx}}\, d$ per token forward (Kaplan's estimate; causal masking halves the useful work, but kernels may still compute part of it). For a 7B shape ($32$ layers, $d=4096$) at 4K context this is $\approx 1.1 \times 10^{9}$ versus $2N = 1.4 \times 10^{10}$, 8%; at 32K it is about 60%, and at 128K it dominates.
- **Activation recomputation.** Full recomputation adds another forward: $8N$ per token of hardware FLOPs (MFU conventionally still counts $6N$ as useful).
- **MoE.** Use active, not total, parameters, and add router and all-to-all overheads.
- **Small models / big vocabularies.** The output projection $V \times d$ is a real matmul; for small models with $V=128\text{K}$ it is a large fraction of compute.

</details>

**Follow-ups:**

- What is the inference cost of serving that model for 1T tokens per month, and how does it compare to training? Expected: $2N$ per token makes 1T tokens $1.4 \times 10^{22}$, a sixth of training per month; inference dominates within a year.
- How do you measure MFU versus HFU? Expected: MFU counts model FLOPs only; HFU includes recomputation.

**Red flags:**

- Off by $10^3$ in unit conversions with no sanity check.
- Assumes 100% utilisation.

#### Q17.5 — Memory budget: bytes per parameter for training and serving
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** You are handed an 8B-parameter dense decoder (32 layers, $d_{model}=4096$, GQA with 8 KV heads of dimension 128). Estimate the GPU memory needed to (a) serve it in bf16 with an 8k context and batch 16, and (b) fully fine-tune it with Adam in mixed precision. Which term dominates in each case, and what would you do about it?

**Listen for:**

- Weights at 2 bytes per parameter for bf16 serving; roughly 16 bytes per parameter for mixed-precision Adam training.
- KV cache written from the formula, not guessed, and recognised as the dominant serving term at long context and large batch.
- Activations as a separate training term that depends on batch, sequence length and recomputation, not on parameters alone.
- Concrete mitigations: ZeRO/FSDP sharding, activation checkpointing, LoRA, KV quantisation, paged KV.

<details markdown="1">
<summary>Model answer</summary>

**Serving.** Weights in bf16 cost 2 bytes per parameter: $8 \times 10^9 \times 2 = 16$ GB. The KV cache per token is

$$
\text{KV bytes/token} = 2 \times L \times n_{kv} \times d_{head} \times \text{bytes} = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072 \text{ B} \approx 128 \text{ KiB}.
$$

The leading 2 is for K and V. At 8k tokens that is $8192 \times 128$ KiB $= 1$ GiB per sequence, so batch 16 needs about 16 GiB of KV cache, the same as the weights. Without GQA (32 KV heads) it would be 4 GiB per sequence and 64 GiB for the batch, which is why GQA exists. Add a few GB for activations of the current step, CUDA graphs and allocator fragmentation. An 80 GB accelerator fits this comfortably, and the remaining memory decides the maximum concurrent batch, which in turn decides throughput. In serving, the KV cache, not the weights, is the term you tune: paged attention to avoid fragmentation, FP8 or INT8 KV quantisation to halve it, prefix sharing for common system prompts, and limits on maximum context.

**Training (full fine-tune, mixed precision Adam).** Per parameter:

- bf16 weights: 2 bytes
- bf16 gradients: 2 bytes
- fp32 master weights: 4 bytes
- Adam first moment $m$: 4 bytes
- Adam second moment $v$: 4 bytes

Total 16 bytes per parameter, so $8 \times 10^9 \times 16 = 128$ GB of model state before a single activation. That does not fit on one 80 GB device. Activations come on top and scale with micro-batch $b$, sequence $s$, hidden size $h$ and layers $L$; a common rule (Korthikanti et al.) is about $34\,sbh$ bytes per layer plus an $s^2$ attention term that FlashAttention removes. For $s=4096$, $b=1$, $h=4096$, that is about 0.57 GB per layer, roughly 18 GB for 32 layers, before recomputation.

**What to do.**

- Shard model state with ZeRO-3 or FSDP: across 8 GPUs, 128 GB becomes 16 GB per device.
- Activation checkpointing trades about 30% extra compute for storing only layer inputs.
- If full fine-tuning is not required, LoRA freezes the base weights (2 bytes per parameter, or 0.5 with 4-bit QLoRA) and keeps optimizer state only for adapters, often under 1% of parameters.
- 8-bit optimizers cut $m$ and $v$ from 8 to 2 bytes per parameter.

The general lesson: serving memory is weights plus KV cache, where KV grows with batch times context; training memory is roughly 16 bytes per parameter plus activations, and the optimizer state, not the weights, is the largest piece.

</details>

**Follow-ups:**

- How does the serving estimate change for a 70B model with the same GQA ratio on 8 GPUs with tensor parallelism?
- Why are the master weights kept in fp32 at all?
- What changes if you use FP8 training?

**Red flags:**

- Treats the model as 8 GB because it is "8B parameters".
- Forgets optimizer state or quotes 2 bytes per parameter for training.
- Cannot write the KV cache formula or omits the factor of 2 for K and V.

#### Q17.6 — Decoding: temperature, top-k, top-p and why your eval is not reproducible
`Level: Foundations` · `Type: Coding` · `Time: ~10 min`

**Ask:** Write a function that turns a vector of next-token logits into a sampled token with temperature, top-k and top-p (nucleus) filtering. Then explain why a team that runs the "same" LLM-judge relevance eval twice at temperature 0 gets different scores.

**Listen for:**

- Temperature divides logits before softmax; $T \to 0$ approaches argmax, $T>1$ flattens.
- Top-k keeps a fixed count; top-p keeps the smallest set whose cumulative probability reaches $p$, so its size adapts to the model's confidence.
- Correct order of operations and that the most probable token is always kept.
- Non-determinism at temperature 0 comes from floating point and batching, not from sampling.

<details markdown="1">
<summary>Model answer</summary>

Temperature rescales logits: $p_i = \operatorname{softmax}(z_i / T)$. Lower $T$ sharpens the distribution; $T=1$ is the model's distribution; greedy decoding is the limit $T \to 0$. Top-k truncates to the $k$ highest-probability tokens. Top-p sorts tokens by probability and keeps the shortest prefix whose cumulative mass is at least $p$, then renormalises. Top-p adapts: when the model is confident, the nucleus may be one token; when it is uncertain, it may be hundreds. Min-p (2024) keeps tokens with $p_i \ge \alpha \cdot p_{max}$, which scales the cut-off with confidence even more directly.

```python
import torch

def sample(logits: torch.Tensor, temperature: float = 1.0,
           top_k: int = 0, top_p: float = 1.0) -> int:
    if temperature == 0.0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum - probs >= top_p  # mass before this token already reaches p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(0, idx, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1))
```

The `cum - probs >= top_p` test keeps the token that crosses the threshold and always keeps the top token, so the distribution is never empty. Temperature is applied first so that the truncation acts on the distribution you will actually sample from; libraries differ on this order, which is itself a source of mismatch between offline and online numbers.

**Why temperature 0 is not reproducible.** Greedy decoding is deterministic only if the logits are bit-identical. They are not, for three reasons:

1. Floating-point addition is not associative. The order of reductions inside matmuls and attention kernels depends on the kernel chosen, which depends on the batch size and sequence shape. Continuous batching in the serving engine means your request shares a batch with different neighbours each run.
2. When two tokens have nearly tied logits (common for "Relevant" versus "Somewhat"), a difference in the last bit of bf16 flips the argmax, and the divergent prefix then changes every later token.
3. MoE routing can change with tiny numeric differences, and some hosted APIs do not guarantee the same model replica or version.

The fix for an eval is to treat the judge as a stochastic instrument: fix the serving configuration where possible (batch-invariant kernels exist but cost throughput), score with log-probabilities of the label tokens rather than a sampled string, run multiple samples and report confidence intervals, and pin the model version. A 1-point swing in judge accuracy between runs is noise until proven otherwise.

</details>

**Follow-ups:**

- What does repetition penalty do to the logits, and why can it hurt structured output such as JSON?
- How would you constrain decoding to a fixed set of labels or a grammar?
- Why might top-p at 0.9 behave very differently for a 3B model and a 70B model?

**Red flags:**

- Applies temperature after softmax or after truncation without noticing the difference.
- Claims temperature 0 is always deterministic.
- Top-p implementation that can remove every token.

### Depth

#### Q17.7 — Derive RoPE
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Derive rotary position embeddings from the requirement that the query-key inner product depend only on relative position. Then explain what the base frequency controls and why Llama 3 raised it to 500,000.

**Listen for:**

- States the functional requirement $\langle f(q,m), f(k,n)\rangle = g(q,k,m-n)$.
- Uses the complex or 2x2 rotation view and shows the angle difference.
- Multi-frequency construction $\theta_i = b^{-2i/d}$ and the wavelength interpretation.
- Applied to $q$ and $k$ only; not $v$; per-head.
- Base controls the longest wavelength; raising it keeps low-frequency pairs in-distribution at longer contexts.

<details markdown="1">
<summary>Model answer</summary>

Requirement: find $f$ such that $\langle f(q, m), f(k, n) \rangle = g(q, k, m - n)$ for all content vectors and positions.

Work in 2-D and identify $(x_1, x_2)$ with $x_1 + i x_2$. The real inner product of two complex numbers is $\langle a, b \rangle = \mathrm{Re}(a \bar{b})$. Try $f(q, m) = q e^{i m \theta}$:

$$
\langle f(q,m), f(k,n) \rangle = \mathrm{Re}\left(q e^{i m\theta}\, \bar{k} e^{-i n\theta}\right) = \mathrm{Re}\left(q \bar{k}\, e^{i(m-n)\theta}\right)
$$

depending only on $m-n$. In real form, $f(q, m) = R(m\theta)\, q$ with

$$
R(\phi) = \begin{pmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{pmatrix}, \qquad R(m\theta)^\top R(n\theta) = R((n-m)\theta)
$$

Su et al. show this is essentially the general solution under mild conditions (norm preserved, $f(x, 0) = x$). For $d_h$ dimensions, use a block-diagonal rotation with $d_h/2$ independent pairs and frequencies $\theta_i = b^{-2i/d_h}$. One frequency would alias every $2\pi/\theta$ tokens; a geometric ladder gives a positional "clock" with hands from about 6 tokens (fast) up to $2\pi b^{(d_h - 2)/d_h}$ tokens (slow), like a multi-resolution Fourier code.

Implementation: rotate $q$ and $k$ after projection and before the dot product, per head; never $v$, since values carry content to the output and should not be position-twisted. It costs a few elementwise ops and can be fused.

Base frequency: the slowest pair has wavelength about $2\pi b$. With $b = 10^4$ and $d_h = 128$, about $54$K tokens; a model trained at 4K or 8K never sees those slow pairs complete even a fraction of a turn beyond the training length, so their angles at longer positions are out of distribution. Raising $b$ to $5 \times 10^5$ stretches every wavelength except the fastest so that more pairs remain "slow and smooth" over 8K to 128K, making continued training at long context an interpolation problem rather than an extrapolation problem. Trade-off: with a large base fewer pairs have short wavelengths, so local positional resolution is spread over fewer dimensions; empirically this costs little.

</details>

**Follow-ups:**

- Does RoPE make attention decay with distance? Expected: there is a soft long-term decay of the upper bound on the position-dependent term, not a hard prior like ALiBi.
- What breaks if you cache K after RoPE and then change the RoPE scaling at serving? Expected: the cache is invalid; cached keys carry old angles.
- In MLA, why the decoupled RoPE key? Expected: rotation between query and up-projection blocks weight absorption.

**Red flags:**

- Says RoPE adds a vector to the embedding.
- Applies rotation to values.

#### Q17.8 — Extending context: PI, NTK, YaRN, ALiBi
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** We have a RoPE model trained at 8K and product wants 64K for long-document reranking. Walk me through the extension methods, what each one does to the frequency spectrum, and what you would actually ship.

**Listen for:**

- PI scales all positions by $1/s$, compressing high frequencies too.
- NTK-aware changes the base: $b' = b\, s^{d/(d-2)}$; zero-shot friendlier.
- YaRN: per-frequency treatment by wavelength plus attention temperature.
- ALiBi as a different design with recency bias, not a drop-in.
- Ships with fine-tuning on long data and evaluates task-level long-range use, not perplexity.

<details markdown="1">
<summary>Model answer</summary>

Scale factor $s = 64\text{K}/8\text{K} = 8$.

**Position Interpolation.** Use $m' = m / s$. Every pair's angle $m\theta_i / s$ stays within what was seen. But high-frequency pairs, which encode "is this token one or two positions back", now rotate 8x slower, so neighbouring tokens become nearly indistinguishable to those channels. Zero-shot quality is poor; with about 1,000 steps of fine-tuning at the new length it recovers well.

**NTK-aware.** Leave positions alone, change the base so that the highest-index (slowest) pair is interpolated by $s$ and the fastest is untouched: $b' = b \cdot s^{d_h/(d_h-2)}$. Intermediate pairs are interpolated by intermediate factors. Better zero-shot than PI; but some mid-frequency pairs end up slightly extrapolated, which shows up as degradation near the limit. "Dynamic NTK" recomputes $s$ from the current sequence length at inference so short inputs are untouched.

**NTK-by-parts and YaRN.** Decide per pair by its wavelength $\lambda_i$ versus training length $L$: if $L / \lambda_i > \beta$ (many full rotations seen, e.g. $\beta = 32$), leave it; if $L/\lambda_i < \alpha$ (less than one rotation, $\alpha = 1$), interpolate by $s$; ramp linearly in between. YaRN adds a temperature: multiply logits by $1/t$ with $\sqrt{1/t} = 0.1 \ln s + 1$ (about $1.21$ for $s = 8$), countering the entropy increase that comes from spreading attention over more positions. With a few hundred steps of fine-tuning it reaches the target with the least short-context regression of these methods.

**ALiBi.** Not an extension method for a RoPE model; it is an alternative design that biases logits by $-m_h (i - j)$. Extrapolates in perplexity because it is a recency prior, but the same prior suppresses attention to distant evidence, which is exactly what long-document reranking needs.

What I would ship: YaRN-style or by-parts scaling (or a large base if I control pretraining), followed by continued training on a few billion tokens with a length mixture skewed to long *natural* documents plus synthetic long-range tasks, keeping 30% or more short data to protect short-context quality. Evaluate on (a) the short-context regression suite, (b) needle and multi-needle retrieval and RULER-style tasks at 16K, 32K, 64K, and (c) the actual reranking task with relevant evidence placed at controlled depths. Also budget serving: at 64K the KV cache per sequence for a 7B GQA model (32 layers, 8 KV heads, $d_h=128$) is $2 \times 32 \times 8 \times 128 \times 2 \times 65536 = 8$ GiB, and attention FLOPs now exceed parameter FLOPs.

Honest counterpoint: for reranking, chunking documents and aggregating chunk scores (max or learned) at 512 to 2K tokens is often as accurate and 10x cheaper. Prove that long context beats chunking on your data before paying for it.

</details>

**Follow-ups:**

- Why does perplexity look fine at 64K while retrieval-in-context fails? Expected: perplexity is dominated by local predictions; long-range use is a small fraction of tokens.
- What is "lost in the middle" and how would you mitigate it for reranking? Expected: U-shaped position sensitivity; order evidence, shorter contexts, position-randomised training.

**Red flags:**

- Thinks you can raise `max_position_embeddings` in a config and be done.
- Evaluates only perplexity.

#### Q17.9 — KV cache math and MQA, GQA, MLA
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Derive the KV-cache bytes per token, compute it for a 70B GQA model, and tell me how many concurrent 8K-token sequences fit on an 8xH100 node in bf16. Then compare MQA, GQA and MLA.

**Listen for:**

- Formula $2 \times n_{\text{layers}} \times n_{kv} \times d_h \times b$ with the factor 2 explained.
- 320 KiB per token for 80 layers, 8 KV heads, $d_h = 128$, bf16.
- Subtracts weights and runtime overhead before dividing.
- Explains why decode is memory-bandwidth bound and how cache size sets throughput.
- MLA: latent compression plus decoupled RoPE, absorption.

<details markdown="1">
<summary>Model answer</summary>

For each layer and each KV head we store a key and a value vector of length $d_h$ for every past token:

$$
\text{bytes/token} = 2 \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_h \cdot b
$$

Llama-3-70B shape: $2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327{,}680$ bytes $= 320$ KiB. An 8K sequence ($8192$ tokens) is $2.5$ GiB.

Node: 8 x 80 GB = 640 GB. Weights in bf16: $70.6 \times 10^9 \times 2 \approx 141$ GB. Reserve about 10% for activations, CUDA graphs, fragmentation: about 64 GB. Left: about 435 GB, i.e. about 405 GiB, so roughly $405 / 2.5 \approx 160$ concurrent 8K sequences with tensor parallelism of 8 (each GPU holds $1/8$ of the KV heads, one head each). With fp8 KV cache, about 320. With fp8 weights, more again. With paged attention, sequences that are not full do not reserve 8K, so effective concurrency is higher.

Why it matters: in decode each step reads all weights plus every cached K/V for the batch to produce one token per sequence. Arithmetic intensity for the attention part is about 1 FLOP per byte regardless of batch, so it is purely bandwidth bound; weight reads amortise over the batch. Larger batches raise throughput until the KV cache fills memory or the step time breaches the latency SLO. Cache size per token therefore sets cost per token.

Variants:

- **MHA** ($n_{kv} = n_h = 64$): 2.5 MiB per token; about 20 concurrent 8K sequences on the same node. Unusable economics at this size.
- **MQA** ($n_{kv} = 1$): 40 KiB per token; maximal throughput but measurable quality loss and some training instability; also wastes TP since the single KV head must be replicated across 8 GPUs.
- **GQA** ($n_{kv} = 8$): the sweet spot; aligns with TP=8 so each GPU owns one KV head with no replication.
- **MLA**: cache a shared latent $c^{KV}$ ($d_c = 512$) plus a decoupled RoPE key ($64$) per layer: 576 elements per token per layer regardless of head count. Keys and values are reconstructed as $W^{UK} c$ and $W^{UV} c$, but at inference $W^{UK}$ is folded into the query projection and $W^{UV}$ into the output projection, so attention runs in latent space. Since RoPE is position-dependent and would sit between $W_Q$ and $W^{UK}$, a small separate set of rotary dimensions carries position. Result: smaller cache than GQA-8 at quality comparable to or better than MHA, at the cost of more complex kernels and more compute per cached byte (which is good for decode on bandwidth-bound hardware).

</details>

**Follow-ups:**

- With prefix caching of a shared 2K-token system prompt, how does capacity change? Expected: shared blocks stored once; big win for RAG templates.
- Why can MQA hurt under tensor parallelism? Expected: one KV head cannot be split across GPUs, so it is replicated.
- How does sliding-window attention change the formula? Expected: replace context length with $\min(L, w)$ for windowed layers.

**Red flags:**

- Forgets the factor 2 or uses $n_h$ instead of $n_{kv}$.
- Divides total HBM by per-sequence cache without subtracting weights.

#### Q17.10 — FlashAttention and online softmax
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** FlashAttention does more FLOPs than standard attention yet runs several times faster. Explain why, derive the online softmax update, and write a blockwise attention function for a single head that is exact.

**Listen for:**

- HBM versus SRAM; standard attention is memory-bound on the $N^2$ matrices.
- Tiling, no materialisation of $S$ or $P$, recomputation in backward.
- Correct rescaling by $e^{m - m'}$ of both the normaliser and accumulator.
- Code that matches a reference to floating-point tolerance.
- Knows it is exact, $O(N)$ memory, still $O(N^2)$ FLOPs.

<details markdown="1">
<summary>Model answer</summary>

Standard attention writes $S = QK^\top$ to HBM, reads it for softmax, writes $P$, reads $P$ for $PV$, and for training stores $P$ for backward. HBM traffic is $\Theta(Nd + N^2)$ per head. With $N = 8192$ and bf16 that is 128 MiB per head per matrix pass; at about 3 TB/s the elementwise passes take longer than the matmuls, which run at about 1 PFLOP/s. The workload is memory-bound.

FlashAttention tiles $Q$ into row blocks and $K, V$ into column blocks sized to SRAM (about 100 to 200 KB per SM), computes $S_{ij}$ in SRAM, updates running softmax statistics, accumulates into the output block, and discards $S_{ij}$. HBM traffic becomes $\Theta(N^2 d^2 / M)$. Backward recomputes $S$ and $P$ from $Q$, $K$, $V$ and the saved per-row log-sum-exp, which adds FLOPs but avoids storing and reading $N^2$ values. Memory is $O(N)$ beyond inputs and outputs.

Online softmax (derivation in the primer): keep $m, \ell, o$; for each new block compute $m' = \max(m, \max s)$, rescale old $\ell$ and $o$ by $e^{m - m'}$, add the new block's contributions with exponent $s - m'$; finally divide.

```python
import torch

def blockwise_attention(q, k, v, block_size=128, causal=False):
    """Exact single-head attention with online softmax.
    q: [Nq, d], k and v: [Nk, d]. Returns [Nq, d]."""
    nq, d = q.shape
    scale = d ** -0.5
    q32, k32, v32 = q.float(), k.float(), v.float()
    m = torch.full((nq, 1), float("-inf"))
    l = torch.zeros(nq, 1)
    o = torch.zeros(nq, d)
    q_pos = torch.arange(nq).unsqueeze(1)
    for start in range(0, k.shape[0], block_size):
        kj = k32[start:start + block_size]
        vj = v32[start:start + block_size]
        s = (q32 @ kj.T) * scale
        if causal:
            k_pos = torch.arange(start, start + kj.shape[0]).unsqueeze(0)
            s = s.masked_fill(k_pos > q_pos, float("-inf"))
        m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
        # Rows whose keys are all masked so far keep m_new = -inf; guard the exp.
        m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
        p = torch.exp(s - m_safe)
        alpha = torch.exp(m - m_safe)
        l = alpha * l + p.sum(dim=-1, keepdim=True)
        o = alpha * o + p @ vj
        m = m_new
    return (o / l).to(q.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    q, k, v = torch.randn(300, 64), torch.randn(300, 64), torch.randn(300, 64)
    mask = torch.triu(torch.ones(300, 300, dtype=torch.bool), diagonal=1)
    ref = torch.softmax((q @ k.T / 8.0).masked_fill(mask, float("-inf")), dim=-1) @ v
    out = blockwise_attention(q, k, v, block_size=64, causal=True)
    assert torch.allclose(out, ref, atol=1e-5)
```

With causal masking every query row sees at least key 0 in the first block, so $\ell > 0$ at the end. A real kernel also skips blocks that are entirely masked (about half the work for causal), parallelises over query blocks and heads (FlashAttention-2), and on Hopper overlaps softmax with asynchronous matmuls and supports fp8 (FlashAttention-3).

What it does not change: FLOPs remain $O(N^2 d)$. FlashAttention makes long context *feasible* (memory) and *faster by a constant* (IO), not sub-quadratic.

</details>

**Follow-ups:**

- How does the same trick enable ring attention? Expected: each device processes K/V blocks from neighbours with the same online-softmax merge.
- What do you save for backward? Expected: output and per-row log-sum-exp $m + \log \ell$.
- How does FlashDecoding differ? Expected: at decode $N_q = 1$, so parallelise over the KV length with split-K and merge partial softmaxes.

**Red flags:**

- Calls FlashAttention an approximation or sparse method.
- Rescales the accumulator but not the normaliser.

#### Q17.11 — Mixture of Experts in practice
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Explain top-k MoE routing, the load-balancing loss, capacity factor and expert parallelism. Then tell me whether you would use an MoE for a latency-critical query-understanding model.

**Listen for:**

- Router softmax, top-k, gate-weighted combine; total versus active parameters.
- Writes $\alpha E \sum_i f_i P_i$ and explains why the product form (non-differentiable $f$, differentiable $P$).
- Capacity factor formula and token dropping; dropless alternatives.
- All-to-all communication as the EP bottleneck.
- Serving argument: memory holds all experts; small-batch latency does not benefit much.

<details markdown="1">
<summary>Model answer</summary>

Router: $g(x) = \mathrm{softmax}(W_r x) \in \mathbb{R}^E$. Select $\mathcal{T} = \mathrm{TopK}(g, k)$; output $y = \sum_{i \in \mathcal{T}} \tilde{g}_i\, E_i(x)$ with $\tilde{g}$ the renormalised (or raw) top-k gates. FLOPs per token scale with $k \times$ expert size; parameters with $E \times$ expert size. Fine-grained designs (DeepSeekMoE) use many small experts plus one or more always-on shared experts to capture common knowledge.

Load balancing: without pressure, the router reinforces early winners and a few experts take most tokens. Switch's auxiliary loss for a batch of $T$ tokens:

$$
\mathcal{L}_{\text{aux}} = \alpha\, E \sum_{i=1}^{E} f_i\, P_i, \quad f_i = \frac{1}{T}\sum_t \mathbb{1}[\text{token } t \to i], \quad P_i = \frac{1}{T}\sum_t g_i(x_t)
$$

$f_i$ is discrete so gradients flow through $P_i$; the product penalises putting high probability on experts that already receive many tokens. Under uniform routing it equals $\alpha$. Typical $\alpha = 10^{-2}$; too large and it fights the LM loss. The alternative (DeepSeek-V3) adds a per-expert bias to scores for selection only, adjusted by observed load, plus a tiny sequence-level auxiliary loss. Router z-loss keeps router logits small for stability.

Capacity: expert buffer size $C = \mathrm{CF} \cdot kT/E$. At $\mathrm{CF} = 1$ any imbalance drops tokens; at 1.25 you spend 25% padding. Dropped tokens skip the layer via the residual, a quiet quality tax. Dropless kernels use variable-size grouped GEMMs.

Expert parallelism: experts sharded across devices; each MoE layer performs all-to-all dispatch and all-to-all combine. That traffic scales with tokens times hidden size times $k$ and crosses node boundaries; it is commonly the throughput limiter. Mitigations: node-limited routing, overlapping communication with shared-expert compute, fp8 dispatch.

For a latency-critical query-understanding model (say p99 under 20 ms, small batches): no, in most cases. At batch 1 to 8, a top-2-of-8 MoE still reads all active expert weights per token from HBM and the memory footprint is the total parameter count; you gain little latency versus a dense model of the active size and pay in memory, routing jitter (tail latency when experts are imbalanced across GPUs), and operational complexity. MoE shines when you serve at large batch across many GPUs (high-throughput offline labelling, LLM-based relevance judgement at scale) or when you need more knowledge capacity at a fixed FLOP budget. For an online query model I would distil an MoE teacher into a small dense student.

</details>

**Follow-ups:**

- How would routing interact with fine-tuning on a narrow domain? Expected: routing can collapse onto few experts; freeze router or keep the balancing loss.
- Is token-choice or expert-choice routing better for causal decoding? Expected: expert-choice needs the whole batch to choose, leaking future tokens; awkward for autoregressive decoding.

**Red flags:**

- Says MoE reduces memory.
- Cannot explain why balancing is needed.

#### Q17.12 — Count the parameters
`Level: Senior` · `Type: Math` · `Time: ~10 min`

**Ask:** Here is a config: $d = 8192$, 80 layers, 64 query heads, 8 KV heads, head dim 128, SwiGLU $d_{ff} = 28672$, vocabulary 128K, untied embeddings. Count the parameters and tell me where they live.

**Listen for:**

- Attention per layer with GQA: $2d \cdot n_h d_h + 2d \cdot n_{kv} d_h$.
- SwiGLU has three matrices.
- Embedding and LM head counted separately.
- Lands near 70B and notes FFN dominance.
- Ignores norms as negligible but says so.

<details markdown="1">
<summary>Model answer</summary>

Attention per layer: $W_Q$ and $W_O$ are $8192 \times 8192$ each: $2 \times 67.1\text{M} = 134.2\text{M}$. $W_K$, $W_V$ are $8192 \times 1024$: $2 \times 8.39\text{M} = 16.8\text{M}$. Total $151.0\text{M}$.

FFN per layer: $3 \times 8192 \times 28672 = 704.6\text{M}$.

Norms: $2 \times 8192$ per layer, negligible.

Per layer $\approx 855.6\text{M}$; times 80 $= 68.45\text{B}$.

Embeddings: $128{,}256 \times 8192 \approx 1.05\text{B}$; untied head another $1.05\text{B}$. Total $\approx 70.55\text{B}$, the Llama-3-70B count.

Where they live: FFN 82% of layer parameters, attention 18%, and of attention, K and V are only 11% thanks to GQA. Implications: (a) factual capacity and most FLOPs are in the FFN, which is why MoE replaces the FFN rather than attention; (b) LoRA on attention projections only touches a minority of parameters; (c) training memory at 16 bytes per parameter is about 1.1 TB before activations; (d) inference weights in bf16 are 141 GB, so the model does not fit one 80 GB GPU without quantisation.

</details>

**Follow-ups:**

- What changes with tied embeddings and a 32K vocabulary? Expected: subtract about 1.8B; small models are dominated by embeddings at large vocab.
- How many FLOPs per token in forward at 8K context? Expected: $2N \approx 1.4 \times 10^{11}$ plus about $1.1 \times 10^{10}$ attention.

**Red flags:**

- Two FFN matrices for SwiGLU, or treats K and V as $d \times d$ under GQA.

#### Q17.13 — Debugging loss spikes in a pre-training run
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A 7B decoder pre-training run on your company's query and document corpus is healthy for 40k steps, then shows a loss spike every few thousand steps; twice it never recovers and you roll back to a checkpoint. Walk me through the likely causes inside the architecture and optimizer, what you would log to tell them apart, and the fixes.

**Listen for:**

- Separates data causes (bad shard, duplicated junk) from numerical causes (attention logit growth, output logit drift, Adam second-moment staleness).
- Names concrete diagnostics: per-layer max attention logit, gradient norm, update-to-weight ratio, per-batch data provenance.
- Knows the standard mitigations: QK-norm, z-loss, lower $\beta_2$, gradient clipping, warmup, skipping bad batches.
- Treats rollback-and-skip as an operational tool, not a fix.

<details markdown="1">
<summary>Model answer</summary>

First, make the spike reproducible: restore the checkpoint before the spike and replay the same data order. If the spike recurs at the same step, it is data-triggered or deterministic numerics; if it moves when you shuffle, it is optimizer state meeting a rare batch.

**Cause 1: attention logit growth.** Query and key norms can grow during training, so $q^\top k / \sqrt{d_k}$ becomes very large in some heads. Softmax saturates to one-hot, its gradient vanishes for most entries and becomes large and brittle for the rest, and bf16 rounding makes it worse. Diagnostic: log the maximum pre-softmax attention logit per layer; a value climbing steadily into the hundreds before the spike is the signature. Fix: QK-norm (apply LayerNorm or RMSNorm to $q$ and $k$ per head before the dot product), used in several 2023-2025 open models, or logit soft-capping $c \tanh(x/c)$ as in Gemma 2.

**Cause 2: output logit drift.** The final softmax is shift-invariant, so nothing stops the log-partition $\log Z$ from drifting. Large logits in bf16 lose precision. Fix: z-loss, an auxiliary term $10^{-4} \cdot (\log Z)^2$ that anchors $\log Z$ near zero (introduced in PaLM).

**Cause 3: Adam with stale second moments.** If a parameter's gradient was tiny for a long time, $v_t$ decays toward zero. When a rare token or domain suddenly produces a gradient, the update $m_t / (\sqrt{v_t} + \epsilon)$ is huge relative to normal. Embedding rows for rare tokens are the classic victim. Diagnostic: log the update-to-weight norm ratio per layer and look for one layer jumping by an order of magnitude. Fixes: lower $\beta_2$ from 0.999 to 0.95 so $v$ adapts faster, a larger $\epsilon$, global gradient clipping at 1.0, and a smaller learning rate on embeddings.

**Cause 4: data.** A shard of near-duplicate boilerplate, an encoding bug producing long runs of one byte, or a sudden domain shift. Diagnostic: log per-sample loss and shard IDs for each step; the spike batch usually has a few samples with extreme loss. Fix: dedup and quality filters; skip the batch on replay.

**Cause 5: learning rate and normalisation.** Post-LN, missing warmup or too high a peak LR make all of the above more likely; pre-LN or RMSNorm with warmup is the baseline. Spikes that grow with model width under a fixed LR suggest you need µP-style scaling or a lower peak LR.

**What I would log from step zero:** global and per-layer gradient norm, update-to-weight ratio, max attention logit per layer, output $\log Z$, loss per data source, and the exact sample IDs in every batch. Most teams add these after their first lost week.

**Operational policy:** automatic spike detection (loss above a rolling median plus k MADs), automatic rollback to the last good checkpoint with the offending batches skipped, and an alert. Rolling back and skipping is how large runs finish, but if spikes keep recurring you have an architectural or optimizer problem and QK-norm plus z-loss plus $\beta_2 = 0.95$ is the first change to make.

</details>

**Follow-ups:**

- Why is a spike that recovers still harmful to the final model?
- How does the picture change for an MoE model with a router?
- How would you tell a data-triggered spike from an optimizer-triggered one without a replay?

**Red flags:**

- Only suggests lowering the learning rate.
- Cannot explain why large attention logits destabilise training.
- No plan for logging; debugs from the loss curve alone.

#### Q17.14 — Speculative decoding: prove it is lossless and estimate the speed-up
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Speculative decoding lets a small draft model propose $\gamma$ tokens that the large target model verifies in one forward pass. Show that the acceptance rule leaves the output distribution exactly equal to the target model's. Then derive the expected number of tokens per target call and estimate the speed-up for $\alpha = 0.8$, $\gamma = 4$ and a draft that costs 5% of the target per token.

**Listen for:**

- Accept draft token $x \sim q$ with probability $\min(1, p(x)/q(x))$; on rejection, resample from the normalised residual $\max(0, p - q)$.
- A clean marginalisation showing the output distribution is $p$.
- Geometric series for expected accepted tokens, including the bonus token from the target.
- Why it works: decode is memory-bandwidth bound, so verifying $\gamma + 1$ positions costs about the same as one.

<details markdown="1">
<summary>Model answer</summary>

**Why it helps at all.** In autoregressive decode at small batch, each step reads all weights and the KV cache from HBM to produce one token, so the arithmetic units are mostly idle. Scoring $\gamma+1$ positions in one forward pass costs almost the same wall-clock time as scoring one. Speculative decoding converts idle compute into accepted tokens.

**The rule.** For one position, let $p$ be the target distribution and $q$ the draft distribution. Draw $x \sim q$. Accept with probability $\min(1, p(x)/q(x))$. If rejected, draw from

$$
r(x) = \frac{\max(0, p(x) - q(x))}{\sum_{y} \max(0, p(y) - q(y))}.
$$

**Proof of losslessness.** Let $\beta = \sum_x \min(p(x), q(x))$ be the total acceptance probability. Note $\sum_x \max(0, p(x) - q(x)) = \sum_x (p(x) - \min(p(x), q(x))) = 1 - \beta$. The probability the procedure outputs $x$ is

$$
P(x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + (1-\beta)\,\frac{\max(0, p(x)-q(x))}{1-\beta} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x).
$$

So each emitted token is an exact sample from the target. After the first rejection, the remaining drafts are discarded because they were conditioned on a token that was not emitted. If all $\gamma$ drafts are accepted, the target's distribution at position $\gamma+1$ is already computed, so one extra "bonus" token is sampled for free. With greedy decoding, the rule reduces to "accept while the draft token equals the target argmax".

**Expected tokens per target call.** Assume each draft is accepted independently with probability $\alpha$ (this $\alpha$ is $\beta$ averaged over contexts). The number of tokens produced per verification is one plus the number of accepted drafts, which gives

$$
\mathbb{E}[\text{tokens}] = \sum_{i=0}^{\gamma} \alpha^{i} = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}.
$$

For $\alpha = 0.8$, $\gamma = 4$: $(1 - 0.8^5)/0.2 = (1 - 0.328)/0.2 \approx 3.36$ tokens per call.

**Speed-up.** Each cycle costs $\gamma$ draft steps plus one target step. With draft cost ratio $c = 0.05$, cycle cost is $1 + 4 \times 0.05 = 1.2$ target-step equivalents, so speed-up is about $3.36 / 1.2 \approx 2.8\times$. This is an upper bound: verification of 5 positions is slightly more expensive than one, and the overhead of the draft's own KV cache and scheduling eats some.

**Practical points.**

- $\alpha$ depends on the task: high for code, extraction and templated outputs, lower for creative text. Measure it per traffic slice.
- The optimal $\gamma$ grows with $\alpha$ and shrinks with $c$.
- At large serving batches, decode becomes compute bound and the free compute disappears, so speculative decoding helps latency at low batch more than throughput at high batch.
- Variants avoid a separate draft model: Medusa adds extra prediction heads, EAGLE drafts from the target's hidden states, and n-gram or prompt-lookup drafting copies spans from the input, which is very effective for RAG answers that quote retrieved passages.

</details>

**Follow-ups:**

- What happens to losslessness if the draft and target use different tokenisers?
- How would you pick $\gamma$ adaptively per request?
- Why does speculative decoding interact badly with very large continuous batches?

**Red flags:**

- Believes speculative decoding approximates the target distribution.
- Forgets that drafts after the first rejection must be discarded.
- Cannot explain why verifying several tokens costs about the same as one.

### Staff

#### Q17.15 — Choosing a backbone for embeddings and reranking
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** You need a new query-document embedding model and a reranker for web-scale product search. Candidates: a 300M-parameter bidirectional encoder, a 7B decoder LLM, and a T5-style encoder-decoder. How do you choose for each role, and what changes if you pick the decoder?

**Listen for:**

- Separates roles: embedding (index-time and query-time cost, pooling), reranking (per-pair cost), generative retrieval.
- Pooling under causal attention: last-token or EOS, or conversion to bidirectional (LLM2Vec).
- Quantifies serving cost per query and index-build cost.
- Proposes distillation from large to small as the default shape.
- Mentions instruction-prefix and asymmetric query/document handling.

<details markdown="1">
<summary>Model answer</summary>

Frame by role and by cost.

**Embedding model.** Query-side runs online for every query (tens of thousands of QPS, single-digit ms budget); document-side runs offline over maybe $10^9$ items and on every refresh. A 300M encoder over a 32-token query is about $2 \times 3 \times 10^8 \times 32 \approx 2 \times 10^{10}$ FLOPs, sub-millisecond on a GPU at batch. A 7B decoder is 23x more per token. For $10^9$ documents of 128 tokens, the 7B model needs $2 \times 7 \times 10^9 \times 1.28 \times 10^{11} \approx 1.8 \times 10^{21}$ FLOPs, about 1,250 H100-hours at 40% MFU per full re-embed. Feasible, but a weekly re-index becomes a budget line.

Quality: decoder embedders (E5-Mistral, NV-Embed, GTE-Qwen) lead MTEB, especially on reasoning-heavy and long queries, because of pretraining scale and instruction following. For product search with short queries, a well-trained encoder with hard negatives and in-domain data typically closes most of the gap. My default: train or distil a 7B decoder embedder as the *teacher* and distil to a 100M to 400M encoder for online serving; use the large model directly only if offline gains survive in an A/B and the cost is acceptable, possibly asymmetric (large model for documents offline, small model for queries trained to map into the same space).

If I use the decoder: causal attention means token $i$ sees only $\le i$. Mean pooling over-weights early tokens' partial views; first-token pooling is useless. Options: (1) append an EOS token and use its final hidden state (last-token pooling), which works well after contrastive fine-tuning; (2) enable bidirectional attention and adapt briefly with masked next-token prediction plus unsupervised contrastive learning (LLM2Vec), then mean-pool; (3) NV-Embed-style latent attention pooling. Add task instructions on the query side only ("Given a shopping query, retrieve relevant products: ..."), keep documents instruction-free so the index is reusable across tasks. Use left padding or careful position handling for last-token pooling in batched inference.

**Reranker.** Per-pair cost multiplies by candidates: 100 candidates times 256 tokens is 25.6K tokens per query. A 300M cross-encoder: $1.5 \times 10^{13}$ FLOPs per query, about 40 ms of H100 time at 40% MFU, so 2,000 QPS needs on the order of 80 GPUs: affordable. A 7B pointwise reranker: $3.6 \times 10^{14}$ FLOPs, about 0.9 s of H100 time per query, so 2,000 QPS needs roughly 1,800 GPUs. That is a different business case. Listwise LLM reranking over 20 to 50 documents captures interactions between candidates but adds generation latency and position bias. My default: cross-encoder online, LLM reranker as offline teacher and for a small high-value slice (head queries cached, or long-tail complex queries).

**Encoder-decoder.** Natural fit for generative retrieval (encode query, constrained-decode a semantic ID) and for monoT5-style rerankers scored by the logit of a "true" token. The T5 encoder alone (GTR, Sentence-T5) is a strong embedder. I would choose it if generative retrieval is on the roadmap, so one backbone serves both.

</details>

**Follow-ups:**

- How do you keep a document index stable when the embedding model updates monthly? Expected: backward-compatible training, or full re-embed with dual-index cutover; see [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md).
- How would you detect that last-token pooling is broken in serving? Expected: padding side bugs; compare embeddings of identical text at different batch compositions.

**Red flags:**

- Picks the 7B decoder for online query embedding without a cost estimate.
- Uses mean pooling over a causal decoder without comment.

#### Q17.16 — Long context versus retrieval
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A partner team proposes replacing our RAG pipeline with a 1M-token context model: "just put the whole knowledge base in the prompt." Evaluate this with numbers and tell me what long-context mechanisms they would be relying on.

**Listen for:**

- Prefill FLOPs and KV-cache memory at 1M tokens, computed.
- Mechanisms: ring/context parallelism, sliding window or hybrid layers, RoPE scaling, FlashAttention; none make it free.
- Effective versus advertised context; lost-in-the-middle; RULER-style evidence.
- Freshness, access control, attribution and cost per query.
- Where long context does win: within-document reasoning, prompt caching of a stable corpus.

<details markdown="1">
<summary>Model answer</summary>

Numbers for a 70B GQA-8 model at $n = 10^6$:

- KV cache: $320\text{ KiB} \times 10^6 \approx 305$ GiB per request in bf16. Four H100s just for one request's cache.
- Prefill FLOPs: parameter part $2N n = 1.4 \times 10^{17}$; attention part about $2\, n_{\text{layers}}\, d\, n^2 / 2$ for causal, i.e. $80 \times 8192 \times 10^{12} \approx 6.6 \times 10^{17}$. Total about $8 \times 10^{17}$ FLOPs, roughly 30 minutes on one H100 at 40% MFU, or under a minute across 64 GPUs. Per query.
- Decode: each generated token reads 305 GiB of cache: at 3.35 TB/s per GPU and 8 GPUs, about 12 ms per token from cache bandwidth alone, before weights.

Mechanisms they would rely on: context parallelism / ring attention to shard the sequence for prefill; FlashAttention for $O(n)$ memory; RoPE base scaling or YaRN plus long-context training; often hybrid local/global layers or SSM layers to cut cost; KV-cache quantisation and offloading. None of them changes the asymptotics of full attention's quadratic prefill.

Quality: advertised context is not effective context. Benchmarks like RULER show many models degrade well before their nominal limit on multi-hop and aggregation tasks; position sensitivity (lost in the middle) persists. Retrieval keeps the relevant evidence near the question.

Product: RAG gives freshness (update the index, not the prompt), per-user access control (filter at retrieval), attribution (cite retrieved passages), and cost proportional to evidence rather than corpus. A 1M-token "knowledge base" is about 750K words; most real corpora are orders of magnitude larger anyway.

Where long context wins: reasoning across one long artefact (a contract, a codebase subset, a user's full session history), and a stable shared corpus with *prompt caching* where prefill is paid once and amortised over many queries. The right design is usually retrieval to select a few tens of thousands of tokens, then long-context reasoning over them. I would ask the partner team for an offline comparison at matched cost on our query set, including tail and multi-hop queries.

</details>

**Follow-ups:**

- With prompt caching of a fixed 200K-token corpus, what is the marginal cost per query? Expected: decode plus attention reads over cached KV; memory pinning is the cost.
- How does sliding-window attention change the analysis? Expected: linear cost but cannot retrieve beyond window without global layers.

**Red flags:**

- Accepts nominal context length as effective.
- No cost estimate.

#### Q17.17 — Scaling laws for a production model
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Explain the difference between the Kaplan and Chinchilla scaling conclusions and why they disagreed. Then: we have $10^{23}$ FLOPs to train an in-house model that will power query rewriting at 50K QPS. What size and token count do you pick?

**Listen for:**

- Kaplan: $N_{\text{opt}} \propto C^{0.73}$; Chinchilla: about equal exponents, about 20 tokens per parameter.
- Reasons: LR schedule not matched to run length, small models, non-embedding parameter counting.
- Derivation of compute-optimal allocation from the parametric loss.
- Inference-aware argument: over-train a smaller model.
- Data constraints: repeated epochs, quality-filtered token supply.

<details markdown="1">
<summary>Model answer</summary>

Kaplan et al. (2020) fit power laws in $N$, $D$, $C$ and concluded that optimal model size grows as about $C^{0.73}$ and data as $C^{0.27}$, which motivated GPT-3 (175B on 300B tokens). Hoffmann et al. (2022) ran three methods (envelope of training curves, IsoFLOP profiles, parametric fit) and found $N_{\text{opt}} \propto C^{\approx 0.5}$, $D_{\text{opt}} \propto C^{\approx 0.5}$: about 20 tokens per parameter. Reasons for the discrepancy include Kaplan using a fixed cosine schedule length, so shorter runs were evaluated mid-schedule and looked worse; mostly smaller models where curvature differs; and counting non-embedding parameters only. Later reconciliation work attributes the gap to these factors plus last-layer compute accounting and warmup.

Derivation: minimise $L(N,D) = E + A N^{-\alpha} + B D^{-\beta}$ subject to $6ND = C$. Substitute $D = C/(6N)$ and set the derivative to zero:

$$
\alpha A N^{-\alpha - 1} = \beta B \left(\frac{C}{6}\right)^{-\beta} N^{\beta - 1}
\;\Rightarrow\;
N_{\text{opt}} \propto C^{\beta/(\alpha+\beta)}, \quad D_{\text{opt}} \propto C^{\alpha/(\alpha+\beta)}
$$

With the parametric fit's $\alpha \approx 0.34$, $\beta \approx 0.28$, exponents are about $0.45$ and $0.55$; the other two methods gave about $0.5$ each.

Our case: $C = 10^{23}$. Chinchilla-optimal: $N \cdot 20N \cdot 6 = 10^{23}$ gives $N \approx 29\text{B}$, $D \approx 580\text{B}$. But this model serves 50K QPS. Suppose 100 tokens processed per request (prompt plus output): $5 \times 10^6$ tokens/s, $1.6 \times 10^{14}$ tokens/year. Inference FLOPs per year at $2N$: for 29B that is $9 \times 10^{24}$, ninety times the training budget. A 3B model trained on $C/(6 \times 3 \times 10^9) \approx 5.5\text{T}$ tokens (about 1,800 tokens per parameter) costs $10\times$ less to serve. Its loss will be somewhat higher than the compute-optimal 29B; the question is whether that gap matters for query rewriting, which is a narrow task where fine-tuning and distillation from a larger teacher recover most of it.

So I would pick roughly 1B to 3B, trained on as many high-quality tokens as the budget allows (watching data supply: repeating data up to about 4 epochs costs little, more degrades), then fine-tune and distil from a large teacher for the task. And I would question whether we should pretrain at all versus adapting an open over-trained model of that size; $10^{23}$ FLOPs buys roughly what an open 3B model already embodies.

</details>

**Follow-ups:**

- How do you run a small-scale scaling study cheaply to set hyperparameters for the big run? Expected: $\mu$P or fitted LR scaling, IsoFLOP sweeps at 3 to 5 small budgets.
- What happens to scaling laws when data is repeated or quality-filtered? Expected: diminishing returns per epoch; quality filtering shifts the curve down but shrinks supply.

**Red flags:**

- "20 tokens per parameter is the right size for any model."
- Ignores inference cost entirely.

#### Q17.18 — Emergence, in-context learning and induction heads
`Level: Staff` · `Type: Concept` · `Time: ~12 min`

**Ask:** Are emergent abilities real? And what do we actually know about the mechanism of in-context learning? Ground your answer in how you would forecast whether a model 4x larger will solve a task ours fails today.

**Listen for:**

- The metric-artefact argument and its limits.
- Induction heads: two-head circuit, phase change, link to ICL.
- Other ICL lenses: implicit Bayesian inference, gradient descent in forward pass, format over label correctness.
- Forecasting using continuous proxies: log-probability of correct answer, partial-credit metrics across model sizes.
- Calibrated humility.

<details markdown="1">
<summary>Model answer</summary>

**Emergence.** Wei et al. (2022) showed task accuracy curves flat near chance then jumping at some scale. Schaeffer et al. (2023) argued many such jumps are artefacts of nonlinear or discontinuous metrics: if a task needs $k$ tokens all correct and per-token accuracy $p$ improves smoothly, exact-match $p^k$ looks like a cliff. Re-scoring with token edit distance or answer log-likelihood often reveals smooth improvement. My position: the underlying loss is smooth and predictable; "emergence" at the task level is mostly a measurement phenomenon but not entirely: tasks that require composing skills can show genuine threshold behaviour when each sub-skill crosses a reliability bar. Either way it changes practice: track continuous metrics.

**ICL mechanisms.** Olsson et al. (2022) identified induction heads: a previous-token head in layer $l$ writes "the token before me was A" into each position; an induction head in a later layer uses that as a key, so when the current token is A it attends to the position *after* the earlier A and copies its token B. That implements "[A][B] ... [A] then predict [B]", the primitive behind pattern continuation. They form in a sudden phase change early in training that coincides with a drop in loss on later-context tokens; ablations in small models support causality, while for large models evidence is correlational. Complementary views: ICL as implicit Bayesian inference over a latent task (Xie et al., 2022); transformers implementing gradient descent steps on in-context linear regression (von Oswald et al., 2023), shown for toy settings; and Min et al. (2022) showing randomising demonstration labels barely hurts many classification tasks, so demonstrations convey format and label space more than input-label mapping. Larger models do follow flipped labels more, suggesting a shift from prior-driven to mapping-driven ICL with scale.

**Forecasting.** Evaluate a family of sizes (e.g. 1B, 3B, 8B, 70B of one family) on our task with a continuous metric: mean log-probability of the gold answer, or partial credit. Fit a trend against log compute. If log-prob is improving steadily, a 4x model will likely improve and the exact-match threshold crossing can be estimated; if flat, scaling is unlikely to help and data or task reformulation is the lever. Also test few-shot versus fine-tuned at the current size; fine-tuning a small model frequently beats ICL on a 4x larger one for narrow ranking tasks.

</details>

**Follow-ups:**

- Why might demonstration order matter so much for LLM relevance labelling? Expected: recency and label-bias; calibrate or permute and average.
- Do induction heads exist in retrieval encoders? Expected: copying behaviour is a decoder thing, but analogous matching heads appear; not a well-studied claim.

**Red flags:**

- Treats emergence as settled either way.
- Describes ICL as "the model updates its weights."

#### Q17.19 — Prefill versus decode: sizing an LLM fleet from first principles
`Level: Staff` · `Type: Math` · `Time: ~20 min`

**Ask:** Product wants an 8B GQA model (same shape as Llama-3-8B) to generate a short summary on the search results page. Expect 2,000 requests per second at peak, about 1,500 prompt tokens (query plus retrieved snippets) and 150 output tokens each, with a time-to-first-token target of 500 ms and 30 ms per output token. Using H100-class accelerators (about 1,000 TFLOPS bf16 dense, 3.35 TB/s HBM, 80 GB), estimate how many GPUs you need, explain which phase is compute bound and which is memory bound, and name the levers that move the number most.

**Listen for:**

- Prefill is compute bound at about $2N$ FLOPs per token; decode is memory-bandwidth bound because each step re-reads weights and KV cache.
- Arithmetic intensity argument: decode intensity is roughly the batch size, far below the hardware ridge point of about 300 FLOPs per byte.
- KV cache capacity, not FLOPs, limits decode batch size.
- Levers ranked by impact: prefix caching, disaggregated prefill and decode, FP8, distillation to a smaller model.

<details markdown="1">
<summary>Model answer</summary>

**Ridge point.** $1000 \times 10^{12} / 3.35 \times 10^{12} \approx 300$ FLOPs per byte. Kernels below that intensity are bandwidth bound.

**Prefill.** A forward pass costs about $2N$ FLOPs per token, so one request is $2 \times 8 \times 10^9 \times 1500 = 2.4 \times 10^{13}$ FLOPs (attention adds a few percent at 1.5k context). At 2,000 requests per second, that is $4.8 \times 10^{16}$ FLOP/s. Prefill processes many tokens per weight read, so it is compute bound; at a realistic 40-50% MFU (about 450 TFLOPS effective) one GPU prefills roughly 19 requests per second, about 53 ms each, well inside the 500 ms TTFT budget. Fleet for prefill: $4.8 \times 10^{16} / 4.5 \times 10^{14} \approx 107$ GPUs.

**Decode.** Each decode step must read all weights (16 GB in bf16) plus every active sequence's KV cache. KV per token is 128 KiB for this shape; an average live sequence holds about 1,600 tokens, around 200 MB. At batch 64, KV is about 13 GB, total read about 29 GB, so a step takes $29 / 3.35 \approx 8.7$ ms at peak bandwidth, roughly 14 ms at a realistic 60% efficiency. That meets the 30 ms per-token target and yields $64 / 0.014 \approx 4{,}600$ tokens per second per GPU. FLOP intensity at batch 64 is about 64 FLOPs per byte of weights, far below 300: we are bandwidth bound and could batch more, but KV capacity and the per-token latency target cap us. Required decode throughput: $2000 \times 150 = 300{,}000$ tokens per second, so about 65 GPUs. Cross-check with Little's law: each request decodes for $150 \times 14$ ms $= 2.1$ s, so $2000 \times 2.1 = 4{,}200$ concurrent sequences, divided by 64 per GPU, again about 65.

**Total.** About 170 GPUs of pure work; with 30% headroom for peaks, failures and imperfect batching, plan for roughly 220-250. That is a real budget line, and the conversation with product starts here.

**Levers, in the order I would pull them.**

1. **Prefix caching.** If 1,000 of the 1,500 prompt tokens are a shared system prompt and instructions, caching their KV cuts prefill FLOPs by two thirds, roughly 70 GPUs saved. Cheapest win.
2. **Disaggregated prefill and decode.** Mixing long prefills into decode batches causes per-token latency spikes. Running separate pools (or chunked prefill if you must co-locate) lets each be sized and batched for its own bottleneck.
3. **FP8 weights and KV.** Halves bytes read in decode, nearly doubling decode throughput, and FP8 tensor cores roughly double prefill throughput. Requires a quality check on the summary task.
4. **Smaller model.** A distilled 3B model cuts both phases by about 2.5x; for templated summaries quality often holds.
5. **Shorter prompts.** Fewer, tighter snippets reduce prefill linearly; often the retrieval team can cut 30% of tokens with no quality loss.
6. **Speculative or prompt-lookup decoding.** Summaries copy heavily from snippets, so acceptance rates are high and per-token latency drops at low batch.

Also question the requirement: does every query need a summary? Triggering on 30% of queries is the biggest lever of all.

</details>

**Follow-ups:**

- How does the estimate change if the output grows to 1,000 tokens?
- What breaks if you run tensor parallelism across 8 GPUs for this 8B model?
- How would you set autoscaling signals for prefill and decode pools separately?

**Red flags:**

- Sizes the fleet from FLOPs only and ignores memory bandwidth in decode.
- No sanity check via Little's law or concurrency.
- Never questions the trigger rate or prompt length.

#### Q17.20 — Quantising an LLM reranker without losing the tail
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Your 7B LLM pointwise reranker costs too much. The infra team proposes INT4 weight-only quantisation and reports "average NDCG@10 down only 0.2%". You are the technical owner. What do you need to know about how quantisation interacts with transformer internals, which scheme would you choose for this workload, and what evidence would you require before launch?

**Listen for:**

- Activation outliers: a few hidden dimensions with magnitudes 10-100x larger, which make naive INT8 activation quantisation fail.
- Distinguishes weight-only (W4A16, helps bandwidth-bound decode) from weight-and-activation (W8A8, FP8, helps compute-bound prefill).
- Recognises a reranker is prefill-dominated, so W4A16 may save memory but little latency.
- Evaluation beyond the average: score calibration, tail slices, ranking flips near the decision boundary.

<details markdown="1">
<summary>Model answer</summary>

**What the internals do to quantisation.** Transformer weights are well behaved and quantise to 8 bits almost losslessly and to 4 bits with modest loss if you use error-compensating methods: GPTQ quantises column by column and uses second-order information to push the error into not-yet-quantised columns; AWQ scales salient channels (identified by activation magnitude) before quantising. Activations are harder. From around 6B parameters, LLMs develop a handful of hidden dimensions with very large magnitudes, tied to attention sinks and to specific tokens such as delimiters. Per-tensor INT8 activation quantisation then wastes the whole range on outliers and crushes everything else. Fixes are LLM.int8() (keep outlier dimensions in fp16), SmoothQuant (migrate scale from activations to weights with a per-channel factor), rotation methods such as QuaRot and SpinQuant (apply an orthogonal rotation so outliers spread across dimensions), or FP8, whose exponent bits handle dynamic range natively.

**Match the scheme to the bottleneck.** A pointwise reranker reads a query and a document of a few hundred tokens and emits one score: it is almost pure prefill, which is compute bound. W4A16 shrinks weights 4x and speeds up bandwidth-bound decode, but in prefill the weights are dequantised to bf16 and the matmuls run at bf16 speed, so latency barely improves; at large batch it can even be slower because of dequantisation overhead. The right scheme here is W8A8 in FP8 (on hardware that supports it) or INT8 with SmoothQuant: it roughly doubles matmul throughput. INT4 makes sense if memory is the constraint, for example fitting the model on smaller GPUs or co-locating with other models.

**Evidence I would require.**

1. **Calibration of scores.** A reranker's score feeds thresholds, blending with other features, and sometimes auctions. Quantisation can shift and compress the score distribution even when ranking is preserved. Compare score histograms and expected calibration error, and re-fit any downstream calibrator.
2. **Rank agreement, not just NDCG.** Measure Kendall tau and the fraction of top-10 sets that change between bf16 and quantised models on production traffic. An average 0.2% NDCG loss can hide 5% of queries with large changes.
3. **Tail slices.** Long documents, non-Latin scripts, rare tokens, numeric and SKU-heavy queries. Outlier activations concentrate on unusual tokens, so damage concentrates there. Report per-slice deltas with confidence intervals.
4. **Long-input behaviour.** Errors accumulate with depth and sequence length; check the longest 5% of inputs separately.
5. **Online A/B** with guardrails on the slices above, because offline labels underweight the tail.

**Where KV quantisation fits.** For a reranker, KV cache is short-lived and small; it matters only if you score many documents against a shared query prefix with prefix caching, in which case FP8 KV is low risk.

**Decision.** I would ship FP8 W8A8 after the evidence above, keep a bf16 shadow on 1% of traffic to monitor drift, and treat INT4 as a memory play for a different deployment, not a latency play for this one. If cost is still too high, distillation to a smaller reranker usually beats more aggressive quantisation of a large one.

</details>

**Follow-ups:**

- Why do outlier features appear, and why do they make per-tensor scaling fail?
- How does quantisation-aware training compare with post-training quantisation for this case?
- What would change for a listwise reranker that generates a permutation?

**Red flags:**

- Accepts the average metric without slice analysis.
- Assumes INT4 always means faster.
- Unaware of activation outliers.

### Principal

#### Q17.21 — Attention, SSMs or hybrids for user-sequence modelling
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Our user-modelling stack encodes each user's last 2,000 actions with a transformer for retrieval and ranking. Research proposes moving to Mamba-style SSMs to reach 100K-action histories. Make the multi-year call.

**Listen for:**

- Precise SSM properties: selective recurrence, constant-size state, parallel scan training, $O(1)$ per-step inference.
- The recall versus compression trade-off and why it matters differently for user sequences than for language.
- Serving architecture implications: incremental state update versus recomputation, state storage per user.
- Hybrid options and alternatives: linear attention, target-aware attention, retrieval over history.
- Experiment plan with kill criteria; hedging.

<details markdown="1">
<summary>Model answer</summary>

First, the mechanics. A selective SSM computes $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$, $y_t = C_t h_t$ with input-dependent discretisation, trained by parallel scan, with inference cost $O(1)$ per new event and a fixed-size state (e.g. a few thousand to tens of thousands of floats per layer). A transformer over $L$ events costs $O(L^2)$ to encode and must store or recompute a KV cache of $O(L)$ per user.

Why it is attractive here: user histories are append-only streams, and an SSM state can be updated *incrementally* at event time: store the state per user (say 64 KB), apply one recurrent step per new action in a streaming job, and serving reads a fresh state with no sequence encoding at request time. For a transformer, you either recompute over 2,000 events at request time (expensive) or cache a pooled embedding that goes stale. That is an architectural win independent of benchmark quality.

Why to be careful: a fixed state is lossy. The ranking signal often needs *exact* recall of specific earlier items relative to the candidate ("viewed this exact product 3 weeks ago", "bought this brand twice"), which is attention's strength and the documented weakness of SSMs on associative recall and copying. Target-aware attention (DIN-style, candidate attends over history) is precisely a retrieval operation. And 100K actions is mostly noise for many users; the median user does not have that history, and value per extra action decays.

My call, as a sequence of bets:

1. **Year 1, separate the two jobs.** Long-horizon summarisation (interests, tastes) is a good SSM or linear-attention job: an incrementally updated user state over the full history. Short-horizon, candidate-specific precision is an attention job over the last few hundred events plus *retrieved* older events (search the history by candidate category/embedding, as in SIM-style two-stage user-interest modelling). Ship a hybrid: SSM state plus target-aware attention over recent and retrieved events.
2. **Experiment design.** Offline: same data and compute budgets, compare transformer-2K, SSM-100K, hybrid; slice by history length, by repeat-purchase versus discovery, by freshness. Online: A/B on retrieval recall and ranking metrics. Kill criterion: if the SSM's long history does not improve heavy-user slices by a pre-agreed margin over transformer-2K plus retrieval, it does not justify the platform change.
3. **Platform investment** only after the bet pays: per-user state storage and streaming updates, versioned state (a model change invalidates all states; plan for backfill by replaying event logs), and consistency between training (scan over logged sequences) and serving (incremental), which is a fresh class of train/serve skew.
4. **Hedge.** Generative recommenders with efficient attention variants (for example HSTU-style architectures, Zhai et al., 2024) are another credible path at large sequence lengths; keep a small team tracking both, since hardware and kernels shift the relative economics yearly.

The principal-level point: the decision is driven less by perplexity-style benchmark wins than by which architecture makes the *serving system* simpler and fresher, and by being honest about which part of the signal needs exact recall.

</details>

**Follow-ups:**

- How do you backfill SSM states after a model change for 500M users? Expected: replay event logs in a batch scan; cost and window truncation.
- How would you test that the state is not just a recency average? Expected: probes for long-past-interest recall, counterfactual history edits.
- What if the hardware roadmap brings much cheaper attention? Expected: revisit; the serving-freshness argument remains.

**Red flags:**

- Decides on benchmark claims alone without serving architecture.
- Treats SSM and attention as interchangeable.

#### Q17.22 — Build, adopt or adapt a foundation model
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Leadership asks whether we should pretrain our own LLM family to power search, recommendation and ads, or build on open-weight models. Give me a recommendation and the architecture decisions you would lock in either way.

**Listen for:**

- Separates what needs to be owned (data, adaptation, evaluation, serving) from what can be borrowed (base pretraining).
- Cost and talent numbers; refresh cadence; licence and governance.
- Architecture choices with internals justification: GQA or MLA, tokenizer, context length, dense versus MoE, sizes driven by serving.
- Portfolio thinking: teacher-student family.
- Exit criteria and reversibility.

<details markdown="1">
<summary>Model answer</summary>

Recommendation: adapt open-weight bases by default; invest heavily in data, continued pretraining, post-training, distillation and serving; reserve pretraining from scratch for a narrow case where we have a structural advantage (for example, a small model whose tokenizer and data are dominated by our catalogue and behaviour logs).

Reasoning:

- **Economics.** A competitive 70B dense pretrain at about 15T tokens is $6 \times 7 \times 10^{10} \times 1.5 \times 10^{13} \approx 6.3 \times 10^{24}$ FLOPs, roughly 4.4M H100-hours at 40% MFU, plus ablations and failures (often 2x to 3x), plus a team of 20 to 40 people for a year, and the frontier moves every six months. Open bases arrive on a cadence we cannot match, so our pretrain must beat "next open base plus our adaptation" by a margin that pays for itself.
- **Where advantage lives.** Our moat is proprietary data (queries, clicks, conversions, catalogue), task-specific evaluation, and latency/cost engineering. All three are exploitable through continued pretraining on domain text, SFT and preference tuning, and distillation into small models that actually serve traffic.
- **Risk.** Licence terms (usage restrictions, attribution), supply continuity of open models, and safety/compliance of models we did not train. Mitigate with a multi-vendor base strategy and an abstraction layer so swapping bases is a re-adaptation, not a rewrite.

Architecture decisions to lock in, either way:

1. **A model family sized by serving, not leaderboard.** A large teacher (70B-class or MoE) used offline for labelling, judgement and distillation; mid-size (7B to 14B) for near-line tasks; small (under 1B to 3B) and encoder models for online query understanding, embeddings and reranking. Train small models far past Chinchilla.
2. **Attention with GQA or MLA**, since our cost is decode-bound; KV cache per token is a first-class spec line.
3. **Tokenizer governance.** If we extend a base tokenizer for catalogue identifiers and locales, every downstream model, index and cache depends on it; a single owner, versioning, and fertility dashboards per locale.
4. **Context length** set by measured need (most of our tasks fit in 4K to 16K); long context as a separate, priced capability.
5. **Dense for online, MoE for offline throughput.** MoE where large-batch throughput dominates; dense where latency and memory dominate.
6. **Evaluation as the product.** A shared, contamination-controlled evaluation suite across search, recs and ads tasks that gates every base swap.

Exit criteria for the default: revisit from-scratch pretraining if (a) open bases stop being released at competitive quality with usable licences, or (b) a domain-pretrained small model beats the adapted open model by a margin that moves a top-line metric in an online test, at equal serving cost.

</details>

**Follow-ups:**

- How do you de-risk an open-base swap every six months? Expected: automated adaptation pipeline, regression suite, shadow traffic.
- What would make you choose MLA over GQA? Expected: decode-bound serving at long context with kernel support available; MLA's complexity is justified only when cache dominates.

**Red flags:**

- "Pretrain our own because data is our moat" without arithmetic.
- No view of the serving-sized model family.

#### Q17.23 — Post-mortem: the tokenizer upgrade that broke retrieval
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Six weeks after the platform team upgraded the shared tokenizer and base model to a new version with a larger multilingual vocabulary, revenue in three Asian markets dropped 2% and nobody can find the cause. Run the investigation and tell me what you change organisationally.

**Listen for:**

- Enumerates coupled artefacts: embedding indexes, caches, ANN, feature stores, downstream fine-tunes, generative docid vocabularies.
- Hypotheses tied to internals: mixed-version embeddings, truncation shifts, normaliser change, position limits.
- A disciplined investigation: slice, bisect versions, compare token statistics, check index provenance.
- Organisational fix: tokenizer as versioned contract, compatibility tests, staged rollouts with locale slices.
- Blameless framing and prevention over heroics.

<details markdown="1">
<summary>Model answer</summary>

**What changed, really.** A tokenizer change is not a library bump; it changes the input space of every model built on it. Coupled artefacts: query and document embedding models; the ANN index (built with old document embeddings); cached query embeddings; cross-encoders and their truncation budgets; generative retrieval docid tokens; LLM-based features (query rewrites, labels) feeding rankers; and per-locale normalisation.

**Hypotheses grounded in internals:**

1. *Mixed embedding versions.* Query encoder re-fine-tuned on the new tokenizer, but the document index in those markets was rebuilt only partially (or the backfill is lagging), so queries and documents live in drifting spaces. Symptom: recall drop concentrated on older documents.
2. *Truncation shift.* The new vocabulary lowers fertility for Thai/Japanese/Korean, so more of each document fits, changing which fields the model sees relative to its training distribution; or the opposite for some scripts if byte fallback increased. Symptom: changed relevance on long listings.
3. *Normaliser change.* New version applies NFKC where the old did not: fullwidth characters, katakana variants, and half-width forms now map differently; identifiers stop matching the lexical path and the embedding path simultaneously.
4. *Downstream LLM feature drift.* Query rewrites or attribute extraction now tokenise differently and produce different outputs, shifting ranking features without any ranking model change.

**Investigation.** Slice the 2% by market, query class (head/tail, identifier-like, script), and surface (retrieval recall versus ranking). Bisect by replaying a frozen query set through old and new stacks component by component (tokenizer only, then embedding, then index, then ranker) and diffing outputs; compute token statistics (fertility, truncation rate, unknown or byte-fallback rate) per locale for both versions; audit index provenance (which model version produced each shard's vectors). Usually the culprit is found at the first component where outputs diverge on the failing slice.

**Organisational changes.**

- Treat the tokenizer plus normaliser as a versioned contract with an owner, a compatibility test suite (golden strings per locale, identifiers, numbers), and a manifest listing every dependent artefact.
- Embed tokenizer and model versions in every vector and feature; refuse to score across mismatched versions.
- Staged rollouts with per-locale guardrail metrics, not global averages, and a dual-serve period for indexes.
- Pre-launch "blast radius" review for shared-foundation changes, the same way we review schema migrations.

</details>

**Follow-ups:**

- How would you design the index migration so this cannot recur? Expected: dual indexes, versioned queries, atomic cutover per shard set.
- Who should own tokenizer decisions? Expected: a platform owner with a cross-org review, not each model team.

**Red flags:**

- Debugs by retraining the ranker.
- Treats it as one team's bug instead of a systemic coupling problem.

#### Q17.24 — Test-time compute: a three-year bet for search
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Since 2024, reasoning models trained with reinforcement learning trade inference-time tokens for accuracy, and their benchmark gains are large. Your CEO asks whether the search and recommendations organisation should re-architect around "thinking" models over the next three years. Give a recommendation, the economic model behind it, and how you would structure the investment so that you are not wrong either way.

**Listen for:**

- Frames test-time compute as a new cost axis: tokens per request times traffic, not a fixed model cost.
- Separates request classes: head queries (cache, cheap), complex tail and agentic tasks (where reasoning pays), offline workloads (labelling, catalogue enrichment) with no latency budget.
- Uses distillation as the bridge: spend reasoning compute offline to train cheaper online models.
- Staged bets with explicit kill or scale criteria; avoids an all-in re-architecture.

<details markdown="1">
<summary>Model answer</summary>

**Recommendation.** Do not re-architect the online path around reasoning models. Do re-architect the *compute allocation* so that the system can decide, per request, how much inference to spend, and put reasoning models first where latency does not bind: offline data generation, relevance labelling, and a gated slice of complex queries.

**The economics.** A reasoning model may emit 1,000-10,000 hidden tokens per request. Using the decode estimate for an 8B model (about 4,500 tokens per second per GPU), 2,000 tokens of thinking costs roughly 0.45 GPU-seconds per request; at 50,000 queries per second that is over 20,000 GPUs, before considering that useful reasoning models are larger than 8B. Latency is worse: 2,000 sequential tokens at 15 ms each is 30 seconds. Neither fits a search results page. The value curve is also uneven: for navigational and head queries, today's ranker is already near the ceiling, while for multi-constraint or exploratory queries ("waterproof hiking boots under 150 dollars that fit wide feet and ship by Friday") reasoning genuinely changes quality. Roughly, spend should follow the marginal gain per token, which is concentrated in a small fraction of traffic.

**Three horizons.**

1. **Year 1, offline.** Use reasoning models as teachers: generate relevance labels with rationales, synthesise hard negatives, rewrite queries, enrich catalogue attributes. Distil into the existing cross-encoders and query-understanding models (see [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md)). Measurable win, no latency risk, and it builds the eval harness you will need later.
2. **Year 1-2, routed online.** Build a router that estimates query complexity and value, and sends a few percent of traffic to an asynchronous or "deep" mode with a different UX (progressive results, a research panel). Budget thinking tokens per request and measure quality per token. This is an agentic product surface (see [LLM agents, tool use and reasoning](./29_llm_agents_tool_use_and_reasoning.md)), not a ranker replacement.
3. **Year 2-3, platform.** Make inference compute a first-class, schedulable resource: variable-budget serving, prefix and result caching for reasoning traces, and evaluation that reports quality against cost curves rather than single points. Hardware and serving costs per token have been falling fast; the platform lets you move the routing threshold as they fall without another re-architecture.

**Not wrong either way.** If reasoning costs collapse faster than expected, the router simply widens its slice and the distilled models become fallbacks. If reasoning gains plateau or do not transfer to your domain, you have still banked better labels and distilled models from year 1. The only irreversible mistake is rebuilding the latency-critical path around a cost structure that you cannot afford at full traffic.

**Organisation.** A small applied research team owns the teacher pipeline and evaluation; the ranking teams own distillation targets; the platform team owns variable-budget serving. Success metrics per horizon: label quality and downstream NDCG gains; quality per GPU-second on the routed slice; cost per quality point across the fleet. Review the routing threshold quarterly against token prices.

</details>

**Follow-ups:**

- How would you measure whether reasoning helps on your domain rather than on public benchmarks?
- What new failure modes appear when reasoning traces drive ranking decisions?
- How does this change if a vendor offers reasoning at one tenth of today's price per token?

**Red flags:**

- Either "ignore it, too expensive" or "replace the ranker with a reasoning model" with no economics.
- No routing or tiering of traffic.
- No plan to capture value offline through distillation.

#### Q17.25 — Architecture decisions that outlive the model: dense or MoE, and what to lock in
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Your company will train an in-house model family over the next three years, used by search, ads and recommendations for embeddings, reranking, query understanding and generation. Hardware procurement is decided now for the next two years. Which architectural choices are cheap to change between model generations and which are effectively locked in by the fleet, the data pipelines and downstream consumers? Specifically, would you build the family as dense or mixture-of-experts, and how would you de-risk that choice?

**Listen for:**

- Distinguishes reversible choices (depth, width, FFN ratio, training recipe) from sticky ones (tokeniser, embedding dimension consumed by indices, context length contracts, MoE versus dense given hardware topology).
- MoE economics: compute scales with active parameters, memory with total parameters; wins at high batch on large interconnected fleets, loses for small, latency-bound, many-replica deployments.
- Workload mix analysis: most search, ads and recsys inference is short-prefill scoring and embedding at huge QPS, often on smaller nodes.
- De-risking: a shared data and eval backbone, a dense small tier for distillation, MoE only where serving topology supports it.

<details markdown="1">
<summary>Model answer</summary>

**Sticky versus reversible.** Some choices are internal to a checkpoint and can change every generation: layer count, width, FFN ratio, normalisation, optimizer and data mix. Others leak into the rest of the company and are expensive to change:

- **Tokeniser.** Changes break cached prefixes, token-level features, length limits and, as in the tokeniser post-mortem earlier in this chapter, retrieval behaviour. Pick one with good multilingual and numeric coverage and keep it across generations.
- **Embedding interfaces.** Dimension, normalisation and similarity function are baked into ANN indices and feature stores; changing them means re-embedding billions of items (see [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md)). Use Matryoshka-style training so you can change served dimension without changing the contract.
- **Context-length and latency contracts** with product teams.
- **Dense versus MoE**, because it is coupled to hardware topology that you are buying now.

**MoE economics.** An MoE with 8 experts and top-2 routing might have about 47B total parameters but about 13B active per token. Training FLOPs and prefill compute scale with the 13B, so quality per training FLOP is better than a 13B dense model. Memory scales with the 47B: about 94 GB in bf16 just for weights, so it needs multiple GPUs per replica and expert parallelism with all-to-all communication, which wants fast intra-node interconnect. At large batch nearly every expert is touched each step, so decode reads close to all 47B weights; MoE's bandwidth advantage appears mainly at moderate batch. Load imbalance, token dropping and routing instability add operational cost.

**The workload mix decides.** In search, ads and recommendations, most inference volume is short-input scoring, embedding and classification at very high QPS with tight latency, deployed on many smaller replicas close to the ranking services. That favours small dense models (1-8B) with predictable latency and easy quantisation. Generation and agentic workloads (summaries, assistants, offline labelling) are lower QPS and can run on large interconnected nodes, where MoE's quality-per-FLOP pays off.

**Recommendation.** Two tiers sharing one tokeniser, one data pipeline and one evaluation suite:

1. A **large MoE teacher** for generation, offline labelling and synthetic data, trained and served on the high-interconnect part of the fleet.
2. A **dense student family** (for example 0.5B, 3B, 8B) distilled from the teacher, used for embeddings, rerankers and query understanding on commodity inference nodes.

Procure accordingly: a minority of tightly interconnected nodes for training and the teacher, and a majority of inference-optimised accelerators with strong FP8 support for the dense tier.

**De-risking.**

- Run a scaled-down dense versus MoE comparison at equal training FLOPs and at equal serving cost on your own tasks before committing the large run; public results are measured on different workloads.
- Keep the serving stack model-agnostic (one engine supporting both) so the teacher can switch architecture in the next generation without touching consumers.
- Version every sticky interface and budget a migration path, including re-embedding cost, before you need it.
- Revisit annually: hardware with larger memory and faster interconnect shifts the break-even toward MoE, and hybrid attention-SSM models may change long-context economics.

The Principal-level point: the model is replaced every year; the tokeniser, embedding contracts and fleet are not. Optimise the sticky decisions for five years and keep the rest cheap to change.

</details>

**Follow-ups:**

- What would make you choose a single shared MoE for all workloads?
- How do you price a tokeniser change across the company before approving it?
- What signals would tell you that the procurement split is wrong after one year?

**Red flags:**

- Chooses MoE or dense from benchmark leaderboards without considering serving topology.
- Treats the tokeniser and embedding dimension as free to change.
- No connection between architecture and hardware purchase.

## Case study / design exercise

**Prompt.** Design the model and serving plan for an LLM-based listwise reranker in product search. For each query, the system receives the top 50 candidates from first-stage retrieval, each represented in about 200 tokens (title, key attributes, price), plus a 100-token instruction and query. The reranker outputs a permutation of the top 20. Traffic: 3,000 QPS peak for the slice routed to it (complex, long-tail queries). Latency budget for this stage: p99 300 ms. You may fine-tune any open model up to 8B parameters.

**Constraints and numbers to use.** H100 80 GB, about 989 TFLOP/s dense bf16 peak, 3.35 TB/s HBM. Assume 40% MFU in prefill. Candidate models: 1B, 3B, 8B dense, all GQA with 8 KV heads and $d_h = 128$; layer counts 16, 28, 32 respectively.

**Expected phases.**

1. Clarify: is it listwise generation or listwise scoring? (Generation of 20 IDs is about 60 to 100 output tokens.)
2. Compute prefill tokens per request: $100 + 50 \times 200 = 10{,}100$, and compare with output tokens.
3. Compute FLOPs and KV cache per request for each size; derive GPUs needed.
4. Identify the bottleneck (prefill compute versus decode latency) and propose architecture changes: single-token scoring instead of generation, shorter candidate representations, prefix caching, smaller model with distillation.
5. Training plan: teacher labels, permutation augmentation against position bias, evaluation.
6. Failure modes and rollout.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Quantification | Correct prefill FLOPs, KV size, GPU count within 2x | Identifies that generation latency, not FLOPs, breaks p99, and quantifies both |
| Architecture | Picks a size with justification; uses GQA cache maths | Replaces generation with single-pass scoring, proposes distillation into a cross-encoder for the head |
| Quality | Plans position-bias mitigation and offline metrics | Designs teacher-student pipeline and online guardrails per query class |
| Systems | Batching and prefix caching | Routing policy deciding which queries deserve the LLM stage, with cost-per-gain curve |
| Risk | Lists failure modes | Rollback, shadow traffic, and cost guardrails tied to business metrics |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Prefill per request.** 10,100 tokens. For the 8B model, parameter FLOPs $2 \times 8 \times 10^9 \times 10^4 \approx 1.6 \times 10^{14}$; attention (causal, about $n_{\text{layers}} \cdot d \cdot n^2$) $32 \times 4096 \times 10^8 \approx 1.3 \times 10^{13}$; total about $1.75 \times 10^{14}$. At $400$ TFLOP/s effective: 0.44 s of one GPU per request. At 3,000 QPS that is 1,300 GPUs for prefill alone. Not viable. For the 1B model (about $2.2 \times 10^{13}$ per request): about 165 GPUs. For 3B: about 500.

**KV cache.** 8B: $2 \times 32 \times 8 \times 128 \times 2 = 128$ KiB per token, so 1.3 GB per request; fine for memory, irrelevant compared with compute.

**Decode.** Generating 20 IDs at 3 to 5 tokens each is 60 to 100 sequential steps; at even 10 ms per step for a batched 8B decode, 0.6 to 1.0 s. Breaks p99 regardless of GPU count. So generation must go.

**Redesign.**

- Replace listwise generation with *single-pass listwise scoring*: append a special token after each candidate, and score each candidate from the hidden state at its marker (a linear head), trained with a listwise loss (softmax cross-entropy over candidates, or LambdaLoss) against teacher permutations. One prefill, no decode. Candidates still attend to each other, so listwise context is preserved (use a mask so candidates see the query and optionally each other).
- Shrink candidate text to about 80 tokens (title plus top attributes): prefill drops to about 4,100 tokens.
- Use the 1B or 3B model distilled from an offline 8B-to-70B teacher that does full listwise generation with permutation self-consistency (multiple shuffled orders, aggregate) to remove position bias.
- Cost for 3B at 4,100 tokens: about $2.6 \times 10^{13}$ FLOPs, 65 ms GPU time; 3,000 QPS needs about 200 GPUs at 100% packing, plan 260 with headroom. For 1B: under 100 GPUs. Choose by offline NDCG gain per GPU.
- Prefix caching: the instruction is shared, a small win; the query is per-request, so caching is modest.

**Training.** Teacher labels on a few million queries; train with randomised candidate order to kill position bias; evaluate NDCG@10 on human-labelled tail queries, plus positional bias tests (shuffle invariance). Guardrails: fallback to the cross-encoder order on timeout.

**Routing.** Only route queries where the cross-encoder is uncertain (low score margin) or long-tail classes where offline gains are largest; plot gain versus traffic fraction and choose the knee.

</details>

## Rapid-fire round

1. Why is decode memory-bound but prefill compute-bound?
2. Bytes per token of KV cache for 32 layers, 8 KV heads, $d_h = 128$, fp8?
3. What is the receptive field of 32 layers of sliding-window attention with $w = 4096$?
4. Which positions does RoPE rotate: Q, K, V?
5. Why $\frac{8}{3}d$ for SwiGLU's hidden size?
6. What does the router z-loss penalise?
7. Chinchilla-optimal tokens for a 10B model?
8. What is an attention sink?
9. Why is MQA awkward with tensor parallelism of 8?
10. What does YaRN's temperature correct for?
11. Why is mean pooling questionable for a causal decoder embedder?
12. What is byte fallback in a SentencePiece tokenizer?
13. Does FlashAttention reduce FLOPs?
14. Name one task where SSMs provably lag transformers.

<details markdown="1">
<summary>Answers</summary>

1. Decode processes one token per sequence per step, so each weight and cached KV byte read from HBM yields about 1 to batch-size FLOPs; prefill processes thousands of tokens per weight read, giving high arithmetic intensity.
2. $2 \times 32 \times 8 \times 128 \times 1 = 65{,}536$ bytes, 64 KiB.
3. About $32 \times 4096 \approx 131$K tokens theoretically; effective range is much shorter.
4. Q and K only.
5. A gated FFN has three matrices; $3 \cdot d \cdot \frac{8}{3}d = 8d^2$ matches the $2 \cdot d \cdot 4d$ of a standard FFN.
6. The squared log-sum-exp of router logits, keeping logits small for numerical stability.
7. About 200B tokens.
8. Initial tokens that receive large attention mass regardless of content, acting as a no-op target; keeping them stabilises streaming windows.
9. One KV head cannot be split across 8 GPUs, so it is replicated and its memory saving partly evaporates.
10. Increased attention entropy when attention is spread over a longer interpolated context.
11. Earlier tokens never see later ones, so their states are partial views; last-token or bidirectional adaptation is preferred.
12. Characters not in the vocabulary are encoded as their UTF-8 bytes rather than an unknown token.
13. No; it reduces HBM traffic and memory, and in backward adds recomputation FLOPs.
14. Copying long strings or associative recall of arbitrary earlier tokens.

</details>

## Preparation notes for candidates

- Be able to write, from a blank page and in under five minutes: attention with the $\sqrt{d_k}$ argument, the KV-cache formula, $C = 6ND$, the online softmax update, the RoPE angle identity, the Switch balancing loss. Interviewers at this level use these as warm-ups and then escalate to systems questions immediately.
- Do the arithmetic on a model you actually use: parameters, FLOPs per token at your context, KV per token, max batch on your GPU. Candidates who quote their own production numbers stand out.
- Implement a tiny decoder (a few hundred lines) with RoPE, GQA, RMSNorm and SwiGLU, and verify your blockwise attention against a reference. Then extend context with PI and YaRN and watch what breaks.
- Common traps: confusing total and active MoE parameters; quoting nominal context as effective; saying FlashAttention is approximate; forgetting that tokenizer limits are in tokens; treating Chinchilla as the right answer for deployed models.
- For Staff and Principal loops, rehearse turning internals into decisions: "because KV per token is X, we choose Y, which changes cost by Z."
- Cross-reference [Deep learning fundamentals](./03_deep_learning_fundamentals.md) for optimisation basics and [Efficient inference and serving](./20_efficient_inference_and_serving.md) for the serving side of these numbers.

## Further reading

- Vaswani et al., 2017, *Attention Is All You Need* — the baseline architecture and the $\sqrt{d_k}$ scaling.
- Xiong et al., 2020, *On Layer Normalization in the Transformer Architecture* — why pre-LN trains without long warmup.
- Zhang and Sennrich, 2019, *Root Mean Square Layer Normalization* — RMSNorm.
- Shazeer, 2020, *GLU Variants Improve Transformer* — SwiGLU and friends.
- Su et al., 2021, *RoFormer: Enhanced Transformer with Rotary Position Embedding* — RoPE derivation.
- Press et al., 2022, *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation* — ALiBi.
- Chen et al., 2023, *Extending Context Window of Large Language Models via Positional Interpolation* — PI.
- Peng et al., 2023, *YaRN: Efficient Context Window Extension of Large Language Models* — by-parts interpolation plus temperature.
- Shazeer, 2019, *Fast Transformer Decoding: One Write-Head is All You Need* — MQA.
- Ainslie et al., 2023, *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* — GQA and uptraining.
- DeepSeek-AI, 2024, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* — MLA and fine-grained MoE.
- Dao et al., 2022, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* — IO-aware exact attention.
- Liu et al., 2023, *Ring Attention with Blockwise Transformers for Near-Infinite Context* — sequence-parallel attention.
- Fedus et al., 2022, *Switch Transformers* — top-1 routing, balancing loss, capacity factor.
- Kaplan et al., 2020, *Scaling Laws for Neural Language Models*; Hoffmann et al., 2022, *Training Compute-Optimal Large Language Models* — the two scaling-law poles.
- Schaeffer et al., 2023, *Are Emergent Abilities of Large Language Models a Mirage?* — the metric-artefact argument.
- Olsson et al., 2022, *In-context Learning and Induction Heads* — mechanistic account of ICL.
- Gu and Dao, 2023, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* — selective SSMs.
- Jelassi et al., 2024, *Repeat After Me: Transformers are Better than State Space Models at Copying* — the recall limitation.
- BehnamGhader et al., 2024, *LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders* — decoder-to-embedder conversion.
