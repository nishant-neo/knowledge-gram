---
title: "Tokens are All You Need: Dual-purpose Semantic IDs for Achieving LLM-Level I/O Efficiency in Recommendation Systems"
authors: Baolei Li, Yiping Yuan, Yilin Zheng, Likang Yin, Ling Liu, Fabio Soldo, Romer Rosales, Xinyang Yi, Lichan Hong
affiliation: YouTube / Google DeepMind
venue: RecSys '26, Minneapolis, USA (arXiv:2607.24865v1 [cs.IR], 26 Jul 2026)
tags:
  - recommendation-systems
  - semantic-ids
  - quantization
  - embedding-compression
  - generative-retrieval
  - youtube
  - google
  - paper-summary
---

# Tokens are All You Need: Dual-purpose Semantic IDs for Achieving LLM-Level I/O Efficiency in Recommendation Systems

## TL;DR

YouTube/Google DeepMind propose **Dual-purpose Semantic IDs**: instead of using discrete Semantic IDs (SIDs) purely as replacements for item IDs (the standard generative-retrieval usage), they make each SID *also* serve as a compressed, on-the-fly-reconstructable stand-in for the item's full high-dimensional dense content embedding. A lightweight **Semantic Decoder (SiDec)** reconstructs an approximate dense embedding from the SID codebook tokens at training/serving time, instead of storing, logging, or joining massive floating-point vectors. This breaks the "Memory Wall" I/O bottleneck that limits recommendation systems from scaling the way LLMs do. Deployed in production ranking and retrieval systems at YouTube, delivering measurable **Online Satisfied Engagement** gains (e.g., +0.80% Watchpage, +0.22% Homepage) with **negligible additional I/O cost** versus the existing SID-based baseline.

---

## 1. Problem Being Solved

### 1.1 The "Memory Wall"
LLMs scale elegantly because they are **compute-bound** and operate over a unified, compact discrete token vocabulary. Large-scale recommendation systems, by contrast, are **memory/I/O-bound**: they rely on massive, dense floating-point embedding tables for users, items, and high-dimensional continuous features (e.g., pre-trained content/video-language-model embeddings). Ingesting these dense vectors during training and inference creates severe I/O and memory-bandwidth bottlenecks — especially as user activity sequences scale to lengths of 10⁴ or higher.

### 1.2 Generative Retrieval Solved Half the Problem
Generative retrieval (e.g., TIGER) replaced meaningless atomic item IDs with sequences of discrete Semantic ID tokens, aligning item representation with the discrete-token paradigm LLMs use. This helps with the cold-start problem and gives a compact identifier. **However**, prior work uses SIDs *only* as discrete identification tokens — high-dimensional continuous inputs (complex contextual signals, historical engagement densities, pre-trained content embeddings) still have to be handled as inefficient dense floating-point vectors alongside the SIDs. The I/O problem for *content features* (as opposed to item identity) was left unsolved.

### 1.3 Inspiration from Computer Vision
The paper draws an explicit analogy to **VQ-VAE** and **VQGAN**: these works proved that continuous, high-dimensional spatial data (pixels) could be compressed into discrete, codebook-indexed token sequences without losing intrinsic semantic meaning — letting standard Transformers process images as efficiently as text. The implication: high-dimensional continuous *feature* distributions (not just item identities) don't need to stay in native floating-point format to retain predictive power.

---

## 2. Proposed Solution: Dual-Purpose Semantic IDs

The core idea: make the **same** Semantic ID token sequence serve **two simultaneous roles** inside the recommendation model:

1. **Collaborative Identity (In-Graph Collaborative Identity Embedding Learning)** — treat `S_i` as a set of categorical features; the model learns embeddings per token to capture user-item interaction patterns and generalize via shared prefixes (already an established/actively-deployed technique, per prior work [14]).
2. **Content Reconstruction (Semantic Decoding, "SiDec")** — treat `S_i` as a compressed pointer to the item's dense content embedding, and reconstruct an *approximation* of that embedding on-the-fly at training/serving time via a lightweight decoder, instead of storing/logging/joining the full floating-point vector.

**This paper's experimental focus is specifically on validating the SiDec (content reconstruction) half** of the framework, since the collaborative-identity half is already well-studied and in production.

### 2.1 Semantic ID Generation via Quantization

For item `i` with high-dimensional content embedding `e_i ∈ R^d` (from a pre-trained content model, e.g. a video-language model or multimodal transformer), compress it into a `K`-token discrete Semantic ID via hierarchical quantization (e.g., **RQ-VAE**):

`S_i = [t_i,1, t_i,2, ..., t_i,K]`

where each `t_i,k ∈ {1,...,V}` is an index into a shared codebook `C` of size `V`.

**Compression math**: storage drops from `d × 32` bits (FP32 dense vector) to `K × log2(V)` bits — a typical **compression ratio of 50–100×**.

### 2.2 Semantic Decoding (SiDec)

Introduce:
- An operator `φ` — a static **codebook lookup + aggregation** over the K tokens.
- A lightweight, learnable **Semantic Decoder `f_θ`** (an MLP or shallow Transformer) operating on `φ(S_i)`.

Together they reconstruct an approximation of the original content embedding:

`ê_i = f_θ(φ(S_i))`

**Training**: during Semantic ID generation, the codebook and reconstruction are trained jointly to minimize MSE against the true content embedding:

`L_rec = Σ_{i∈I} ||e_i − f_θ(φ(S_i))||²`

By **freezing the decoder** during downstream recommendation-model training (or fine-tuning with a small learning rate), `ê_i` stays a stable, content-centric signal that is **independent of item popularity**.

### 2.3 Four Strategies for Collaborative Identity Embedding

To balance memorization (specific item behavior) vs. generalization (sharing patterns across similar items), the paper considers 4 ways to embed the K-token SID within the model graph:

1. **Unigram Representation**: each token treated as an independent categorical feature — `x_i^uni = Aggregate({Emb_k(t_i,k) | k=1..K})`. Lowest memory footprint, but no cross-level dependency modeling.
2. **Overlapping Bigram Representation**: sliding-window pairs of adjacent tokens — `x_i^over = Aggregate({Emb_{k,k+1}(t_i,k, t_i,k+1) | k=1..K-1})`. Captures local "semantic neighborhoods" spanning sub-clusters; more robust to minor quantization noise.
3. **Nested N-gram (Hierarchical) Representation**: embeds the *prefix* of the ID at each depth — `x_i^nest = Aggregate({Emb_{1:k}(t_i,1,...,t_i,k) | k=1..D})`. Items sharing a semantic prefix (e.g., all "Jazz Music" videos) share the same top-level embeddings; explicitly hierarchical, good for tail items via parent-cluster behavior. `D ≤ K` controls granularity; random hashing can limit N-gram vocab size for `k > 2`.
4. **Sentence Piece Model (SPM)**: adaptively learns token combinations from the empirical data distribution (à la subword tokenization in NLP) — `x_i^spm = Emb({SPM(t_i,1,...,t_i,k) | k=1..K})`.

**Trade-offs**: Nested N-gram and SPM are preferred for **cold-start** (strict hierarchy, more memorization flexibility) but need larger embedding tables. Unigram and Overlapping Bigram are preferred for **I/O efficiency** (smaller footprint, more embedding reuse across positions). In production, these strategies are combined or selected per use case (ranking vs. retrieval).

### 2.4 Semantic Decoder Architecture & I/O-Efficient Integration

The decoder `f_θ` is deliberately lightweight (MLP or shallow Transformer) to preserve inference efficiency.

**I/O-efficient model integration pipeline** (for a user history `H = {j_1,...,j_L}`):
1. **Token Parsing**: retrieve the K discrete tokens `S_j` per history item.
2. **Codebook lookup (`φ`)**: reconstruct the semantic representation in hidden space using the *pre-trained, exported* codebook.
3. **Semantic Decoding**: pass through `f_θ` to reconstruct the approximate content embedding — `f_θ` can be a new trainable module (to better align with the application domain) or the identity function (to directly leverage the static latent representation).
4. **Contextual Aggregation**: feed reconstructed embeddings into the model's sequence processor (Transformer encoder or mean pooling):
   `u_history = Attention(q_cand, ê_j1, ..., ê_jL)`

**Why this matters for I/O**: this replaces the classic "join dense content embeddings to user history" operation — previously the single biggest bottleneck in large-scale ranking/retrieval — with a simple lookup of K integer tokens. Concrete example: with history length `L=200` and content embedding dim `d=256`, a dense-embedding approach must ingest `L×d = 51,200` floats (**200 KB in FP32**) *per training example*. At billions of examples, logging/storing/joining these dense vectors becomes the dominant bottleneck. With on-the-fly SiDec, the incremental cost is roughly that of adding one more sparse embedding feature — orders of magnitude fewer parameters.

---

## 3. Relation to Contemporary Paradigms (Related Work Highlights)

| System | Approach | How SiDec Differs |
|---|---|---|
| **SIDE** (Embedding-Free Sequence Learning) | Custom vector quantization compressing multiple item-level embeddings into ternary codewords, packed via n-gram hashing, parsed directly as features — eliminates embedding-lookup memory overhead | SiDec uses standard **RQ-VAE** (native to the SID/generative-retrieval ecosystem) rather than custom ternary/scalar quantization, and **reconstructs directly from the original quantization codebook's latent space** (not projecting raw codewords from scratch) for more stable, high-fidelity reconstructions |
| **HiSAC** (Hierarchical Target Routing) | Multi-level SID codebooks representing personalized user interest-agents; Soft-Routing Attention decodes candidate-vs-interest-agent relationships, minimizing quantization loss — targets ultra-long sequence compression | SiDec is designed as a **general-purpose, application-agnostic** input feature (usable in both ranking and retrieval, unrestricted downstream consumption), and uses a **trainable decoder** explicitly aligned to target tasks during joint end-to-end training (vs. HiSAC's more architecture-specific routing) |
| **TIGER / OneRec / PLUM / HSTU** | Generative retrieval — SIDs as the sole discrete item identifier, generated autoregressively | These treat SIDs *only* as identity tokens; SiDec's core contribution is recognizing SIDs can *also* carry compressed content-feature information, reconstructed on demand |

---

## 4. Experimental Setup

### 4.1 Offline Evaluation Design
- **Fixed-step training** (not time-bounded/continuous, which is typical in production) — this deliberately isolates *representation quality* from *data volume/throughput* effects, since I/O-heavy arms would otherwise process fewer examples per unit time under a continuous training paradigm and appear to underperform for the wrong reason.
- **Metrics**:
  - Offline model quality: next-item prediction loss (Cross-Entropy) at convergence; **Hit Rate @100** for retrieval models; **CTR AUC** for ranking models.
  - System efficiency: **Training Speed (steps/s)**.
  - Online: proprietary **Online Satisfied Engagement** composite metric (prolonged watch time + positive interactions like likes/saves).

### 4.2 Five Experimental Arms (Retrieval Model)

| Arm | Content Representation | Description |
|---|---|---|
| Control | — | Standard IDs + lightweight context features, **no** pre-trained content embeddings or codebooks (throughput upper bound, but underfits) |
| Arm 1 | Direct Dense Embeddings | Raw 64-dim pre-trained content embedding ingested directly per video — I/O pressure upper bound |
| Arm 2 (SID v0) | Codebook v0 Decoder | Decodes stored SIDs into 64-dim latent content embeddings on-the-fly |
| Arm 3 (SID v1) | Codebook v1 Decoder | Decodes SIDs into a richer, higher-fidelity **256-dim** latent space |
| Arm 4 (SID v1 + Scaling) | Codebook v1 (256-dim) + architectural scaling | Same codebook as Arm 3, plus expanded Transformer block capacity |

---

## 5. Results

### 5.1 Table 2 — Performance & I/O Efficiency Across Experimental Arms (Retrieval Model)

| Experiment Arm | Content Representation | Loss @ Convergence | Hit Rate @100 | Training Speed (steps/s) |
|---|---|---|---|---|
| Control | – | 2.766 | 0.2811 | 16.80 |
| Arm 1 (Raw 64-dim Embedding) | Direct Dense Embeddings | 2.723 | 0.2844 | 12.07 |
| Arm 2 (SID v0) | Codebook v0 Decoder | 2.764 | 0.2816 | 15.41 |
| Arm 3 (SID v1) | Codebook v1 Decoder | 2.758 | 0.2870 | 15.26 |
| Arm 4 (SID v1 + Scaling) | Codebook v1 + Scaling | **2.681** | **0.2910** | 14.53 |

**Key findings:**
- **Control vs. Arm 1**: adding raw dense content embeddings clearly helps quality (Hit Rate @100: 0.2811 → 0.2844) but **tanks throughput by 28.2%** (16.80 → 12.07 steps/s) — confirms the fundamental quality-vs-I/O tension.
- **Arm 2 breaks the bottleneck**: SID-based on-the-fly decoding recovers throughput to **15.41 steps/s (+27.7% over Arm 1)** while staying competitive on convergence loss vs. Control.
- **Arm 3 reclaims lost quality**: a richer 256-dim codebook (SID v1) pushes Hit Rate @100 to **0.2870** — *higher than Arm 1's raw-embedding approach* — while still running at **15.26 steps/s**, far faster than Arm 1.
- **Arm 4 is the best of both worlds**: pairing the SID v1 codebook with architectural scaling achieves the **lowest loss (2.681)** and **highest Hit Rate @100 (0.2910)** of all arms, while still running at **14.53 steps/s — a 20.4% throughput improvement over Arm 1** (the raw dense-embedding approach). This demonstrates that discrete tokenization converts an I/O bottleneck into a *compute* budget that can be spent on more useful model capacity.

### 5.2 Table 1 — Online Production Deployment Results (YouTube)

Deployed in both a multitask production ranking model and a foundational transformer retrieval model. Because baseline systems **already use SID-based embeddings for collaborative identity**, these reported gains isolate the **pure incremental lift from adding SiDec (content reconstruction)** on top of that baseline — with negligible additional training/serving cost, since the SID tokens are already retrieved/cached for the baseline.

| Application | Semantic ID Features Used | Online Satisfied Engagement |
|---|---|---|
| Watchpage Ranking | Watch, Candidate, and Watch History SIDs | **+0.09% Sitewide**, **+0.80% Watchpage** |
| Homepage Ranking | Candidate and Watch History SIDs | **+0.08% Sitewide**, **+0.22% Homepage** |
| Retrieval Model | Watch History SIDs | **+0.06% Sitewide**, **+0.13% Homepage**, **+0.09% Watchpage** |

At YouTube's scale, these absolute percentage gains are described as **highly statistically significant**, representing substantial shifts in daily user behavior. Notably, the improvements **disproportionately benefit nascent accounts with sparse interaction histories and long-tail content** — i.e., SiDec specifically helps alleviate traditional popularity bias, consistent with its design goal of providing a stable, content-centric (not popularity-driven) signal.

### 5.3 Ablation Studies (Ranking Model)

**Table 3 — Limiting SiDec to different SID types (Δ CTR AUC, absolute percentage points):**

| Semantic Decoder Type | CTR AUC |
|---|---|
| Candidate & Watch SIDs Only | −0.04% |
| Watch History SIDs Only | −0.03% |
| No lightweight decoder | −0.01% |

- **Most of the gain comes from watch-history SIDs** — this makes sense since watch history contains far more videos than a single candidate, so it benefits most from SiDec's I/O efficiency.
- **Removing the lightweight decoder `f_θ` only slightly hurts performance** — suggesting the raw decoded codebook embeddings (`φ(S_i)` alone, without the learned decoder) already provide a fairly robust baseline signal on their own.

**Table 4 — Reliance on surrounding architecture (Δ CTR AUC):**

| Ablation Type | CTR AUC |
|---|---|
| Ablate SSL (contrastive loss between watch/candidate) | −0.05% |
| Ablate Cross Attention | −0.08% |
| Ablate multi-modal content | −0.06% |

- **SiDec needs deep integration with advanced content-learning architecture components** (contrastive self-supervised loss, cross-attention, multi-modal content representations) to realize its **full** predictive potential — it's not a drop-in replacement that works in isolation; the surrounding model design still matters a lot.

---

## 6. Key Takeaways

1. **Semantic IDs can be dual-purpose**: the same discrete token sequence used for collaborative-filtering identity can *also* serve as a compressed pointer for reconstructing dense content features — no need to choose one or the other.
2. **The core mechanism is genuinely simple**: codebook lookup (`φ`) + a small learned decoder (`f_θ`), trained once via MSE reconstruction loss, then frozen (or lightly fine-tuned) downstream. This is architecturally lightweight and adds minimal serving cost since SID tokens are typically already cached.
3. **Discrete tokenization converts an I/O bottleneck into a compute bottleneck** — and compute is far easier and cheaper to scale (more Transformer capacity) than I/O/memory bandwidth. Arm 4 proves you can spend the "savings" from quantization on more model capacity and still net out ahead on both throughput *and* quality vs. the dense-embedding baseline.
4. **A 50–100× compression ratio is achievable** with `K × log2(V)` bits vs. `d × 32` bits, while Arm 3/4 show you can actually **exceed** raw dense-embedding quality (higher Hit Rate) by choosing a richer codebook (256-dim v1) — compression doesn't have to mean information loss if the codebook capacity is sized well.
5. **This especially helps cold-start / long-tail items** — because the SiDec signal is trained on the full corpus and frozen independent of popularity, items with sparse or zero interactions in the ranking training set still get a stable, meaningful content signal (unlike collaborative-identity-only embeddings, which need interaction data to learn).
6. **SiDec's value is architecture-dependent** — the ablations show it needs to be paired with contrastive learning, cross-attention, and multi-modal content representations to unlock its full benefit; it's a component, not a standalone fix.
7. **Watch-history-length features benefit most** — because the I/O savings scale with the *number* of items being processed per example, features derived from long sequences (like watch history) see the largest wins from switching to on-the-fly SID decoding vs. dense joins.
8. **Broader philosophical claim ("tokens are indeed all you need")**: the authors argue this pattern generalizes far beyond item IDs or content embeddings — almost *any* high-dimensional, dense, continuous feature in a recommender (contextual states, spatial representations, historical engagement densities, multi-modal vectors) could in principle be quantized into a discrete token space, letting recommendation systems fully decouple from continuous floating-point I/O and align with the compute-bound hardware scaling laws that benefit LLMs.

---

## 7. Future Work Noted by the Authors

- **Advanced Ultra-Compression Architectures**: adaptive codebook learning, multi-stage neural compression, targeting compression ratios **> 100×** with near-zero downstream information loss.
- **Dynamic Codebook Adaptation**: mechanisms to update codebook boundaries over time (addressing collaborative/semantic drift) without requiring full downstream model retraining.

---

## 8. Relevance for AdTech / Recommendation Work

- **Directly applicable to any ranking/retrieval system that logs or joins dense pre-trained content embeddings against long user histories** — this is one of the most common, most expensive I/O patterns in large-scale rec/ads systems, and this paper offers a validated, production-proven pattern to eliminate it.
- **The "freeze the decoder, treat reconstructed embedding as popularity-independent signal" trick** is a clean, reusable technique for **cold-start mitigation** in any system where interaction-based (collaborative) signals are sparse for new/tail items.
- **The four collaborative-identity embedding strategies (Unigram/Bigram/Nested N-gram/SPM)** are a useful decision menu when designing how to embed any hierarchical discrete-token ID (SIDs, hashed features, etc.) — the trade-off table (memory footprint vs. memorization capacity vs. cold-start friendliness) generalizes to ad creative/targeting ID schemes too.
- **The controlled 5-arm offline methodology** (fixed-step training to isolate representation quality from throughput effects) is a good template for any team wanting to rigorously A/B different embedding-compression schemes without confounding results with "faster arms just see more data."
- Complements papers like **UniSGR** and **TSGR** (which focus on making SIDs *value-aware* for retrieval/ranking) and **"Understanding Semantic IDs"** (which studies SID information loss during generation) — this paper is orthogonal, focusing specifically on **using SIDs as a compression mechanism for arbitrary dense features**, not just item identity. A team could combine value-aware SID construction + dual-purpose content reconstruction + inference-time safeguards (ISD) in the same generative recommendation stack.

---

## References (Key)

- RQ-VAE (residual quantization) — Lee et al., CVPR 2022
- VQ-VAE — van den Oord, Vinyals & Kavukcuoglu, NeurIPS 2017
- VQGAN ("Taming Transformers") — Esser, Rombach & Ommer, CVPR 2021
- TIGER — Rajput et al., NeurIPS 2023 — "Recommender Systems with Generative Retrieval"
- SIDE (Embedding-Free Sequence Learning) — Ramasamy et al. 2025
- HiSAC (Hierarchical Sparse Activation Compression) — Yuan et al. 2026
- "Better generalization with semantic ids" (production ranking Semantic ID case study) — Singh et al., RecSys 2024 [ref. 14]
- PLUM — He et al., WWW 2026 — "Adapting Pre-trained Language Models for Industrial-scale Generative Recommendations"
- HSTU — Zhai et al., ICML 2024 — "Actions Speak Louder than Words"
- LONGER — Chai et al., RecSys 2025 — long-sequence modeling in industrial recommenders
- Matryoshka Representation Learning — Kusupati et al., NeurIPS 2022
- SASRec — Kang & McAuley, ICDM 2018
- SentencePiece / subword regularization — Kudo, ACL 2018
- arXiv: https://arxiv.org/abs/2607.24865