---
title: "UniSGR: Unified Framework for Semantic ID Generation and Ranking"
authors: Jiawei Sun, Jun Yang, Ziyue Guo, Dongyue Xu, Jianan Yan, Lifang Deng, Xiaoyi Zeng
affiliation: Alibaba International Digital Commerce Group
venue: arXiv preprint (arXiv:2607.04068v1, July 2026)
tags:
  - recommendation-systems
  - generative-retrieval
  - semantic-ids
  - multi-objective-ranking
  - autoregressive-generation
  - sparse-moe
  - rq-vae
  - scaling-laws
  - e-commerce
  - alibaba
---

# UniSGR: Unified Framework for Semantic ID Generation and Ranking

## TL;DR

UniSGR is a unified generative recommendation framework that jointly trains semantic ID generation (retrieval) and multi-objective ranking in a single model, eliminating the objective mismatch in traditional cascaded recommendation pipelines. It introduces a two-stage training paradigm, task-aware tokens, value-aware parallel multi-token prediction, and a novel inference acceleration strategy called STARK that delivers 200% throughput improvement.

---

## 1. Problem Being Solved

### 1.1 The Cascade Architecture Problem
Industrial recommendation systems are typically structured as cascaded pipelines:
> Retrieval → Pre-ranking → Ranking → Re-ranking

Each stage is optimized for its local subtask, not the global end-to-end objective. This creates two critical issues:
- Items filtered out in the retrieval stage can never be recovered by downstream rankers.
- Stage-wise decomposition inherently limits holistic optimization.

### 1.2 The Generative Retrieval Gap
Generative retrieval (e.g., TIGER, OneRec) improves upon dual-tower matching by generating item identifiers autoregressively as discrete **semantic IDs**. This provides a more unified view of candidate generation. However:
- Existing generative methods **lack fine-grained ranking capability**.
- A naive fix — adding a separate discriminative ranker after the generator — reintroduces objective mismatch: the generator is optimized for candidate plausibility, while the ranker optimizes utility over a truncated candidate set.

### 1.3 The Training Paradigm Problem
Large-scale platforms contain multiple business scenarios with heterogeneous user intents, behaviors, and objectives. Training exclusively on a single target scenario leads to:
- Poor generalization
- Data sparsity and overfitting in low-traffic scenarios

---

## 2. Proposed Solution: UniSGR

UniSGR (**Uni**fied Framework for **S**emantic ID **G**eneration and **R**anking) addresses all of the above by:
1. Coupling generative retrieval + discriminative ranking in a **single learning framework**.
2. Using a **two-stage training paradigm** (multi-scenario pre-training → scenario-specific alignment).
3. Introducing **VA-PMTP**, **TAT**, **FACL**, and **STARK** as key design innovations.

---

## 3. Architecture Overview

UniSGR is an **asymmetric Transformer-based encoder-decoder** with:
- A **lightweight feature encoder** (MemoryNet) — O(L) complexity, no self-attention.
- A **deep sparse Mixture-of-Experts (MoE) decoder** — autoregressively generates semantic ID tokens.

### 3.1 Tokenizer (Item → Semantic ID)
Items are first converted into a 3-layer hierarchical semantic ID using:

**Step 1: Multimodal Collaborative Embeddings**
- Fine-tune **Qwen3-VL** on textual metadata + visual features of items.
- Optimize with **InfoNCE contrastive loss** using interacted item pairs (positive), exposed-but-unclicked items (hard negatives), and in-batch items (easy negatives).

**Step 2: Residual Quantization**
- Apply **RQ-VAE** with **Sinkhorn-Knopp balanced assignment** to discretize embeddings into a **3-layer semantic codebook** with K=8192 codes per layer.
- Each item maps to a semantic ID: `(c_v1, c_v2, c_v3)`.
- Upper codebook layers capture coarse semantic clusters; lower layers provide fine-grained item discrimination.

**Codebook size ablation results:**
| Config | HR@100 | HR@500 | Collision Rate |
|--------|--------|--------|----------------|
| K=2048 | 0.2917 | 0.4051 | 45.00% |
| K=4096 | 0.3126 | 0.4360 | 31.00% |
| K=8192 | 0.3266 | 0.4597 | 24.03% ← Optimal |
| K=10240 | 0.3264 | 0.4603 | 23.58% (diminishing returns) |

### 3.2 Feature Encoder (MemoryNet)
- Processes **user profiles**, **previously interacted items**, and **contextual tags**.
- User profiles are mapped through an MLP and prepended as prefix tokens to the behavior sequence (no self-attention → O(L) complexity).
- Each historical item is represented as its semantic ID embedding + behavior type + position information.
- Produces a static memory representation **M** passed to the decoder via cross-attention.
- Deliberately lightweight to circumvent quadratic self-attention over long user histories.

### 3.3 Sparse MoE Decoder
- Autoregressively generates semantic ID tokens starting from a learnable BOS token.
- Conditioned on encoder memory M through cross-attention.
- **Token Type Embedding (TTE)**: added to semantic ID embeddings to encode hierarchical level (upper = coarse clusters, lower = fine item identity).
- **Grouped Query Attention (GQA)**: every 4 query heads share 1 KV head → reduces KV cache cost.
- **SwiGLU-MoE FFN layers**: 
  - 1 shared expert for common recommendation patterns.
  - Multiple routed experts for distinct semantic subspaces and user-interest modes.
  - Activates only ~7% of total parameters per token.
- **RMSNorm + QK-Norm** for training stability.

### 3.4 Unified Multi-Objective Ranking Module
Rather than introducing an independent item-ID-based ranker, the ranking module **reuses representations from the generator**:

**Shared Inputs:**
- **Semantic ID Representation Sharing**: Concatenated multi-level semantic IDs serve as candidate inputs to the ranking module.
- **Encoder Representation Sharing**: Encoder outputs (user behavior memory) are shared with the ranking module.
- **Decoder Representation Sharing (DRS)**: As the decoder generates semantic IDs autoregressively, decoder hidden states at each level progressively capture higher-order user-item interactions. These are reused by the ranker.

**Ranking Architecture:**
- **Target Attention**: Cross-attention over user behavior encoder representations using candidate semantic IDs.
- **PLE (Progressive Layered Extraction)**: Takes user info, semantic ID reps, Target Attention outputs, and decoder states as bottom-layer inputs. Outputs click/ATC/purchase predictions via BCE losses.

This shared design enables **ranking gradients to propagate back through the shared decoder**, reinforcing multi-objective awareness in generation representations.

---

## 4. Two-Stage Training Paradigm

### Stage 1: Multi-Scenario Pre-Training
- Mix user behavior logs from **multiple business scenarios**.
- Train as a pure generative retriever using **Next Token Prediction (NTP) loss**:
  - Objective: P(v_{L+1} | x_u, S_u) = product of P(c_{j} | x_u, S_u, c_{<j}) across all codebook layers.
- Produces a strong backbone with broad cross-scenario user interest representations.
- Especially beneficial for sparse target scenarios prone to overfitting.

**Why this matters:** Pre-train-only achieves HR@100 of 0.1886 (click), 0.2276 (ATC), 0.2783 (purchase). Scenario-align-only achieves 0.2297/0.2397/0.2573. Full two-stage: **0.2842/0.3073/0.3408** — a massive jump.

### Stage 2: Scenario-Specific Alignment
The pre-trained model is adapted to a target scenario via joint optimization of:

#### 4.1 VA-PMTP (Value-Aware Parallel Multi-Token Prediction)
- Captures **multiple concurrent user interests** in a session.
- For each session, collect target items across behavior types (click, add-to-cart, purchase).
- Uses a **custom parallel causal attention mask**:
  - Within the same item: causal masking between semantic ID levels.
  - Across different items: enforce mutual invisibility.
  - Shared BOS token: all semantic IDs can attend to BOS.
- Assign **business-value weights** over behaviors: `purchase > add-to-cart > click > impression`.
- Loss: weighted cross-entropy over all behavior-type targets in the session.
- Result: generates higher-value candidates, increases diversity of retrieved candidates.

#### 4.2 TAT (Task-Aware Tokens) for Generation-Ranking Alignment
- Pure generation objectives don't encode which business objective (click vs. purchase) a representation should serve.
- Solution: prepend **3 learnable task token embeddings** (e_click, e_atc, e_pay) before the BOS token.
- Causal mask: task tokens follow the funnel order (click → ATC → purchase); all semantic ID tokens can attend to preceding task tokens.
- Objective-specific signals are injected from the very first decoding step.
- **Zero inference overhead** — fixed prefix positions incur no additional autoregressive steps.

#### 4.3 FACL (Funnel-Aware Contrastive Learning)
- Task tokens influence sequence representations primarily through attention → susceptible to semantic drift.
- Auxiliary contrastive loss applied to each task token output h_τ against item ID embeddings:
  - **Click token**: positives = clicked items; negatives = random items from pool.
  - **Add-to-cart token**: positives = ATC items; negatives = clicked-but-not-added items.
  - **Purchase token**: positives = purchased items; negatives = clicked-but-not-purchased items.
- Negatives become progressively harder along the conversion funnel.
- Final loss = L_gen + α × L_rank + β × L_aux

#### 4.4 Joint Training Objective

L = L_gen + α · L_rank + L_aux ↑ ↑ ↑ generation ranking contrastive (VA-PMTP) (PLE BCE) (FACL)
Ranking gradients propagate back through shared decoder parameters, reinforcing multi-objective awareness in generation.

---

## 5. STARK: Semantic Tree Attention with Reorganized KV Cache

### Problem with Conventional Beam Search for Semantic IDs
Standard beam search expands top-K candidates along the **batch dimension**, causing:
1. **KV cache duplication**: copying and rearranging KV caches across batch dimension uses significant memory bandwidth.
2. **Redundant attention**: independently processing batched candidates recomputes attention over shared prefixes repeatedly.
3. **Padding under-utilization**: semantic IDs are extremely short (3 tokens), causing attention kernels optimized for long sequences to be severely under-utilized.

### STARK's Solution: Sequence-Dimension Expansion
Instead of K independent batch samples, **concatenate candidate tokens along the sequence dimension** using a tree-structured attention mask.

**Tree Mask Construction:**
- At each decoding level l, let P(l) = {p1, p2, ..., pk} be the candidate paths.
- Mask M(l)[i,j] = 1 if j is an ancestor of path i OR j = i; else 0.
- Each token can only attend to its own ancestor prefix nodes + itself.
- Preserves exact beam-search correctness while computing shared prefixes exactly once.

**KV Cache Reorganization:**
- KV cache follows the same tree topology.
- When two candidate paths share a prefix, corresponding keys/values are stored once and referenced by descendant nodes through pre-computed index mapping.
- No repeated data copying — candidate expansion appends only newly selected tokens.

**Results:**

| Method    | Batch | QPS | AVG Lat (ms) | P99 Lat (ms) |
| --------- | ----- | --- | ------------ | ------------ |
| w/o STARK | 1     | 119 | 30.9         | 33.5         |
| STARK     | 1     | 219 | 14.1         | 15.6         |
| STARK     | 8     | 596 | 26.1         | 26.8         |

**~200% throughput improvement** at batch size 8 vs. baseline batch size 1.

---

## 6. Experiments

### 6.1 Setup
- **Dataset**: Lazada homepage "Guess You Like" large-scale e-commerce recommendation logs.
- **Pre-training**: Mixed behavior data from multiple business scenarios.
- **Alignment**: Target-scenario logs with behavior labels (click, ATC, purchase).
- **Metric (retrieval)**: Hit Rate at top-K (HR@50/100/200/500) — hit = ground-truth item in top-K generated candidates.
- **Metric (ranking)**: AUC and GAUC for click, add-to-cart, and purchase prediction.
- **Baselines**: TIGER, OneRec, OneRec-V2.
- **Implementation**: d=128 embedding dim, GQA (4 query heads / 1 KV head), ~7% parameters active per token (sparse MoE), beam widths = (512, 512, 1024) for 3 codebook layers.

### 6.2 Main Retrieval Results (Offline)
| Model | HR@50 | HR@100 | HR@200 | HR@500 |
|-------|-------|--------|--------|--------|
| TIGER | 0.1445 | 0.2026 | 0.2698 | 0.3675 |
| OneRec-V2 | 0.1529 | 0.2126 | 0.2816 | 0.3812 |
| OneRec | 0.1538 | 0.2151 | 0.2855 | 0.3866 |
| **UniSGR-M (Ours)** | **0.1579** | **0.2195** | **0.2896** | **0.3913** |

### 6.3 Model Variant Ablation (Decoder Architecture)
| Model | HR@50 | HR@100 | HR@200 | HR@500 |
|-------|-------|--------|--------|--------|
| UniSGR-M (full) | 0.1579 | 0.2195 | 0.2896 | 0.3913 |
| w/o SwiGLU | 0.1523 | 0.2119 | 0.2813 | 0.3802 |
| **w/o MoE** | **0.1229** | **0.1725** | **0.2313** | **0.3183** |
| w/o Shared Expert | 0.1571 | 0.2180 | 0.2882 | 0.3883 |

→ MoE is the single most critical component. Removing it causes ~21% HR@100 drop.

### 6.4 Scaling Behavior
| Model | Params | HR@50 | HR@100 | HR@200 | HR@500 |
|-------|--------|-------|--------|--------|--------|
| UniSGR-XS | 0.2B | 0.1364 | 0.1911 | 0.2549 | 0.3489 |
| UniSGR-S | 0.4B | 0.1471 | 0.2058 | 0.2732 | 0.3705 |
| UniSGR-M | 0.8B | 0.1579 | 0.2195 | 0.2896 | 0.3913 |
| UniSGR-L | 1.2B | 0.1631 | 0.2266 | 0.2987 | 0.4018 |
| UniSGR-XL | 1.6B | 0.1655 | 0.2298 | 0.3030 | 0.4062 |
| UniSGR-XXL | 2.0B | 0.1664 | 0.2311 | 0.3048 | 0.4097 |

Scaling law follows: HR@100 ≈ 0.232 - 0.061·e^(-0.147x) (R²=0.9992)
→ Consistent gains, diminishing returns above ~1B. Sweet spot is small-to-medium scale.

### 6.5 Alignment Component Ablation (Retrieval HR)
| Model | Clk HR@100 | Atc HR@100 | Pay HR@100 | Clk HR@500 | Atc HR@500 | Pay HR@500 |
|-------|-----------|-----------|-----------|-----------|-----------|-----------|
| NTP baseline | 0.2752 | 0.2841 | 0.3117 | 0.4962 | 0.5010 | 0.5117 |
| + VA-PMTP | 0.2777 | 0.3006 | 0.3382 | 0.5107 | 0.5287 | 0.5566 |
| + Ranking | 0.2903 | 0.3076 | 0.3621 | 0.5203 | 0.5380 | 0.5716 |
| + TAT | 0.2924 | 0.3141 | 0.3614 | 0.5234 | 0.5389 | 0.5754 |
| Full UniSGR | 0.2932 | 0.3176 | 0.3636 | 0.5229 | 0.5379 | 0.5728 |

VA-PMTP especially helps higher-value behaviors (ATC, purchase) > click.

### 6.6 Ranking Performance Ablation (AUC/GAUC)
| Model | Click GAUC | ATC GAUC | Pay GAUC | Click AUC | ATC AUC | Pay AUC |
|-------|-----------|---------|---------|----------|--------|--------|
| VA-PMTP only | 0.5513 | 0.5245 | 0.5340 | 0.5684 | 0.5360 | 0.5603 |
| + Ranking | 0.5624 | 0.5710 | 0.5767 | 0.6218 | 0.6780 | 0.7662 |
| + Ranking + TAT | 0.5626 | 0.5697 | 0.5787 | 0.6219 | 0.6855 | 0.7656 |
| Full UniSGR | **0.5744** | **0.5901** | **0.6153** | **0.6334** | **0.6978** | **0.7870** |

FACL on top of TAT delivers the largest GAUC boost across all objectives.

### 6.7 Online A/B Test (Lazada Homepage vs. Production Cascade System)
| Metric | Improvement |
|--------|------------|
| Item Page View (IPV) | **+3.36%** |
| Transaction Count | **+2.17%** |
| Gross Merchandise Volume (GMV) | **+5.68%** |

---

## 7. Key Takeaways & Insights

1. **Generation and ranking are complementary, not competing.** Sharing decoder representations benefits both retrieval HR and ranking AUC/GAUC simultaneously. The ranking loss doesn't just add an auxiliary head — it fundamentally changes the representation space in a way that improves both candidate generation and final scoring.

2. **MoE is critical for heterogeneous user interests.** Removing MoE routing causes the biggest single performance drop (~21% HR@100), more than any other component. Sparse activation (~7%) achieves this without prohibitive computational overhead.

3. **Value-aware generation biases toward high-value items.** VA-PMTP's business-weight assignment (purchase > ATC > click) disproportionately improves ATC/purchase HR — exactly the behaviors that matter most for GMV.

4. **Two-stage training dramatically outperforms either stage alone.** Pre-train-only suffers from sparse target-scenario supervision; scenario-align-only overfits to the target domain and misses cross-scenario generalizations. The combination unlocks the best of both.

5. **STARK solves a real inference bottleneck.** Short semantic ID sequences (3 tokens) make conventional beam search especially wasteful. STARK's tree attention in the sequence dimension elegantly sidesteps all three bottlenecks (KV duplication, redundant prefix computation, padding waste) with zero accuracy loss.

6. **Codebook size has a sweet spot.** K=8192 balances collision rate (24%) with parameter efficiency. K=10240 shows near-zero additional benefit, suggesting the ID space is adequately covered at 8192 without under-utilizing embedding capacity.

---

## 8. Relation to Prior Work

| Paper | Approach | How UniSGR Differs |
|-------|----------|-------------------|
| TIGER | RQ-VAE semantic IDs + generative retrieval only | UniSGR adds joint ranking module |
| OneRec / OneRec-V2 | End-to-end generative + preference optimization | UniSGR: explicit multi-objective ranking via shared decoder states |
| OneRanker, GRank, GPR | Couple generation + ranking | UniSGR: semantic ID-based; ranking directly on decoder hidden states |
| HSTU | Linear gated aggregation for efficiency | UniSGR: sparse MoE for interest specialization |
| MTGR | Scaling generative recommendation | UniSGR: scaling + multi-objective joint optimization |

---

## 9. Relevance to Advertising / Recommendation Systems

For anyone working on AdTech recommendation or ranking pipelines:
- The **VA-PMTP approach** is directly applicable to any multi-objective funnel (impression → click → conversion → purchase).
- The **shared representation architecture** (one encoder-decoder serving both retrieval and ranking) is an interesting alternative to maintaining separate retrieval and ranking model stacks.
- **STARK** is immediately relevant for any system using autoregressive decoding with beam search — especially if semantic IDs are short (which is typical).
- The **two-stage training paradigm** mirrors LLM pre-train/fine-tune and could be applied to cross-category or cross-market recommendation settings.

---

## References (Key)
- TIGER: Rajput et al. 2023. Recommender systems with generative retrieval. NeurIPS.
- OneRec: Deng et al. 2025. arXiv:2502.18965
- OneRec-V2: Zhou et al. 2025. arXiv:2508.20900
- HSTU: Zhai et al. 2024. arXiv:2402.17152
- RQ-VAE: Lee et al. 2022. CVPR.
- GQA: Ainslie et al. 2023. arXiv:2305.13245
- DeepSeekMoE: Dai et al. 2024. arXiv:2401.06066
- arXiv link: https://arxiv.org/abs/2607.04068