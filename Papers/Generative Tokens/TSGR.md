---
title: "TSGR: Taobao Search Generative Retrieval"
authors: Tianyu Zhan, Gui Ling, Tong Xiong, Kunhai Lin, Yang Wang, Kaixuan Zhang, Zhihong Chen, Yuliang Yan, Dan Ou, Shengyu Zhang, Haihong Tang, Bo Zheng
affiliation: Taobao & Tmall Group of Alibaba (+ Zhejiang University)
venue: arXiv:2607.18796v2 [cs.IR], 22 Jul 2026
tags:
  - recommendation-systems
  - generative-retrieval
  - search
  - semantic-ids
  - alibaba
  - taobao
  - value-aware-ranking
  - paper-summary
---
---
title: "TSGR: Taobao Search Generative Retrieval"
authors: Tianyu Zhan, Gui Ling, Tong Xiong, Kunhai Lin, Yang Wang, Kaixuan Zhang, Zhihong Chen, Yuliang Yan, Dan Ou, Shengyu Zhang, Haihong Tang, Bo Zheng
affiliation: Taobao & Tmall Group of Alibaba (+ Zhejiang University)
venue: arXiv:2607.18796v2 [cs.IR], 22 Jul 2026
tags:
  - recommendation-systems
  - generative-retrieval
  - search
  - semantic-ids
  - alibaba
  - taobao
  - value-aware-ranking
  - paper-summary
---

# TSGR: Taobao Search Generative Retrieval

## TL;DR

TSGR is a unified generative retrieval framework deployed in production at Taobao that fixes the "value-blindness" of standard generative retrieval (GR) systems. It embeds business value directly into Semantic ID (SID) construction via **Query-aware Parallel SID (QP-SID)**, and adds a **Value-aware Ranking Module (VRM)** on the same generative backbone so a single model serves as both retriever and pre-ranker — collapsing two cascaded stages into one. Fully deployed on Taobao Search: **+0.43% IPV, +1.12% Transaction Count, +1.64% GMV** in a 38-day, 1% traffic online A/B test.

---

## 1. Problem Being Solved

Generative retrieval (GR) reframes item retrieval as sequence generation: a single autoregressive model directly generates the Semantic IDs (SIDs) of target items, instead of dual-tower embedding + ANN search. This is attractive because:
- It enables end-to-end optimization.
- It reduces infrastructure overhead of maintaining massive indices.
- SID encoding compresses the huge product space into a compact token vocabulary, alleviating negative-sampling bias found in dual-encoder models.

However, industrial e-commerce search is ultimately driven by **business objectives** (CTR, CVR, GMV) — and existing GR systems are optimized purely for semantic matching, not business value. Two concrete limitations follow:

### 1.1 Value-Insensitive SID Construction
- Existing RQ-based SID pipelines (TIGER, OneRec) preserve multimodal semantic similarity but have no mechanism to reflect item business value.
- Items with similar semantics but very different value get mapped into the same SID neighborhood.
- SIDs are fixed globally and query-agnostic — same item, same ID, regardless of query, even though relevance/value varies by search intent.

### 1.2 Value-Unaware Candidate Ranking
- Standard GR ranks candidates purely by SID token probability under beam search — reflecting semantic likelihood, not business relevance.
- Since candidates are only known after decoding, the model can't incorporate rich item side-info (features, value signals) during generation.
- Result: candidates ranked highest by beam-search score often diverge from what's actually most likely to be clicked or purchased.

---

## 2. Proposed Solution: TSGR

Unifies **retrieval and pre-ranking within a single model**, injecting value-awareness into both:
1. **Item representation** → via QP-SID (Query-aware Parallel SID)
2. **Candidate ranking** → via VRM (Value-aware Ranking Module), jointly optimized with the generation objective

This eliminates the need for a separate downstream pre-ranking model, which normally introduces objective misalignment: GR optimizes SID likelihood over its own retrieval distribution, while pre-ranking scores from the full multi-source candidate pool — a distribution mismatch that undermines their combination.

---

## 3. Methodology

### 3.1 Query-aware Parallel SID (QP-SID) Construction

Builds **distinct SID representations for each item** based on query-item statistics, using two codebooks:
- **Semantic codebook**: 32768 × 8192 — captures semantic structure.
- **Efficiency codebook**: size 8192, composed of *L* parallel branches — enables diverse retrieval paths while concentrating decoding budget on high-probability branches.

#### Semantic Codebook Construction (Levels 1–2, merged into one final level)
Builds a natural hierarchy: **Item → Cluster → Category**.
- Compute category-level and cluster-level embeddings by averaging item embeddings within each group:
  - `e_cat(g) = (1/|G|) Σ_{i∈G} e_i`
  - `e_cluster(g) = (1/|C|) Σ_{i∈C} e_i`
- **Level-1 codebook**: initialized directly with category embeddings (categories ≈ 8100+, closely matching codebook size 8192).
- **Level-2 codebook**: learned via RQ-KMeans on the residual `r(g) = e_cluster(g) − e_cat(g)`.
- Produces a 3-level intermediate codebook (8192 × 4 × 8192); the first two levels are merged into one to avoid the deployment cost of a 4-level codebook → **final semantic codebook of 32768 × 8192**.

This construction injects two structural priors:
- **Category prior**: domain taxonomy embedded directly into the coarsest partition.
- **Cluster prior**: quantizing cluster centroids (not individual item embeddings) guarantees all items in the same cluster share an identical semantic SID prefix.

#### Efficiency Codebook Construction (Level 3)
Built independently **within each cluster**, ordering items by click-based value so **higher-value items occupy earlier token indices** (visited more often during training → more training signal, decoding budget concentrated on promising items).

- **Default ordering** (query-agnostic): rank items by click count over the past 30 days:
  `O_0 = argsort_{i∈C} p_0(i)`
- **Query-aware orderings (the key innovation)**: since a query can be segmented into key terms and each item belongs to one cluster, term-cluster relations can be inferred from query-item statistics.
  - For each cluster, identify the **top-3 most representative terms**, filtering out terms whose *coverage* exceeds 80% (coverage = fraction of items in cluster clicked under that term):
    `cov(q, C) = |{i ∈ C : p(i,q) > 0}| / |C|`
  - For each retained representative term *q*, rank items by term-specific click count:
    `O_q = argsort_{i∈C} p(i,q)`
  - This yields **3 term-conditioned orderings + 1 default ordering = 4 parallel orderings per cluster**.

At **SFT data construction time**, the third-level token for an item is dynamically assigned based on the query:
- Extract the query's key terms, match against the item cluster's representative terms.
- If a match exists, pick the best-matching term `q* = argmax_{q ∈ terms(cluster) ∩ terms(query)} rel(q, C)`.
- Assign `R_3(i, q) = O_{q*}(i)` if a match exists, else `O_0(i)` (default).
- Net effect: an item gets an **earlier token index** when the query aligns with its dominant usage context.

### 3.2 Value-aware Ranking Module (VRM)

Sits on top of the generative backbone, reusing its hidden states (near-zero extra serving cost) to re-rank beam-search candidates by business value rather than raw generation probability.

**Four components:**

1. **Item Representation** — for each candidate SID triple `(c1, c2, c3)` from beam search:
   - `x_i`: item side-info vector from offline feature tables — behavioral stats over multiple time windows (PV, payment counts), category features, global seller stats, query-item co-occurrence features.
   - `e_i`: item embedding from offline feature table (recovers info lost during SID quantization).
   - `z_i`: SID embedding — candidate SIDs mapped through the backbone's embedding layer, compressed via MLP `ψ(·)`: `z_i = ψ(Emb(c1), Emb(c2), Emb(c3))`.
   - Final item rep: `v_i = [x_i; e_i; z_i]`

2. **User Representation** — reuses the generative backbone's hidden states `H_u ∈ R^(L×d)` (no extra encoding cost). Global user rep via mean pooling + MLP:
   `u = φ((1/T) Σ_t H_u[t])`

3. **User-Item Interaction** — cross-attention where the item representation attends to user context:
   `a_i = CrossAttn(v_i, H_u, H_u)`

4. **Feature Fusion and Scoring** — concatenate `[a_i; u; v_i]`, feed into three parallel MLP heads with sigmoid output for PV, CTR, CVR:
   `ŷ_i^t = σ(MLP_t([a_i; u; v_i]))`, for `t ∈ {pv, ctr, cvr}`

At inference, candidates are re-ranked by the **composite score** `ŷ_i^pv × ŷ_i^ctr` (best-performing combination — see ablations below).

Because VRM shares the backbone embedding and reuses hidden states already computed during generation, it **unifies retrieval and value-aware ranking in a single model at negligible additional cost**.

---

## 4. Training Pipeline

Three capabilities need to be built up together: (1) semantic alignment between item content and SID space, (2) personalized query-to-SID generation, (3) value-aware candidate ranking.

### 4.1 Pre-SFT: Multi-Task Pretraining

| Task Category | Input | Output | Capability |
|---|---|---|---|
| Encoding | Item title | SID | Learn item semantics → SID space mapping |
| Personalization | User profile + query + behavior seq. | Title (natural language) | Activate user intent understanding at textual level |
| Retrieval | Search query | SID | Establish query–item relevance for in-domain retrieval |
| Collaboration | Trigger item (title + SID) | SID | Inject co-purchase collaborative signals into SID space |
| Recommendation | User profile + behavior seq. | SID | Enable personalization and cross-domain generalization |

Most tasks share a unified SID output format; only Personalization uses natural-language (title) output.

### 4.2 SFT: Supervised Fine-Tuning

- **Prompt Generation (PG) framework**: unified, configurable prompt template — supports rapid feature iteration while keeping training/serving consistent.
- **Data construction with QP-SID**: third-level SID token dynamically assigned per query-item pair (see 3.1).
- **Session-wise Weighted Multi-Positive Training**: for each search session, items across four engagement levels (pay, click, pv, unpv) are packed into a single training sample; interacted items serve as multiple labels. Attention masks prevent cross-label interference. Priority weighting: `w_pay > w_clk > w_pv`.
  - Generation loss: `L_gen = Σ_{i∈Y} w_i · CE(o_i, y_i)`
- **VRM trained jointly** via three BCE losses over PV, CTR, CVR predictions:
  `L_rank = Σ_{i∈Y} Σ_{t∈{pv,ctr,cvr}} BCE(ŷ_i^t, y_i^t)`
- **Overall objective**: `L = L_gen + λ · L_rank` (λ = 1)
- Value score weights used: `(w_pv, w_clk, w_pay) = (1, 2, 3)`

### 4.3 Reinforcement Learning (Explored, Not Deployed)
- Full RL pipeline based on **GRPO**, using the online ranking model as reward source.
- Only **+0.55% HR@1000** — marginal vs. VRM.
- **VRM adopted as primary solution** — fuses backbone-derived user reps with item side-info under joint optimization, avoiding cross-stage objective misalignment, with no additional serving latency.

---

## 5. Experimental Setup

- **Dataset**: 200M+ real user interactions from Taobao search over two weeks; test set from the following day.
- **Baselines**: **FORGE** (random last-level SID token init, each maps to up to 5 items); **Pre-Ranking Model** (conventional cascade baseline).
- **Metric**: HitRate@K (HR@K); **HR@1000 is the primary metric**.
- **Implementation**: Backbone **Qwen2.5-0.5B**; SID codebook **32768 × 8192 × 8192** (3-level); beam sizes **[400, 400, 10000]**; 4 parallel third-level orderings per item; AdamW (β1=0.9, β2=0.999), cosine LR 1×10⁻⁴, batch size 256; λ=1; weights (w_pv, w_clk, w_pay) = (1, 2, 3).

---

## 6. Results

### 6.1 Overall Comparison (Table 2)

| Category | Method | HR@20 | HR@100 | HR@500 | HR@1000 | HR@5000 |
|---|---|---|---|---|---|---|
| SID | FORGE | 0.4328 | 0.5863 | 0.7207 | 0.7735 | 0.8604 |
| SID | **QP-SID** † | 0.4635 | 0.6235 | 0.7669 | 0.8177 | 0.8961 |
| Pre-processing | **Pre-SFT** † | 0.4694 | 0.6340 | 0.7740 | 0.8222 | 0.8987 |
| Post-processing | Pre-Ranking Model | 0.4248 | 0.6264 | 0.8112 | 0.8552 | 0.8771 |
| Post-processing | RL | 0.4659 | 0.6420 | 0.7857 | 0.8277 | 0.9027 |
| Post-processing | **VRM (TSGR)** † | 0.4586 | **0.6677** | **0.8250** | **0.8651** | 0.8953 |

(† = methods adopted in final TSGR; best per column in bold)

**Key findings:**
- **QP-SID outperforms FORGE by +4.42% in HR@1000**.
- **Pre-SFT** adds further substantial gains on top of QP-SID.
- **Pre-Ranking Model** boosts HR@500/HR@1000 (+3.30%) but hurts other metrics.
- **RL** gives consistent but marginal gains (+0.55% HR@1000) — not adopted in production.
- **VRM** matches/beats pre-ranking on HR@1000 (+3.73% vs +3.30%) while outperforming it on nearly all other metrics — the unified approach beats the cascaded design.

### 6.2 Ablation: SID Design Evolution

Progression: FORGE → re-ranked FORGE → dedicated efficiency codebook → RQ-KMeans w/ category/cluster priors → 3-level (merged from 4) → **QP-SID**.

Two key findings:
1. **Input/output SID ordering consistency is essential** — mismatches weaken the model's ability to copy the input sequence, causing a substantial HR@100 drop.
2. **Auxiliary query-matched labels make the third SID level harder to learn**, hurting levels 1–2 if not designed carefully — 99.8% of a poorly-configured model's outputs collapsed to the Default path.

**Table 3 — Hierarchical SID prediction accuracy (top-100):**

| Label Strategy | Cluster Hit Rate | Level-3 Hit Rate | Overall Hit Rate |
|---|---|---|---|
| QP-SID (final) | 78.71 | 72.83 | 57.32 |
| Multi-path (alt.) | 77.20 | 71.90 | 55.50 |

**Table 4 — QP-SID category distribution:**

| Category | Train Seq | Label | Eval Seq | Model Output |
|---|---|---|---|---|
| No Hit (Default) | 55.37% | 23.20% | 61.42% | 32.05% |
| Term Rank = 1 | 25.46% | 54.54% | 22.99% | 44.91% |
| Term Rank = 2 | 11.63% | 15.00% | 9.71% | 14.53% |
| Term Rank = 3 | 7.54% | 7.26% | 5.88% | 8.51% |

Up to **76.8% of training labels are query-relevant** (Term Rank 1/2/3); model output distribution confirms it learned to use multiple ranking channels, not just Default.

### 6.3 Ablation: Value-aware Ranking Module (VRM)

Conducted on a candidate pool of 5,000 items.
- **Score combination**: all combos beat baseline on HR@1000; **PV × CTR best overall**. Removing CVR loss → negligible impact.
- **Architecture**:
  - Removing item embeddings → severe degradation in HR@20 and HR@1000.
  - Excluding item side-info → substantial HR@20 drop, moderate HR@1000 impact.
  - Replacing cross-attention with mean pooling / EOS-token → considerable HR@20 decline, marginal HR@1000 drop — viable lightweight alternatives for latency-sensitive scenarios.

### 6.4 Ablation: Training Strategy

**Pre-SFT tasks**: every task yields a positive gain over Encoding-only base.
- **Retrieval task contributes the most** (closest alignment with downstream objective).
- **Personalization contributes the least** (output-space gap from title-generation format).
- **Joint multi-task training across all 5 tasks: +5.76%**, beating any individual task.

**Table 5 — SFT objective: Pointwise vs. Listwise:**

| Method | HR@20 | HR@100 | HR@500 | HR@1k | HR@5k |
|---|---|---|---|---|---|
| Pointwise | 0.3851 | 0.5653 | 0.7188 | 0.7714 | 0.8577 |
| **Listwise** | **0.4042** | **0.5890** | **0.7405** | **0.7922** | **0.8718** |

Listwise (session-wise weighted multi-positive) consistently outperforms pointwise training.

### 6.5 Online A/B Test

- Deployed as an additional retrieval channel, outputs passed **directly to ranking**, bypassing conventional pre-ranking.
- Served on **NVIDIA H20 GPUs**, latency budget **65ms**.
- Inference: constrained beam search (prefix-tree constraint for levels 1–2, standard beam search level 3); VRM scores candidates; re-ranked and returned.
- **Test**: 1% of live traffic, **38 consecutive days**, top-1,500 candidates forwarded directly to ranking.

| Metric | Improvement |
|---|---|
| IPV | **+0.43%** |
| Transaction Count | **+1.12%** |
| GMV | **+1.64%** |

Statistically significant. **TSGR fully deployed in production**, serving hundreds of millions of users.

---

## 7. Key Takeaways

1. **Value-awareness can be baked directly into the SID vocabulary itself** — high-value/query-relevant items get earlier token indices, becoming part of the item's identity rather than a post-hoc adjustment.
2. **Query-conditioning at the token level is genuinely novel** — the same item can carry up to 4 different Level-3 identities depending on matched query term.
3. **Consistency between training labels and input SID sequences matters a lot** — mismatched orderings break the model's ability to copy/continue sequences.
4. **Sharing backbone hidden states for ranking is nearly free and highly effective** — VRM matches/beats a separate pre-ranking model with negligible added latency.
5. **RL (GRPO) gave only marginal gains** vs. VRM — direct joint optimization with rich side-info beat reward-modeling RL here.
6. **Progressive capability-building (Pre-SFT → SFT → optional RL)** is more sample/compute efficient than one-shot supervised training.
7. **Collapsing retrieval + pre-ranking into one model removes real, measurable objective misalignment** vs. the cascaded architecture.

---

## 8. Relation to Prior Work

| System | Approach | How TSGR Differs |
|---|---|---|
| DSI | First paradigm demo — memorizes corpus in model params | TSGR targets industrial e-commerce search with value-aware SIDs |
| TIGER | RQ-VAE hierarchical SID quantization | TSGR's SIDs are value-informed and query-aware (parallel), not fixed/global |
| IDGenRec | Textual ID generation | TSGR keeps discrete SID tokens, injects value/query signals into codebook |
| HSTU / HLLM | Efficiency-focused attention/hierarchical LLM designs | Orthogonal — TSGR focuses on value-awareness |
| OneRec | Generic sequence prediction + preference alignment | TSGR targets search with explicit query-conditioning |
| OneSearch / OneSearch-V2 | Unified end-to-end generative search | TSGR's novelty is QP-SID + joint VRM |
| FORGE | SID benchmarking at Taobao 14B-interaction scale (baseline) | QP-SID improves +4.42% HR@1000 over FORGE |
| UniSID | Joint SID + rec objective optimization | TSGR also makes SIDs query-conditioned (parallel per-query) |
| GenRank / QGS / UniVA / GoalRank / GReF / DeGRe | Generative/value-aware ranking approaches | TSGR fuses item side-info into scoring within the generative model directly, rather than using generation likelihood as a ranking proxy |

**Core novelty**: existing methods assign each item a **single, fixed, query-agnostic SID**. TSGR is the first to construct **parallel, query-conditioned, value-informed SIDs**.

---

## 9. Relevance for AdTech / Recommendation Work

- **QP-SID's value-ordered efficiency codebook** is a reusable pattern for embedding business value directly into generative retrieval vocabularies (ads, search, rec).
- **Query-conditioned parallel-SID** could generalize to ad-serving where the same creative/product should be represented differently by matched keyword intent.
- **VRM's "reuse hidden states, don't re-encode"** is a strong efficiency pattern for merging pre-ranking into retrieval under tight latency budgets (65ms here).
- **RL (GRPO) underperforming a well-designed supervised ranking head** is a useful prior before investing in RLHF-style ranking approaches.
- **Session-wise weighted multi-positive listwise loss** transfers directly to any funnel objective (view → click → cart → purchase).

---

## References (Key)

- TIGER — Rajput et al., NeurIPS 2023
- DSI — Tay et al. 2022
- OneRec / OneSearch / OneSearch-V2, FORGE, UniSID — cited baselines/related SID work
- GenRank, QGS, UniVA, GoalRank, GReF, DeGRe — value-aware/generative ranking related work
- GRPO — RL algorithm used in exploratory (non-deployed) RL pipeline
- Backbone: Qwen2.5-0.5B
- arXiv: https://arxiv.org/abs/2607.18796