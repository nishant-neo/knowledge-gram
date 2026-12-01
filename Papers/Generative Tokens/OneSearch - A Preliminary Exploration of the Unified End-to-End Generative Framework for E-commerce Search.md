---
title: "OneSearch: A Preliminary Exploration of the Unified End-to-End Generative Framework for E-commerce Search"
authors: Ben Chen, Xian Guo, Siyuan Wang, Zihan Liang, Yue Lv, Yufei Ma, Xinlong Xiao, Bowen Xue, Xuxin Zhang, Ying Yang, Huangyu Dai, Xing Xu, Tong Zhao, Mingcan Peng, Xiaoyang Zheng, Chao Wang, Qihang Zhao, Zhixin Zhai, Yang Zhao, Bochao Liu, Jingshan Lv, Xiao Liang, Yuqing Ding, Jing Chen, Chenyi Lei, Wenwu Ou, Han Li, Kun Gai
affiliation: Kuaishou Technology, Beijing, China
venue: arXiv:2509.03236v5 [cs.IR], 22 Oct 2025
tags:
  - e-commerce-search
  - generative-retrieval
  - semantic-ids
  - reward-model
  - dpo
  - kuaishou
  - paper-summary
---

# OneSearch: A Preliminary Exploration of the Unified End-to-End Generative Framework for E-commerce Search

## TL;DR

OneSearch is (per the authors) **the first industrial-deployed end-to-end generative framework specifically for e-commerce search** (as opposed to recommendation) — replacing Kuaishou's traditional multi-stage cascading architecture (recall → pre-ranking → ranking) with a single generative model. It introduces three innovations: (1) **Keyword-enhanced Hierarchical Quantization Encoding (KHQE)** — a combined RQ-Kmeans + OPQ tokenizer that preserves both hierarchical semantics and item-distinctive attributes while staying tightly tied to query relevance; (2) a **multi-view user behavior sequence injection** strategy that builds behavior-driven user IDs and mixes explicit short-term + implicit long-term sequences; and (3) a **Preference-Aware Reward System (PARS)** combining multi-stage SFT with an adaptive, list-wise DPO-style reward-weighted fine-tuning stage. Deployed on Kuaishou's mall search, delivering **+1.67% item CTR, +2.40% buyers, +3.22% order volume**, while cutting operational expenditure by **75.40%** and raising Model FLOPs Utilization from **3.26% → 27.32%**.

---

## 1. Problem Being Solved

### 1.1 The Multi-Stage Cascading Architecture (MCA) Problem

E-commerce search needs to find items matching a user's real intent, from hundreds of millions of candidates, within about one second. The standard **Multi-stage Cascading Architecture (MCA)** does this coarse-to-fine:

$$
\text{Recall } (\sim 10^{8}) \;\to\; \text{Pre-ranking } (\sim 10^{4}) \;\to\; \text{Ranking } (\sim 10^{2})
$$

This balances latency vs. accuracy well, but suffers from two structural problems:
- **Fragmented compute**: most serving resources go to communication/storage between stages, not actual numerical computation.
- **Objective collision**: each stage optimizes a different, heterogeneous objective (recall stages favor broad coverage; ranking stages need fine-grained personalization) — combined with **multi-layer filtering**, an item discarded at an earlier stage can never be recovered later, no matter how good the downstream ranker is. Traditional MCA also handles cold-start users/items poorly.

### 1.2 Search Is Harder for Generative Retrieval Than Recommendation

Generative Retrieval (GR) has already succeeded in recommendation (TIGER, OneRec) by generating Semantic IDs (SIDs) autoregressively instead of matching. But **search poses distinct challenges** recommendation doesn't:
1. Query text is **multiple and low-density** (short, noisy, ambiguous) compared to structured item attributes.
2. There's a **strong relevance constraint** between the query and the returned items (unlike recommendation, where "similar-ish" is often good enough) — 2–3 word queries can carry very specific intent.
3. **Inferring user intent from queries is harder** than inferring it from behavior sequences alone.

Prior GR-for-search efforts (GenRet-PO, GRAM, OneSug) exist, but the paper argues none have unified the *entire* search pipeline (recall + pre-ranking + ranking) end-to-end at industrial scale for **closed-vocabulary item search** — that's OneSearch's target gap.

---

## 2. Proposed Solution: OneSearch

Three core innovations, matching the pipeline in Figure 4:
1. **§3.1 Keyword-enhanced Hierarchical Quantization Encoding (KHQE)** — how items/queries become Semantic IDs.
2. **§3.2 Multi-view Behavior Sequence Injection** — how user history informs the model.
3. **§3.3 Unified Encoder-Decoder Architecture** — the backbone model.
4. **§3.4 Preference-Aware Reward System (PARS)** — multi-stage SFT + adaptive reward-weighted ranking alignment.

---

## 3. Methodology

### 3.1 Hierarchical Quantization Encoding (Item/Query → Semantic ID)

**The core problem with standard quantizers** (VQ-VAE, RQ-VAE, RQ-Kmeans): they tokenize *shared* signals among items using a reduced, fixed vocabulary — this causes **many similar-but-not-identical items to collapse onto the same SID**, losing distinctive fine-grained attributes. Alternatives like FSQ/OPQ tokenize more effective information but fail to represent core attributes **hierarchically**. OneSearch combines both paradigms: **RQ-Kmeans for hierarchical clustering + OPQ for the residual, item-distinguishing signal**.

#### 3.1.1 Aligned Collaborative & Semantic Representation

High-quality query2item, item2item, and query2query pairs are mined from real search logs using existing retrieval models (ItemCF, Swing). Content (title, price, keyword, OCR) and business statistics (clicks, add-to-cart, purchases) are encoded via a **distilled BGE** model to produce content embeddings $e_q$ (query) and $e_i$ (item).

Four interrelated training losses align semantic + collaborative signal:
- $\mathcal{L}_{q2q}$, $\mathcal{L}_{i2i}$ — contrastive losses aligning collaboratively-similar query/item pairs.
- $\mathcal{L}_{q2i}$ — contrastive loss ensuring embeddings reflect real business relevance (query ↔ item).
- $\mathcal{L}_{rank}$ — a margin loss over query-item pairs at different behavior levels (show < click < order), teaching the model that collaborative signal *degrades* through this funnel.
- $\mathcal{L}_{rel}$ — a hard-negative relevance correction loss, where an LLM scores true relevance for borderline-similarity pairs, and the distilled BGE model is trained to match that score.

**Total alignment loss:**

$$
\mathcal{L}_{\text{align}} = \lambda_1 \mathcal{L}_{q2q} + \lambda_2 \mathcal{L}_{i2i} + \lambda_3 \mathcal{L}_{q2i} + \lambda_4 \mathcal{L}_{rank} + \lambda_5 \mathcal{L}_{rel}
$$

where each $\lambda_i$ is a tunable weight.

#### 3.1.2 Core Keyword Enhancement

Item text often has redundant, weakly-ordered, even contradictory attributes (sellers over-stuff titles for exposure), which makes it hard for encoders to identify what actually matters. Solution:
- Identify **18 structured attributes** (Entity, Modifier, Brand, Material, Style, Function, Location, Audience, Color, Marketing, Season, Anchor, Scene, Specifications, Price, Model, Pattern, Series) via **Named Entity Recognition (NER)** over a year of click query-item pairs.
- For each attribute, rank candidate keywords by page views (PV) and keep the high-frequency ones as **"core keywords."**
- Use **Qwen-VL** to tag each item with its core keywords; use an **Aho-Corasick Automaton** for fast keyword matching on queries at inference time.
- Feed core keywords through the previously trained alignment model to get keyword vectors $e^i_k$, then blend them into a "keyword-enhanced" representation:

$$
e_q^p = \frac{1}{2}\left( e_q + \frac{1}{m}\sum_{k=1}^{m} e_k^i \right), \qquad
e_i^p = \frac{1}{2}\left( e_i + \frac{1}{n}\sum_{k=1}^{n} e_k^i \right)
$$

**Effect**: this measurably improves codebook utilization rate (CUR) and independent coding rate (ICR) of the downstream RQ-Kmeans tokenizer — e.g., with a (4096-1024-512) codebook config, keyword enhancement gives **+6.01% CUR at Level 1, +24.84% at Level 2, +26.15% at Level 3**, and **+6.86%** overall ICR.

#### 3.1.3 RQ-OPQ Hierarchical Quantization Tokenization

- **RQ-Kmeans** is adopted as the foundational tokenizer over RQ-VAE (empirically stronger — see Table 3).
- Base codebook size = 1024, 3 layers (matching the size of the candidate item pool), but e-commerce items have far more varied categories/attributes than typical rec-system items, so RQ-Kmeans tends to over-cluster shared prominent features in earlier layers. To fix this, OneSearch **increases the codebook size of the earlier layers**: tested configs $(1024,1024,1024)$, $(2048,1024,512)$, $(4096,1024,256)$ — the **4096-first-layer configuration achieves the highest CUR/ICR**.
- Given seasonal spikes in item count (shopping festivals like 11.11/6.18), the codebook was further expanded to **(4096-1024-512)**, increasing semantic tokens by **11.56%** and independent coding rate by **43.42%** vs. the (4096-1024-256)+keywords config.
- **Balanced k-means only at Layer 3** (not all layers): applying balanced clustering across *all* layers actually collapses fine-grained distinctions (many similar items get pushed into the same few clusters); restricting the balancing operation to the **third (finest) layer only** avoids this collapse while still ensuring good coding rate.
- **OPQ on the residual**: after RQ-Kmeans quantization, the *residual* embedding (what RQ-Kmeans couldn't capture) still holds distinctive per-item attributes. **Optimized Product Quantization (OPQ)** is applied to this residual specifically to preserve those fine, item-unique features — RQ-Kmeans handles hierarchical semantics, OPQ handles item-level lateral distinctiveness. Two additional SID digits from OPQ (256-256) significantly improve ICR and downstream recall/ranking (see Table 3).

### 3.2 Multi-View Behavior Sequence Injection

Three complementary ways user behavior is injected into the model:

#### 3.2.1 Behavior-Sequence-Constructed User IDs

Prior work (TIGER) prepends a **hashed, fixed-vocabulary user token** — but this fails to meaningfully personalize, since many different users with very different behavior collide onto the same hashed ID. OneSearch instead **constructs the user ID directly from behavior sequences**:

- Short (recent) clicked-item sequence: $\text{Seq}_{short} = \{s_1, s_2, \ldots, s_m\}$
- Long historical sequence: $\text{Seq}_{long} = \{l_1, l_2, \ldots, l_n\}$

The user ID is the **concatenation of a weighted-SID summary of both**:

$$
\text{SID}_{short} = \left[ \sum_{i=1}^{m} \lambda_i \cdot \text{SID}_{s_i} \right], \qquad
\lambda_i = \frac{\exp(\sqrt{i})}{\sum_{j=1}^{m} \exp(\sqrt{j})}
$$

$$
\text{SID}_{long} = \left[ \sum_{i=1}^{n} \mu_i \cdot \text{SID}_{l_i} \right], \qquad
\mu_i = \frac{\exp(\sqrt{i})}{\sum_{j=1}^{n} \exp(\sqrt{j})}
$$

The weighting scheme ($\exp(\sqrt{i})$) gives **more weight to more recent items** in the sequence, without being purely linear. The resulting user ID has a fixed length of 10 tokens. For new/cold-start users, the system falls back to the most globally-clicked items for a given query (ranked by page views) as a default behavior sequence.

#### 3.2.2 Explicit Short Behavior Sequence

Recent behavior reflects **immediate intent** (e.g., a soon-to-enroll student searching for dorm items), while long-term behavior reflects a **stable profile** (e.g., preference for cost-effectiveness or a particular style). Short behavior — the user's latest search queries $\text{Seq}_{query}$ and clicked items $\text{Seq}_{short}$ — is injected **explicitly** by directly inserting their SIDs into the model's input prompt (after the user ID and current query).

#### 3.2.3 Implicit Long Behavior Sequence

Long-term behavior sequences (clicks, orders, and "Search Relevant Unit" / RSU sequences) can be up to $10^5$ items long — far too long to fit as raw text in a prompt. Instead:

$$
\text{Item}_{sid} = \text{RQ-Kmeans}(e_i^p), \qquad \text{Item}_{emb} = \text{Emb\_lookup}(\text{Item}_{sid})
$$

For each of the three long-sequence types, the items' RQ centroid embeddings are aggregated **per hierarchy level** (3 levels):

$$
\mathcal{M}_{click} = \left\{ \sum_{i=1}^{m} \text{Item}_{emb}^{L1},\; \sum_{i=1}^{m} \text{Item}_{emb}^{L2},\; \sum_{i=1}^{m} \text{Item}_{emb}^{L3} \right\}
$$

$$
\mathcal{M}_{order} = \left\{ \sum_{i=1}^{n} \text{Item}_{emb}^{L1},\; \sum_{i=1}^{n} \text{Item}_{emb}^{L2},\; \sum_{i=1}^{n} \text{Item}_{emb}^{L3} \right\}
$$

$$
\mathcal{M}_{RSU} = \left\{ \sum_{i=1}^{k} \text{Item}_{emb}^{L1},\; \sum_{i=1}^{k} \text{Item}_{emb}^{L2},\; \sum_{i=1}^{k} \text{Item}_{emb}^{L3} \right\}
$$

These three aggregated vectors are fused by a **Q-Former**:

$$
Q = \text{QFormer}(\mathcal{M}_{click}, \mathcal{M}_{order}, \mathcal{M}_{RSU}), \qquad Q \in \mathbb{R}^{N_q \times d_{model}} \;(d_{model}=768)
$$

This gives a compact, fixed-size **implicit** long-term user representation — capturing "who the user generally is" without needing to encode $10^5$-length sequences as raw tokens.

### 3.3 Unified Encoder-Decoder Architecture

The full model input $X_u$ concatenates five components:
1. User-distinctive ID ($\text{uid}$, from §3.2.1)
2. Entered query $q$ and its SID $\text{SID}_q$
3. Explicit short behavior: recent queries $\text{Seq}_q$ and short clicked-item sequence $\text{Seq}_{short}$
4. Implicit long behavior: $\text{Seq}_{long}$ (via the Q-Former embedding from §3.2.3)
5. User profile $\mathcal{U}$ (platform-fitted "crowd portrait")

The backbone can be an encoder-decoder model (BART, T5, mT5) or a decoder-only model (Qwen) — OneSearch **adopts the encoder-decoder architecture for production** (better training/inference performance trade-off). The inference formalization:

$$
I = M\big(\text{uid},\, q,\, \text{SID}_q,\, \text{Seq}_q,\, \text{Seq}_{short},\, \text{Seq}_{long}^{\text{emb}},\, \mathcal{U}\big)
$$

Sequence construction uses $[\text{BOS}]$/$[\text{EOS}]$ tokens at the start/end and a $[\text{SEP}]$ token between adjacent elements. Inference decodes SIDs via **beam search** — constrained beam search (restricting to valid SID paths) trades higher decoding latency for guaranteed-valid output; unconstrained beam search explores more broadly but risks invalid sequences.

### 3.4 Preference-Aware Reward System (PARS)

Search has a much **stronger relevance constraint** between query and returned item than recommendation does — balancing relevance vs. ranking quality is framed as a **Pareto optimization problem**. PARS has two parts: multi-stage SFT, then an adaptive reward-weighted ranking alignment stage.

#### 3.4.1 Multi-Stage Supervised Fine-Tuning (SFT)

Since the backbone (BART/T5) is pretrained on natural text but OneSearch's inputs/outputs are SIDs, the model needs to be gradually taught to bridge text ↔ SID space:

1. **Stage 1 — Semantic Content Alignment**: three sub-tasks — (a) query/item text → SID, (b) SID → query/item text, (c) query/item text → category. Establishes basic SID ↔ text ↔ category correspondence.
2. **Stage 2 — Co-occurrence Synchronization**: mutual prediction between query and item SIDs from large-scale online interaction logs (user identity ignored at this stage) — learns intrinsic query-item semantic/collaborative relationships.
3. **Stage 3 — User Personalization Modeling**: concatenates $\text{uid}$, query, $\text{SID}_q$, $\text{Seq}_{short}$, $\text{Seq}_{long}^{\text{emb}}$ as input, with the target item's SID as the label — teaches the model personalized generation conditioned on full user context.

**Sliding-window data augmentation** is applied to $\text{Seq}_{short}$: for a sequence of $m$ items, generate $m$ training samples by sliding a window along the sequence, using each item as the prediction target at its step (with a maximum window length cap to bound sequence length). This helps the model generalize to **new users with limited history** by training on many shorter subsequences.

#### 3.4.2 Adaptive Reward System

**Difference from OneRec-V1's approach**: rather than training a separate reward model + Early Clipped GRPO, OneSearch uses **real user interactions directly as feedback signals**, via **adaptive-weighted training data** + a **user-behavior-guided hybrid ranking framework**.

**Adaptive-weighted reward signal** — six behavior levels (following OneSug), with base weights:

$$
\lambda = [2.0,\ 1.5,\ 1.0,\ 0.5,\ 0.2,\ 0.0]
$$

corresponding to: (1) purchased in search, (2) same-category purchased in recommendation, (3) clicked, (4) shown-but-not-clicked, (5) shown-in-other-category, (6) random.

To avoid biased CTR/CVR estimates (e.g., a brand-new item shown once and clicked looks like 100% CTR; popular items shown under many suboptimal queries look artificially worse), these are **Laplace-style smoothed and calibrated**:

$$
\text{Cnt}_T = \log\big((\text{Cnt}_{pv}+10)(\text{Cnt}_{clk}+10)(\text{Cnt}_{order}+10)\big)
$$

$$
\text{Ctr}_i = \frac{\log(\text{Cnt}_{clk}+10)}{\text{Cnt}_T}, \qquad
\text{Cvr}_i = \frac{\log(\text{Cnt}_{order}+10)}{\text{Cnt}_T}
$$

The final weighted reward score for a query-item pair $(q, i)$:

$$
r(q, i) = 2\lambda \cdot \frac{\text{Ctr}_i \cdot \text{Cvr}_i}{\text{Ctr}_i + \text{Cvr}_i}
$$

For a positive sample $i_{pos}$ and negative sample $i_{neg}$, a **preference-difference weight** is computed:

$$
rw_\Delta = \frac{1.0}{r(q, i_{pos}) - r(q, i_{neg})}
$$

Smaller $rw_\Delta$ values push the model to focus on distinguishing **nuanced** differences in user behavior (i.e., where the reward gap between positive/negative is small, weight it more heavily during optimization).

**Reward Model Training** — a **three-tower model based on the Search-based Interest Model (SIM)** architecture, each tower predicting one objective (CTR, CVR, CTCVR) via binary cross-entropy:

$$
R_{\text{score}} = \lambda_1 \cdot \text{CTR} + \lambda_2 \cdot \text{CVR} + \lambda_3 \cdot \text{CTCVR} + 10\lambda_4 \cdot S_{\text{Rel}}
$$

where $S_{\text{Rel}}$ is an **offline-calculated relevance score**, added explicitly to keep generated results relevance-constrained (with the $10\lambda_4$ weight tuned; $\lambda_4=1$ in experiments). This reward model differs from the standard MCA ranking click model in two ways: (1) it uses only user ID, query, behavior sequence, and SID as features (vs. thousands of features in MCA ranking) — matching OneSearch's actual input space; (2) it uses expanded/augmented training samples (including cross-scenario recommendation clicks) and can distill the *ranking order* rather than absolute scores from the existing online MCA ranker for efficiency.

**Hybrid Ranking Framework (List-wise DPO-style optimization)**:
1. Collect real queries from search logs; use the reward model to **re-rank** items output by the fine-tuned OneSearch model.
2. Select samples where **ranking changes occurred** (i.e., where the reward model disagrees with the SFT model's ordering) for list-wise preference training.
3. Use **hierarchical negative sampling** — one positive sample paired with multiple negatives per query.

**Optimization objective:**

$$
\mathcal{L} = -\mathbb{E}\left[ \log \sigma\!\left( \log \sum_{i \in I_l} \exp\!\Big( rw_\Delta \cdot \max\big(0,\; \theta_{\pi_\theta}(x_u, i_w) - \theta_{\pi_\theta}(x_u, i_l) - \delta\big) \Big) + \alpha \cdot \log \pi_\theta(i_w \mid x_u) \right) \right]
$$

where $I_l$ is the set of negative samples, $\delta$ is a margin, and the implicit rewards are defined (DPO-style) via the policy model $\pi_\theta$ and a frozen reference model $\pi_{\text{ref}}$:

$$
\theta_{\pi_\theta}(x_u, i_{w/l}) = \beta \log \frac{\pi_\theta(i_{w/l} \mid x_u)}{\pi_{\text{ref}}(i_{w/l} \mid x_u)}
$$

The term $\log \pi_\theta(i_w \mid x_u)$ is the **NLL loss carried over from the SFT stage** — by combining **list-wise preference alignment** with **log-likelihood prediction of the preferred sample**, OneSearch establishes what the authors call a **novel hybrid paradigm for generative ranking** (DPO-style contrastive preference + supervised NLL, jointly).

**Two-phase training**: Phase 1 trains the initial OneSearch model this way; because the reward model is itself trained on data from the *existing* MCA system, this initial phase inherently caps how far OneSearch can exceed MCA's own performance ceiling. **Phase 2** resumes training using **actual user interactions** — collecting positive/negative samples from the first three and last three of the six behavior levels, continuing with the same loss — allowing the model to eventually surpass the ceiling implied by the MCA-trained reward model.

---

## 4. Experimental Setup

- Base pretrained model: **Bart-Base** (efficient, optimized for accelerated production deployment; the online model is disclosed to be "at least 100 times larger" than the offline test model, for confidentiality reasons).
- Training data: ~1 billion PVs from Kuaishou's mall search platform (May 2025 – Aug 2025), including SFT and DPO data.
- RQ-OPQ: **5 total codebook layers** — 3 layers for RQ-Kmeans + 2 layers for residual OPQ; codebook sizes per layer $(4096, 1024, 512, 256, 256)$.
- Beam search size = 512 for SFT/initial training, batch size 512 for SFT and 128 for DPO (list-wise DPO needs more per-query samples, so smaller batch).
- **Evaluation metrics**: HitRate@K (HR@K) and Mean Reciprocal Rank (MRR@K) — computed for both **click-labeled** and **order-labeled** test pairs (30k each), comparing against the **online MCA** baseline and a **"w/o ranking"** variant (pre-ranking output only, no final ranking).

---

## 5. Results

### 5.1 Tokenization Ablations (Table 2 — Codebook Utilization Rate / Independent Coding Rate)

Testing symmetric vs. asymmetric codebook configurations, with and without keyword enhancement:

| Configuration | $CUR_{L1}$ | $CUR_{L1+L2}$ | $CUR_{Total}$ | ICR |
|---|---|---|---|---|
| 1024-1024-1024 | 100% | 54.27% | 1.72% | 36.67% |
| + keywords | 100% | 65.40% | 2.03% | 40.25% |
| 2048-1024-512 | 100% | 46.88% | 1.98% | 37.80% |
| + keywords | 100% | 57.16% | 2.51% | 40.76% |
| 4096-1024-256 | 99.90% | 39.21% | — | 36.98% |
| + keywords | 99.90% | 48.95% | 2.94% | 40.52% |
| 4096-1024-512 | 99.90% | 39.21% | 1.30% | 40.54% |
| + keywords | 99.90% | 48.95% | 1.64% | 43.32% |
| + L3 balanced | 99.93% | 41.45% | 0.51% | 33.47% |

- Larger first-layer codebooks (4096) and keyword enhancement both consistently improve CUR and ICR.
- Applying balanced K-means only at Layer 3 preserves fine-grained distinctiveness better than balancing all layers.

### 5.2 Tokenizer Comparison (Table 3)

| Method | $CUR_{Total}$ | ICR | Recall@10 | MRR@10 |
|---|---|---|---|---|
| OnlineMCA | – | – | 0.3440 | 0.1323 |
| RQ-VAE | 1.17% | 38.83% | 0.2171 | 0.0689 |
| RQ-Kmeans | 7.03% | 68.08% | 0.2844 | 0.1038 |
| **RQ-OPQ** | – | **91.91%** | **0.3369** | **0.1194** |

RQ-OPQ (combining hierarchical RQ-Kmeans + residual OPQ) dramatically improves ICR (91.91% vs. 68.08% for plain RQ-Kmeans) and closes most of the gap to (or exceeds, on some metrics) the online MCA baseline — despite MCA benefiting from thousands of ranking features vs. OneSearch's compact SID-based input.

### 5.3 Offline Performance vs. Online MCA (Table 5)

| Method | Order HR@350 | Order MRR@350 | Click HR@350 | Click MRR@350 |
|---|---|---|---|---|
| OnlineMCA | 51.74% | 19.26% | 64.40% | 16.89% |
| w/o ranking | 75.57% | 4.19% | 80.23% | 3.00% |
| OPQ (8/256) | 19.43% | 9.55% | 22.57% | 7.42% |
| (1024-1024-1024) | 57.39% | 9.12% | 63.63% | 7.66% |
| (2048-1024-512) | 58.29% | 10.79% | 61.55% | 8.66% |
| (4096-1024-256) | 58.57% | 11.59% | 64.51% | 9.24% |
| + keywords | 59.58% | 14.30% | 66.14% | 12.10% |
| + L3 balanced | 62.38% | 13.90% | 68.26% | 17.51% |
| + Adaptive RS | 63.16% | 13.59% | 68.94% | 13.80% |
| RQ-OPQ (2/256) | 65.05% | 15.33% | 68.88% | 12.55% |
| **+ Adaptive RS** | **66.46%** | **18.38%** | **71.06%** | **16.33%** |

**Key finding**: the "w/o ranking" (pre-ranking-only) row has **much higher HR but far lower MRR** than OnlineMCA — this directly illustrates the paper's core thesis: pre-ranking casts a wide net (high recall) but can't place the truly relevant item near the top (low MRR); the ranking stage exists to fix ordering but **can only reorder what pre-ranking already surfaced** — the classic MCA objective-collision problem. OneSearch's full pipeline (RQ-OPQ + Adaptive RS) closes this gap by unifying both concerns in one model.

### 5.4 Ablation: Multi-view Behavior Sequence Injection (Table 6)

| Variant | Δ Order HR@350 | Δ Order MRR@350 | Δ Click HR@350 | Δ Click MRR@350 |
|---|---|---|---|---|
| OneSearch (full) | 66.46% | 18.38% | 71.06% | 16.33% |
| w/o User SIDs | −0.94% | −0.37% | −1.72% | −0.36% |
| w/o $\text{Seq}_{short}$ | −3.43% | −1.53% | −4.15% | −1.32% |
| w/o $\text{Seq}_{long}^{\text{emb}}$ | −2.26% | −1.01% | −3.05% | −1.05% |
| w/o Sliding Window | −1.91% | −0.81% | −1.80% | −0.94% |

- Replacing behavior-sequence-constructed user IDs with hashed IDs (à la TIGER) hurts performance — confirms sequence-derived user IDs personalize better than random hashing.
- **Removing explicit short behavior sequences hurts the most** (−3.43%/−4.15% HR@350) — recent behavior is the single most valuable signal.
- Sliding-window augmentation on the short sequence also meaningfully helps.

### 5.5 Ablation: OPQ Tokenization Depth (Table 7)

| Method | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---|---|---|---|
| **RQ-OPQ (2/256)** | **28.42%** | **14.15%** | **33.69%** | **11.94%** |
| \*-OPQ (4/256) | −2.36% | −1.77% | −2.52% | −1.56% |
| \*-OPQ (4×2/256) | −10.20% | −5.57% | −11.77% | −3.84% |
| \*-OPQ (4×4/256) | −24.18% | −11.83% | −27.11% | −9.61% |

**Deeper OPQ quantization actively hurts performance** — mirroring the earlier finding that over-balancing/over-quantizing collapses fine-grained hierarchical distinctions, causing many items to aggregate under the same SID. The simplest RQ-OPQ (2/256) configuration wins.

### 5.6 Robustness to Item Churn

Over time (including through major shopping festivals like 11.11/6.18, when items are added/removed rapidly), CUR/ICR for the RQ-OPQ tokenizer stayed remarkably stable — e.g., RQ-Kmeans alone saw a 1.11% CUR increase post-promotion, while RQ-OPQ only decreased by 0.45% — validating RQ-OPQ's robustness to a constantly-changing item catalog without needing frequent re-tokenization.

### 5.7 Online A/B Testing

Deployed on Kuaishou's mall search platform against the existing online MCA baseline:
- **Pure OneSearch** (RQ-OPQ + long behavior sequence, no reward model) already achieves comparable performance to online MCA, with **+1.45% item CTR, +1.40% PV CTR**.
- **Adding the reward-model-based selection stage** (full PARS): **+1.10% search PVs, +1.67% item CTR, +3.14% PV CTR, +1.78% PV CVR, +2.40% buyers, +3.22% order volume**.
- **Sanity-check control**: an MCA variant with *only* recall + pre-ranking (no final ranking stage) saw item CTR drop by **9.97%** and order volume drop by **39.14%** — a clear demonstration of how much the ranking stage normally contributes, and by extension how significant it is that OneSearch replicates/exceeds that value in a single unified model.
- **Efficiency**: pure OneSearch saves **~75.40%** of operational expenditure vs. the full MCA stack, and improves **Model FLOPs Utilization (MFU) from 3.26% (MCA) to 27.32%** — i.e., MCA wastes the vast majority of its compute budget on stage-to-stage overhead rather than actual useful computation, while OneSearch's unified architecture uses hardware far more efficiently.

---

## 6. Key Takeaways

1. **Generative retrieval for search is harder than for recommendation** — query text is short/noisy, relevance constraints are much stricter, and user intent is less directly observable from queries alone than from behavior. OneSearch is presented as one of the first successful industrial answers to this harder version of the problem.
2. **Combining RQ-Kmeans (hierarchical) + OPQ (residual/lateral) tokenization is a meaningful architectural insight**: plain hierarchical clustering discards item-distinctive information as a side effect of enforcing coarse-to-fine structure; applying a *second*, different quantization scheme to the leftover residual recovers that lost distinctiveness cheaply, without sacrificing the hierarchy's benefits.
3. **Balancing should be applied selectively, not uniformly across all levels** — forcing balanced clusters at every level of a hierarchy act