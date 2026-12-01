---
title: "OneRec: Unifying Retrieve and Rank with Generative Recommender and Preference Alignment"
authors: Jiaxin Deng, Shiyao Wang, Kuo Cai, Lejian Ren, Qigen Hu, Weifeng Ding, Qiang Luo, Guorui Zhou
affiliation: Kuaishou Inc.
venue: arXiv:2502.18965v1 [cs.IR], 26 Feb 2025
tags:
  - recommendation-systems
  - generative-recommendation
  - semantic-ids
  - direct-preference-optimization
  - mixture-of-experts
  - kuaishou
  - short-video
  - paper-summary
---

# OneRec: Unifying Retrieve and Rank with Generative Recommender and Preference Alignment

## TL;DR

OneRec is (to the authors' knowledge) the **first end-to-end generative recommendation model deployed in production that significantly surpasses a well-designed, complex multi-stage cascade recommender system**, on Kuaishou — a short-video platform with hundreds of millions of daily active users. It replaces the traditional retrieve → pre-rank → rank cascade with a single encoder-decoder generative model that (1) uses a **sparse Mixture-of-Experts (MoE)** decoder to scale capacity cheaply, (2) generates entire **sessions** of videos at once (not one item at a time), and (3) is further refined via an **Iterative Preference Alignment (IPA)** procedure — a recommendation-adapted variant of Direct Preference Optimization (DPO) using a purpose-built reward model instead of human-labeled preferences. Result: **+1.68% total watch time** and **+6.56% average view duration** in a live Kuaishou A/B test.

---

## 1. Problem Being Solved

### 1.1 The Cascade Ranking Bottleneck

Most industrial recommenders use a **cascade pipeline**: Retrieval ($\sim10^{10} \to \sim10^{5}$ items) → Pre-ranking ($\sim10^{5} \to \sim10^{3}$) → Ranking ($\sim10^{3} \to$ dozens/$\sim10^{2}$). Each stage independently selects the top-$k$ and passes results downstream. This is efficient but has a structural flaw: **each stage's effectiveness is capped by whatever the previous stage already filtered out** — a good ranker can't recover items an earlier retrieval stage discarded.

### 1.2 Generative Retrieval Was Retrieval-Only

Generative retrieval-based recommenders (GRs) directly generate a candidate item's identifier (semantic ID) via autoregressive sequence generation, instead of dual-tower embedding + ANN search. But **existing GR methods still only function as a *selector* during the retrieval stage** — their raw recommendation accuracy hasn't matched well-designed multi-stage cascade rankers, so a downstream ranker is still needed.

### 1.3 The Goal

Build a **single-stage** generative model good enough end-to-end to **replace the entire cascade**, not just the retrieval stage — and prove it in a real, massive-scale production deployment.

---

## 2. Proposed Solution: OneRec

Three main components:
1. **Encoder-decoder architecture with sparse MoE** — scales model capacity following LLM-style scaling laws without proportionally increasing FLOPs.
2. **Session-wise (listwise) generation** — instead of predicting the next single item, generate a whole coherent, diverse *session* (~5–10 videos) at once.
3. **Iterative Preference Alignment (IPA)** — a DPO-based preference-alignment loop using a trained reward model to construct chosen/rejected pairs from the model's own beam-search outputs (self-hard negatives), since recommendation systems get only one shot per user request.

---

## 3. Methodology

### 3.1 Feature Engineering & Semantic ID Tokenization

- **User-side input**: positive historical behavior sequence $\mathcal{H}_u = \{v_1^h, v_2^h, \ldots, v_n^h\}$ — videos the user effectively watched or interacted with (likes, follows, shares).
- **Output**: a session $\mathcal{S} = \{v_1, v_2, \ldots, v_m\}$, where $m$ is the number of videos within a session.
- Each video $v_i$ has a multi-modal embedding $e_i \in \mathbb{R}^d$ (aligned with the real user-item behavior distribution, per QARM).

**Tokenization problem**: existing generative recommenders (TIGER, etc.) use **RQ-VAE** to convert embeddings into semantic tokens, but this is suboptimal due to the **"hourglass phenomenon"** — an unbalanced code distribution where a small number of clusters absorb a disproportionate number of items.

**OneRec's fix — Balanced K-means Residual Quantization**:

At the first level ($l=1$), the initial residual is:

$$
r_i^1 = e_i
$$

At each level $l$, given a codebook $\mathcal{C}^l = \{c_1^l, \ldots, c_K^l\}$ of size $K$, the semantic token is the index of the closest centroid:

$$
s_i^l = \arg\min_k \; \lVert r_i^l - c_k^l \rVert_2^2
$$

and the residual carried forward to the next level is:

$$
r_i^{l+1} = r_i^l - c_{s_i^l}^l
$$

Applying this recursively across $L$ total layers yields the full hierarchical semantic ID for item $i$:

$$
s_i^1 = \arg\min_k \lVert r_i^1 - c_k^1 \rVert_2^2, \quad r_i^2 = r_i^1 - c_{s_i^1}^1
$$

$$
s_i^2 = \arg\min_k \lVert r_i^2 - c_k^2 \rVert_2^2, \quad r_i^3 = r_i^2 - c_{s_i^2}^2
$$

$$
\vdots
$$

$$
s_i^L = \arg\min_k \lVert r_i^L - c_k^L \rVert_2^2
$$

**Algorithm 1 — Balanced K-means Clustering**: partitions the full item set $\mathcal{V}$ into exactly $K$ clusters of equal size $w = |\mathcal{V}|/K$.

Input: Item set V, number of clusters K

1. $w ← |V| / K$
2. Initialize centroids $C^l = {c_1^l, ..., c_K^l}$ randomly
3. repeat: 
	1. $U ← V$ (unassigned set) 
	2. for each cluster k in {1, ..., K}
		1. sort U by ascending distance to centroid $c_k^l
		2. $V_k ← U[0 : w-1]$ # assign nearest w items 
		3. $c_k^l ← (1/w) · Σ_{r ∈ V_k}$ r # update centroid (mean) 
		4. $U ← U \\\ V_k$ # remove assigned items 
		end
	until assignment convergence 
	Output: Optimized codebook $C^l = {c_1^l, ..., c_K^l}$


This explicitly **forces balance at every quantization level**, directly countering the hourglass phenomenon that plain RQ-VAE suffers from — every cluster is guaranteed exactly $w$ members.

### 3.2 Session-Wise List Generation

**Why session-wise, not point-wise**: point-by-point (next-item) generation requires hand-crafted rules to stitch together a coherent, diverse final list. Session-wise generation lets the model **learn the optimal session structure directly from real high-engagement session data**.

**High-quality session selection criteria** (used to build training data):
- User actually watched **≥ 5** videos within the session.
- Total watch duration within the session exceeds a threshold.
- User exhibited positive interaction behaviors (like, collect, share).

**Formal objective** — the session-wise generative model $M$ maps a user's encoded history to a target session:

$$
\mathcal{S} := M(\mathcal{H}_u)
$$

where $\mathcal{H}_u$ is represented via its items' semantic IDs:

$$
\mathcal{H}_u = \Big\{ (s_1^1, s_1^2, \ldots, s_1^L),\; (s_2^1, s_2^2, \ldots, s_2^L),\; \ldots,\; (s_n^1, s_n^2, \ldots, s_n^L) \Big\}
$$

and the target session is likewise a sequence of semantic-ID tuples:

$$
\mathcal{S} = \Big\{ (s_1^1, \ldots, s_1^L),\; (s_2^1, \ldots, s_2^L),\; \ldots,\; (s_m^1, \ldots, s_m^L) \Big\}
$$

**Architecture** (T5-style encoder-decoder Transformer):
- **Encoder**: stacked multi-head self-attention + FFN layers process $\mathcal{H}_u$ into an encoded representation $H = \text{Encoder}(\mathcal{H}_u)$.
- **Decoder**: takes semantic IDs of the *target session* as input, generates autoregressively, conditioned on $H$ via cross-attention.
- **MoE in the decoder FFNs**: replaces each FFN with a sparse mixture. For token $t$ at layer $l$:

$$
H_t^{l+1} = \sum_{i=1}^{N_{\text{MoE}}} \Big( g_{i,t} \cdot \text{FFN}_i\big(H_t^l\big) \Big) + H_t^l
$$

with the gating value defined as a **sparse top-$K_{\text{MoE}}$ softmax selection**:

$$
g_{i,t} =
\begin{cases}
s_{i,t}, & s_{i,t} \in \text{TopK}\big(\{s_{j,t} \mid 1 \le j \le N_{\text{MoE}}\},\; K_{\text{MoE}}\big) \\
0, & \text{otherwise}
\end{cases}
$$

$$
s_{i,t} = \text{Softmax}_i\Big( {H_t^l}^{T} e_i^l \Big)
$$

where $N_{\text{MoE}}$ is the total number of experts, $\text{FFN}_i(\cdot)$ is the $i$-th expert FFN, and only $K_{\text{MoE}}$ of the $N_{\text{MoE}}$ gate values are non-zero per token — this sparsity keeps compute manageable while allowing much larger total parameter counts.

- **Decoder input construction**: prepend a beginning-of-sequence token $s_{[\text{BOS}]}$ before each item's semantic-ID sequence within the session:

$$
\bar{\mathcal{S}} = \Big\{ s_{[\text{BOS}]}, s_1^1, s_1^2, \ldots, s_1^L,\; s_{[\text{BOS}]}, s_2^1, s_2^2, \ldots, s_2^L,\; \ldots,\; s_{[\text{BOS}]}, s_m^1, \ldots, s_m^L \Big\}
$$

- **Training loss — Next Token Prediction (NTP) over the whole session**:

$$
\mathcal{L}_{\text{NTP}} = -\sum_{i=1}^{m} \sum_{j=1}^{L} \log P\Big( s_i^{j+1} \;\big|\; \big[ s_{[\text{BOS}]}, s_1^1, \ldots, s_1^L, \ldots, s_{[\text{BOS}]}, s_i^1, \ldots, s_i^j \big];\; \Theta \Big)
$$

After sufficient NTP training on session-wise data, this produces the **seed model $M_t$**.

### 3.3 Iterative Preference Alignment (IPA) with a Reward Model

**The core challenge**: unlike NLP, a recommendation system shows a user only **one** result per request — you can't naturally observe both a "good" and "bad" response to the *same* request from the *same* user simultaneously. This makes standard DPO inapplicable out of the box.

**Solution — build a Reward Model (RM) to simulate preference, then mine self-hard negatives from the model's own beam search output.**

#### 3.3.1 Reward Model Training

For each item $v_i$ in candidate session $\mathcal{S}$, compute a **target-aware representation**:

$$
e_i = v_i \odot u
$$

where $\odot$ denotes the target-aware operation (e.g. target attention toward user behavior $u$). This produces the per-session representation set $h = \{e_1, e_2, \ldots, e_m\}$.

Items within the session then interact via **self-attention**:

$$
h_f = \text{SelfAttention}\big( h W_s^Q,\; h W_s^K,\; h W_s^V \big)
$$

Multiple prediction **towers** (each a sigmoid-activated MLP) predict multiple target rewards from the pooled session representation:

$$
\hat{r}^{swt} = \text{Tower}^{swt}\big(\text{Sum}(h_f)\big), \qquad
\hat{r}^{vtr} = \text{Tower}^{vtr}\big(\text{Sum}(h_f)\big)
$$

$$
\hat{r}^{wtr} = \text{Tower}^{wtr}\big(\text{Sum}(h_f)\big), \qquad
\hat{r}^{ltr} = \text{Tower}^{ltr}\big(\text{Sum}(h_f)\big)
$$

where

$$
\text{Tower}(\cdot) = \text{Sigmoid}\big(\text{MLP}(\cdot)\big)
$$

**Training objective** — binary cross-entropy against ground-truth labels $y^{swt}, y^{vtr}, \ldots$ for each target:

$$
\mathcal{L}_{\text{RM}} = -\sum_{\text{xtr} \,\in\, \{swt,\, vtr,\, wtr,\, ltr\}} \Big[ y^{xtr} \log(\hat{r}^{xtr}) + (1 - y^{xtr}) \log(1 - \hat{r}^{xtr}) \Big]
$$

#### 3.3.2 Iterative Preference Alignment Procedure (Algorithm 2)

1. Given the current model $M_t$ and pretrained reward model $R(u, \mathcal{S})$, generate **$N = 128$ different session responses** per user via beam search:

$$
\mathcal{S}_u^n \sim M_t(\mathcal{H}_u), \qquad \text{for all } u \in \mathcal{U},\; n \in [N]
$$

2. Score each response with the reward model:

$$
r_u^n = R(u, \mathcal{S}_u^n)
$$

3. Build a preference pair by choosing the **winner** (highest reward) and **loser** (lowest reward) — these are **self-hard negatives** (both come from the model's *own* beam-search distribution, not random sampling):

$$
\mathcal{S}_u^w \leftarrow \mathcal{S}_u^{\arg\max_n r_u^n}, \qquad
\mathcal{S}_u^l \leftarrow \mathcal{S}_u^{\arg\min_n r_u^n}
$$

4. Train $M_{t+1}$ (initialized from $M_t$) using the **DPO loss**:

$$
\mathcal{L}_{\text{DPO}} = \mathcal{L}_{\text{DPO}}\big(\mathcal{S}_u^w, \mathcal{S}_u^l \mid \mathcal{H}_u\big)
= -\log \sigma\!\left( \beta \log \frac{M_{t+1}(\mathcal{S}_u^w \mid \mathcal{H}_u)}{M_t(\mathcal{S}_u^w \mid \mathcal{H}_u)} - \beta \log \frac{M_{t+1}(\mathcal{S}_u^l \mid \mathcal{H}_u)}{M_t(\mathcal{S}_u^l \mid \mathcal{H}_u)} \right)
$$

5. Combined training objective when a sample is chosen for DPO:

$$
\mathcal{L} = \mathcal{L}_{\text{NTP}} + \lambda \, \mathcal{L}_{\text{DPO}}
$$

otherwise, for the remaining samples, just $\mathcal{L} = \mathcal{L}_{\text{NTP}}$.

6. **Only $r_{\text{DPO}} = 1\%$ of training samples** use the DPO branch per step, to control the computational cost of running beam search for preference-pair generation.
7. This is done **iteratively**: $M_{t+1}$ becomes the new reference/generation model for the next round, allowing continuous **self-improvement**.

**Key distinction from standard NLP DPO variants**: OneRec's negatives are **self-generated and reward-model-scored**, not human-annotated or randomly sampled.

---

## 4. System Deployment (Kuaishou Production)

Three core components:
1. **Distributed training system** — trains OneRec-1B; uses XLA + bfloat16 mixed precision.
2. **Online serving system** — 1B-parameter online inference model; uses **KV-cache decoding + float16 quantization** to reduce GPU memory, and **beam search with beam size 128** balancing quality vs. latency.
3. **DPO Sample Server** — generates beam-search responses and reward scores in production to continuously feed the IPA loop; model parameters are synced between training, serving, and the DPO server.

**Efficiency note**: thanks to the MoE architecture, only **~13% of parameters are activated during inference**.

---

## 5. Experimental Setup

- **Implementation**: Adam optimizer, learning rate $= 2\times10^{-4}$; NVIDIA A800 GPUs.
- $r_{\text{DPO}} = 1\%$; $N = 128$ beam-search responses per user for preference-pair construction.
- Semantic ID: $K = 8192$ clusters per codebook layer, $L = 3$ codebook layers.
- MoE: $N_{\text{MoE}} = 24$ total experts, $K_{\text{MoE}} = 2$ activated per forward pass.
- Session modeling: $m = 5$ target session items, $n = 256$ historical behavior items as context.
- **Baselines**: SASRec, BERT4Rec, FDSA (pointwise discriminative); TIGER-0.1B/1B (pointwise generative); and DPO variants — DPO, IPO, cDPO, rDPO, CPO, simPO, S-DPO.
- **Evaluation metrics**: $\text{swt}$ (session watch time), $\text{vtr}$ (view probability), $\text{wtr}$ (follow probability), $\text{ltr}$ (like probability) — mean and max across sampled test cases. $\text{swt}$/$\text{vtr}$ = watching-time metrics; $\text{wtr}$/$\text{ltr}$ = interaction metrics.

---

## 6. Results

### 6.1 Offline Performance (Table 1)

| Model | swt mean | swt max | vtr mean | vtr max | wtr mean | wtr max | ltr mean | ltr max |
|---|---|---|---|---|---|---|---|---|
| SASRec | 0.0375 | 0.0803 | 0.4313 | 0.5801 | 0.00294 | 0.00978 | 0.0314 | 0.0604 |
| BERT4Rec | 0.0336 | 0.0706 | 0.4192 | 0.5633 | 0.00281 | 0.00932 | 0.0316 | 0.0606 |
| FDSA | 0.0325 | 0.0683 | 0.4145 | 0.5588 | 0.00271 | 0.00921 | 0.0313 | 0.0604 |
| TIGER-0.1B | 0.0879 | 0.1286 | 0.5826 | 0.6625 | 0.00277 | 0.00671 | 0.0316 | 0.0541 |
| TIGER-1B | 0.0873 | 0.1368 | 0.5827 | 0.6776 | 0.00292 | 0.00758 | 0.0323 | 0.0579 |
| OneRec-0.1B | 0.0973 | 0.1501 | 0.6001 | 0.6981 | 0.00326 | 0.00870 | 0.0349 | 0.0642 |
| **OneRec-1B** | 0.0991 | 0.1529 | 0.6039 | 0.7013 | 0.00349 | 0.00919 | 0.0360 | 0.0660 |
| OneRec-1B+DPO | 0.1014 | 0.1595 | 0.6127 | 0.7116 | 0.00339 | 0.00896 | 0.0351 | 0.0644 |
| OneRec-1B+IPO | 0.0979 | 0.1528 | 0.6000 | 0.7012 | 0.00335 | 0.00905 | 0.0350 | 0.0654 |
| OneRec-1B+cDPO | 0.0993 | 0.1547 | 0.6030 | 0.7030 | 0.00339 | 0.00901 | 0.0355 | 0.0652 |
| OneRec-1B+rDPO | 0.1005 | 0.1555 | 0.6071 | 0.7059 | 0.00339 | 0.00899 | 0.0357 | 0.0657 |
| OneRec-1B+CPO | 0.0993 | 0.1538 | 0.6045 | 0.7029 | 0.00343 | 0.00911 | 0.0357 | 0.0659 |
| OneRec-1B+simPO | 0.0995 | 0.1536 | 0.6047 | 0.7022 | 0.00349 | 0.00918 | 0.0360 | 0.0659 |
| OneRec-1B+S-DPO | 0.1021 | 0.1575 | 0.6096 | 0.7070 | 0.00345 | 0.00909 | 0.0361 | 0.0659 |
| **OneRec-1B+IPA** | **0.1025** | **0.1933** | **0.6141** | **0.7646** | **0.00354** | **0.00992** | **0.0397** | **0.1203** |

**Three key observations:**
1. **Session-wise generation (OneRec) beats pointwise methods** (dot-product-based AND generative like TIGER) — OneRec-1B achieves **+1.78% higher max swt** and **+3.36% higher max ltr** vs. TIGER-1B.
2. **A small ratio of DPO training yields substantial gains** — with only **1% DPO ratio**, OneRec-1B+IPA beats base OneRec-1B by **+4.04% max swt** and **+5.43% max ltr**.
3. **IPA beats all other DPO variants** — some standard DPO variants (IPO, cDPO) *underperform even the non-aligned OneRec-1B baseline*, showing iterative mining of self-generated outputs is more effective than generic NLP-derived preference-optimization objectives.

### 6.2 Ablation: DPO Sample Ratio

Varying $r_{\text{DPO}}$ from 1% to 5%:
- Marginal gains beyond the 1% baseline are **insignificant** relative to the added compute.
- **Linear relationship** between sample ratio and GPU resource use: 5% ratio requires **5× more GPU resources** than 1%.
- Chosen setting (**1%**) achieves ~**95% of maximum observed performance** while using only **~20%** of the compute needed for higher ratios.

### 6.3 Ablation: Model Scaling

Scaling from 0.05B → 1B parameters shows **consistent, monotonic accuracy gains**:
- OneRec-0.05B → OneRec-0.1B: **+14.45%** max accuracy gain.
- Further scaling to 0.2B, 0.5B, 1B: **+5.09%, +5.70%, +5.69%** additional gains respectively.
- Confirms LLM-style **scaling laws hold** for this generative recommendation architecture.

### 6.4 Prediction Dynamics Analysis

- **OneRec+IPA shows a marked confidence shift** toward preferred generation patterns compared to the base model.
- **Entropy decreases sharply across layers**: Layer 1 entropy $\approx 6.00$, Layer 2 average entropy $\approx 3.71$, Layer 3 entropy $\approx 0.048$.
- The **first semantic-ID token carries the most uncertainty** (broadest item-cluster decision), while later tokens are increasingly constrained by accumulated context — a hierarchical uncertainty-reduction pattern.

### 6.5 Online A/B Test (Table 2)

Conducted on Kuaishou's main-page video recommendation scenario, 1% of main traffic, comparing OneRec vs. the existing production multi-stage cascade system.

| Model | Total Watch Time | Average View Duration |
|---|---|---|
| OneRec-0.1B | +0.57% | +4.26% |
| OneRec-1B | +1.21% | +5.01% |
| **OneRec-1B+IPA** | **+1.68%** | **+6.56%** |

At Kuaishou's scale (hundreds of millions of DAUs), these gains represent **substantial revenue increments** for the platform — one of the first industrial deployments of a single-stage generative model fully surpassing a multi-stage cascade system in production.

---

## 7. Key Takeaways

1. **A single, unified generative model can outperform a well-engineered multi-stage cascade in production** — one of the first demonstrated instances of this at massive scale.
2. **Session-wise (listwise) generation beats point-wise generation** for coherence and diversity — the model learns session structure directly from high-engagement data.
3. **Balanced K-means residual quantization directly fixes RQ-VAE's "hourglass phenomenon"** — forcing exactly equal cluster sizes at every quantization level.
4. **Sparse MoE is what makes scaling to 1B+ parameters production-feasible** — only ~13% of parameters activate per inference call.
5. **Preference alignment (DPO) can be adapted to recommendation despite the "one-shot" feedback problem** — via a reward model + self-hard negatives from the model's own beam-search distribution.
6. **A tiny DPO sample ratio (1%) captures most of the benefit** — a valuable cost-control finding for production systems.
7. **The proposed IPA variant beats generic NLP-derived DPO variants** (IPO, cDPO, rDPO, CPO, simPO, S-DPO) — some of these even *underperform* the non-aligned baseline.
8. **Scaling laws hold**: consistent gains from 0.05B → 1B parameters, mirroring LLM scaling behavior.
9. **Known limitation (acknowledged by authors)**: watch-time metrics improve strongly, but **interaction indicators like likes show more limited gains** — multi-objective modeling is flagged as future work.

---

## 8. Relation to Prior Work

| System / Concept | Approach | How OneRec Differs |
|---|---|---|
| **TIGER** | RQ-VAE hierarchical semantic IDs, point-wise generative retrieval, retrieval-stage selector only | OneRec generates whole **sessions** (listwise) and is a **complete single-stage replacement** for retrieval + ranking |
| **DSI** | First structured semantic IDs for generative document retrieval | OneRec adapts this with balanced quantization and session-level generation |
| **GENRE** | Autoregressive entity name generation | Conceptual precursor to treating retrieval as sequence generation |
| **LC-Rec / Recforest / EAGER** | Various semantic indexing/tokenization approaches | OneRec's balanced K-means specifically targets the hourglass/imbalance problem |
| **RLHF** | Reward-model-guided RL for LLM alignment with human feedback | OneRec uses a reward model but for a feedback regime with no paired human preference data |
| **DPO** (Rafailov et al.) | Closed-form preference optimization from human-labeled pairs | OneRec's IPA generates its own chosen/rejected pairs via beam search + reward-model scoring |
| **IPO, cDPO, rDPO, CPO, simPO, S-DPO** | Various DPO variants | All tested as baselines; OneRec's IPA **outperforms all of them** |
| **QARM** | Multi-modal embedding alignment at Kuaishou | Provides the multi-modal item embeddings OneRec's quantization operates on |

**Core novelty**: OneRec is the first to combine (a) session-wise/listwise generation, (b) MoE-scaled capacity, and (c) a recommendation-adapted iterative preference-alignment loop into a **single model that fully replaces the cascade**.

---

## 9. Relevance for AdTech / Recommendation Work

- **The "cascade → single generative model" thesis** is directly relevant to any ads/recommendation pipeline still relying on retrieve→pre-rank→rank stages.
- **Balanced K-means quantization** is broadly reusable for any generative retrieval system using semantic IDs, especially with skewed item/content distributions (common in ads inventory).
- **The "self-hard-negative + reward-model" preference alignment recipe** is a general pattern for adapting DPO-style techniques to domains lacking natural paired human feedback — directly applicable to ad ranking/creative selection.
- **The 1% DPO sample ratio finding** is a useful cost-control data point for teams worried about beam-search-based reward-scoring compute costs.
- **The MoE-for-capacity-without-proportional-cost pattern** generalizes directly to ads ranking models with similar latency/capacity trade-offs.
- Complements UniSGR, TSGR, "Tokens are All You Need," and "Understanding Semantic IDs" — OneRec is the strongest evidence yet that a **fully unified single-stage generative recommender** is production-viable at massive scale.

---

## References (Key)

- TIGER — Rajput et al., NeurIPS 2023
- DSI — Tay et al., NeurIPS 2022
- GENRE — De Cao et al. 2020
- DPO — Rafailov et al., NeurIPS 2024
- IPO — Azar et al. 2024; cDPO — Mitchell 2023; rDPO — Chowdhury et al., ICML 2024; CPO — Xu et al. 2024; simPO — Meng et al., NeurIPS 2024; S-DPO — Chen et al., NeurIPS 2024
- QARM — Luo et al. 2024
- Hourglass phenomenon — Kuai et al., EMNLP 2024 (Industry Track)
- SASRec — Kang & McAuley, ICDM 2018; BERT4Rec — Sun et al., CIKM 2019; FDSA — Zhang et al., IJCAI 2019
- arXiv: https://arxiv.org/abs/2502.18965