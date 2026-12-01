---
title: "OneSearch-V2: The Latent Reasoning Enhanced Self-distillation Generative Search Framework"
authors: Ben Chen, Siyuan Wang, Yufei Ma, Zihan Liang, Xuxin Zhang, Yue Lv, Ying Yang, Huangyu Dai, Lingtao Mao, Tong Zhao, Zhipeng Qian, Xinyu Sun, Zhixin Zhai, Yang Zhao, Bochao Liu, Jingshan Lv, Xiao Liang, Hui Kong, Jing Chen, Han Li, Chenyi Lei, Wenwu Ou, Kun Gai
affiliation: Kuaishou Technology, Beijing, China
venue: arXiv:2603.24422v2 [cs.IR], 14 May 2026
tags:
  - e-commerce-search
  - generative-retrieval
  - latent-reasoning
  - self-distillation
  - grpo
  - preference-alignment
  - kuaishou
  - paper-summary
---

# OneSearch-V2: The Latent Reasoning Enhanced Self-distillation Generative Search Framework

## TL;DR

OneSearch-V2 upgrades Kuaishou's production generative search system (OneSearch/V1) to fix three specific weaknesses: shallow understanding of complex/ambiguous queries, over-reliance on historical log-fitting rather than true latent user intent, and a fragile, sampling-biased reward model prone to reward hacking. It introduces three innovations: (1) **thought-augmented query understanding** — LLM-generated keyword-based Chain-of-Thought (CoT) used as training signal; (2) **reasoning-internalized self-distillation** — a same-weights teacher/student distillation scheme that bakes CoT-derived reasoning into the model's parameters *without* adding inference cost or extra parameters; and (3) **behavior feedback preference alignment** — replacing the separately trained reward model with direct composite rewards from real user interactions, optimized via a novel **Token-Position Marginal Advantage (TPMA)** variant of GRPO that respects the hierarchical, coarse-to-fine structure of Semantic IDs. Deployed on Kuaishou mall search: **+3.98% item CTR, +2.90% PV CVR, +2.07% buyer volume, +2.11% order volume, +3.45% GMV**, plus manual-evaluation gains of **+1.37% page good rate** and **+1.65% query-item relevance** — all with **zero additional inference cost or serving latency**.

---

## 1. Problem Being Solved

OneSearch-V1 (the predecessor, already summarized separately) successfully unified e-commerce search's recall/pre-ranking/ranking into one generative model. But as user preferences diversified and queries grew more complex, three limitations emerged:

### 1.1 Insufficient Understanding of Complex Queries
Typical queries are 2–3 short keywords, often underspecified (e.g., "indoor fitness equipment" could mean treadmills or dumbbells, but not mountain bikes). Long-tail queries can be **negation-type** ("relieve fatigue, no supplements") or **question-type** ("what swimming essentials?") — these need real semantic reasoning, but OneSearch-V1 does a single forward pass under strict latency constraints, with only coarse category-level supervision (SFT Stage 1) — insufficient for deep comprehension.

### 1.2 Insufficient Personalized Intent Reasoning
Beyond the query itself, true intent requires reasoning over user-specific context. Example: a user allergic to certain flowers searching "seasonal fresh flowers" — the ideal system should reason about the current season, which varieties are blooming, and proactively **avoid allergenic species**, even if those items historically convert well for that query. LLMs can do this via explicit CoT, but the extra token generation is **too slow for real-time serving**.

### 1.3 Fragile Reward System with Distributional Bias
OneSearch-V1's periodically-updated, separately-trained reward model can't adapt quickly to new queries/intents, and — because it's trained on a narrow subset of historical logs — is prone to **sampling bias and reward hacking**. This reinforces long-tail distributional bias (the same "information bubble" problem that plagues traditional cascaded systems).

**Diagnostic evidence**: OneSearch-V1's CTR gains show an **inverted-U pattern across query frequency** — strong gains for torso queries, weaker for both head queries (too many co-occurrence candidates → "which to retrieve" dilemma) and tail queries (too little behavioral signal, too much lexical diversity → "what can be retrieved" dilemma). On Kuaishou Mall, these complex/ambiguous queries are ~1/3 of page views but only ~8% of conversions — a highly disproportionate underperformance.

---

## 2. Proposed Solution: OneSearch-V2

Three components addressing the three problems above, one-to-one:
1. **§3.2 Thought-Augmented Query Understanding** — keyword-based CoT generation to enrich training data and (optionally) inputs.
2. **§3.3 Reasoning-Internalized Self-Distillation** — converts the CoT-augmented "teacher" behavior into the base model's weights via same-model, information-asymmetric distillation — so inference never needs the CoT at all.
3. **§3.4 Behavior Feedback Preference Alignment** — replaces the separate reward model with direct composite user-behavior rewards, optimized via **TPMA-GRPO**, a position-aware variant of GRPO tailored to the hierarchical SID structure.

Additionally, §3.1 revisits the **tokenization design question**: is multimodal or unimodal SID tokenization better for e-commerce search?

---

## 3. Methodology

### 3.1 Multimodal vs. Unimodal SID Tokenization

Search must align **unimodal queries** with **multimodal item content** (text + multiple images + video) within one shared tokenization. The paper tests several configurations empirically:

| Type | Model | Size | CUR | ICR | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|
| Unimodal | bge-base | 109M | 4.54% | 96.88% | 0.2445 | 0.1013 |
| Unimodal | qwen3 | 0.6B | 5.11% | 97.56% | 0.2468 | 0.1025 |
| Multimodal | uniecs | 200M | 4.54% | 94.62% | 0.2368 | 0.1007 |
| Multimodal | bge-vl | 149M | 4.23% | 94.46% | 0.2364 | 0.1009 |
| Multimodal | qwen3-vl | 2B | 4.86% | 95.27% | 0.2389 | 0.1012 |
| Multimodal | CLIP | 188M | 4.03% | 94.16% | 0.2358 | 0.1003 |
| **KHQE (unimodal, keyword-enhanced)** | bge+kw. | **109M** | **5.11%** | **99.50%** | **0.2542** | **0.1085** |

**Finding**: unimodal approaches clearly beat multimodal ones at comparable scale — even the small bge-base beats the much larger Qwen3-VL (2B). This is due to **cross-modal representational discrepancies** (e.g., a dress shown in multiple colors across images = mutually exclusive attributes) and **redundant attributes** (e.g., button count/position on a T-shirt) that dilute what actually matters. **KHQE (OneSearch-V1's keyword-enhanced hierarchical quantization, from the V1 paper) achieves the best result overall**, while also being the smallest and fastest — validating V1's original design choice and confirming that mitigating cross-modal disparity + surfacing salient information are the two critical factors for e-commerce SID design.

### 3.2 Thought-Augmented Query Understanding

The paper proposes **keyword-based CoT** — a compact, information-dense alternative to full free-form CoT (which is too slow to generate and too heterogeneous to align with discrete SID output).

**Three-step reasoning pipeline** (Figure 3):

1. **Query Analysis** — four sub-components:
   - *Intent understanding*: primary retrieval target (merchandise / shop / live-stream anchor).
   - *Category identification*: coarse-to-fine hierarchical category matching.
   - *Attribute recognition*: extract attribute type + value explicitly stated in the query.
   - *Topic recommendation*: speculative candidate topics satisfying the need.

2. **Keyword Extraction** — for merchandise-intent queries, extract keywords from the full analysis (constrained by intent/category/attribute consistency), then refine via synonym merging + redundant-word removal, and rank by item popularity. Non-merchandise queries (handled by dedicated matching engines) terminate the pipeline here.

3. **Preference Calibration** — using the user's profile and historical behavior (past queries, interacted items), the LLM filters/augments the keyword set to align with individual interests. During training, items interacted with in the current session are injected as signals, ensuring ground-truth-relevant keywords are preserved or explicitly added.

**Training corpus construction**: the resulting $\langle \text{query}, \text{keywords} \rangle$ and $\langle \text{query}, \text{user}, \text{keywords} \rangle$ tuples become four CoT tasks incorporated into **SFT Stage 1** (Semantic Alignment) of the OneSearch-V1 pipeline.

**Deployment note**: keyword-based CoT generation runs **asynchronously per distinct query**, cached and reused, feeding streaming training and near-line inference — this means the (potentially expensive) LLM call happens off the critical serving path and doesn't add online latency.

### 3.3 Reasoning-Internalized Self-Distillation

**The core problem**: naively training the model to *first generate* reasoning keywords, *then* SIDs fails — the representational heterogeneity between discrete SIDs and free text severely degrades a small model's performance (see ablation: "+ direct CoT" collapses HR@10 from ~0.20 to ~0.09). Using keywords purely as **input-side augmentation** ("+ RAG") does help — but at inference time this requires an extra LLM call per query, which is too slow for production.

**Solution — Self-Distillation with shared weights.** Teacher and student are literally **the same parameters** $\theta$ — asymmetry comes purely from *what input each sees*, not from different weights or extra modules.

**Formulation**: for a training sample, the teacher sees the fully keyword-augmented prompt:

$$
x^{(T)} = (\text{uid},\, q,\, \text{SID}_q,\, \text{Seq}_q,\, \text{Seq}_{short},\, \text{Seq}_{long}^{\text{emb}},\, \text{kw})
$$

and the student sees the same prompt **minus the keywords**:

$$
x^{(S)} = (\text{uid},\, q,\, \text{SID}_q,\, \text{Seq}_q,\, \text{Seq}_{short},\, \text{Seq}_{long}^{\text{emb}})
$$

Both produce logits over the same target label sequence $y = (y_1, \ldots, y_L)$ using the **same model** $M_\theta$:

$$
z^{(T)} = M_\theta(y \mid x^{(T)}), \qquad z^{(S)} = M_\theta(y \mid x^{(S)})
$$

The distillation loss pulls the student's distribution toward the teacher's, computed only over valid (non-padding) token positions $\mathcal{V} = \{t : y_t \neq -100\}$:

$$
\mathcal{L}_{\text{KL}} = \frac{1}{|\mathcal{V}|} \sum_{t \in \mathcal{V}} \text{KL}\Big( \text{softmax}(z_t^{(T)}/\tau) \,\Big\|\, \text{softmax}(z_t^{(S)}/\tau) \Big) \cdot \tau^2
$$

where $\tau$ is the distillation temperature. The teacher's logits are **detached** (via `torch.no_grad()`), so gradients flow only through the student's forward path — this is exactly why teacher and student can share weights: they're literally the same forward pass computed twice with different inputs, and only one direction gets gradient updates.

**Base training objective:**

$$
\mathcal{L}_{\text{base}} = \mathcal{L}_{\text{CE}}(z^{(S)}, y) + \alpha_{\text{KL}} \cdot \mathcal{L}_{\text{KL}}
$$

**Mitigating representation instability.** Because the student must be equally confident from *strictly less* information, its loss surface becomes sharp/fragile near keyword-absent inputs. Two complementary fixes:

**(a) Prediction consistency via R-Drop**: run the student forward **twice** with independent dropout masks, producing $z_1^{(S)}, z_2^{(S)}$, and penalize their divergence:

$$
\mathcal{L}_{\text{R-Drop}} = \frac{1}{2}\Big[ \text{KL}(P_1 \| P_2) + \text{KL}(P_2 \| P_1) \Big], \qquad P_k = \text{softmax}(z_k^{(S)})
$$

**(b) Input robustness via adversarial perturbation (FGM)**: after the first backward pass, perturb the shared embedding layer along its gradient direction:

$$
r_{\text{adv}} = \epsilon \cdot \frac{\nabla_e \mathcal{L}_{\text{base}}}{\lVert \nabla_e \mathcal{L}_{\text{base}} \rVert_2}
$$

A second forward-backward pass on the perturbed embeddings $e + r_{\text{adv}}$ produces $\mathcal{L}_{\text{adv}}$; its gradients accumulate before restoring $e$. This smooths the loss landscape so neighboring embeddings corresponding to semantically distinct queries don't produce sharp decision-boundary artifacts.

**Total student objective:**

$$
\mathcal{L}_{\text{SDFT}} = \mathcal{L}_{\text{CE}} + \alpha_{\text{KL}} \cdot \mathcal{L}_{\text{KL}} + \alpha_R \cdot \mathcal{L}_{\text{R-Drop}} + \mathcal{L}_{\text{adv}}
$$

**Focal loss** additionally replaces standard cross-entropy to counter long-tail class imbalance in the SID vocabulary.

**Why this matters**: unlike prior latent-reasoning methods (Coconut, CODI, Latent-R³) that add trainable tokens, projection layers, or continuous "thought vector" embeddings — all of which complicate deployment — this approach requires **zero architectural changes, zero extra parameters, and zero extra inference tokens**. The reasoning capability is fully absorbed into the existing weights.

### 3.4 Behavior Feedback Preference Alignment

**Replaces OneSearch-V1's separately trained reward model** with direct real-user-feedback rewards, addressing sampling bias/reward hacking risk. Search's feedback landscape differs from video recommendation (where OneRec/OneRec-V2 operate): multiple items shown simultaneously, interactions follow a strict hierarchy (click → cart → purchase), and there's a much stronger relevance constraint between query intent and the exposed item.

#### 3.4.1 Composite Reward Design

For each rollout $o_i$ (a generated $L$-token SID sequence), a scalar reward $R_i$ aggregates three signals:

- **Relevance Reward** ($R_{\text{Rel}}$): categorize into 4 tiers — 3-Excellent, 2-Related, 1-Mismatch, 0-Irrelevant.
- **Posterior Conversion Reward** ($R_{\text{CTR}}$): the calibrated posterior CTR from OneSearch-V1's adaptive-weighted reward signal, clipped to $(0,1)$ to prevent high-CTR-but-low-relevance items from dominating.
- **Click and Order Score** ($R_{\text{C\&O}}$):

$$
R_{\text{C\&O}}(o_i) =
\begin{cases}
V_o, & \text{if } o_i \in \mathcal{S}_{\text{order}} \\
V_c, & \text{if } o_i \in \mathcal{S}_{\text{click}} - \mathcal{S}_{\text{order}} \\
0, & \text{otherwise}
\end{cases}
$$

where $\mathcal{S}_{\text{order}}$ and $\mathcal{S}_{\text{click}}$ are the SIDs of purchased/clicked items, and $V_o > V_c$ (purchase signals stronger preference than click).

**Final composite item-level reward:**

$$
R_{\text{item}}(o_i) = R_{\text{C\&O}}(o_i) + R_{\text{CTR}}(o_i) + R_{\text{Rel}}(o_i)
$$

The additive design avoids reward sparsity and balances relevance against conversion.

#### 3.4.2 Standard GRPO Baseline (and its limitation)

**Group Relative Policy Optimization (GRPO)** eliminates the need for a critic network via within-group advantage normalization. For prompt $x_u$, policy $\pi_\theta$ generates $G$ rollouts $\{o_i\}_{i=1}^{G}$; the sequence-level advantage:

$$
\hat{A}_i = \frac{R_i - \text{mean}_{j \in [G]}(R_j)}{\text{std}_{j \in [G]}(R_j) + \delta}
$$

GRPO loss (with PPO-style clipping):

$$
\mathcal{L}_{\text{GRPO}} = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\Big( r_{i,t} \hat{A}_i,\; \text{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon)\, \hat{A}_i \Big)
$$

where $r_{i,t} = \pi_\theta(o_{i,t} \mid x_u, o_{i,<t}) / \pi_{\theta_{\text{old}}}(o_{i,t} \mid x_u, o_{i,<t})$.

**The problem**: every token position in $o_i$ gets the **same** advantage $\hat{A}_i$. But SID generation has a **strict hierarchical causal structure** — early tokens = coarse category, later tokens = fine attributes. A correct-prefix-then-wrong-suffix is qualitatively different from an entirely-wrong sequence, but uniform advantage assignment conflates these — weakening the learning signal specifically for fine-grained (later) tokens.

#### 3.4.3 Token-Position Marginal Advantage (TPMA-GRPO)

**Prefix Reward** — for rollout $o_i$ generating $L$ SID tokens, define the reward at position $l$ as the best cumulative match against any ground-truth target:

$$
R_{i,l} = \max_{t \in \mathcal{T}} \sum_{k=1}^{l} \big[ o_i^k = t^k \big] \cdot \Delta R_{i,l}, \qquad l = 1, \ldots, L
$$

where $\mathcal{T} = \mathcal{S}_{\text{click}} \cup \mathcal{S}_{\text{order}}$, and the **marginal contribution weight** at each position gives more importance to earlier (shared/hierarchical) positions:

$$
\Delta R_{i,l} = [l < 3] \cdot 2 + [3 \le l < L] \cdot 1, \qquad R_{i,0} \triangleq 0
$$

(The factor of 2 for positions $l<3$ reflects that these correspond to shared hierarchical/category encoding — which should matter more for query-content alignment — versus the later, unique-feature quantization positions.)

**Position-level advantage** — normalizes marginal contributions independently *per position* across the group of $G$ rollouts:

$$
\hat{A}_{i,l} = \frac{\Delta R_{i,l} - \text{mean}_{j \in [G]}(\Delta R_{j,l})}{\text{std}_{j \in [G]}(\Delta R_{j,l}) + \delta}
$$

This means each token is judged **only against the same position** across other rollouts, giving precise credit assignment along the coarse-to-fine hierarchy.

**Prefix Gate** — modulates gradient magnitude by how correct the *prefix so far* was:

$$
g_{i,l} = [l = 1] \cdot 1 + [l \ge 2] \cdot \frac{R_{i,l-1}}{l-1}, \qquad g_{i,l} \in [0, 1]
$$

If the prefix is perfectly matched, the gate is fully open ($g=1$); if the prefix is entirely wrong, the gate closes ($g=0$), suppressing gradients for downstream tokens — since optimizing a suffix within an already-wrong branch is counterproductive. This naturally creates a **hierarchical curriculum**: the model must first nail coarse-level tokens before fine-grained ones matter.

**Combined Advantage** — incorporates the richer conversion signal from the item-level reward:

$$
\hat{A}_i^{\text{item}} = \frac{R_{\text{item}}(o_i) - \text{mean}_{j \in [G]}(R_{\text{item}}(o_j))}{\text{std}_{j \in [G]}(R_{\text{item}}(o_j)) + \delta}
$$

$$
\hat{A}_{i,l}^{\text{final}} = \hat{A}_{i,l} + w_{\text{item}} \cdot \hat{A}_i^{\text{item}}
$$

**TPMA-GRPO Loss:**

$$
\mathcal{L}_{\text{TPMA}} = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{L} \sum_{l=1}^{L} g_{i,l} \cdot r_{i,l} \cdot \hat{A}_{i,l}^{\text{final}}
$$

where $r_{i,l} = \pi_\theta(o_{i,l} \mid x_u, o_{i,<l}) / \pi_{\theta_{\text{old}}}(o_{i,l} \mid x_u, o_{i,<l})$ is the token-level importance ratio.

**Notably, the clipping operation from standard GRPO is deliberately omitted** — the prefix gate itself provides a natural regularization: as $g_{i,l} \to 0$, the effective gradient for that position vanishes regardless of ratio magnitude, preventing gradient explosion without needing explicit clipping. This is philosophically similar to OneRec-V2's GBPO (Gradient-Bounded Policy Optimization) but achieves stability via structural gating rather than explicit truncation. Additional SFT is retained alongside RL to keep the model stable.

---

## 4. Experimental Setup

- **Data**: highly reliable user interaction pairs from Kuaishou's mall search platform over the past 3 months (training) and the last day's logs (test).
- **Baselines**: since V1 is fully deployed, all offline models are trained from the same raw pretrained checkpoint for fair comparison. Online A/B uses the latest deployed OneSearch-V1 as baseline.
- **Backbones tested**: encoder-decoder **BART-B**, decoder-only **GPT-2** and **Qwen3-0.6B** — to confirm cross-architecture generalization.
- **Keyword-CoT generation**: **Qwen3-32B**.
- Beam search size = 512; batch sizes: SFT = 512, DPO = 2048, GRPO = 256.
- Self-distillation: $\tau = 1.0$, $\alpha_{\text{KL}} = 0.1$, $\alpha_R = 0.5$ (R-Drop coefficient), FGM perturbation $\epsilon = 0.6$.
- Focal loss: $\alpha = 2$, $\gamma = 3$.
- TPMA-GRPO: $V_o = 3$, $V_c = 4$ (reward values for order/click).
- Multi-stage SFT trained sequentially; RL stage is **streaming**; keyword-based CoT generation with user interaction data updates as close to real-time as possible.

---

## 5. Results

### 5.1 Overall Offline Performance (Table 5)

| Method | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---|---|---|---|
| OneSearch (V1) | 0.2046 | 0.0985 | 0.2231 | 0.0728 |
| + CoT tasks | 0.2094 | 0.1008 | 0.2266 | 0.0731 |
| + self-distill | 0.2163 | 0.1017 | 0.2398 | 0.0757 |
| + rdrop | 0.2168 | 0.1045 | 0.2398 | 0.0760 |
| + FGM | 0.2180 | 0.1047 | 0.2422 | 0.0766 |
| + focal loss | 0.2214 | 0.1048 | 0.2471 | 0.0788 |
| + PARS (V1's adaptive reward, baseline for RL comparison) | 0.2221 | 0.1067 | 0.2538 | 0.0809 |
| + GRPO | 0.2248 | 0.1106 | 0.2481 | 0.0798 |
| + TPMA | 0.2265 | 0.1136 | 0.2498 | 0.0815 |
| **OneSearch-V2 (full)** | **0.2314** | **0.1151** | **0.2568** | **0.0833** |

**Key findings**:
- The **keyword-based CoT mechanism** effectively addresses semantic ambiguity in queries.
- **Self-distillation** further boosts reasoning capability by converting explicit CoT into inherent parameters.
- **R-Drop + FGM** build more consistent/robust predictions; **focal loss** fixes item-class imbalance.
- Combined: **22.14% vs. 20.46% order recall** and **10.48% vs. 9.85% MRR** — average **+2.04% HR@10, +0.62% MRR@10** vs. baseline.
- **TPMA-based RL** (replacing the separate reward model) beats even the original PARS reward-model baseline — direct behavior feedback + hierarchical credit assignment outperforms a separately trained reward model.
- Production deployment uses **listwise DPO first** (to learn fundamental preference from real logs) **then TPMA** (to balance multiple reward objectives and improve generalization) — DPO and GRPO are treated as complementary, not competing, techniques.

### 5.2 Valid SID Rate (Figure 4)

Nearly every optimization step improves the proportion of valid, successfully-converted SIDs among generated candidates. Final OneSearch-V2 achieves **98.90% (click)** and **99.15% (order)** valid SID rate — maintaining semantic coherence while generating diverse candidates.

### 5.3 Ablation: CoT Task Augmentation on Head/Tail Queries (Table 4)

| Model | Head HR@10 | Head MRR@10 | Tail HR@10 | Tail MRR@10 |
|---|---|---|---|---|
| baseline | 0.2362 | 0.0817 | 0.1952 | 0.0733 |
| + CoT tasks | 0.2419 | 0.0829 | 0.1963 | 0.0734 |
| + direct CoT | 0.1116 | 0.0180 | 0.0809 | 0.0120 |
| + RAG | 0.2438 | 0.0845 | 0.1973 | 0.0779 |

- **CoT-as-training-signal consistently helps both head and tail queries.**
- **"+ direct CoT" (generate explicit CoT text before SIDs) catastrophically degrades performance** — confirms the representational-heterogeneity problem between free text and discrete SIDs.
- **"+ RAG" (keywords injected as input augmentation) genuinely helps**, but at the cost of an extra inference-time LLM call — motivating the self-distillation approach that captures this benefit without the latency cost.

### 5.4 Ablation: Reasoning-Internalized Self-Distillation Components (Table 6)

| Method | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---|---|---|---|
| Baseline | 0.2046 | 0.0985 | 0.2231 | 0.0728 |
| + R-Drop (alone) | 0.2124 | 0.1020 | 0.2292 | 0.0733 |
| + FGM (alone) | 0.2109 | 0.1011 | 0.2279 | 0.0732 |
| + Focal Loss (alone) | 0.2074 | 0.1010 | 0.2237 | 0.0723 |
| Self-Distill (alone) | **0.2163** | **0.1017** | **0.2398** | **0.0757** |
| Self-Distill + R-Drop | 0.2168 | 0.1045 | 0.2398 | 0.0760 |
| Self-Distill + FGM | 0.2168 | 0.1050 | 0.2380 | 0.0757 |
| Self-Distill + Focal Loss | 0.2161 | 0.1042 | 0.2385 | 0.0753 |

- **Self-distillation alone is the single largest contributor** (+1.17% order HR@10, +1.67% click HR@10 over baseline) — confirming internalizing keyword-guided reasoning is the primary performance driver.
- On top of self-distillation, R-Drop/FGM/focal-loss individually give modest gains, but **combining all three (full OneSearch-V2) exceeds the sum of individual contributions** — suggesting the representation instability from teacher-student information asymmetry manifests across multiple dimensions (fragile inputs, volatile outputs, imbalanced classes) that these three regularizers each separately address.

### 5.5 Self-Distillation Verification (Table 7)

| Method | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---|---|---|---|
| Base (S) — no keywords, trained/evaluated without | 0.2094 | 0.1008 | 0.2266 | 0.0731 |
| Base (T) — keywords, trained/evaluated with | 0.2139 | 0.1011 | 0.2327 | 0.0743 |
| Self-Distill (T) | 0.2155 | 0.1015 | 0.2397 | 0.0756 |
| **Self-Distill (S)** | **0.2163** | **0.1017** | **0.2398** | **0.0757** |

**Critical finding**: Self-Distill (S) — evaluated *without ever seeing keywords at inference* — **outperforms Base (T)**, which *does* have keyword access. This directly confirms the reasoning capability is genuinely internalized into the model weights, not merely dependent on keyword availability. Interestingly, Self-Distill (S) even slightly beats Self-Distill (T): the authors hypothesize this is because in self-mode distillation, gradients are entirely driven by the student's KL-constrained loss (which rewards accurate prediction from truncated/information-deficient inputs), so optimization favors robustness under information scarcity — letting the student generalize *beyond* the keyword-augmented teacher.

### 5.6 Comparison Against Alternative Reasoning-Internalization Strategies (Table 8)

| Method | Order HR@10 | Order MRR@10 | Click HR@10 | Click MRR@10 |
|---|---|---|---|---|
| Baseline | 0.2094 | 0.1008 | 0.2266 | 0.0731 |
| (i) Special-token distillation | 0.2092 | 0.0999 | 0.2335 | 0.0739 |
| (ii) Latent + CODI (hidden-state alignment) | 0.2105 | 0.0985 | 0.2269 | 0.0714 |
| (iii) EMA-mode (teacher = EMA of student) | 0.2097 | 0.1009 | 0.2317 | 0.0746 |
| (iv) Joint-mode (teacher co-trained with student) | 0.2156 | 0.1016 | 0.2348 | 0.0748 |
| **Self-mode (ours)** | **0.2163** | **0.1017** | **0.2398** | **0.0757** |

Self-mode (shared weights, KL-only, input-level asymmetry) beats every alternative — including latent-token approaches (special-token, CODI) and alternative teacher-update strategies (EMA, joint training).

**Why self-mode wins** (further analyzed via Table 11, CODI variants on BART):
1. **Supervision granularity**: self-distillation gives a **position-wise** learning signal at *every* SID token, directly reflecting how keywords shift candidate-code likelihoods. CODI-style methods supervise only a **single distillation token** via L1 hidden-state regression — remaining SID positions get no reasoning guidance. Adding a projection layer doesn't close this gap, so it's a fundamental limitation of the supervision *form*, not model capacity.
2. **Loss incompatibility**: combining CODI's L1 loss with logit-level KL distillation actually **degrades performance below either alone** — L1 pulls hidden activations toward the teacher's layer-wise geometry while KL shapes the output distribution; these are competing constraints. The KL-only formulation avoids this tension entirely.

### 5.7 Online A/B Testing (Table 9)

Three progressively-complete versions tested vs. OneSearch-V1 baseline (all statistically significant, P < 0.05):

| Method | Item CTR | PV CTR | PV CVR | Buyer | Order |
|---|---|---|---|---|---|
| OneSearch-V2_RAG (V1 + CoT tasks in SFT Stage 1) | +0.52% | +0.77% | +0.63% | +1.04% | +1.07% |
| OneSearch-V2_Reason (+ self-distillation in Stage 3) | +2.59% | +1.42% | +2.21% | +1.50% | +1.57% |
| **OneSearch-V2 (full, + TPMA behavior feedback)** | **+3.98%** | **+1.17%** | **+2.90%** | **+2.07%** | **+2.11%** |

Each incremental component adds real business value; the full system with all three innovations delivers the strongest gains across the board. Manual evaluation (Table 10, 200 queries / 3,200 query-item pairs at identical exposure positions):

| Metric | V2_Reason | V2_Full |
|---|---|---|
| Page Good Rate | +1.12% | **+1.37%** |
| Item Quality | +0.28% | +0.55% |
| Query-Item Relevance | +1.01% | **+1.65%** |

### 5.8 Segment-Level Analysis (Figures 5–6)

- **Across industries**: CTR gains observed almost universally (avg. +3.98%), most pronounced in categories with extensive head-but-ambiguous queries (Clothing, Shoes, Cosmetics, Hardware & Electrical) — exactly the segments the reasoning enhancements were designed to help.
- **By query frequency**: **long-tail queries got the largest gain (+5.37%)**, followed by high-frequency (+5.01%), then mid-frequency (+4.88%) — confirms CoT-enhanced semantic alignment is especially valuable for rare/ambiguous queries where traditional log-fitting struggles.
- **By item popularity**: **cold items (published ≤7 days, zero interactions) got the biggest CTR lift (+6.16%)**, vs. warm items (+5.69%) and hot items (+4.81%) — directly demonstrates mitigation of the "information bubble"/long-tail sparsity problem the paper set out to fix, since cold-start surfacing is a direct win for merchant satisfaction and platform ecosystem health.

### 5.9 Flexible Objective Adjustment (Case Study)

During Kuaishou's 3.18 Global Shopping Festival, emerging merchants needed extra traffic support. The team applied a **targeted intervention** within TPMA-GRPO: boosting the relevance reward for items from emerging merchants ($R_{\text{rel}}^{\text{new}} = R_{\text{rel}}^{\text{ori}} + 1$) for matching queries, resulting in measurably higher rankings for those items. This demonstrates the practical business flexibility of a reward-composable RL system vs. a rigid separately-trained reward model.

### 5.10 Cross-Architecture Generalization (Appendix A)

The full pipeline (self-distillation + R-Drop + FGM + focal loss) was validated on **GPT-2** and **Qwen3-0.6B** decoder-only backbones (in addition to BART-B), showing the same **cumulative improvement pattern** in each case — confirming the approach is architecture-agnostic, not specific to encoder-decoder models.

---

## 6. Key Takeaways

1. **You can get the benefits of test-time reasoning without paying its inference cost** — the central architectural insight of this paper is that CoT-style reasoning, if constructed compactly (keyword-based rather than free-text) and then internalized via same-weights self-distillation, can be baked entirely into model parameters with **zero extra inference tokens, zero extra parameters, and zero extra latency**.
2. **Naively chaining "generate reasoning, then generate SID" fails badly for small industrial models** — the representational gap between free text and discrete SIDs is too large; input-side augmentation ("+RAG") works but costs latency; self-distillation is the way to get the "+RAG" benefit without the "+RAG" cost.
3. **Position-aware credit assignment matters a lot for hierarchical, discrete-token generation** — standard GRPO's uniform sequence-level advantage is a poor fit for SID sequences with a strict coarse-to-fine causal structure; TPMA's per-position advantages + prefix gating meaningfully improve on vanilla GRPO.
4. **A prefix gate can replace explicit PPO-style clipping** as a stability mechanism — closing the gate when the prefix is wrong naturally zeroes out the gradient for downstream tokens, achieving stability through structural design rather than an artificial truncation rule.
5. **Direct behavior feedback can outperform a separately-trained reward model** — removing the reward model entirely (replacing it with composite real-interaction signals) both improves offline metrics *and* eliminates a major source of sampling bias/reward hacking risk, while enabling streaming updates.
6. **DPO and GRPO are complementary, not competing** — the production recipe uses listwise DPO first (to anchor to real preference data) then TPMA-GRPO (for reward-balanced generalization) rather than choosing one exclusively.
7. **Unimodal, keyword-enhanced tokenization beats multimodal tokenization** for e-commerce search SIDs — a somewhat counterintuitive empirical finding, validated directly against much larger multimodal encoders (Qwen3-VL 2B), reinforcing OneSearch-V1's original design choice.
8. **The biggest wins land exactly where they're needed most** — long-tail queries, cold-start items, and ambiguous head queries all see outsized gains, directly addressing the "information bubble" and long-tail sparsity problems that motivated this work, rather than just improving average-case metrics.
9. **A composable, per-token reward system is practically valuable for real business flexibility** — the 3.18 Shopping Festival case study shows how easy it is to inject a temporary business objective (boosting emerging merchants) into an RL-based system, vs. the friction of retraining a separate reward model.

---

## 7. Relation to Prior Work

| System / Concept | Approach | How OneSearch-V2 Differs |
|---|---|---|
| **OneSearch (V1)** | Unified generative retrieval for e-commerce search (KHQE tokenization + PARS reward system) | V2 is a direct successor addressing V1's three specific weaknesses: shallow query understanding, log-fitting-only personalization, and reward-model fragility |
| **TIGER** | RQ-VAE hierarchical SIDs for sequential recommendation | Foundational SID approach; OneSearch-V2 inherits SID-based generation but adds reasoning + behavior-feedback RL on top |
| **IDGenRec** | Textual ID generator natively in LLM vocabulary | Different approach to bridging item ID space with generative models; not directly used here |
| **OneRec / OneRec-V2** | Session-wise generation + reward-model-driven ECPO / GBPO for video recommendation | V2 explicitly avoids GRPO variants like ECPO/GBPO (found to introduce irrelevant SIDs for search) in favor of the custom TPMA mechanism; also replaces OneRec-V2's proxy-reward approach with direct composite rewards, similarly motivated by avoiding reward-model sampling bias |
| **OneSug** | Reward-weighted generative query suggestion | Source of the adaptive-weighted reward signal (posterior CTR) reused in OneSearch-V2's composite reward |
| **Coconut** | Continuous "thought vector" latent reasoning (replaces textual steps) | Requires additional trainable tokens/embeddings; OneSearch-V2's self-distillation requires none |
| **CODI** | Compresses explicit CoT into continuous thought vectors via single-stage self-distillation with L1 hidden-state alignment | Directly compared (Table 8, 11): OneSearch-V2's logit-level KL + position-wise supervision beats CODI's single-token L1 regression; combining both losses actively hurts (competing objectives) |
| **Latent-R³** | Reinforcement learning over continuous latent representations | Different mechanism (RL over latents vs. supervised self-distillation over logits); not directly compared |
| **SDFT / OPSD / SDPO** | Information-asymmetric self-distillation (teacher sees richer context, e.g. few-shot demos or reference solutions) via reverse-KL or token-level JSD | OneSearch-V2 extends this general paradigm (same weights, asymmetric input, no external teacher) specifically to **generative retrieval**, where the asymmetry is keyword-based CoT and the output space is discrete SIDs rather than natural language |
| **GRPO (DeepSeekMath)** | Standard group-relative policy optimization with uniform sequence-level advantage | OneSearch-V2's TPMA-GRPO decomposes this into position-level marginal advantages + prefix gating, specifically motivated by SID's hierarchical causal structure |
| **R2ec** | First architecture intrinsically integrating a reasoning chain into the generative recommendation loop (joint reasoning + recommend heads) | Different mechanism (dual-head joint optimization) vs. OneSearch-V2's single-model self-distillation; both target the same underlying goal of reasoning-enhanced generative retrieval with practical inference cost |
| **EARN** | Register tokens caching repetitive intermediate computations to reduce inference latency | Different efficiency lever (caching vs. internalization); could in principle be complementary to OneSearch-V2's approach |

**Core novelty vs. all prior latent-reasoning work**: OneSearch-V2 is the first to apply information-asymmetric, same-weights self-distillation specifically to **generative retrieval with discrete SID output**, using **keyword-based CoT** (rather than free-text or continuous vectors) as the asymmetry source — achieving reasoning internalization with strictly zero architectural or inference overhead.

---

## 8. Relevance for AdTech / Recommendation Work

- **The self-distillation recipe (same weights, information-asymmetric input, KL-only logit alignment) is a very general and cheap way to inject "reasoning" or any other privileged signal into a production model** without adding a single token or parameter to the serving path — directly transferable to ad ranking/creative selection systems that want LLM-quality reasoning without LLM-scale latency.
- **TPMA's position-aware advantage + prefix gating** is broadly applicable to **any RL-optimized system generating hierarchical/structured discrete outputs** (not just SIDs) — anywhere a "coarse decision, then fine decision" structure exists (e.g., campaign → ad group → creative selection funnels), uniform sequence-level advantage is likely leaving signal on the table.
- **Replacing a separately-trained reward model with direct composite behavior rewards** is a strong practical lesson for any team maintaining reward models that risk sampling bias/reward hacking — worth strongly considering whenever real interaction signals (clicks, purchases, calibrated CTR) can be composed directly instead.
- **The keyword-based CoT pipeline (query analysis → keyword extraction → preference calibration)**, run asynchronously and cached, is a reusable pattern for injecting LLM-quality query/intent understanding into any latency-constrained retrieval system, ads included.
- **The unimodal-vs-multimodal tokenization finding** is directly relevant to any team building SID-based generative retrieval over multimodal ad creative/product catalogs — worth testing keyword-enhanced unimodal tokenization before assuming a larger multimodal encoder is strictly better.
- Complements OneSearch(-V1), OneRec, OneRec-V2, and UniSGR/TSGR — together this family of papers is building an increasingly complete picture of how to make generative retrieval both business-effective and inference-cheap at massive industrial scale.

---

## References (Key, as cited in the paper)

- TIGER — Rajput et al., NeurIPS 2023
- IDGenRec — Tan et al., SIGIR 2024
- OneSearch (V1) — Chen et al. 2025 — arXiv:2509.03236
- OneRec — Deng et al. 2025 — arXiv:2502.18965
- OneRec-V2 — Zhou et al. 2025 — arXiv:2508.20900
- OneSug — Guo et al. 2025 — arXiv:2506.06913
- Coconut — Hao et al. 2025 — "Training LLMs to Reason in a Continuous Latent Space"
- CODI — Shen et al. 2025 — "Compressing Chain-of-Thought into Continuous Space via Self-Distillation"
- Latent-R³ — Zhang et al. 2026 — "Reinforced Latent Reasoning for LLM-based Recommendation"
- SDFT, OPSD, SDPO — information-asymmetric self-distillation lineage
- R-Drop — Liang et al., NeurIPS 2021
- FGM (adversarial training) — Miyato, Dai & Goodfellow 2021
- Focal Loss — Lin et al. 2018
- GRPO / DeepSeekMath — Shao et al. 2024
- R2ec — You et al., NeurIPS 2025
- EARN — Yang et al., KDD 2025
- Code: https://github.com/benchen4395/onesearch-family
- arXiv: https://arxiv.org/abs/2603.24422