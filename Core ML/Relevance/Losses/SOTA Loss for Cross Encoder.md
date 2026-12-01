 
# 📚 State-of-the-Art Loss Functions for Cross-Encoder Training

> **Scope**: Comprehensive treatment of loss functions for cross-encoder rerankers — from classical to SOTA.
> **Architecture context**: Cross-encoders jointly encode (query, document) pairs through full self-attention, producing a single relevance score. Used as rerankers on top of bi-encoder retrieval.

---

## Table of Contents

1. [[#Architecture Recap]]
2. [[#Taxonomy]]
3. [[#Binary Cross-Entropy (BCE)]]
4. [[#Softmax Cross-Entropy — Listwise CE]]
5. [[#RankNet — Pairwise Logistic]]
6. [[#LambdaLoss — NDCG-Optimizing]]
7. [[#LambdaRank / LambdaMART]]
8. [[#Poly-Encoder and Late Interaction Losses]]
9. [[#Knowledge Distillation Losses for Cross-Encoders]]
10. [[#Ordinal / Graded Relevance Losses]]
11. [[#Focal Loss for Imbalanced Reranking]]
12. [[#Pairwise Hinge with Graded Margins]]
13. [[#SetRank — Attention-Based Listwise]]
14. [[#Direct NDCG Optimization (ApproxNDCG / NeuralNDCG)]]
15. [[#Multi-Task Reranking Losses]]
16. [[#Combined / Hybrid Losses]]
17. [[#Full Comparison Table]]
18. [[#Decision Guide]]
19. [[#PyTorch Reference Implementations]]
20. [[#Key References]]

---

## Architecture Recap

```
Cross-Encoder:

  Input:  [CLS] query [SEP] document [SEP]
              ↓
       Full Transformer (e.g. BERT, ModernBERT)
       All tokens attend to all tokens
              ↓
       [CLS] embedding  ∈ ℝ^d
              ↓
       Linear head → scalar score s ∈ ℝ

  At inference:
    Score all (query, doc) pairs independently
    Sort by score → reranked list
```

**Key property**: Full cross-attention between query and document tokens.  
This is what makes cross-encoders **more accurate** but **less scalable** than bi-encoders.

---

## Taxonomy

```
Cross-Encoder Losses
│
├── Pointwise
│   ├── Binary Cross-Entropy (BCE)           ← most common default
│   ├── Focal Loss                           ← imbalanced label handling
│   └── Ordinal / CORN                       ← graded relevance
│
├── Pairwise
│   ├── RankNet (Pairwise Logistic)          ← classic neural ranking
│   ├── Hinge Loss (RankSVM-style)           ← margin-based
│   └── Pairwise Hinge with Graded Margins   ← graded labels
│
├── Listwise
│   ├── Softmax CE (Listwise CE)             ← strong default
│   ├── LambdaLoss                           ← direct NDCG optimization
│   ├── LambdaRank                           ← gradient-weighted pairwise
│   ├── ApproxNDCG / NeuralNDCG             ← differentiable NDCG
│   └── SetRank                             ← attention-based listwise
│
├── Distillation
│   ├── Listwise KL (teacher → student)      ← cross-encoder as teacher
│   ├── Margin MSE                           ← margin matching
│   └── Progressive Distillation            ← staged training
│
└── Multi-Task / Hybrid
    ├── BCE + Pairwise                       ← combined objectives
    ├── BCE + ListwiseCE                     ← pointwise + listwise
    └── Task-specific heads                  ← multi-objective
```

---

## 1. Binary Cross-Entropy (BCE)

### The Default Starting Point

The most widely used loss for cross-encoder rerankers with binary (relevant/irrelevant) labels.

### Loss Function

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log \sigma(s_i) + (1 - y_i) \log(1 - \sigma(s_i)) \right]$$

Where:
- $s_i \in \mathbb{R}$ = raw logit from linear head
- $y_i \in \{0, 1\}$ = binary relevance label
- $\sigma$ = sigmoid function

### Probabilistic Interpretation

Model learns:

$$P(\text{relevant} \mid q, d) = \sigma(s) = \frac{1}{1 + e^{-s}}$$

### Gradient

$$\frac{\partial \mathcal{L}}{\partial s_i} = \sigma(s_i) - y_i$$

Clean, stable gradient. When model is overconfident on wrong label → large gradient. When correct → small gradient.

### Practical Considerations

**Label smoothing** helps prevent overconfidence:

$$y_i^{\text{smooth}} = y_i(1 - \epsilon) + \frac{\epsilon}{2}$$

$$\mathcal{L}_{\text{BCE-smooth}} = -\sum_i \left[ y_i^{\text{smooth}} \log \sigma(s_i) + (1-y_i^{\text{smooth}}) \log(1-\sigma(s_i)) \right]$$

Typical $\epsilon = 0.1$.

**Class imbalance** — usually far more negatives than positives. Handle via:
1. Positive weighting: $w_+ \cdot y \log \sigma(s)$
2. Focal loss (see below)
3. Subsampling negatives

### Key Properties

✅ Simple, well-understood  
✅ Stable training  
✅ Produces calibrated probabilities  
✅ Used in: **MonoBERT, MiniLM reranker, MS-MARCO rerankers**  
❌ Treats each document independently (ignores list structure)  
❌ Equal penalty for all ranking mistakes (position-unaware)  
❌ Not directly aligned with NDCG

---

## 2. Softmax Cross-Entropy — Listwise CE

### Core Idea

Instead of scoring each document independently with BCE, score **all candidates jointly** for a query and apply softmax.

### Loss Function

Given query $q$ with $N$ candidate documents:

$$\mathcal{L}_{\text{listwise}} = -\sum_{i=1}^{N} P_y(i) \log P_\phi(i)$$

Where:

$$P_\phi(i) = \frac{e^{s_i / \tau}}{\sum_{j=1}^{N} e^{s_j / \tau}}$$

$$P_y(i) = \frac{y_i}{\sum_j y_j} \quad \text{(normalized labels)}$$

### With Binary Labels (one positive)

$$\mathcal{L}_{\text{listwise-binary}} = -\log \frac{e^{s^+/\tau}}{\sum_{j=1}^{N} e^{s_j/\tau}}$$

This is exactly **InfoNCE applied to cross-encoder scores** — valid and commonly used.

### With Graded Labels

Convert to NDCG gains:

$$P_y(i) = \frac{2^{r_i} - 1}{\sum_j (2^{r_j} - 1)}$$

This naturally up-weights highly relevant documents.

### Why Better Than BCE for Reranking

BCE asks: "Is this document relevant?"  
Listwise CE asks: "Which document is **most** relevant among these candidates?"

The second question is exactly what reranking needs to answer.

### Key Properties

✅ Models full list structure  
✅ Handles both binary and graded labels  
✅ Stronger alignment with NDCG than BCE  
✅ Used in: **RankT5, RankLLaMA, monoT5**  
❌ Requires grouping all candidates per query in a batch  
❌ Sensitive to number of candidates $N$

---

## 3. RankNet — Pairwise Logistic Loss

### Origin

Burges et al. (2005) — foundational pairwise neural ranking loss.  
Still widely used as a building block for LambdaRank.

### Loss Function

For each pair $(i, j)$ where document $i$ is more relevant than $j$ ($y_i > y_j$):

$$\mathcal{L}_{\text{RankNet}} = \sum_{(i,j): y_i > y_j} \log\left(1 + e^{-(s_i - s_j)}\right)$$

### Probabilistic View

Model the probability that $i$ ranks above $j$:

$$P_{ij} = \sigma(s_i - s_j) = \frac{1}{1 + e^{-(s_i - s_j)}}$$

RankNet minimizes the cross-entropy between this and the true ordering:

$$\mathcal{L} = -\bar{P}_{ij} \log P_{ij} - (1 - \bar{P}_{ij}) \log(1 - P_{ij})$$

Where $\bar{P}_{ij} \in \{0, 0.5, 1\}$ for (prefer $j$, tie, prefer $i$).

### Gradient

$$\frac{\partial \mathcal{L}}{\partial s_i} = \sigma(s_j - s_i) = 1 - P_{ij}$$

Large gradient when the pair is **incorrectly ordered** (model thinks $j > i$).

### Factored Computation

RankNet can be written as:

$$\mathcal{L} = \sum_i \lambda_i \cdot s_i$$

Where $\lambda_i = \sum_{j: y_j < y_i} (1 - P_{ij}) - \sum_{j: y_j > y_i} P_{ij}$

This factorization is key to LambdaRank.

### Key Properties

✅ Directly optimizes pairwise ordering  
✅ Smooth, differentiable  
✅ Foundation for LambdaRank  
❌ $O(n^2)$ pairs per query  
❌ Doesn't weight pairs by their ranking importance  
❌ Doesn't directly optimize NDCG

---

## 4. LambdaLoss — Direct NDCG Optimization

### The Most Theoretically Grounded NDCG Loss

LambdaLoss (Wang et al. 2018) provides a **unified framework** that derives LambdaRank as a special case and directly optimizes ranking metrics.

### Framework

Define a **weighting function** $w_{ij}$ for each pair $(i, j)$:

$$\mathcal{L}_{\text{LambdaLoss}} = \sum_{(i,j): y_i > y_j} w_{ij} \cdot \log\left(1 + e^{-(s_i - s_j)}\right)$$

Different choices of $w_{ij}$ give different losses:

| $w_{ij}$ | Loss |
|---|---|
| $1$ | RankNet |
| $|\Delta\text{NDCG}_{ij}|$ | LambdaRank |
| $\frac{1}{\log(1+\pi_i)} - \frac{1}{\log(1+\pi_j)}$ | NDCG-weighted |
| $|\Delta\text{ERR}_{ij}|$ | ERR-optimizing |

### NDCG Weight Derivation

The optimal weight for maximizing NDCG:

$$w_{ij}^{\text{NDCG}} = \left| \frac{G_i - G_j}{\log(1+\pi_i)} - \frac{G_i - G_j}{\log(1+\pi_j)} \right|$$

Where:
- $G_i = 2^{r_i} - 1$ = gain of document $i$
- $\pi_i$ = current rank position of document $i$

### Key Properties

✅ Theoretically principled NDCG optimization  
✅ Unifies many existing losses  
✅ Handles graded labels  
✅ Used in: **TF-Ranking, LightGBM LambdaRank**  
❌ More complex than BCE  
❌ Requires rank positions during training  
❌ Non-convex optimization landscape

---

## 5. LambdaRank / LambdaMART

### Core Idea

Instead of defining a loss function and computing gradients, **define the gradients directly** weighted by ranking metric improvement.

### Lambda Gradients

For each pair $(i, j)$ where $y_i > y_j$:

$$\lambda_{ij} = -\frac{|\Delta\text{NDCG}_{ij}|}{1 + e^{s_i - s_j}}$$

The gradient for document $i$:

$$\lambda_i = \sum_{j: y_i > y_j} \lambda_{ij} - \sum_{j: y_i < y_j} \lambda_{ji}$$

### ΔNDCG Calculation

When documents $i$ and $j$ swap positions $\pi_i \leftrightarrow \pi_j$:

$$|\Delta\text{NDCG}_{ij}| = \frac{1}{\text{IDCG}} \cdot |G_i - G_j| \cdot \left| \frac{1}{\log(1+\pi_i)} - \frac{1}{\log(1+\pi_j)} \right|$$

**Key insight**: Swapping a relevant doc from position 10 to position 1 → huge $\Delta$NDCG → huge gradient.  
Swapping two irrelevant docs → zero $\Delta$NDCG → zero gradient.

### Intuition

```
Query has docs ranked: [irrelevant, irrelevant, relevant, irrelevant, ...]
                           pos 1       pos 2      pos 3       pos 4

ΔNDCG for swapping pos 1 (irrel) and pos 3 (rel):
  = gain from moving relevant to pos 1 = LARGE

ΔNDCG for swapping pos 1 and pos 2 (both irrelevant):
  = 0 → no gradient
```

### LambdaMART

LambdaRank gradients + **Gradient Boosted Trees**:

```
For each boosting iteration:
  1. Compute λ_i for each document
  2. Fit regression tree to λ_i
  3. Update scores: s_i += learning_rate × tree(features_i)
```

State of the art for **tabular LTR features** (e.g., BM25, PageRank, query term features).

### Key Properties

✅ **Best empirical NDCG performance**  
✅ Position-aware — focuses on top-K mistakes  
✅ Handles graded labels  
✅ Used in: **Bing, Google, Yahoo LTR systems, LightGBM**  
❌ Non-differentiable NDCG approximated via lambdas  
❌ Requires rank positions  
❌ Complex to implement from scratch

---

## 6. Knowledge Distillation Losses for Cross-Encoders

### Cross-Encoder as Both Teacher and Student

Cross-encoders appear in distillation in two roles:

```
Role 1: Teacher
  Large cross-encoder → distill into → small cross-encoder or bi-encoder

Role 2: Student
  Distill from ensemble → into → single cross-encoder
```

---

### 6a. Score Distillation — MSE on Logits

$$\mathcal{L}_{\text{logit-MSE}} = \frac{1}{N} \sum_{i=1}^{N} (s_i^{\text{student}} - s_i^{\text{teacher}})^2$$

Simple but effective. Teacher provides soft targets.

---

### 6b. Margin MSE

Match the **score difference** between positive and negative:

$$\mathcal{L}_{\text{MarginMSE}} = \left( (s^+ - s^-) - (t^+ - t^-) \right)^2$$

Where $t^+, t^-$ are teacher scores.

More robust than raw score MSE because:
- Teacher scores may not be calibrated across queries
- Margins are consistent relative measures

---

### 6c. Listwise KL Distillation

Most powerful. Match full score distribution:

$$\mathcal{L}_{\text{KL}} = \sum_{i} P_T(i) \log \frac{P_T(i)}{P_S(i)}$$

Where:
$$P_T(i) = \text{softmax}(s_i^{\text{teacher}} / \tau_T)$$
$$P_S(i) = \text{softmax}(s_i^{\text{student}} / \tau_S)$$

---

### 6d. Progressive / Staged Distillation

Train sequence of increasingly smaller models:

```
Stage 1: Large cross-encoder (24 layers) — trained on labeled data
Stage 2: Medium cross-encoder (12 layers) — distilled from Stage 1
Stage 3: Small cross-encoder (6 layers) — distilled from Stage 2
Stage 4: Bi-encoder — distilled from Stage 3
```

Each stage uses KL distillation from the previous stage's outputs.

Used in: **MiniLM, TinyBERT, DistilBERT for ranking**

---

### 6e. Ranking-Aware Distillation

Standard KL treats all positions equally. Rank-weighted distillation:

$$\mathcal{L}_{\text{rank-distill}} = \sum_i w_i \cdot P_T(i) \log \frac{P_T(i)}{P_S(i)}$$

Where $w_i = \frac{1}{\log(1 + \pi_i^T)}$ weights higher teacher-ranked documents more.

### Key Properties

✅ Compress large cross-encoder → small cross-encoder  
✅ Transfer cross-encoder knowledge to bi-encoder  
✅ Often outperforms training small model from scratch  
✅ Used in: **MiniLM, ColBERT v2, SPLADE distillation**  
❌ Requires large teacher inference  
❌ Teacher quality upper-bounds student quality

---

## 7. Ordinal Losses for Graded Relevance

When labels are graded (0–4) and you want calibrated probability outputs.

### 7a. CORN — Conditional Ordinal Regression

For $K=5$ relevance levels (0–4), use 4 conditional binary heads:

$$\hat{p}_k = \sigma(\mathbf{w}_k^\top \phi(q, d) + b_k), \quad k = 1, \ldots, K-1$$

Each head estimates $P(\text{label} \geq k \mid \text{label} \geq k-1, q, d)$.

$$\mathcal{L}_{\text{CORN}} = \sum_{k=1}^{K-1} \mathcal{L}_k^{\text{BCE}}(\mathcal{D}_k)$$

Where $\mathcal{D}_k$ only includes samples with label $\geq k-1$.

See [[Ordinal Regression Loss]] for full treatment.

---

### 7b. Cumulative Link Loss

$$P(\text{label} \leq k) = \sigma(\theta_k - s)$$

$$\mathcal{L}_{\text{cumulative}} = -\sum_{k=0}^{K-2} \left[ \mathbf{1}[y \leq k] \log P(\text{label} \leq k) + \mathbf{1}[y > k] \log (1 - P(\text{label} \leq k)) \right]$$

---

### 7c. Soft Label BCE (Simple Graded Approach)

Convert graded labels to soft binary targets and use BCE:

$$y_i^{\text{soft}} = \frac{r_i}{r_{\max}}$$

$$\mathcal{L} = -y_i^{\text{soft}} \log \sigma(s_i) - (1 - y_i^{\text{soft}}) \log(1 - \sigma(s_i))$$

Simple but loses ordinal structure.

---

### Key Properties

✅ Calibrated probability outputs per relevance level  
✅ Respects ordinal structure of labels  
✅ CORN used in: **relevance rerankers with 1–5 labels**  
❌ More complex than BCE  
❌ Requires enough samples per relevance level

---

## 8. Focal Loss for Imbalanced Reranking

### The Problem

Reranking datasets are heavily imbalanced:

```
Query with 1000 candidates:
  Relevant:     5    (0.5%)
  Irrelevant:   995  (99.5%)
```

Standard BCE dominated by easy irrelevant examples → poor recall of relevant docs.

### Focal Loss

Proposed by Lin et al. (2017) for object detection, directly applicable to reranking:

$$\mathcal{L}_{\text{focal}} = -\sum_i (1 - p_i)^\gamma \cdot y_i \log p_i - p_i^\gamma \cdot (1-y_i) \log(1-p_i)$$

Where $p_i = \sigma(s_i)$ and $\gamma > 0$ is the focusing parameter.

### How It Works

$(1 - p_i)^\gamma$ is the **modulating factor**:

```
Easy negative (model correctly scores low, p_i = 0.05):
  BCE weight:   1.0
  Focal weight: (1-0.05)^2 = 0.90  ← still reduced

Hard positive (model incorrectly scores low, p_i = 0.1):
  BCE weight:   1.0
  Focal weight: (1-0.1)^2 = 0.81

Very easy negative (p_i = 0.001):
  BCE weight:   1.0
  Focal weight: (1-0.001)^2 ≈ 1.0  ← not reduced much

Hmm, focal works better for the correctly classified easy examples:
p_i = 0.95 for negative (easily classified):
  Focal weight: (0.95)^2 = 0.90  ← downweighted
```

More precisely, for **well-classified examples** (low loss), focal down-weights them:

```
γ = 0: identical to BCE
γ = 1: mild focusing
γ = 2: standard choice (Lin et al.)
γ = 5: very aggressive focusing on hard examples
```

### Class-Balanced Focal Loss

Combine with class weighting:

$$\mathcal{L}_{\text{focal-balanced}} = -\alpha_t (1-p_t)^\gamma \log p_t$$

Where $\alpha_t$ is the class frequency-inverse weight.

### Key Properties

✅ Handles extreme class imbalance  
✅ Focuses training on hard/misclassified examples  
✅ Minimal implementation change from BCE  
✅ Used in: **dense retrieval, reranking with skewed labels**  
❌ Two extra hyperparameters ($\alpha$, $\gamma$)  
❌ Sensitive to $\gamma$ — needs tuning per dataset

---

## 9. Pairwise Hinge with Graded Margins

### Extending Hinge Loss for Graded Labels

Standard hinge: penalize if $s^+ < s^- + 1$  
Graded hinge: margin scales with **label difference**

$$\mathcal{L}_{\text{graded-hinge}} = \sum_{(i,j): y_i > y_j} \max\left(0,\ (y_i - y_j) \cdot m - (s_i - s_j)\right)$$

Where $m$ is a base margin.

**Effect**: 
```
y_i=4, y_j=0 → required margin = 4m (large gap enforced)
y_i=3, y_j=2 → required margin = 1m (small gap tolerated)
```

### Smooth Version (Pairwise Logistic with Weights)

$$\mathcal{L} = \sum_{(i,j): y_i > y_j} (y_i - y_j) \cdot \log(1 + e^{-(s_i - s_j)})$$

Weighting by label difference makes the loss naturally align with graded relevance.

### Key Properties

✅ Simple extension of hinge/logistic for graded labels  
✅ Preserves ordinal structure  
✅ Easy to combine with other losses  
❌ Still pairwise — $O(n^2)$  
❌ Margin $m$ needs tuning

---

## 10. SetRank — Attention-Based Listwise Loss

### Core Idea

Standard cross-encoders score documents **independently**.  
SetRank adds a **self-attention layer over all candidate scores** before computing the final ranking:

```
Standard cross-encoder:
  (q, d1) → s1
  (q, d2) → s2        ← independent
  (q, d3) → s3

SetRank:
  (q, d1) → h1
  (q, d2) → h2  → self-attention over {h1, h2, h3} → s1, s2, s3
  (q, d3) → h3         ↑ documents interact with each other
```

### Loss Function

Listwise cross-entropy on the attention-refined scores:

$$\mathcal{L}_{\text{SetRank}} = -\log \frac{e^{s^+/\tau}}{\sum_j e^{s_j/\tau}}$$

But now $s^+$ is informed by **all other candidates** in the set — making it context-aware.

### Why It Helps

```
Document A: "Python tutorial for beginners"
Document B: "Advanced Python decorators"
Query: "Python programming"

Without SetRank: both scored independently → may both get high scores
With SetRank: B sees A is highly relevant → adjusts relative scores
```

SetRank learns to **differentiate within a candidate set**, not just score in isolation.

### Key Properties

✅ Context-aware scoring (documents see each other)  
✅ Better at differentiating similar documents  
✅ Drop-in with listwise CE  
❌ Requires all candidates in memory simultaneously  
❌ More complex architecture  
❌ Inference cost scales with candidate set size

---

## 11. ApproxNDCG / NeuralNDCG

### Direct Differentiable NDCG Optimization

NDCG itself is not differentiable (requires sorting).  
ApproxNDCG replaces the hard sort with a **soft differentiable approximation**.

### Hard NDCG

$$\text{NDCG} = \frac{1}{\text{IDCG}} \sum_i \frac{2^{r_i} - 1}{\log_2(1 + \pi_i)}$$

Where $\pi_i$ is the rank of document $i$ (from hard sort → not differentiable).

### Soft Rank Approximation

Replace hard rank $\pi_i$ with soft rank:

$$\hat{\pi}_i(\tau) = 1 + \sum_{j \neq i} \sigma\left(\frac{s_j - s_i}{\tau}\right)$$

As $\tau \to 0$: approaches hard sort.  
As $\tau \to \infty$: all ranks become $N/2$ (uniform).

### ApproxNDCG Loss

$$\mathcal{L}_{\text{ApproxNDCG}} = -\frac{1}{\text{IDCG}} \sum_i \frac{2^{r_i} - 1}{\log_2(1 + \hat{\pi}_i(\tau))}$$

Fully differentiable, backprop through soft ranks.

### NeuralNDCG (Stronger Approximation)

Uses the **Plackett-Luce distribution** for a tighter approximation:

$$\mathcal{L}_{\text{NeuralNDCG}} = -\mathbb{E}_{\pi \sim \text{PL}(s/\tau)} \left[ \text{NDCG}(\pi, r) \right]$$

Approximated via straight-through estimator or REINFORCE.

### Key Properties

✅ **Most direct NDCG optimization**  
✅ Fully differentiable  
✅ Used in: **tf-ranking, PyTerrier Neural, AllRank**  
❌ $\tau$ sensitive — too small → instability  
❌ Slower than BCE/ListwiseCE  
❌ Approximation quality degrades for large candidate sets

---

## 12. Multi-Task Reranking Losses

### Why Multi-Task?

A reranker trained on one task (e.g., passage retrieval) may underperform on others (e.g., code search, product ranking).  
Multi-task training with a **shared loss** improves generalization.

### Approach 1: Weighted Sum

$$\mathcal{L}_{\text{multi}} = \sum_{t=1}^{T} w_t \cdot \mathcal{L}_t$$

Where each task $t$ has its own labeled data and loss.

### Approach 2: Uncertainty Weighting (Kendall et al.)

Learn the weight for each task automatically:

$$\mathcal{L}_{\text{multi}} = \sum_{t=1}^{T} \frac{1}{2\sigma_t^2} \mathcal{L}_t + \log \sigma_t$$

Where $\sigma_t$ are learned noise parameters per task.  
Tasks with high uncertainty → lower weight automatically.

### Approach 3: Task-Specific Heads, Shared Backbone

```
Shared encoder (e.g., ModernBERT)
    ↓
    ├── Head 1: BCE for passage reranking
    ├── Head 2: Listwise CE for product ranking
    └── Head 3: CORN for graded relevance (1–5)
```

Each head optimized with its own loss.  
Backbone gets gradients from all heads.

### Key Properties

✅ Better generalization  
✅ More efficient (one model, many tasks)  
✅ Used in: **RankT5, Gecko, mGTE**  
❌ Task balancing is non-trivial  
❌ Requires diverse labeled datasets

---

## 13. Combined / Hybrid Losses

Most production rerankers combine multiple losses.

### BCE + Listwise CE

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{BCE}} + (1-\alpha) \cdot \mathcal{L}_{\text{listwise}}$$

BCE: pointwise calibration  
Listwise CE: relative ordering within candidate set

Best of both worlds — calibrated scores + list-aware training.

---

### Pairwise + Listwise (Common in LTR)

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{RankNet}} + (1-\alpha) \cdot \mathcal{L}_{\text{listwise}}$$

---

### BCE + KL Distillation

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{BCE}}(y_{\text{hard}}) + (1-\alpha) \cdot \mathcal{L}_{\text{KL}}(P_T \| P_S)$$

Hard labels provide clean signal.  
Soft teacher labels provide ranking nuance.

---

### Listwise CE + LambdaLoss

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{listwise}} + (1-\alpha) \cdot \mathcal{L}_{\text{LambdaLoss}}$$

Listwise CE: stable gradients  
LambdaLoss: NDCG-aware weighting

---

### Practical Mixing Ratios

| Combination | $\alpha$ | Use Case |
|---|---|---|
| BCE + ListwiseCE | 0.5 | General reranking |
| BCE + KL distill | 0.3 / 0.7 | Compression pipeline |
| RankNet + LambdaLoss | 0.4 / 0.6 | NDCG optimization |
| Listwise + CORN | Task-dependent | Graded + calibrated |

---

## Full Comparison Table

| Loss | Label Type | List-Aware | NDCG-Aligned | Distillation | Graded | Complexity |
|---|---|---|---|---|---|---|
| BCE | Binary | No | No | No | Partial (soft) | Lowest |
| Focal BCE | Binary | No | No | No | Partial | Low |
| Soft Label BCE | Graded | No | No | No | Yes | Low |
| RankNet | Binary / Graded | Partial | No | No | Yes (weighted) | Medium |
| Hinge (graded) | Graded | Partial | No | No | Yes | Medium |
| Listwise CE | Binary / Graded | Yes | Partial | No | Yes | Medium |
| LambdaRank | Graded | Yes | Yes | No | Yes | High |
| LambdaLoss | Graded | Yes | Yes | No | Yes | High |
| ApproxNDCG | Graded | Yes | Yes | No | Yes | High |
| NeuralNDCG | Graded | Yes | Yes | No | Yes | Very High |
| SetRank | Binary / Graded | Yes | Partial | No | Yes | High |
| CORN Ordinal | Graded (ordered) | No | No | No | Yes | Medium |
| Margin MSE | Binary / Graded | No | No | Yes | Partial | Low |
| Listwise KL | Any | Yes | Partial | Yes | Yes | Medium |
| Multi-Task | Any | Depends | Depends | Optional | Depends | High |

---

## Decision Guide

```
What labels do you have?
│
├── Binary (relevant / not relevant)
│   ├── Simple baseline          → BCE
│   ├── Imbalanced dataset       → Focal Loss
│   ├── Have candidate list      → Listwise CE (recommended)
│   ├── Have a teacher model     → BCE + KL distillation
│   └── Care about NDCG          → LambdaRank or ApproxNDCG
│
├── Graded (0–4 / 1–5)
│   ├── Want calibrated probs    → CORN ordinal
│   ├── Want NDCG optimization   → LambdaRank (best)
│   ├── Neural model             → Listwise CE with gain weights
│   ├── Pairwise training        → Weighted pairwise logistic
│   └── Distilling teacher       → Listwise KL
│
└── Soft labels (from teacher)
    ├── Score matching           → Margin MSE (simple)
    ├── Distribution matching    → Listwise KL (better)
    └── Combined                 → α·BCE + (1-α)·KL

What is your primary evaluation metric?
├── NDCG@K      → LambdaRank / LambdaLoss / ApproxNDCG
├── MRR@K       → Listwise CE (focus on top-1)
├── Recall@K    → BCE or Focal (recall-focused)
└── MAP         → LambdaRank

What is your compute budget?
├── Minimal     → BCE
├── Moderate    → Listwise CE
└── High        → LambdaRank + distillation pipeline

Production recommendation:
  Stage 1: BCE warm-up (fast, stable)
  Stage 2: Listwise CE fine-tuning (list-aware)
  Stage 3: LambdaRank or ApproxNDCG (metric-aligned)
  Optional: KL distillation from larger model
  Loss: α·ListwiseCE + (1-α)·LambdaLoss
```

---

## PyTorch Reference Implementations

### BCE

```python
import torch
import torch.nn.functional as F

def bce_loss(scores, labels):
    """
    scores: (N,) raw logits
    labels: (N,) binary {0, 1}
    """
    return F.binary_cross_entropy_with_logits(scores, labels.float())
```

---

### BCE with Label Smoothing

```python
def bce_label_smooth(scores, labels, epsilon=0.1):
    labels_smooth = labels * (1 - epsilon) + epsilon / 2
    return F.binary_cross_entropy_with_logits(scores, labels_smooth)
```

---

### Focal Loss

```python
def focal_loss(scores, labels, gamma=2.0, alpha=0.25):
    """
    scores: (N,) raw logits
    labels: (N,) binary {0, 1}
    """
    bce = F.binary_cross_entropy_with_logits(scores, labels.float(),
                                              reduction='none')
    probs = torch.sigmoid(scores)
    p_t = probs * labels + (1 - probs) * (1 - labels)
    alpha_t = alpha * labels + (1 - alpha) * (1 - labels)
    focal_weight = alpha_t * (1 - p_t) ** gamma
    return (focal_weight * bce).mean()
```

---

### Listwise Cross-Entropy

```python
def listwise_ce_loss(scores, labels, temperature=1.0):
    """
    scores: (B, N) — B queries, N candidates each
    labels: (B, N) — relevance labels (binary or graded)
    """
    # Convert graded labels to gain-based soft targets
    gains = (2 ** labels - 1).float()
    p_y = gains / (gains.sum(dim=-1, keepdim=True) + 1e-9)

    log_p_phi = F.log_softmax(scores / temperature, dim=-1)
    loss = -(p_y * log_p_phi).sum(dim=-1).mean()
    return loss
```

---

### RankNet

```python
def ranknet_loss(scores, labels):
    """
    scores: (N,) scores for N documents
    labels: (N,) relevance labels
    """
    # All pairs where i is more relevant than j
    s_i = scores.unsqueeze(1)   # (N, 1)
    s_j = scores.unsqueeze(0)   # (1, N)
    y_i = labels.unsqueeze(1)
    y_j = labels.unsqueeze(0)

    # Mask: only pairs where i > j
    mask = (y_i > y_j).float()

    loss = mask * torch.log(1 + torch.exp(-(s_i - s_j)))
    return loss.sum() / (mask.sum() + 1e-9)
```

---

### LambdaRank Gradient (Manual)

```python
def lambdarank_gradients(scores, labels, k=10):
    """
    Compute lambda gradients for LambdaRank.
    scores: (N,) document scores
    labels: (N,) graded relevance labels
    k:      cutoff for NDCG@k
    Returns: (N,) lambda gradients
    """
    N = len(scores)
    device = scores.device

    # Sort by score (current ranking)
    rank_order = torch.argsort(scores, descending=True)
    ranks = torch.zeros(N, device=device)
    ranks[rank_order] = torch.arange(1, N+1, dtype=torch.float, device=device)

    # Gains and discounts
    gains = 2 ** labels.float() - 1
    discounts = 1.0 / torch.log2(ranks + 1)

    # IDCG
    sorted_gains = torch.sort(gains, descending=True).values[:k]
    idcg = (sorted_gains / torch.log2(
        torch.arange(1, len(sorted_gains)+1, dtype=torch.float, device=device) + 1
    )).sum()

    lambdas = torch.zeros(N, device=device)

    for i in range(N):
        for j in range(N):
            if labels[i] <= labels[j]:
                continue
            # Delta NDCG when swapping i and j
            delta_ndcg = abs(
                (gains[i] - gains[j]) * (discounts[ranks[i].long()-1] - discounts[ranks[j].long()-1])
            ) / (idcg + 1e-9)

            rho = torch.sigmoid(scores[j] - scores[i])
            lambdas[i] += delta_ndcg * rho
            lambdas[j] -= delta_ndcg * rho

    return lambdas
```

---

### Margin MSE Distillation

```python
def margin_mse_loss(student_scores, teacher_scores):
    """
    student_scores: (B, N) — student cross-encoder scores
    teacher_scores: (B, N) — teacher cross-encoder scores
    Assumes index 0 is positive, rest are negatives.
    """
    # Margins: positive score minus each negative score
    student_margins = student_scores[:, 0:1] - student_scores[:, 1:]  # (B, N-1)
    teacher_margins = teacher_scores[:, 0:1] - teacher_scores[:, 1:]  # (B, N-1)

    return F.mse_loss(student_margins, teacher_margins)
```

---

### Listwise KL Distillation

```python
def listwise_kl_loss(student_scores, teacher_scores,
                     tau_teacher=1.0, tau_student=1.0):
    """
    student_scores: (B, N)
    teacher_scores: (B, N)
    """
    p_teacher = F.softmax(teacher_scores / tau_teacher, dim=-1)
    log_p_student = F.log_softmax(student_scores / tau_student, dim=-1)

    # KL(teacher || student)
    return F.kl_div(log_p_student, p_teacher, reduction='batchmean')
```

---

### Combined BCE + Listwise KL

```python
def combined_reranker_loss(scores, hard_labels, teacher_scores,
                           alpha=0.5, tau=1.0):
    """
    scores:         (B, N) student scores
    hard_labels:    (B, N) binary labels
    teacher_scores: (B, N) teacher scores
    alpha:          weight on BCE vs KL
    """
    # BCE on positive (index 0 = positive)
    pos_scores = scores[:, 0]
    l_bce = F.binary_cross_entropy_with_logits(
        pos_scores, torch.ones_like(pos_scores)
    )

    # KL distillation over full list
    l_kl = listwise_kl_loss(scores, teacher_scores, tau_student=tau)

    return alpha * l_bce + (1 - alpha) * l_kl
```

---

## Key References

### Foundational

1. **RankNet** — Burges et al. (2005) — *Learning to Rank using Gradient Descent* — ICML 2005
2. **LambdaRank** — Burges et al. (2006) — *Learning to Rank with Nonsmooth Cost Functions* — NeurIPS 2006
3. **LambdaMART** — Burges (2010) — *From RankNet to LambdaRank to LambdaMART: An Overview*
4. **LambdaLoss** — Wang et al. (2018) — *The LambdaLoss Framework for Ranking Metric Optimization* — CIKM 2018

### Cross-Encoder Rerankers

5. **MonoBERT** — Nogueira & Cho (2019) — *Passage Re-ranking with BERT* — https://arxiv.org/abs/1901.04085
6. **monoT5** — Nogueira et al. (2020) — *Document Ranking with a Pretrained Sequence-to-Sequence Model* — https://arxiv.org/abs/2003.06713
7. **RankT5** — Zhuang et al. (2022) — *RankT5: Fine-Tuning T5 for Text Ranking with Ranking Losses* — https://arxiv.org/abs/2210.10634
8. **RankLLaMA** — Ma et al. (2023) — *Fine-Tuning LLaMA for Multi-Stage Text Retrieval* — https://arxiv.org/abs/2310.08319

### Distillation for Rerankers

9. **MiniLM** — Wang et al. (2020) — *MiniLM: Deep Self-Attention Distillation* — https://arxiv.org/abs/2002.10957
10. **Margin MSE / TASB** — Hofstätter et al. (2021) — https://arxiv.org/abs/2108.09007
11. **ColBERT v2** — Santhanam et al. (2021) — https://arxiv.org/abs/2112.01488

### Direct Metric Optimization

12. **ApproxNDCG** — Qin et al. (2010) — *A General Approximation Framework for Direct Optimization of IR Measures*
13. **NeuralNDCG** — Pobrotyn et al. (2021) — *NeuralNDCG: Direct Optimization of a Ranking Metric* — https://arxiv.org/abs/2102.07830
14. **AllRank** — Pobrotyn et al. (2020) — *Context-Aware Learning to Rank with Self-Attention* — https://arxiv.org/abs/2005.11147

### Focal Loss

15. **Focal Loss** — Lin et al. (2017) — *Focal Loss for Dense Object Detection* — https://arxiv.org/abs/1708.02002

### SetRank

16. **SetRank** — Pang et al. (2020) — *SetRank: Learning a Permutation-Invariant Ranking Model* — https://arxiv.org/abs/1912.05891

### Ordinal Regression

17. **CORN** — Shi et al. (2021) — https://arxiv.org/abs/2111.08851

---

*Last updated: 2026-06-15*
*Tags: #ml #reranking #cross-encoder #loss-functions #bce #lambdarank #listwise #ndcg #distillation #focal-loss #ranknet #ltr*