# 📚 Ranking Loss Functions: A Complete Technical Reference

> **Scope**: Search, Recommender Systems, Learning-to-Rank, Retrieval, Embedding Models
> **Key Question**: Which loss to use, when, and why?

---

## Table of Contents

1. [[#Taxonomy Overview]]
2. [[#Pointwise Losses]]
3. [[#Pairwise Losses]]
4. [[#Listwise Losses]]
5. [[#Contrastive · Triplet · InfoNCE]]
6. [[#Ordinal Regression Losses]]
7. [[#Cross-Encoder vs Bi-Encoder — Loss Alignment]]
8. [[#Why Not Regression for Ranking?]]
9. [[#Graded Relevance (0–4 / 1–5 Labels)]]
10. [[#Final Cheat Sheet]]
11. [[#Key References]]

---

## Taxonomy Overview

```
Ranking Losses
├── Pointwise      → score each item independently
├── Pairwise       → compare item pairs
├── Listwise       → optimize full ranked list
└── Contrastive    → learn embedding space ordering
```

| Type | Example | Strength | Weakness |
|---|---|---|---|
| Pointwise | MSE, Log Loss | Simple, scalable | Ignores ranking |
| Pairwise | Hinge, RankNet, BPR | Captures ordering | Ignores full list |
| Listwise | ListMLE, LambdaMART | Optimizes metrics | Complex |
| Contrastive | InfoNCE, Triplet | Great for embeddings | Needs careful negatives |

---

## 1. Pointwise Losses

Treat ranking as standard regression/classification on individual items.

### Mean Squared Error (MSE)

$$\mathcal{L} = \sum_i (y_i - \hat{y}_i)^2$$

### Binary Cross-Entropy (Log Loss)

$$\mathcal{L} = -\sum_i \left[ y_i \log \hat{y}_i + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

### Use Cases
- CTR prediction
- Relevance scoring baselines

✅ Simple, stable training  
❌ Doesn't directly optimize ranking order  
❌ Treats all errors equally (ignores rank position)

---

## 2. Pairwise Losses

Compare **pairs of items** and learn which should rank higher.

### Hinge Loss (RankSVM)

$$\mathcal{L} = \sum_{(i,j)} \max(0, 1 - (s_i - s_j))$$

- Penalizes when relevant item $i$ doesn't score higher than less-relevant item $j$
- Hard margin — no gradient when margin is satisfied

---

### Pairwise Logistic Loss (RankNet)

$$\mathcal{L} = \sum_{(i,j)} \log(1 + e^{-(s_i - s_j)})$$

- Smooth, differentiable version of hinge loss
- Used in neural ranking models
- Foundation for LambdaRank

---

### Bayesian Personalized Ranking (BPR)

$$\mathcal{L} = -\sum_{(u,i,j)} \log \sigma(s_{ui} - s_{uj})$$

Where:
- $u$ = user, $i$ = positive item, $j$ = negative item
- $\sigma$ = sigmoid

**Widely used in recommender systems** with implicit feedback (clicks, views, purchases).

---

✅ Directly optimizes ordering  
✅ More aligned with ranking metrics than pointwise  
❌ Doesn't consider full list structure  
❌ $O(n^2)$ pairs — expensive at scale

---

## 3. Listwise Losses

Operate on the **entire ranked list**. Best alignment with metrics like NDCG.

### ListNet

Uses top-1 probability from Plackett-Luce model:

$$P_\phi(i) = \frac{e^{s_i}}{\sum_j e^{s_j}}$$

$$\mathcal{L} = -\sum_i P_y(i) \log P_\phi(i)$$

Where $P_y$ uses true relevance labels as scores.

---

### Softmax Cross-Entropy (Listwise CE)

$$\mathcal{L} = -\sum_i y_i \log \frac{e^{s_i}}{\sum_j e^{s_j}}$$

**Practical trick** — convert graded labels to gains:

$$y_i \leftarrow \frac{2^{r_i} - 1}{\sum_j (2^{r_j} - 1)}$$

This directly mirrors the NDCG gain function.

---

### LambdaRank / LambdaMART ⭐

**Key insight**: Instead of defining a loss, define **gradients directly** weighted by metric improvement.

The gradient for item $i$ is:

$$\lambda_i = \sum_{j: y_i > y_j} |\Delta \text{NDCG}_{ij}| \cdot \frac{\partial \mathcal{L}_{\text{RankNet}}}{\partial s_i}$$

Where $|\Delta \text{NDCG}_{ij}|$ is how much NDCG changes if items $i$ and $j$ swap positions.

**Implication**:
```
4 vs 0 swap at position 1 → HUGE gradient
3 vs 2 swap at position 100 → tiny gradient
```

This is exactly the behavior you want for search ranking.

> **LambdaMART** = LambdaRank gradients + Gradient Boosted Trees (XGBoost/LightGBM)

✅ Best alignment with NDCG  
✅ Handles graded labels natively  
✅ Production standard for classical LTR  
❌ More complex implementation

---

### ApproxNDCG / SoftNDCG

Differentiable approximation of NDCG:

$$\text{NDCG} = \frac{1}{\text{IDCG}} \sum_i \frac{2^{r_i} - 1}{\log_2(\pi_i + 1)}$$

Approximated by replacing hard sort $\pi_i$ with soft approximation using temperature $\tau$:

$$\hat{\pi}_i(\tau) = 1 + \sum_{j \neq i} \sigma\left(\frac{s_j - s_i}{\tau}\right)$$

✅ Directly differentiable NDCG  
✅ Works with standard backprop

---

## 4. Contrastive · Triplet · InfoNCE

These are **representation learning losses** that implicitly enforce ranking in embedding space. Critical for modern retrieval.

---

### Contrastive Loss

$$\mathcal{L} = y \cdot d^2 + (1-y) \cdot \max(0, m - d)^2$$

Where:
- $d = \|f(x_i) - f(x_j)\|_2$ — Euclidean distance between embeddings
- $y = 1$ if similar pair, $y = 0$ if dissimilar
- $m$ = margin hyperparameter

**Behavior**:
- Positive pair ($y=1$): minimize distance
- Negative pair ($y=0$): push distance beyond margin $m$

✅ Simple, interpretable  
❌ Only 1 negative at a time — slow convergence  
❌ Sensitive to margin choice

---

### Triplet Loss

$$\mathcal{L} = \max\left(0,\ d(a, p) - d(a, n) + m\right)$$

Where:
- $a$ = anchor
- $p$ = positive (same class/relevant)
- $n$ = negative (different class/irrelevant)

**Enforces**: $d(a, p) < d(a, n) - m$

i.e., anchor should be strictly closer to positive than negative by margin $m$.

#### Negative Mining Strategies

| Strategy | Description | Trade-off |
|---|---|---|
| Random | Random negatives | Fast but weak signal |
| Hard | Closest negative | Strong signal, risk collapse |
| Semi-hard | Outside margin but closest | **Best balance** |
| Batch-all | All valid triplets in batch | Comprehensive but slow |
| Batch-hard | Hardest per anchor in batch | Efficient, strong |

✅ Encodes relative ordering  
✅ Works well for fine-grained embedding tasks  
❌ Requires careful negative mining  
❌ Slow convergence vs InfoNCE

---

### InfoNCE Loss ⭐ (Most Important)

The **modern standard** for contrastive learning and retrieval.

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(x_i, x_i^+) / \tau)}{\sum_{j=1}^{N} \exp(\text{sim}(x_i, x_j) / \tau)}$$

Where:
- $x_i^+$ = positive sample for anchor $x_i$
- $x_j$ = all samples in batch (including negatives)
- $\tau$ = temperature hyperparameter (typically 0.05–0.1)
- $\text{sim}(\cdot, \cdot)$ = cosine similarity or dot product

#### Key Insights

**1. It's a softmax classification problem**:
> "Among all items in the batch, identify the positive one"

**2. In-batch negatives** — you get $N-1$ free negatives per query:
```
Batch size 256 → 255 negatives per query
Batch size 2048 → 2047 negatives per query
```

**3. Temperature $\tau$ controls sharpness**:
- Low $\tau$ → sharper distribution, harder negatives
- High $\tau$ → smoother, easier optimization

**4. Relationship to other losses**:
- 1 positive + 1 negative → reduces to **pairwise logistic (RankNet)**
- Many negatives → behaves like **listwise ranking**

#### Special Cases

| Setting | Equivalent to |
|---|---|
| $N=2$ (1 neg) | Pairwise logistic loss |
| Large $N$ | Listwise ranking |
| $\tau \to 0$ | Hard max (ranking SVM) |

#### Used In
- **DPR** (Dense Passage Retrieval)
- **CLIP** (image-text alignment)
- **SimCLR / MoCo** (self-supervised learning)
- **Sentence-BERT** (semantic similarity)
- All modern bi-encoder retrieval models

✅ Scales naturally with batch size  
✅ No explicit negative mining needed  
✅ More stable than triplet loss  
✅ State of the art for retrieval  
❌ Requires large batches for best performance  
❌ Assumes one positive per anchor

---

### Comparison: Contrastive vs Triplet vs InfoNCE

| Aspect | Contrastive | Triplet | InfoNCE |
|---|---|---|---|
| Negatives per step | 1 | 1 | $N-1$ (batch) |
| Stability | Medium | Low-Medium | High |
| Negative mining | Needed | Critical | Optional |
| Scalability | Limited | Limited | Excellent |
| Modern usage | Rare | Moderate | **Default** |
| Best for | Small metric learning | Controlled datasets | Large-scale retrieval |

> **Rule of thumb**: Use InfoNCE as default. Fall back to triplet only when you need explicit control over negatives with small datasets.

---

## 5. Ordinal Regression Losses

For tasks with **ordered labels** (1–5 relevance, 1–5 stars) where class distance matters.

> See dedicated note: [[Ordinal Regression Loss]]

### Why Not Plain Cross-Entropy?

Plain CE treats classes as unordered. Predicting label `1` when truth is `2` gets the same penalty as predicting `5`. Ordinal losses fix this.

---

### Cumulative Link Model (Proportional Odds)

$$P(y \leq k \mid x) = \sigma(\theta_k - \mathbf{w}^\top x), \quad k = 1, \ldots, K-1$$

- $\theta_1 < \theta_2 < \ldots < \theta_{K-1}$: learned threshold parameters
- Decompose into $K-1$ binary problems

$$\mathcal{L} = -\sum_{k=1}^{K-1} \left[ \mathbf{1}[y \leq k] \log P(y \leq k) + \mathbf{1}[y > k] \log(1-P(y \leq k)) \right]$$

---

### CORN — Conditional Ordinal Regression Neural Network ⭐

Models **conditional probabilities** instead of cumulative:

$$P(y \geq k \mid y \geq k-1, x)$$

For $K$ classes, use $K-1$ independent binary MLP heads:

$$\hat{p}_k = \sigma(\mathbf{w}_k^\top \phi(x) + b_k), \quad k = 2, \ldots, K$$

**Training subset trick**: Train head $k$ only on samples where $y \geq k-1$:

$$\mathcal{D}_k = \{(x_i, y_i) : y_i \geq k-1\}$$

$$\mathcal{L}_k = -\frac{1}{|\mathcal{D}_k|} \sum_{i \in \mathcal{D}_k} \left[ \mathbf{1}[y_i \geq k] \log \hat{p}_k + \mathbf{1}[y_i < k] \log(1-\hat{p}_k) \right]$$

$$\mathcal{L}_{\text{CORN}} = \sum_{k=2}^{K} \mathcal{L}_k$$

**Inference — chain the probabilities**:

$$P(y \geq k \mid x) = \prod_{j=2}^{k} \hat{p}_j(x)$$

$$P(y = k \mid x) = P(y \geq k) - P(y \geq k+1)$$

$$\hat{y} = 1 + \sum_{k=2}^{K} \mathbf{1}[\hat{p}_k > 0.5]$$

---

### OR-NN — Ordinal Regression Neural Network

Simpler variant with **shared weights** and $K-1$ learned biases:

$$\hat{p}_k = \sigma(\mathbf{w}^\top x + b_k), \quad b_1 > b_2 > \ldots > b_{K-1}$$

$$\mathcal{L} = -\sum_{k=1}^{K-1} \left[ \mathbf{1}[y > k] \log \hat{p}_k + \mathbf{1}[y \leq k] \log(1-\hat{p}_k) \right]$$

| | CORN | OR-NN |
|---|---|---|
| Weights | Separate per head | Shared |
| Training sets | Conditional subsets | All samples |
| Theoretical rigor | Higher | Lower |
| Implementation | Medium | Simple |

---

### Earth Mover's Distance (EMD / Wasserstein-1)

$$\mathcal{L}_{\text{EMD}} = \sum_{k=1}^{K-1} \left| \sum_{j=1}^{k} \hat{P}(j) - \sum_{j=1}^{k} P(j) \right|$$

Penalizes predictions proportionally to **ordinal distance** — predicting 1 when truth is 5 costs much more than predicting 4.

---

### Ordinal Loss Comparison

| Method | Calibrated | Respects Order | Complexity | Best For |
|---|---|---|---|---|
| Cross-Entropy | Yes | No | Low | Unordered classes |
| MSE | No | Implicit | Lowest | Quick baseline |
| Cumulative Link | Yes | Yes | Low | Classic stats models |
| OR-NN | Yes | Yes | Low | Simple neural |
| **CORN** | Yes | Yes | Medium | **Deep models (recommended)** |
| EMD | Yes | Yes | Medium | Distribution alignment |

---

## 6. Cross-Encoder vs Bi-Encoder — Loss Alignment

### Architecture Recap

```
Cross-Encoder:
  Input:  [CLS] query [SEP] document [SEP]
  Output: single relevance score
  → Full token-level interaction
  → Best accuracy, slowest

Bi-Encoder (Dual Encoder):
  Input A: query → embedding q ∈ ℝ^d
  Input B: document → embedding d ∈ ℝ^d
  Score:   sim(q, d) = q · d
  → No cross-attention
  → Scalable to millions of docs
```

---

### Loss Alignment by Architecture

#### Bi-Encoder → Contrastive Losses

| Scenario | Recommended Loss |
|---|---|
| Large-scale retrieval | **InfoNCE (default)** |
| In-batch training | Multiple Negatives Ranking Loss |
| Small dataset / controlled negatives | Triplet Loss |
| Distance-based metric learning | Contrastive Loss |

**Why InfoNCE fits bi-encoder perfectly**:
1. Encode query **once**, compare to many docs via dot product
2. In-batch negatives = free $N-1$ negatives per query
3. Scales effortlessly with batch size

---

#### Cross-Encoder → Classification / Ranking Losses

| Scenario | Recommended Loss |
|---|---|
| Binary relevance | **BCE (default)** |
| Multi-candidate reranking | Softmax CE (listwise) |
| Pair preferences | RankNet |
| Graded labels | CORN ordinal / Softmax CE |
| Optimize NDCG | LambdaRank |

---

### Why InfoNCE is Awkward for Cross-Encoders

Cross-encoder + InfoNCE means:

```
For each query:
  Run full transformer on (q, d1) → score1
  Run full transformer on (q, d2) → score2
  ...
  Run full transformer on (q, dN) → scoreN
  Apply softmax
```

**Problems**:

1. **No shared computation** — must recompute full transformer for every pair
2. **No in-batch negative benefit** — can't reuse embeddings across queries
3. **Equivalent to softmax CE** — you're just doing listwise cross-entropy anyway

> Cross-encoder + InfoNCE ≈ Cross-encoder + softmax CE (just more expensive)

**Exception**: Using softmax CE over a small candidate set (top-10 reranking) is valid and common — this is listwise training, not true InfoNCE.

---

### Two-Stage Production Architecture

```
Stage 1: Retrieval
  Model: Bi-encoder
  Loss:  InfoNCE
  Speed: Fast (ANN search)
  Scale: Millions of docs

Stage 2: Reranking
  Model: Cross-encoder
  Loss:  BCE or Softmax CE
  Speed: Slower (full attention)
  Scale: Top 100–1000 docs
```

---

### Decision Flowchart

```
Do you need to search millions of docs?
├── YES → Bi-encoder + InfoNCE
└── NO (reranking top-k) → Cross-encoder + BCE / Softmax CE

Do you have graded labels (0–4)?
├── Cross-encoder → Softmax CE with gain weights / CORN
└── Bi-encoder → InfoNCE (binary pos/neg still works)

Do you care about NDCG?
├── Classical LTR → LambdaMART
└── Neural reranker → Softmax CE with NDCG-weighted labels
```

---

## 7. Why Not Regression for Ranking?

### The Core Problem

Regression optimizes: $|\hat{y} - y|$

Ranking needs: $s^+ > s^-$

**These are not the same objective.**

---

### Concrete Failure Case

```
Ground truth:
  d1 = 5 (highly relevant)
  d2 = 0 (irrelevant)

Model A (good):
  scores: [4.9, 0.1] → MSE small ✅, ranking correct ✅

Model B (bad):
  scores: [0.6, 0.5] → MSE small ✅, ranking WRONG ❌
```

Regression cannot strongly penalize Model B.

---

### Problems with MSE for Ranking

| Problem | Explanation |
|---|---|
| No ordering enforcement | Optimizes absolute values, not relative order |
| Equal spacing assumption | Assumes $5-4 = 2-1$ (not always true) |
| Metric mismatch | Optimizes MSE, evaluated on NDCG |
| Top-K blindness | Treats position 1 same as position 100 |

---

### When Regression IS Acceptable

| Use Case | Why OK |
|---|---|
| Graded labels with meaningful scale | Scale is semantically consistent |
| Score calibration needed | Want $\hat{y} \approx$ actual probability |
| Knowledge distillation | Teacher provides continuous scores |
| Quick baseline | Simple to implement and debug |

---

### Regression vs Ranking Losses

| Loss | Learns Ordering | Calibrated Scores | Good for Ranking |
|---|---|---|---|
| MSE | No | Yes | Weak |
| BCE | Partial | Yes | Better |
| Pairwise | Yes | No | Strong |
| InfoNCE | Yes | No | Best (retrieval) |
| LambdaRank | Yes | No | Best (LTR) |
| Softmax CE | Yes | Partial | Best (neural) |

---

## 8. Graded Relevance (0–4 / 1–5 Labels)

When labels have **ordered meaning** and you want to optimize NDCG.

---

### Top Choices

#### 🥇 LambdaRank / LambdaMART

Best for classical LTR and when NDCG is your primary metric.

Gradient for item $i$:

$$\lambda_i = \sum_{j: y_i > y_j} |\Delta\text{NDCG}_{ij}| \cdot \frac{-1}{1 + e^{s_i - s_j}}$$

The $|\Delta\text{NDCG}_{ij}|$ weighting means:
- Swapping label 4 with label 0 at top position → huge gradient
- Swapping label 3 with label 2 at bottom → tiny gradient

---

#### 🥈 Listwise Softmax CE with Gain Weights

Best for deep neural cross-encoders.

```python
gains = 2**labels - 1          # NDCG-style gains
soft_labels = gains / gains.sum()
loss = -( soft_labels * log_softmax(scores) ).sum()
```

Naturally handles multiple relevance levels and aligns with NDCG.

---

#### 🥉 Weighted Pairwise Loss

Fallback when listwise is too complex.

$$\mathcal{L} = \sum_{(i,j): y_i > y_j} |y_i - y_j| \cdot \log(1 + e^{-(s_i - s_j)})$$

Weight $|y_i - y_j|$ ensures:
- 4 vs 0 pair → weight 4 (high)
- 3 vs 2 pair → weight 1 (low)

---

#### ⚠️ CORN Ordinal Head

Best when you want **calibrated probabilities** over relevance grades.

```
Input: [CLS] embedding
→ 4 binary MLP heads (for 5 classes)
→ Conditional probabilities
→ Chain → class probabilities
```

---

### Decision Table for Graded Labels

| System Type | Best Loss | Metric |
|---|---|---|
| Production search (classical LTR) | LambdaMART | NDCG@10 |
| Deep cross-encoder reranker | Softmax CE + gain weights | NDCG@10 |
| Calibrated score output | CORN ordinal | NDCG + Spearman |
| Simple baseline | Weighted pairwise | NDCG@10 |
| Score regression only | MSE | Spearman ρ |

---

### What to Avoid with Graded Labels

| Loss | Why Avoid |
|---|---|
| Plain BCE | Collapses to binary, loses grade info |
| Plain InfoNCE | Only pos/neg, no grade signal |
| Unweighted MSE | Treats all grade errors equally |

---

## 9. Final Cheat Sheet

```
RETRIEVAL (bi-encoder, millions of docs)
  └── InfoNCE / Multiple Negatives Ranking Loss

RERANKING (cross-encoder, top-100)
  ├── Binary labels → BCE
  ├── Graded labels → Softmax CE with gain weights
  └── Calibrated probs → CORN ordinal head

CLASSICAL LTR (tabular/GBDT)
  └── LambdaMART

EMBEDDING / METRIC LEARNING
  ├── Default → InfoNCE
  ├── Small dataset → Triplet (semi-hard mining)
  └── Distance-based → Contrastive

GRADED RELEVANCE (0–4)
  ├── Neural → Softmax CE with gain weights
  ├── Classical → LambdaMART
  └── Calibration needed → CORN

PRODUCTION SYSTEM
  ├── Stage 1 (retrieval): Bi-encoder + InfoNCE
  └── Stage 2 (reranking): Cross-encoder + BCE / Softmax CE
```

---

## 10. Key References

### Foundational Papers

1. **RankNet** — Burges et al. (2005) — *Learning to Rank Using Gradient Descent*
2. **LambdaRank** — Burges et al. (2006) — *Learning to Rank with Nonsmooth Cost Functions*
3. **LambdaMART** — Burges (2010) — *From RankNet to LambdaRank to LambdaMART*
4. **ListNet** — Cao et al. (2007) — *Learning to Rank: From Pairwise Approach to Listwise Approach*
5. **BPR** — Rendle et al. (2009) — *BPR: Bayesian Personalized Ranking from Implicit Feedback*

### Contrastive / InfoNCE

6. **InfoNCE** — Oord et al. (2018) — *Representation Learning with Contrastive Predictive Coding* — https://arxiv.org/abs/1807.03748
7. **SimCLR** — Chen et al. (2020) — *A Simple Framework for Contrastive Learning* — https://arxiv.org/abs/2002.05709
8. **DPR** — Karpukhin et al. (2020) — *Dense Passage Retrieval for Open-Domain QA* — https://arxiv.org/abs/2004.04906

### Ordinal Regression

9. **CORN** — Shi et al. (2021) — *Deep Neural Networks for Rank Consistent Ordinal Regression* — https://arxiv.org/abs/2111.08851
10. **OR-NN** — Niu et al. (2016) — *Ordinal Regression with Multiple Output CNN* (CVPR 2016)
11. **McCullagh (1980)** — *Regression Models for Ordinal Data*

### Differentiable Ranking

12. **ApproxNDCG** — Qin et al. (2010) — *A General Approximation Framework for Direct Optimization of IR Measures*
13. **NeuralSort** — Grover et al. (2019) — *Stochastic Optimization of Sorting Networks* — https://arxiv.org/abs/1903.08850

---

*Last updated: 2026-06-15*  
*Tags: #ml #ranking #loss-functions #retrieval #reranking #embeddings #ltr*