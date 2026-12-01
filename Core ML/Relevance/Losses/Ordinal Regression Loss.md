# Ordinal Regression Loss: A Technical Writeup

## Motivation

Standard classification treats classes as **unordered** (cat vs dog vs car). But many real-world tasks have **ordered** classes:

- Relevance: `Irrelevant < Fair < Good < Excellent`
- Ratings: `1 star < 2 star < 3 star < 4 star < 5 star`
- Severity: `Low < Medium < High < Critical`

Using plain cross-entropy on ordered labels ignores the **rank structure** — predicting label `1` when truth is `2` should be penalized less than predicting label `5`. Ordinal regression captures this.

---

## Problem Setup

Let:
- $x \in \mathbb{R}^d$ — input feature vector (e.g. `[CLS]` embedding)
- $y \in \{1, 2, \ldots, K\}$ — ordinal label with $K$ ordered classes
- Goal: learn $f(x) \to \hat{y}$ that respects the ordering

---

## 1. Classic Ordinal Regression (Proportional Odds Model)

### Cumulative Link Model

Instead of predicting $P(y = k)$ directly, model the **cumulative probabilities**:

$$P(y \leq k \mid x) = \sigma(\theta_k - \mathbf{w}^\top x), \quad k = 1, \ldots, K-1$$

where:
- $\theta_1 < \theta_2 < \ldots < \theta_{K-1}$ are **learned threshold/bias parameters** (one per boundary)
- $\mathbf{w}$ is the **shared weight vector**
- $\sigma$ is the sigmoid function

The class probabilities are then recovered as:

$$P(y = k \mid x) = P(y \leq k \mid x) - P(y \leq k-1 \mid x)$$

with boundary conditions $P(y \leq 0) = 0$ and $P(y \leq K) = 1$.

### Loss

Negative log-likelihood of the cumulative model:

$$\mathcal{L}_{\text{cumulative}} = -\sum_{k=1}^{K-1} \left[ \mathbf{1}[y \leq k] \log P(y \leq k) + \mathbf{1}[y > k] \log(1 - P(y \leq k)) \right]$$

This decomposes the $K$-class problem into **$K-1$ binary classification problems** at each threshold boundary.

---

## 2. CORN — Conditional Ordinal Regression Neural Network

### Key Idea

Instead of modeling $P(y \leq k)$ directly, CORN models **conditional probabilities**:

$$P(y \geq k \mid y \geq k-1, x)$$

i.e. given you've already exceeded rank $k-1$, what's the probability of exceeding rank $k$?

### Architecture

For $K$ classes, CORN uses $K-1$ **binary output neurons**, each with its own MLP head on top of the shared encoder:

$$\hat{p}_k = \sigma\left(\mathbf{w}_k^\top \phi(x) + b_k\right), \quad k = 2, \ldots, K$$

where $\phi(x)$ is the shared representation (e.g. `[CLS]` token), and each $\hat{p}_k$ estimates:

$$\hat{p}_k \approx P(y \geq k \mid y \geq k-1, x)$$

### Training Subset Trick

For each rank threshold $k$, CORN trains **only on samples where $y \geq k-1$** (i.e. the conditioning set). This ensures the conditional probabilities are estimated on the correct support.

Formally, let $\mathcal{D}_k = \{(x_i, y_i) : y_i \geq k-1\}$, then:

$$\mathcal{L}_k = -\frac{1}{|\mathcal{D}_k|} \sum_{i \in \mathcal{D}_k} \left[ \mathbf{1}[y_i \geq k] \log \hat{p}_k(x_i) + \mathbf{1}[y_i < k] \log(1 - \hat{p}_k(x_i)) \right]$$

Total CORN loss:

$$\mathcal{L}_{\text{CORN}} = \sum_{k=2}^{K} \mathcal{L}_k$$

### Inference: Recovering Class Probabilities

The joint cumulative probability is obtained by **chaining** the conditional probabilities:

$$P(y \geq k \mid x) = \prod_{j=2}^{k} \hat{p}_j(x)$$

And individual class probabilities:

$$P(y = k \mid x) = P(y \geq k \mid x) - P(y \geq k+1 \mid x)$$

with $P(y \geq 1) = 1$ and $P(y \geq K+1) = 0$.

### Predicted Label

$$\hat{y} = \arg\max_k P(y = k \mid x)$$

or equivalently, count how many thresholds are exceeded:

$$\hat{y} = 1 + \sum_{k=2}^{K} \mathbf{1}[\hat{p}_k > 0.5]$$

---

## 3. OR-NN — Ordinal Regression Neural Network (Niu et al.)

A simpler but popular variant. Uses **one weight vector** $\mathbf{w}$ and **$K-1$ bias terms** $b_1 > b_2 > \ldots > b_{K-1}$ (monotonicity enforced):

$$\hat{p}_k = \sigma(\mathbf{w}^\top x + b_k), \quad k = 1, \ldots, K-1$$

where $\hat{p}_k \approx P(y \geq k+1 \mid x)$.

Loss is sum of binary cross-entropies across all $K-1$ thresholds:

$$\mathcal{L}_{\text{OR-NN}} = -\sum_{k=1}^{K-1} \left[ \mathbf{1}[y > k] \log \hat{p}_k + \mathbf{1}[y \leq k] \log(1 - \hat{p}_k) \right]$$

**Difference from CORN:** OR-NN uses all samples for every threshold (no conditioning/subsetting). CORN is theoretically more principled but OR-NN is simpler to implement.

---

## 4. MSE as a Naive Baseline

A common shortcut — treat ordinal labels as continuous and use:

$$\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

**Works surprisingly well** when the label scale is roughly linear. But:
- Does not produce calibrated probabilities
- Implicitly assumes equal spacing between classes
- Can be dominated by large errors at extremes

---

## 5. Earth Mover's Distance (EMD) Loss

Also called **Wasserstein-1 loss** on discrete distributions. Given predicted distribution $\hat{P}$ and true one-hot $P$:

$$\mathcal{L}_{\text{EMD}} = \sum_{k=1}^{K-1} \left| \sum_{j=1}^{k} \hat{P}(j) - \sum_{j=1}^{k} P(j) \right|$$

This penalizes predictions proportionally to **how far they are in ordinal space** — predicting class 1 when truth is 5 incurs much higher loss than predicting class 4.

---

## Comparison Summary

| Method | Models | Calibrated Probs | Respects Order | Complexity |
|---|---|---|---|---|
| Cross-Entropy | $P(y=k)$ | Yes | No | Low |
| Cumulative Link | $P(y \leq k)$ | Yes | Yes | Low |
| OR-NN | $P(y \geq k)$ shared $w$ | Yes | Yes | Low |
| CORN | $P(y \geq k \mid y \geq k-1)$ | Yes | Yes | Medium |
| MSE | scalar $\hat{y}$ | No | Implicit | Lowest |
| EMD | full $\hat{P}$ | Yes | Yes | Medium |

---

## Application to Relevance Reranking (1–5 Scale)

For a `Query | Item` cross-encoder:
~~~
Input: [CLS] query [SEP] item_title brand category attributes [SEP]  
|  
Encoder (e.g. ModernBERT-large)  
|  
[CLS] embedding in R^768  
|  
CORN Head: 4 binary MLP heads (K-1 = 4 for K=5 classes)  
|  
p_hat_2, p_hat_3, p_hat_4, p_hat_5 -> P(y=1)...P(y=5)
~~~

Training signal:
- Human-labeled relevance judgments on `(query, item)` pairs rated 1–5
- CORN loss over 4 binary tasks with conditional subsets

Inference:
- Output `P(y=k)` for ranking or threshold to get hard label
- For re-ranking: use `E[y_hat] = sum_k k * P(y=k)` as a continuous score

---

## Key References

1. **CORN**: Shi et al. — *Deep Neural Networks for Rank Consistent Ordinal Regression* (2021) — https://arxiv.org/abs/2111.08851
2. **OR-NN**: Niu et al. — *Ordinal Regression with Multiple Output CNN for Age Estimation* (CVPR 2016)
3. **Cumulative Link Models**: McCullagh (1980) — *Regression Models for Ordinal Data*
4. **EMD Loss**: Hou et al. — *Squared Earth Mover's Distance-based Loss for Training Deep Neural Networks* (2016)