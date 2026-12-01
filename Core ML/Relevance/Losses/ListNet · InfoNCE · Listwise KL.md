# 📚 Bi-Encoder Training Losses: 
> **Scope**: Detailed mathematical treatment of the three key listwise losses used for training bi-encoder retrieval and ranking models.
> **Architecture context**: All losses below operate on **dot-product or cosine similarity scores** between independently encoded query and document embeddings.

---

## Table of Contents

1. [[#Architecture Recap]]
2. [[#Shared Notation]]
3. [[#ListNet Loss]]
4. [[#InfoNCE Loss]]
5. [[#Listwise KL Divergence Loss]]
6. [[#Deep Comparison]]
7. [[#Temperature — The Critical Hyperparameter]]
8. [[#Negative Sampling Strategies]]
9. [[#Hard Negatives — The Most Important Practical Decision]]
10. [[#Putting It All Together — Training Recipe]]
11. [[#PyTorch Reference Implementations]]
12. [[#Key References]]

---

## Architecture Recap

```
Bi-Encoder:

  Query q ──► Encoder_Q ──► q̂ ∈ ℝ^d
  Doc   d ──► Encoder_D ──► d̂ ∈ ℝ^d

  Similarity: s(q, d) = q̂ · d̂      (dot product)
                      = cosine(q̂, d̂) (normalized)

  At inference: ANN search over all d̂ vectors
```

Key constraint: **query and document are encoded independently** — no cross-attention.
This is what makes bi-encoders scalable but requires the loss to enforce good metric space structure.

---

## Shared Notation

| Symbol | Meaning |
|---|---|
| $q$ | Query |
| $d^+$ | Positive document (relevant to $q$) |
| $d^-_1, \ldots, d^-_K$ | Negative documents (irrelevant) |
| $s_i = s(q, d_i)$ | Similarity score for document $i$ |
| $\tau$ | Temperature hyperparameter |
| $N$ | Total number of documents in list/batch |
| $y_i$ | Relevance label for document $i$ (binary or graded) |
| $P$ | True distribution over documents |
| $Q$ | Model's predicted distribution |

---

## 1. ListNet Loss

### Origin

Proposed by **Cao et al. (2007)** in *Learning to Rank: From Pairwise to Listwise*.
One of the first **listwise** ranking losses — operates on the full ranked list.

---

### Core Idea

Instead of comparing individual scores or pairs, ListNet defines **probability distributions over permutations** and minimizes cross-entropy between them.

For tractability, it uses the **top-1 probability** from the **Plackett-Luce model**:

$$P_\phi(i \mid q) = \frac{e^{s_i / \tau}}{\sum_{j=1}^{N} e^{s_j / \tau}}$$

This is the probability that document $i$ is ranked **first** by the model.

Similarly, define the **target top-1 probability** from ground-truth labels $y_i$:

$$P_y(i \mid q) = \frac{e^{y_i / \tau_y}}{\sum_{j=1}^{N} e^{y_j / \tau_y}}$$

---

### Loss Function

$$\boxed{\mathcal{L}_{\text{ListNet}} = -\sum_{i=1}^{N} P_y(i) \log P_\phi(i)}$$

This is the **cross-entropy** between the target distribution $P_y$ and the model distribution $P_\phi$.

---

### Expansion

Substituting the softmax forms:

$$\mathcal{L}_{\text{ListNet}} = -\sum_{i=1}^{N} \frac{e^{y_i}}{\sum_j e^{y_j}} \cdot \log \frac{e^{s_i}}{\sum_j e^{s_j}}$$

$$= -\sum_{i=1}^{N} \frac{e^{y_i}}{\sum_j e^{y_j}} \cdot \left( s_i - \log \sum_j e^{s_j} \right)$$

$$= \log \sum_j e^{s_j} - \sum_{i=1}^{N} \frac{e^{y_i}}{\sum_j e^{y_j}} \cdot s_i$$

$$= \log \sum_j e^{s_j} - \mathbb{E}_{i \sim P_y}[s_i]$$

**Intuition**: Minimize the log-partition function while maximizing the expected score under the true relevance distribution.

---

### Special Case: Binary Labels

When $y_i \in \{0, 1\}$ with one positive:

$$P_y(i) = y_i \quad \text{(one-hot)}$$

$$\mathcal{L}_{\text{ListNet}} = -\log \frac{e^{s^+}}{\sum_j e^{s_j}}$$

👉 This reduces exactly to **InfoNCE** with $\tau = 1$.

---

### Special Case: Graded Labels (0–4)

Convert labels to **NDCG-style gains**:

$$y_i \leftarrow 2^{r_i} - 1$$

Then $P_y$ naturally upweights highly relevant documents, aligning the loss with NDCG.

---

### Gradient Analysis

$$\frac{\partial \mathcal{L}}{\partial s_i} = P_\phi(i) - P_y(i)$$

The gradient for document $i$ is the **difference between model probability and target probability**.

- If model underestimates a relevant doc: $P_\phi(i) < P_y(i)$ → negative gradient → increase $s_i$
- If model overestimates an irrelevant doc: $P_\phi(i) > P_y(i)$ → positive gradient → decrease $s_i$

This is the same gradient form as **standard softmax cross-entropy** — clean, stable, well-understood.

---

### Properties

✅ Operates on the full list simultaneously  
✅ Handles graded labels naturally  
✅ Smooth, convex (in scores)  
✅ Simple gradient — same as softmax CE  
❌ Top-1 approximation ignores full permutation structure  
❌ Doesn't directly optimize NDCG  
❌ All positions treated equally (position 1 = position 100)

---

## 2. InfoNCE Loss

### Origin

Proposed by **van den Oord et al. (2018)** in *Representation Learning with Contrastive Predictive Coding*.
Became the **de facto standard** for bi-encoder training after adoption in SimCLR, DPR, CLIP, and Sentence-BERT.

---

### Core Idea

Given a query $q$ and a batch of $N$ documents where exactly one ($d^+$) is the positive:

> **"Identify the positive document among all negatives"**

This is a $N$-way classification problem.

---

### Loss Function

$$\boxed{\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(s(q, d^+) / \tau)}{\sum_{j=1}^{N} \exp(s(q, d_j) / \tau)}}$$

Where the sum runs over $1$ positive + $N-1$ negatives.

---

### In-Batch Negative Formulation

In practice with batch size $B$, each query $q_i$ uses all other queries' documents as negatives:

$$\mathcal{L}_i = -\log \frac{\exp(s_{ii} / \tau)}{\sum_{j=1}^{B} \exp(s_{ij} / \tau)}$$

$$\mathcal{L}_{\text{InfoNCE}} = \frac{1}{B} \sum_{i=1}^{B} \mathcal{L}_i$$

Where $s_{ij} = s(q_i, d_j)$ and $s_{ii}$ is the positive pair score.

This gives a **score matrix** $S \in \mathbb{R}^{B \times B}$ and the loss is cross-entropy with identity targets:

```
Target:
  q1 → d1 ✓
  q2 → d2 ✓
  q3 → d3 ✓

Score matrix S:
       d1    d2    d3
  q1 [0.9,  0.1,  0.2]   ← softmax → cross-entropy with [1,0,0]
  q2 [0.1,  0.8,  0.3]   ← softmax → cross-entropy with [0,1,0]
  q3 [0.2,  0.1,  0.7]   ← softmax → cross-entropy with [0,0,1]
```

---

### Relationship to Mutual Information

InfoNCE is a **lower bound on mutual information** between $q$ and $d^+$:

$$I(q; d^+) \geq \log N - \mathcal{L}_{\text{InfoNCE}}$$

As $N \to \infty$, the bound becomes tighter.

**Implication**: More negatives → better MI estimation → stronger representation learning.

---

### Relationship to Other Losses

| Setting | Equivalent Loss |
|---|---|
| $N = 2$ (1 positive, 1 negative) | Pairwise logistic (RankNet) |
| $N \to \infty$, uniform negatives | Noise Contrastive Estimation (NCE) |
| $\tau \to 0$ | Hard ranking SVM |
| Soft labels on positives | ListNet |
| KL target distribution | Listwise KL |

---

### Gradient Analysis

$$\frac{\partial \mathcal{L}}{\partial s(q, d_j)} = \begin{cases} P_\phi(d_j \mid q) - 1 & \text{if } d_j = d^+ \\ P_\phi(d_j \mid q) & \text{if } d_j \neq d^+ \end{cases}$$

Where $P_\phi(d_j \mid q) = \text{softmax}(s_j / \tau)$.

- **Positive**: gradient pushes score up proportional to how much model underestimates it
- **Negatives**: gradient pushes all negative scores down, weighted by model's current probability mass on them

**Hard negatives get larger gradients** — this is the key learning signal.

---

### Effect of Temperature $\tau$

$$P_\phi(d^+ \mid q) = \frac{e^{s^+ / \tau}}{e^{s^+ / \tau} + \sum_k e^{s^-_k / \tau}}$$

| $\tau$ | Effect | Risk |
|---|---|---|
| Very low (0.01) | Almost binary — only hardest negative matters | Unstable, collapse |
| Low (0.05) | Sharp distribution, strong signal from hard negatives | Need good negatives |
| Medium (0.1) | Balanced — default for most tasks | — |
| High (0.5) | Soft, gradient spread across all negatives | Slow convergence |
| Very high (1.0) | Nearly uniform distribution | Weak signal |

**Recommended starting point**: $\tau = 0.05$ for retrieval, $\tau = 0.1$ for general use.

---

### Symmetric InfoNCE (CLIP-style)

Compute loss in **both directions** and average:

$$\mathcal{L}_{\text{sym}} = \frac{1}{2}(\mathcal{L}_{q \to d} + \mathcal{L}_{d \to q})$$

Where:
$$\mathcal{L}_{d \to q} = \frac{1}{B} \sum_{j=1}^{B} -\log \frac{\exp(s_{jj}/\tau)}{\sum_i \exp(s_{ij}/\tau)}$$

✅ Uses each pair as both query-side and document-side positive  
✅ Doubles effective training signal  
✅ Used in CLIP, ALIGN, and most multimodal models

---

### Properties

✅ Simple — single positive per query  
✅ In-batch negatives = free, scalable  
✅ Stable training dynamics  
✅ State of the art for retrieval  
✅ Lower bound on mutual information  
❌ Assumes exactly **one positive** per query  
❌ In-batch negatives may be false negatives (if two docs are both relevant)  
❌ Doesn't use graded relevance natively  

---

## 3. Listwise KL Divergence Loss

### Core Idea

Instead of treating ranking as a classification problem (InfoNCE) or using cross-entropy between top-1 distributions (ListNet), **Listwise KL** directly minimizes the **KL divergence** between two full distributions over documents:

$$\boxed{\mathcal{L}_{\text{KL}} = D_{\text{KL}}(P_y \| P_\phi) = \sum_{i=1}^{N} P_y(i) \log \frac{P_y(i)}{P_\phi(i)}}$$

Where:
- $P_y$ = target distribution derived from labels
- $P_\phi$ = model's predicted distribution via softmax over scores

---

### Expanded Form

$$\mathcal{L}_{\text{KL}} = \sum_{i=1}^{N} P_y(i) \log P_y(i) - \sum_{i=1}^{N} P_y(i) \log P_\phi(i)$$

$$= -H(P_y) + \mathcal{L}_{\text{ListNet}}$$

Where $H(P_y) = -\sum_i P_y(i) \log P_y(i)$ is the entropy of the target distribution (a **constant** w.r.t. model parameters).

**Key result**:

$$\boxed{\mathcal{L}_{\text{KL}} = \mathcal{L}_{\text{ListNet}} + \text{const}}$$

> **Minimizing KL divergence is equivalent to minimizing ListNet loss** when the target distribution $P_y$ is fixed.

---

### But They Diverge When $P_y$ is Soft / Learned

The difference matters when:

1. **$P_y$ comes from a teacher model** (knowledge distillation)
2. **$P_y$ is a soft distribution** (not one-hot or label-derived)
3. **$P_y$ is updated during training**

In these cases, the constant $H(P_y)$ changes and the two losses are no longer equivalent.

---

### Target Distribution Construction

#### From Binary Labels (one positive)

$$P_y(i) = \begin{cases} 1 & i = \text{positive} \\ 0 & \text{otherwise} \end{cases}$$

→ KL reduces to InfoNCE

---

#### From Graded Labels

$$P_y(i) = \frac{2^{r_i} - 1}{\sum_j (2^{r_j} - 1)} \quad \text{(NDCG gains)}$$

Or softer version with temperature $\tau_y$:

$$P_y(i) = \frac{\exp(r_i / \tau_y)}{\sum_j \exp(r_j / \tau_y)}$$

---

#### From Teacher Model (Knowledge Distillation)

Most powerful variant. Use a **cross-encoder teacher** to produce soft labels:

$$P_y(i) = \text{softmax}\left(\frac{f_{\text{teacher}}(q, d_i)}{\tau_{\text{teacher}}}\right)$$

Then train bi-encoder student to minimize:

$$\mathcal{L}_{\text{KL}} = \sum_i P_y(i) \log \frac{P_y(i)}{P_\phi(i)}$$

This transfers the **full distribution** of the teacher, not just the top-1 prediction.

Used in:
- **SPLADE distillation**
- **ColBERT distillation**
- **GPL (Generative Pseudo-Labeling)**
- **RetroMAE**

---

### Forward vs Reverse KL

$$D_{\text{KL}}(P_y \| P_\phi) = \sum_i P_y(i) \log \frac{P_y(i)}{P_\phi(i)} \quad \text{(forward KL — used above)}$$

$$D_{\text{KL}}(P_\phi \| P_y) = \sum_i P_\phi(i) \log \frac{P_\phi(i)}{P_y(i)} \quad \text{(reverse KL)}$$

| | Forward KL | Reverse KL |
|---|---|---|
| Also called | M-projection | I-projection |
| Behavior | **Mean-seeking** — covers all modes of $P_y$ | **Mode-seeking** — concentrates on one mode |
| Penalty | Heavy penalty when $P_\phi(i) = 0$ but $P_y(i) > 0$ | Heavy penalty when $P_\phi(i) > 0$ but $P_y(i) = 0$ |
| For ranking | **Preferred** — ensures relevant docs get nonzero probability | Risky — may collapse to single doc |

**Always use forward KL** $D_{\text{KL}}(P_y \| P_\phi)$ for ranking/retrieval.

---

### Gradient Analysis

$$\frac{\partial \mathcal{L}_{\text{KL}}}{\partial s_i} = P_\phi(i) - P_y(i)$$

Identical to ListNet gradient — same update rule.

The difference between KL and ListNet is **only in what $P_y$ represents**:
- ListNet: $P_y$ from label-derived softmax (fixed)
- KL distillation: $P_y$ from teacher model (richer signal)

---

### Properties

✅ Naturally handles **soft/graded targets**  
✅ Best choice for **knowledge distillation**  
✅ Works with **teacher-student training**  
✅ Equivalent to ListNet for fixed label distributions  
❌ Requires a well-calibrated $P_y$ (garbage in, garbage out)  
❌ Forward KL can be unstable if $P_y$ has sharp peaks  
❌ Teacher inference overhead if using model-based $P_y$

---

## 4. Deep Comparison

### Mathematical Relationships

```
One-hot P_y (binary labels):
  ListNet == InfoNCE == KL (all equivalent)

Soft P_y (graded labels, fixed):
  ListNet == KL (differ by constant H(P_y))
  InfoNCE ≠ (doesn't support soft targets)

Soft P_y (teacher model, dynamic):
  KL (most general)
  ListNet (if P_y fixed per batch)
  InfoNCE ✗ (not applicable)
```

---

### Side-by-Side

| Property | ListNet | InfoNCE | Listwise KL |
|---|---|---|---|
| **Label type** | Graded or binary | Binary (1 pos) | Any (soft/hard) |
| **Target distribution** | From labels via softmax | One-hot | Arbitrary $P_y$ |
| **Gradient form** | $P_\phi - P_y$ | $P_\phi - P_y$ | $P_\phi - P_y$ |
| **Negatives needed** | Full list | In-batch | Full list or batch |
| **Teacher distillation** | ✗ (not designed for) | ✗ | ✅ Native |
| **Graded labels** | ✅ | ✗ (binary only) | ✅ |
| **In-batch negatives** | ✅ | ✅ | ✅ |
| **Position-aware** | ✗ | ✗ | ✗ |
| **NDCG alignment** | Partial (with gain weights) | Weak | Strong (with teacher) |
| **Scalability** | High | Very High | High |
| **Implementation** | Simple | Simplest | Medium |
| **Best for** | Graded labels, LTR | Retrieval pre-training | Distillation |

---

### Unified View

All three losses share the **same gradient form**:

$$\frac{\partial \mathcal{L}}{\partial s_i} = P_\phi(i) - P_y(i)$$

They differ **only in how $P_y$ is constructed**:

```
InfoNCE:     P_y = one-hot on positive
ListNet:     P_y = softmax(labels / τ_y)
Listwise KL: P_y = any distribution (teacher / gains / custom)
```

This means:

> **Listwise KL is the most general form. InfoNCE and ListNet are special cases.**

---

## 5. Temperature — The Critical Hyperparameter

Temperature $\tau$ appears in all three losses and fundamentally controls training dynamics.

### In Model Distribution $P_\phi$

$$P_\phi(i) = \frac{e^{s_i / \tau}}{\sum_j e^{s_j / \tau}}$$

| $\tau$ | Distribution shape | Gradient behavior |
|---|---|---|
| → 0 | One-hot on argmax | Only hardest negative updated |
| 0.05 | Very sharp | Strong signal from near-misses |
| 0.1 | Sharp | Balanced — **most common choice** |
| 0.5 | Moderate | Signal spread across candidates |
| → ∞ | Uniform | No signal — all equal |

### In Target Distribution $P_y$ (ListNet / KL)

Separate temperature $\tau_y$ controls how **peaked** the label distribution is:

- Low $\tau_y$: only top-relevance docs matter → aggressive
- High $\tau_y$: all relevant docs weighted similarly → smoother

**Common practice**: Fix $\tau_y = 1$ (no temperature on labels) and only tune $\tau$ on model scores.

### Cosine Similarity Normalization

When using **cosine similarity** (L2 normalized embeddings):

$$s_i = \frac{q \cdot d_i}{\|q\| \|d_i\|} \in [-1, 1]$$

Scores are naturally bounded, making temperature crucial:
- Without $\tau$: gradients too small (scores near 0)
- $\tau = 0.05$: effectively scales scores to $[-20, 20]$ range

---

## 6. Negative Sampling Strategies

The choice of negatives dramatically affects all three losses.

### Types of Negatives

#### In-Batch Negatives
Other queries' positives used as negatives for current query.

```
Batch: [(q1,d1+), (q2,d2+), (q3,d3+)]
q1's negatives: d2+, d3+
```

✅ Free — no extra computation  
✅ Scale with batch size  
❌ May be false negatives (d2+ might also be relevant to q1)  
❌ Usually easy negatives — may not be challenging enough

---

#### Random Corpus Negatives
Sample documents uniformly from corpus.

✅ Unbiased  
❌ Usually too easy — model learns little

---

#### BM25 Negatives
Documents ranked high by BM25 but not relevant.

✅ Lexically similar → harder than random  
✅ Forces model beyond lexical matching  
❌ May not challenge semantic understanding

---

#### Hard Negatives (from dense retriever)
Documents retrieved by current model but not relevant.

$$d^- = \arg\max_{d \notin \text{relevant}} s(q, d)$$

✅ **Most informative gradient signal**  
✅ Forces fine-grained discrimination  
❌ Risk of **false negatives** (actually relevant but unlabeled)  
❌ Requires periodic index refresh  
❌ Risk of **training collapse** if too hard too early

---

#### Curriculum Negatives
Start with easy negatives, gradually introduce harder ones.

```
Epoch 1-2: random negatives
Epoch 3-5: BM25 negatives
Epoch 6+:  hard negatives from dense retriever
```

✅ Stable training  
✅ Best final performance  
❌ More complex pipeline

---

### False Negative Problem

In large corpora, in-batch or hard negatives may actually be **relevant** to the query but unlabeled.

**Mitigations**:
1. **Denoised negatives**: filter out candidates with similarity above threshold
2. **Soft labels**: assign small positive weight rather than treating as hard negative
3. **ANCE** (Approximate Nearest Neighbor Negative Contrastive Estimation): periodically refresh negatives using updated model

---

## 7. Hard Negatives — The Most Important Practical Decision

This deserves special attention. Hard negative quality is often **more impactful than loss choice**.

### Effect on Loss Behavior

```
Easy negatives (random):
  s(q, d+) = 0.9
  s(q, d-) = 0.1
  Loss ≈ 0 (already well-separated)
  Gradient ≈ 0 (model learns nothing)

Hard negatives (retrieved):
  s(q, d+) = 0.72
  s(q, d-) = 0.68
  Loss is large
  Gradient is large → meaningful update
```

### Mining Strategies

#### ANCE (State of the Art)

1. Train initial model on random/BM25 negatives
2. Build ANN index over corpus embeddings
3. Retrieve top-k for each query → use as hard negatives
4. Retrain model
5. Refresh index → repeat

$$d^-_{\text{ANCE}} = \text{top-k retrieved by current model} \setminus \text{known positives}$$

#### Mixing Strategy (Recommended)

```python
negatives = [
    in_batch_negatives,      # free, diverse
    bm25_negatives,          # lexical challenge
    hard_negatives_ance,     # semantic challenge
]
# Mix ratio: 1 : 1 : 1 or tune per task
```

---

## 8. Putting It All Together — Training Recipe

### Stage 1: Pre-training / Warm-up

```
Loss:      InfoNCE (binary labels)
Negatives: In-batch + random
Batch:     Large (512–2048)
τ:         0.05–0.07
Epochs:    2–5
Goal:      Learn basic semantic structure
```

### Stage 2: Hard Negative Fine-tuning

```
Loss:      InfoNCE or Listwise KL
Negatives: ANCE hard negatives (refresh every epoch)
Batch:     256–512
τ:         0.05
Epochs:    5–10
Goal:      Fine-grained discrimination
```

### Stage 3: Distillation (Optional but Powerful)

```
Teacher:   Cross-encoder (e.g. ModernBERT-large)
Loss:      Listwise KL (forward KL)
P_y:       Teacher softmax scores over candidates
Negatives: Hard negatives from Stage 2
τ_teacher: 1.0
τ_student: 0.05
Goal:      Transfer cross-encoder understanding to bi-encoder
```

### Combined Loss (Common in Practice)

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{InfoNCE}} + (1-\alpha) \cdot \mathcal{L}_{\text{KL-distill}}$$

Where $\alpha \in [0.3, 0.7]$ balances between direct contrastive signal and teacher signal.

---

### Which Loss for Which Scenario

| Scenario | Recommended Loss | Notes |
|---|---|---|
| Pre-training from scratch | InfoNCE | Simplest, most stable |
| Binary labels, large corpus | InfoNCE | Default choice |
| Graded labels (0–4) | ListNet with gain weights | Convert labels to $P_y$ |
| Teacher distillation | Listwise KL | Best knowledge transfer |
| Combined labels + teacher | $\alpha$ InfoNCE + $(1-\alpha)$ KL | Tune $\alpha$ |
| Multi-positive per query | ListNet | InfoNCE assumes 1 positive |
| Domain adaptation | InfoNCE + hard negatives | ANCE pipeline |

---

## 9. PyTorch Reference Implementations

### InfoNCE

```python
import torch
import torch.nn.functional as F

def infonce_loss(query_emb, doc_emb, temperature=0.05):
    """
    query_emb: (B, d) — query embeddings
    doc_emb:   (B, d) — positive document embeddings (one per query)
    Returns scalar loss
    """
    # L2 normalize
    q = F.normalize(query_emb, dim=-1)
    d = F.normalize(doc_emb, dim=-1)

    # Score matrix (B, B) — s[i,j] = sim(q_i, d_j)
    scores = torch.matmul(q, d.T) / temperature

    # Targets: diagonal (each query matches its own doc)
    targets = torch.arange(scores.size(0), device=scores.device)

    # Cross-entropy loss
    loss = F.cross_entropy(scores, targets)
    return loss
```

---

### Symmetric InfoNCE (CLIP-style)

```python
def symmetric_infonce_loss(query_emb, doc_emb, temperature=0.05):
    q = F.normalize(query_emb, dim=-1)
    d = F.normalize(doc_emb, dim=-1)

    scores = torch.matmul(q, d.T) / temperature
    targets = torch.arange(scores.size(0), device=scores.device)

    loss_q2d = F.cross_entropy(scores, targets)
    loss_d2q = F.cross_entropy(scores.T, targets)

    return (loss_q2d + loss_d2q) / 2
```

---

### ListNet

```python
def listnet_loss(scores, labels, temperature_y=1.0, temperature_phi=0.05):
    """
    scores: (B, N) — model scores for B queries over N docs
    labels: (B, N) — relevance labels (binary or graded)
    """
    # Target distribution from labels
    p_y = F.softmax(labels / temperature_y, dim=-1)       # (B, N)

    # Model distribution
    log_p_phi = F.log_softmax(scores / temperature_phi, dim=-1)  # (B, N)

    # Cross-entropy: -sum(p_y * log_p_phi)
    loss = -(p_y * log_p_phi).sum(dim=-1).mean()
    return loss
```

---

### Listwise KL Divergence

```python
def listwise_kl_loss(scores, teacher_scores,
                     temperature_teacher=1.0,
                     temperature_student=0.05):
    """
    scores:         (B, N) — student bi-encoder scores
    teacher_scores: (B, N) — teacher cross-encoder scores
    """
    # Teacher distribution (target)
    p_y = F.softmax(teacher_scores / temperature_teacher, dim=-1)

    # Student distribution
    log_p_phi = F.log_softmax(scores / temperature_student, dim=-1)

    # KL divergence: sum(p_y * log(p_y / p_phi))
    # = sum(p_y * log_p_y) - sum(p_y * log_p_phi)
    # F.kl_div expects log-probabilities as input
    loss = F.kl_div(log_p_phi, p_y, reduction='batchmean')
    return loss
```

---

### Combined InfoNCE + KL Distillation

```python
def combined_loss(query_emb, doc_embs, teacher_scores,
                  alpha=0.5, temperature=0.05):
    """
    query_emb:      (B, d)
    doc_embs:       (B, N, d) — N docs per query (first is positive)
    teacher_scores: (B, N) — from cross-encoder
    """
    q = F.normalize(query_emb, dim=-1).unsqueeze(1)  # (B, 1, d)
    d = F.normalize(doc_embs, dim=-1)                 # (B, N, d)

    # Student scores
    scores = torch.bmm(q, d.transpose(1, 2)).squeeze(1) / temperature  # (B, N)

    # InfoNCE (first doc is positive)
    targets = torch.zeros(scores.size(0), dtype=torch.long,
                          device=scores.device)
    l_infonce = F.cross_entropy(scores, targets)

    # KL distillation
    l_kl = listwise_kl_loss(scores, teacher_scores, temperature_student=temperature)

    return alpha * l_infonce + (1 - alpha) * l_kl
```

---

## 10. Key References

### Foundational Papers

1. **ListNet** — Cao et al. (2007)  
   *Learning to Rank: From Pairwise Approach to Listwise Approach*  
   ICML 2007

2. **InfoNCE / CPC** — van den Oord et al. (2018)  
   *Representation Learning with Contrastive Predictive Coding*  
   https://arxiv.org/abs/1807.03748

3. **SimCLR** — Chen et al. (2020)  
   *A Simple Framework for Contrastive Learning of Visual Representations*  
   https://arxiv.org/abs/2002.05709

### Retrieval Applications

4. **DPR** — Karpukhin et al. (2020)  
   *Dense Passage Retrieval for Open-Domain Question Answering*  
   https://arxiv.org/abs/2004.04906

5. **ANCE** — Xiong et al. (2020)  
   *Approximate Nearest Neighbor Negative Contrastive Estimation for Dense Text Retrieval*  
   https://arxiv.org/abs/2007.00808

6. **Sentence-BERT** — Reimers & Gurevych (2019)  
   *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*  
   https://arxiv.org/abs/1908.10084

### Distillation

7. **GPL** — Wang et al. (2021)  
   *GPL: Generative Pseudo Labeling for Unsupervised Domain Adaptation*  
   https://arxiv.org/abs/2112.09118

8. **SPLADE distillation** — Formal et al. (2022)  
   *From Distillation to Hard Negative Sampling: Making Sparse Neural IR Models More Effective*  
   https://arxiv.org/abs/2205.04733

### Embedding Models Using These Losses

9. **GTE** — Li et al. (2023) — https://arxiv.org/abs/2407.19669
10. **BGE / M3-Embedding** — Chen et al. (2024) — https://arxiv.org/abs/2402.03216
11. **EmbeddingGemma** — Google (2025) — https://arxiv.org/abs/2509.20354
12. **Qwen3-Embedding** — Alibaba (2025) — https://huggingface.co/Qwen/Qwen3-Embedding

---

*Last updated: 2026-06-15*  
*Tags: #ml #retrieval #bi-encoder #loss-functions #infonce #listnet #kl-divergence #contrastive-learning #embeddings*