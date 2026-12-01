# 📚 State-of-the-Art Loss Functions for Bi-Encoder Training

> **Scope**: Beyond InfoNCE/ListNet/KL — covering modern SOTA losses used in leading retrieval and embedding models.
> **Context**: All losses operate on independently encoded query/document embeddings scored via dot product or cosine similarity.

---

## Table of Contents

1. [[#Quick Taxonomy]]
2. [[#Multiple Negatives Ranking Loss (MNR)]]
3. [[#Cached Contrastive Loss (GradCache)]]
4. [[#ANCE — Approximate Nearest Neighbor NCE]]
5. [[#SimCSE — Dropout as Data Augmentation]]
6. [[#CoCondenser — Unsupervised Corpus-Aware Pre-training]]
7. [[#AnglE Loss]]
8. [[#Matryoshka Representation Loss (MRL)]]
9. [[#MEDI — Multi-Task Embedding with Instructions]]
10. [[#RetroMAE]]
11. [[#FLOPS Regularization (for Sparse Models)]]
12. [[#Margin MSE — Distillation via Score Margins]]
13. [[#RankCSE]]
14. [[#Full Comparison Table]]
15. [[#Decision Guide]]
16. [[#Key References]]

---

## Quick Taxonomy

```
Bi-Encoder Losses (SOTA Landscape)
│
├── Contrastive / Ranking
│   ├── MNR (Multiple Negatives Ranking)       ← practical default
│   ├── ANCE                                   ← hard negative mining
│   ├── Cached Contrastive (GradCache)         ← large batch trick
│   └── AnglE                                  ← angle-optimized similarity
│
├── Self-Supervised / Augmentation-based
│   ├── SimCSE (dropout augmentation)          ← unsupervised SOTA
│   ├── CoCondenser (MLM + contrastive)        ← pre-training
│   └── RetroMAE (masked autoencoding)         ← pre-training
│
├── Multi-Granularity
│   └── Matryoshka Representation Loss (MRL)   ← flexible dim embeddings
│
├── Distillation-based
│   ├── Margin MSE                             ← teacher score margins
│   └── Listwise KL (covered in prev note)
│
├── Multi-Task
│   └── MEDI / INSTRUCTOR                      ← instruction-following embeddings
│
└── Regularization
    └── FLOPS (sparse models)
```

---

## 1. Multiple Negatives Ranking Loss (MNR)

### What It Is

The **practical workhorse** of bi-encoder training. Used in Sentence-BERT, GTE, BGE, and virtually every modern embedding model.

It is InfoNCE with a specific **asymmetric in-batch negative strategy** — optimized for (query, positive) pairs without explicit negatives.

### Loss Function

Given a batch of $B$ pairs $\{(q_i, d_i^+)\}_{i=1}^{B}$:

$$\mathcal{L}_{\text{MNR}} = \frac{1}{B} \sum_{i=1}^{B} -\log \frac{\exp(s(q_i, d_i^+) / \tau)}{\sum_{j=1}^{B} \exp(s(q_i, d_j^+) / \tau)}$$

Every other query's positive becomes a **free negative** for query $i$.

### With Hard Negatives

Extend to include $K$ explicit hard negatives per query:

$$\mathcal{L}_{\text{MNR+HN}} = \frac{1}{B} \sum_{i=1}^{B} -\log \frac{\exp(s_i^+ / \tau)}{\exp(s_i^+ / \tau) + \sum_{j \neq i}^{B} \exp(s_{ij} / \tau) + \sum_{k=1}^{K} \exp(s_{ik}^- / \tau)}$$

Denominator now has:
- $B-1$ in-batch negatives
- $K$ explicit hard negatives

### Scale Effect

The more negatives, the better the bound on mutual information:

$$I(q; d^+) \geq \log(B + K) - \mathcal{L}_{\text{MNR+HN}}$$

### Key Properties

✅ Simplest to implement — only needs positive pairs  
✅ No explicit negative labels required  
✅ Scales naturally with batch size  
✅ Used in: **Sentence-BERT, GTE, BGE, E5, all-mpnet**  
❌ In-batch false negatives can hurt  
❌ Diminishing returns after batch size ~2048

---

## 2. Cached Contrastive Loss (GradCache)

### The Problem It Solves

InfoNCE/MNR benefits from **large batches** (more negatives = better MI bound).  
But GPU memory limits batch size — you can't fit 4096 pairs in memory.

**GradCache** decouples embedding computation from loss computation:

```
Standard training:
  Forward(q1,...,qB, d1,...,dB) → Loss → Backward
  GPU must hold all activations for all B pairs ❌ memory explosion

GradCache:
  Step 1: Forward(q1,...,qB) → cache q embeddings (no grad)
  Step 2: Forward(d1,...,dB) → cache d embeddings (no grad)
  Step 3: Compute loss on cached embeddings (cheap)
  Step 4: Backward through embeddings → accumulate grads
  Step 5: Backward through encoder with accumulated grads
```

### Mathematical Formulation

Same loss as InfoNCE/MNR — the difference is purely **computational**:

$$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}$$

But computed in **mini-chunks** $m \ll B$ for memory efficiency.

The key insight — gradients w.r.t. embeddings factorize:

$$\frac{\partial \mathcal{L}}{\partial \hat{q}_i} = \frac{1}{\tau} \left( \hat{d}_i^+ \cdot (P_\phi(d_i^+ | q_i) - 1) + \sum_{j \neq i} \hat{d}_j \cdot P_\phi(d_j | q_i) \right)$$

This can be computed after encoding without storing full encoder activations.

### Memory vs Batch Size Trade-off

```
Standard InfoNCE, batch=256:   ~16GB GPU
GradCache, effective batch=4096: ~16GB GPU  ← same memory, 16x more negatives
```

### Key Properties

✅ **Enables 10–100× larger effective batch sizes**  
✅ Same loss as InfoNCE — no approximation  
✅ Drop-in replacement for standard contrastive training  
✅ Used in: **DPR-large scale, E5-mistral, GTE-Qwen**  
❌ More complex implementation  
❌ Slower wall-clock time (multiple forward passes)

---

## 3. ANCE — Approximate Nearest Neighbor NCE

### Core Idea

Standard InfoNCE uses **random or in-batch negatives** which are usually easy.  
ANCE continuously refreshes negatives using **the current model's own hard negatives**.

### Algorithm

```
Initialize: train with BM25 or random negatives

Loop:
  1. Build ANN index with current encoder
  2. For each query q_i:
       hard_neg_i = top-K retrieved by encoder \ known positives
  3. Train for M steps using:
       L = InfoNCE(q_i, d_i+, hard_neg_i)
  4. Refresh ANN index every N steps
  Repeat until convergence
```

### Loss Function

$$\mathcal{L}_{\text{ANCE}} = -\log \frac{e^{s(q, d^+)/\tau}}{e^{s(q, d^+)/\tau} + \sum_{k=1}^{K} e^{s(q, d_k^-)/\tau}}$$

Where $d_k^- = \text{top-K}_{\text{ANN}}(q) \setminus \text{relevant}(q)$.

### Why It Works

```
Random negative: s(q, d-) = 0.1   ← trivially separated
BM25 negative:   s(q, d-) = 0.4   ← moderate challenge
ANCE negative:   s(q, d-) = 0.68  ← near-miss, maximum learning signal
```

Harder negatives → larger gradients → faster convergence.

### Asynchronous Refresh

Full index refresh is expensive. Use **async refresh**:

```
Main process: trains model
Side process: rebuilds index with slightly stale model weights
```

Stale negatives are still useful — they remain hard even if not perfectly up-to-date.

### Key Properties

✅ **Strongest known negative mining strategy**  
✅ Continuously adapts to model improvement  
✅ Used in: **ANCE, RocketQA, AR2, SPLADE**  
❌ Requires periodic full-corpus encoding (expensive)  
❌ Risk of false negatives in unlabeled corpora  
❌ Complex pipeline (ANN index + async training)

---

## 4. SimCSE — Simple Contrastive Sentence Embeddings

### The Key Insight

You don't need labeled data to train good embeddings.  
**Dropout itself is a powerful data augmentation** for contrastive learning.

### Unsupervised SimCSE

Pass the **same sentence twice** through the encoder with different dropout masks:

```
x ──► Encoder(dropout=0.1) ──► z1   ← augmented view 1
x ──► Encoder(dropout=0.1) ──► z2   ← augmented view 2

Treat (z1, z2) as a positive pair
All other sentences in batch as negatives
```

$$\mathcal{L}_{\text{SimCSE-unsup}} = -\log \frac{e^{\text{sim}(z_i^1, z_i^2)/\tau}}{\sum_{j=1}^{B} e^{\text{sim}(z_i^1, z_j^2)/\tau}}$$

### Why Dropout Works as Augmentation

Standard dropout creates a **distribution over encodings** for each input.  
Two forward passes sample two points from this distribution.  
The contrastive loss encourages the distribution to be **tight** (low variance) around a central representation.

Without contrastive objective: anisotropic embedding space (all vectors clustered, low uniformity)  
With SimCSE: uniform, high-rank embedding space

### Supervised SimCSE

Uses NLI data: (premise, entailment, contradiction) triplets:

$$\mathcal{L}_{\text{SimCSE-sup}} = -\log \frac{e^{\text{sim}(q, d^+)/\tau}}{e^{\text{sim}(q, d^+)/\tau} + e^{\text{sim}(q, d^-)/\tau} + \sum_{j} e^{\text{sim}(q, d_j^{\text{batch}})/\tau}}$$

Hard negative $d^-$ = contradiction sentence (semantically opposite).

### Alignment and Uniformity Analysis

SimCSE paper introduced two key metrics for embedding quality:

$$\mathcal{L}_{\text{align}} = \mathbb{E}_{(x,x^+) \sim p_{\text{pos}}} \left[ \|f(x) - f(x^+)\|^2 \right]$$

$$\mathcal{L}_{\text{uniform}} = \log \mathbb{E}_{x,y \sim p_{\text{data}}} \left[ e^{-2\|f(x)-f(y)\|^2} \right]$$

- **Alignment**: positive pairs should be close (low = good)
- **Uniformity**: embeddings should be spread on hypersphere (low = good)

Good embeddings minimize both simultaneously.

### Key Properties

✅ **No labeled data needed** (unsupervised version)  
✅ Simple — just double forward pass  
✅ Strong unsupervised SOTA on STS benchmarks  
✅ Used in: **SimCSE, E5, many sentence transformers**  
❌ Dropout augmentation may be task-specific  
❌ Supervised version requires NLI data

---

## 5. CoCondenser — Corpus-Aware Pre-training

### The Problem

Standard BERT/RoBERTa pre-training (MLM) doesn't prepare the `[CLS]` token for **retrieval**.  
The model learns word-level representations, not passage-level.

### Solution: Add Contrastive Loss on Top of MLM

$$\mathcal{L}_{\text{CoCondenser}} = \mathcal{L}_{\text{MLM}} + \lambda \cdot \mathcal{L}_{\text{contrastive}}$$

Where the contrastive loss operates on **`[CLS]` embeddings of passage spans**:

```
Long document → sample two spans s1, s2 from same doc
                → treat as positive pair
                → other docs' spans as negatives
```

$$\mathcal{L}_{\text{contrastive}} = -\log \frac{e^{\text{sim}(\text{CLS}(s_1), \text{CLS}(s_2))/\tau}}{\sum_j e^{\text{sim}(\text{CLS}(s_1), \text{CLS}(s_j))/\tau}}$$

### Why It Works

MLM alone: CLS token is not meaningful (contextual word representations)  
CoCondenser: CLS token learns to summarize **entire passage meaning**

This creates a better **starting point** for fine-tuning retrieval models.

### Key Properties

✅ Better initialization for retrieval fine-tuning  
✅ No labeled retrieval data needed  
✅ Compatible with any contrastive fine-tuning after  
✅ Used in: **CoCondenser, LaPraDoR**  
❌ Requires pre-training compute (expensive)  
❌ Domain-specific — need target corpus

---

## 6. AnglE Loss

### The Problem with Cosine Similarity

Standard InfoNCE with cosine similarity suffers from **saturation**:

$$\text{cosine}(u, v) = \frac{u \cdot v}{\|u\| \|v\|} \in [-1, 1]$$

When embeddings are well-separated, cosine similarity saturates near ±1.  
Gradients become **vanishingly small** → slow convergence in late training.

### Solution: Optimize Angle in Complex Space

AnglE maps embeddings to **complex space** and optimizes the **angle** between vectors:

$$\text{AnglE-sim}(u, v) = 1 - \frac{2}{\pi} \arccos\left(\text{cosine}(u, v)\right)$$

Or equivalently, using the **arctangent** formulation:

$$f(u, v) = \sin\left(\frac{\pi}{2} \cdot \text{cosine}(u, v)\right)$$

This maps the saturation region to a region with **larger gradients**.

### Loss Function

$$\mathcal{L}_{\text{AnglE}} = -\log \frac{e^{\lambda \cdot f(q, d^+) / \tau}}{\sum_j e^{\lambda \cdot f(q, d_j) / \tau}}$$

Where $\lambda$ is a scaling factor and $f$ is the angle-transformed similarity.

### Gradient Comparison

```
cosine = 0.95  →  cosine gradient ≈ 0.01   (saturated)
cosine = 0.95  →  AnglE gradient ≈ 0.31   (18× larger)
```

AnglE maintains **meaningful gradients** even when embeddings are nearly aligned.

### Key Properties

✅ Solves cosine saturation problem  
✅ Faster convergence in late training  
✅ Drop-in replacement for cosine similarity  
✅ Used in: **AnglE-BERT, UAE-Large-V1** (top MTEB models)  
❌ Slightly more complex than plain cosine  
❌ Scaling factor $\lambda$ needs tuning

---

## 7. Matryoshka Representation Loss (MRL)

### The Core Idea

Standard embeddings are trained at a **fixed dimensionality** (e.g., 768 or 1536).  
If you want a smaller embedding (e.g., 128d for faster search), you must retrain from scratch.

**MRL trains a single model that works at multiple dimensionalities simultaneously** — like Russian nested dolls.

### Loss Function

Train the model to produce good embeddings at dimensions $m \in \mathcal{M} = \{8, 16, 32, 64, 128, 256, 512, 1024\}$:

$$\mathcal{L}_{\text{MRL}} = \sum_{m \in \mathcal{M}} c_m \cdot \mathcal{L}(W_m \cdot z_{1:m})$$

Where:
- $z_{1:m}$ = first $m$ dimensions of the full embedding $z \in \mathbb{R}^D$
- $W_m \in \mathbb{R}^{m \times m}$ = optional linear projection (often identity)
- $c_m$ = weight for dimension $m$ (usually uniform: $c_m = 1$)
- $\mathcal{L}$ = any contrastive loss (InfoNCE, MNR, etc.)

### Training Process

```
Encoder → z ∈ ℝ^1536

Simultaneously optimize:
  L(z[0:8])     ← 8d embedding must work
  L(z[0:16])    ← 16d embedding must work
  L(z[0:32])    ← 32d embedding must work
  ...
  L(z[0:1536])  ← full embedding
```

The first dimensions are forced to be **most informative** since they carry all lower-dim losses.

### Dimension vs Performance Trade-off

```
Model:  text-embedding-3-large (OpenAI MRL)

Dim    MTEB Score    Speed (vs 1536d)
1536   64.6          1×
256    62.0          6×
64     59.1          24×
```

Minimal performance loss at much smaller dimensions.

### Key Properties

✅ **Single model, multiple precisions**  
✅ Enables adaptive retrieval (coarse → fine in stages)  
✅ Used in: **OpenAI text-embedding-3, GTE-Qwen, Cohere Embed v3**  
✅ Compatible with any base contrastive loss  
❌ Slightly higher training compute (multiple loss terms)  
❌ Early dimensions may underfit if $\mathcal{M}$ is too aggressive

---

## 8. MEDI / INSTRUCTOR — Multi-Task Instruction-Tuned Embeddings

### The Problem

A single embedding model trained on one task (e.g., retrieval) may underperform on other tasks (e.g., classification, clustering, paraphrase detection).

### Solution: Task-Conditioned Embeddings

Prepend a **task instruction** to every input, then train on diverse tasks with InfoNCE:

```
Retrieval:
  query = "Represent the query for retrieval: {query text}"
  doc   = "Represent the passage for retrieval: {doc text}"

Classification:
  input = "Represent the sentence for sentiment classification: {text}"

Similarity:
  input = "Represent the sentence for semantic similarity: {text}"
```

### Loss Function

Standard InfoNCE/MNR per task, summed across $T$ tasks:

$$\mathcal{L}_{\text{MEDI}} = \sum_{t=1}^{T} w_t \cdot \mathcal{L}_{\text{InfoNCE}}^{(t)}$$

Where each task $t$ has its own (query, positive, negative) triplets and instruction prefix.

### Why Instructions Help

The instruction shifts the **attention pattern** in the encoder:

- Retrieval instruction → attend to topical relevance
- Classification instruction → attend to sentiment/category signals
- Similarity instruction → attend to paraphrase patterns

Same weights, different behavior per task.

### Key Properties

✅ **One model for many tasks**  
✅ State of the art on MTEB multi-task benchmarks  
✅ Used in: **INSTRUCTOR, E5-mistral, GTE-Qwen2, NV-Embed**  
❌ Requires diverse training data across tasks  
❌ Inference requires correct instruction prefix  
❌ Sensitive to instruction phrasing

---

## 9. RetroMAE

### Pre-training Bi-Encoders from Scratch

RetroMAE is a **pre-training objective** specifically designed for dense retrieval encoders.

### Architecture

```
Encoder:  Standard BERT-style transformer
Decoder:  Single-layer transformer (very lightweight)

Input:    masked passage (masking rate: 50–70%) → encoder → [CLS] embedding
Reconstruct: original passage from [CLS] alone via decoder
```

### Loss Function

$$\mathcal{L}_{\text{RetroMAE}} = -\sum_{i \in \mathcal{M}} \log P(x_i \mid z_{\text{CLS}}, x_{\setminus \mathcal{M}})$$

Where:
- $\mathcal{M}$ = masked token positions
- $z_{\text{CLS}}$ = compressed representation from encoder
- $x_{\setminus \mathcal{M}}$ = visible tokens fed to decoder

The encoder is forced to compress **full passage semantics** into `[CLS]`.

### Enhanced Decoding

Use **different masking rates** for encoder and decoder:

```
Encoder input: 15% masked  (easy → good contextual encoding)
Decoder input: 85% masked  (hard → forces [CLS] to carry full meaning)
```

This asymmetric masking creates a **strong bottleneck** at `[CLS]`.

### Key Properties

✅ Better `[CLS]` representations for retrieval than standard MLM  
✅ No labeled data needed  
✅ Used in: **RetroMAE, BGE-base initialization**  
❌ Pre-training cost  
❌ Only useful as initialization — still needs fine-tuning

---

## 10. Margin MSE — Distillation via Score Margins

### Core Idea

Instead of distilling the full score distribution (KL divergence), distill only the **margin between positive and negative scores**:

$$\text{margin}_{\text{teacher}}(q, d^+, d^-) = f_T(q, d^+) - f_T(q, d^-)$$

Train bi-encoder to reproduce this margin:

$$\mathcal{L}_{\text{MarginMSE}} = \left( (s(q, d^+) - s(q, d^-)) - (f_T(q, d^+) - f_T(q, d^-)) \right)^2$$

### Why Margins Instead of Raw Scores?

Raw cross-encoder scores are not calibrated across different (query, doc) pairs.  
Margins are **relative** and more consistent.

```
Teacher scores for query A:
  d1+ = 0.95, d1- = 0.3  → margin = 0.65

Teacher scores for query B:
  d2+ = 0.7, d2- = 0.1   → margin = 0.6

MarginMSE: train student to match 0.65 and 0.6
KL:        train student to match full distributions (harder to calibrate)
```

### Multi-Negative Extension

With $K$ negatives per positive:

$$\mathcal{L}_{\text{MarginMSE}} = \frac{1}{K} \sum_{k=1}^{K} \left( (s^+ - s_k^-) - (f_T^+ - f_{T,k}^-) \right)^2$$

### Key Properties

✅ Simple to implement  
✅ Robust to teacher score scale differences  
✅ Works with any cross-encoder teacher  
✅ Used in: **TASB, augSBERT, GPL**  
❌ Only uses pairwise margins (loses full distribution info)  
❌ Weaker than KL when teacher is well-calibrated

---

## 11. FLOPS Regularization (Sparse Bi-Encoders)

### Context: SPLADE and Sparse Retrieval

Some bi-encoders produce **sparse lexical-semantic representations** (SPLADE) instead of dense vectors.  
Each document is represented as a weighted vocabulary vector:

$$d = \text{ReLU}(\log(1 + \text{MLM\_logits}))$$

The retrieval score is then:

$$s(q, d) = q \cdot d = \sum_{t \in V} q_t \cdot d_t$$

### FLOPS Regularization

To encourage **sparsity** (few nonzero dimensions), add a regularization term:

$$\mathcal{L}_{\text{FLOPS}} = \lambda \cdot \sum_{t \in V} \left( \frac{1}{B} \sum_{i=1}^{B} |q_{it}| \right)^2$$

This penalizes the **mean activation per dimension** — encourages most dimensions to be zero on average.

### Full Training Objective

$$\mathcal{L} = \mathcal{L}_{\text{InfoNCE}} + \lambda_q \cdot \mathcal{L}_{\text{FLOPS}}(Q) + \lambda_d \cdot \mathcal{L}_{\text{FLOPS}}(D)$$

### Key Properties

✅ Enables inverted-index retrieval (exact, fast)  
✅ Better interpretability (which terms activate?)  
✅ Used in: **SPLADE, SPLADE++, uniCOIL**  
❌ Only for sparse retrieval models  
❌ Regularization weight $\lambda$ needs careful tuning

---

## 12. RankCSE

### Core Idea

Combines **contrastive learning** with **listwise ranking consistency**:

1. Produce embeddings via standard contrastive loss (SimCSE-style)
2. Add a **rank consistency regularization** that enforces similar orderings across augmented views

### Loss Function

$$\mathcal{L}_{\text{RankCSE}} = \mathcal{L}_{\text{SimCSE}} + \alpha \cdot \mathcal{L}_{\text{rank-consistency}}$$

The rank consistency term:

$$\mathcal{L}_{\text{rank}} = \text{KL}\left( \text{softmax}(S^{(1)}/\tau) \| \text{softmax}(S^{(2)}/\tau) \right)$$

Where $S^{(1)}$ and $S^{(2)}$ are score matrices from two augmented views of the same batch.

**Intuition**: Two different dropout masks should produce **the same relative ordering** of documents.

### Key Properties

✅ Better ranking consistency than plain SimCSE  
✅ No additional labeled data  
✅ Helps in zero-shot retrieval scenarios  
❌ Extra hyperparameter $\alpha$  
❌ More compute than SimCSE

---

## Full Comparison Table

| Loss | Labeled Data | Graded Labels | Hard Negatives | Distillation | Pre-training | Key Strength |
|---|---|---|---|---|---|---|
| MNR | Positive pairs | No | Optional | No | No | Simplest, most used |
| GradCache | Positive pairs | No | Optional | No | No | Large effective batch |
| ANCE | Positive pairs | No | Yes (dynamic) | No | No | Best hard negatives |
| SimCSE | No (unsup) / NLI | No | In-batch | No | No | Unsupervised SOTA |
| CoCondenser | No (corpus) | No | In-batch | No | Yes | Better initialization |
| AnglE | Positive pairs | No | Optional | No | No | Solves cosine saturation |
| MRL | Positive pairs | No | Optional | No | No | Multi-dim flexibility |
| MEDI | Multi-task pairs | No | Optional | No | No | Task-conditioned |
| RetroMAE | No (MLM) | No | N/A | No | Yes | Best CLS pre-training |
| Margin MSE | Pos+neg pairs | No | Yes | Yes (teacher) | No | Simple distillation |
| KL Distill | Pos+neg lists | Yes | Yes | Yes (teacher) | No | Full distribution transfer |
| FLOPS | Positive pairs | No | Optional | No | No | Sparse retrieval |
| RankCSE | No (unsup) | No | In-batch | No | No | Rank consistency |

---

## Decision Guide

```
Starting from scratch (no labeled data)?
  ├── Have target corpus → CoCondenser or RetroMAE pre-training
  └── No corpus → SimCSE unsupervised

Have positive pairs only (query, relevant doc)?
  ├── Default → MNR (Multiple Negatives Ranking Loss)
  ├── Want larger effective batch → GradCache + MNR
  └── Want angle optimization → AnglE Loss

Have positive + negative pairs?
  ├── Default → MNR + Hard Negatives
  └── Want best hard negatives → ANCE pipeline

Have a cross-encoder teacher?
  ├── Want full distribution transfer → Listwise KL
  ├── Want simpler implementation → Margin MSE
  └── Combine both → α·InfoNCE + (1-α)·KL

Have graded relevance labels (0–4)?
  ├── Bi-encoder → ListNet with gain weights
  └── Still want contrastive → MNR with soft labels via KL

Need one model for many tasks?
  └── MEDI / INSTRUCTOR style with task instructions

Need flexible embedding dimensions?
  └── MRL on top of any base loss

Building sparse retrieval (SPLADE)?
  └── InfoNCE + FLOPS regularization

Production recommendation (best overall pipeline):
  Stage 1: RetroMAE or CoCondenser pre-training
  Stage 2: MNR + GradCache (large effective batch)
  Stage 3: ANCE hard negative mining
  Stage 4: KL distillation from cross-encoder teacher
  Loss:    α·MNR + (1-α)·KL with MRL wrapper
```

---

## Key References

### MNR / Sentence-BERT Family
1. **Sentence-BERT** — Reimers & Gurevych (2019) — https://arxiv.org/abs/1908.10084
2. **E5** — Wang et al. (2022) — *Text Embeddings by Weakly-Supervised Contrastive Pre-training* — https://arxiv.org/abs/2212.03533

### GradCache / Large Batch
3. **GradCache** — Gao et al. (2021) — *Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup* — https://arxiv.org/abs/2101.06983

### ANCE / Hard Negatives
4. **ANCE** — Xiong et al. (2020) — https://arxiv.org/abs/2007.00808
5. **RocketQA** — Qu et al. (2021) — https://arxiv.org/abs/2010.08191

### SimCSE / Self-Supervised
6. **SimCSE** — Gao et al. (2021) — https://arxiv.org/abs/2104.08821
7. **RankCSE** — Liu et al. (2023) — https://arxiv.org/abs/2305.16726

### Pre-training
8. **CoCondenser** — Gao & Callan (2021) — https://arxiv.org/abs/2108.05540
9. **RetroMAE** — Xiao et al. (2022) — https://arxiv.org/abs/2205.12035

### AnglE / Similarity Optimization
10. **AnglE** — Li & Li (2023) — *AnglE-Optimized Text Embeddings* — https://arxiv.org/abs/2309.12871

### Matryoshka
11. **MRL** — Kusupati et al. (2022) — *Matryoshka Representation Learning* — https://arxiv.org/abs/2205.13147

### Distillation
12. **Margin MSE / TASB** — Hofstätter et al. (2021) — https://arxiv.org/abs/2108.09007
13. **GPL** — Wang et al. (2021) — https://arxiv.org/abs/2112.09118

### Multi-Task / Instructions
14. **INSTRUCTOR** — Su et al. (2022) — https://arxiv.org/abs/2212.09741
15. **E5-mistral** — Wang et al. (2023) — https://arxiv.org/abs/2401.00368

### Sparse Retrieval
16. **SPLADE** — Formal et al. (2021) — https://arxiv.org/abs/2107.05720
17. **SPLADE++** — Formal et al. (2022) — https://arxiv.org/abs/2205.04733

---

*Last updated: 2026-06-15*
*Tags: #ml #retrieval #bi-encoder #loss-functions #infonce #mnr #ance #simcse #mrl #matryoshka #distillation #embeddings #dense-retrieval*