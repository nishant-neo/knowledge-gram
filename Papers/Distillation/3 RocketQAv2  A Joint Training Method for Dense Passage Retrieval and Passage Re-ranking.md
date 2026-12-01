## RocketQAv2: A Joint Training Method for Dense Passage Retrieval and Passage Re-ranking

| Field                                              | Details                                                                                                                                           |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Title**                                          | RocketQAv2: A Joint Training Method for Dense Passage Retrieval and Passage Re-ranking                                                            |
| **Authors**                                        | Ruiyang Ren\*, Yingqi Qu\*, Jing Liu, Wayne Xin Zhao†, Qiaoqiao She, Hua Wu†, Haifeng Wang, Ji-Rong Wen (Renmin University of China + Baidu Inc.) |
| **ArXiv**                                          | arXiv:2110.07367v2 \[cs.CL\] — 23 Apr 2023                                                                                                        |
| **Code**                                           | https://github.com/PaddlePaddle/RocketQA                                                                                                          |
| **\* Equal contribution, † Corresponding authors** |                                                                                                                                                   |

---

## 1. Problem Statement & Motivation

### 1.1 The Two-Stage Retrieve-then-Rerank Pipeline

Given a query $q$, the standard pipeline operates as:

```
Query q
   ↓
[Stage 1] Dense Retriever (Dual-Encoder / Bi-encoder)
   → retrieves k most relevant passages from M-passage corpus
   ↓
[Stage 2] Re-ranker (Cross-Encoder)
   → re-scores the k candidates, returns final ranked list
```

Both stages contribute to final performance, yet they have traditionally been trained **independently or alternately** (fix one, train the other), preventing true mutual improvement.

### 1.2 The Training Objective Mismatch Problem

| Module | Typical Training Objective | Approach |
|---|---|---|
| **Retriever (DE)** | In-batch negatives + hard negatives; maximize $P(\text{positive} \mid q)$ over candidate list | **Listwise** |
| **Re-ranker (CE)** | Pointwise or pairwise relevance scores | **Pointwise / Pairwise** |

This mismatch means a unified joint training objective cannot be trivially constructed. **RocketQAv2's solution:** unify both modules under the **same listwise training approach**, then exploit KL-divergence between their distributions for mutual distillation.

### 1.3 Core Contributions

1. **Dynamic Listwise Distillation** — first joint training of both retriever and re-ranker simultaneously, with parameters of both modules updated during distillation
2. **Hybrid Data Augmentation** — combines denoised and undenoised instances to produce diverse, hard-negative-rich training lists
3. **SOTA on MSMARCO and Natural Questions** — first to jointly train the full retrieve-then-rerank pipeline

---

## 2. Model Architectures

### 2.1 Dual-Encoder Retriever (DE)

Two separate dense encoders $E_P(\cdot)$ and $E_Q(\cdot)$ map passages and queries to $d$-dimensional embeddings. Similarity via dot product:

$$s_{\text{de}}(q, p) = E_Q(q)^\top \cdot E_P(p) \tag{1}$$

An index of all passage embeddings is precomputed for efficient ANN retrieval at query time.

**Backbone:** ERNIE-2.0 base (12-layer, BERT-like, with continual multi-task pre-training)
**Initialization:** Parameters from RocketQA dual-encoder (first step of RocketQA)

### 2.2 Cross-Encoder Re-ranker (CE)

Takes concatenated query and passage as input, inserts `[SEP]` between them:

```
Input: [CLS] query [SEP] passage [SEP]
```

The `[CLS]` token representation is fed into a learned linear function to produce the relevance score $s_{\text{ce}}(q, p)$.

**Backbone:** ERNIE-2.0 base
**Initialization:** Parameters from RocketQA cross-encoder (second step of RocketQA)

---

## 3. Dynamic Listwise Distillation

### 3.1 Listwise Score Normalization

Given a query $q$ and its candidate passage list $\mathcal{P}_q = \{p_{q,i}\}_{1 \leq i \leq m}$, compute raw relevance scores $S_{\text{de}}(q) = \{s_{\text{de}}(q,p)\}_{p \in \mathcal{P}_q}$ and $S_{\text{ce}}(q) = \{s_{\text{ce}}(q,p)\}_{p \in \mathcal{P}_q}$.

Normalize each into a **probability distribution over the candidate list** via softmax:

$$\tilde{s}_{\text{de}}(q, p) = \frac{e^{s_{\text{de}}(q,p)}}{\sum_{p' \in \mathcal{P}_q} e^{s_{\text{de}}(q,p')}} \tag{2}$$

$$\tilde{s}_{\text{ce}}(q, p) = \frac{e^{s_{\text{ce}}(q,p)}}{\sum_{p' \in \mathcal{P}_q} e^{s_{\text{ce}}(q,p')}} \tag{3}$$

These are the **relevance distributions** from the retriever and re-ranker respectively — both over the same candidate list.

### 3.2 KL-Divergence Distillation Loss (Retriever ← Re-ranker)

The retriever is trained to minimize the KL-divergence between its distribution and the re-ranker's distribution:

$$\mathcal{L}_{\text{KL}} = \sum_{q \in \mathcal{Q},\ p \in \mathcal{P}_q} \tilde{s}_{\text{de}}(q, p) \cdot \log \frac{\tilde{s}_{\text{de}}(q, p)}{\tilde{s}_{\text{ce}}(q, p)} \tag{4}$$

**Interpretation:** The re-ranker's distribution $\tilde{s}_{\text{ce}}$ acts as the soft-label target (analogous to Hinton's soft targets). The retriever learns to match this distribution — but crucially, the re-ranker's parameters are **also being updated** during training, making this a **dynamic** teacher.

### 3.3 Supervised Cross-Entropy Loss (Re-ranker ← Ground Truth)

The re-ranker is simultaneously supervised by ground-truth labels:

$$\mathcal{L}_{\text{sup}} = -\frac{1}{N} \sum_{q \in \mathcal{Q},\ p^+} \log \frac{e^{s_{\text{ce}}(q, p^+)}}{e^{s_{\text{ce}}(q, p^+)} + \sum_{p^-} e^{s_{\text{ce}}(q, p^-)}} \tag{5}$$

where $N$ = number of training instances, $p^+$ = positive passage, $p^-$ = negative passages in $\mathcal{P}_q$.

This is a **listwise cross-entropy** — the denominator sums over all passages in the candidate list, not just a single positive-negative pair.

### 3.4 Final Joint Training Objective

$$\mathcal{L}_{\text{final}} = \mathcal{L}_{\text{KL}} + \mathcal{L}_{\text{sup}} \tag{6}$$

**Data flow:**
- $\mathcal{L}_{\text{sup}}$ supervises the re-ranker with ground-truth labels → re-ranker improves
- $\mathcal{L}_{\text{KL}}$ transfers the improved re-ranker's knowledge to the retriever → retriever improves
- Better retriever → better candidates in $\mathcal{P}_q$ → better re-ranker training signal → cycle continues

### 3.5 Dynamic vs. Static Distillation — Key Distinction

| Aspect | Static Distillation (prior work) | Dynamic Listwise Distillation (RocketQAv2) |
|---|---|---|
| Teacher parameters | **Frozen** after initial training | **Updated** throughout joint training |
| Knowledge transfer | One-directional: re-ranker → retriever | **Bidirectional**: re-ranker ↔ retriever |
| Re-ranker optimization | Not optimized during distillation | Optimized jointly via $\mathcal{L}_{\text{sup}}$ |
| Distillation signal | Hard pseudo labels | **Soft relevance distributions** |
| Mutual improvement | ❌ Not possible | ✅ Adaptive mutual improvement |

---

## 4. Hybrid Data Augmentation

### 4.1 Why Data Augmentation is Critical

Listwise distillation requires the candidate list $\mathcal{P}_q$ to:
1. Contain **diverse instances** that represent the full corpus distribution
2. Include **hard negatives** — weak negatives are trivially distinguishable and provide no learning signal
3. Balance denoised (high-quality) and undenoised (noisy but diverse) instances

### 4.2 Augmentation Pipeline

```
Corpus
   ↓ Top-n retrieval via RocketQA Retriever
Retrieved Passages
   ├── [Undenoised Path]
   │     Random sampling → Undenoised Hard Negatives + Ground Truth Positives
   │
   └── [Denoised Path]
         RocketQA Re-ranker denoising:
         → Remove predicted negatives with low confidence
         → Keep Denoised Positives (high confidence positives)
         → Keep Denoised Hard Negatives (predicted negative with moderate confidence)
   ↓
Hybrid Training Data (both paths combined into $\mathcal{P}_q$)
```

### 4.3 Four Types of Instances in $\mathcal{P}_q$

| Instance Type | Source | Label |
|---|---|---|
| **Ground Truth Positive** | Annotated labels | Always $p^+$ |
| **Undenoised Hard Negative** | Random sample from retrieved passages | Hard $p^-$, may be mislabeled |
| **Denoised Positive** | Re-ranker high-confidence positive predictions | Additional $p^+$ |
| **Denoised Hard Negative** | Re-ranker moderate-confidence negative predictions | Clean hard $p^-$ |

**Why include both denoised and undenoised?** Denoised instances improve quality (clean labels), undenoised instances improve diversity (covers broader distribution). The combination better represents the full corpus passage distribution.

**Key finding:** In-batch negatives provide no improvement on top of hard negatives — the diversity from hard negatives is sufficient.

---

## 5. Training Procedure

### 5.1 Full Training Pipeline

```
Step 1: Initialize
  - Retriever ← RocketQA dual-encoder weights
  - Re-ranker ← RocketQA cross-encoder weights

Step 2: Hybrid Data Augmentation
  - Use RocketQA retriever + re-ranker to generate Pq for each query

Step 3: Dynamic Listwise Distillation
  - Jointly optimize both modules via Lfinal = LKL + Lsup
  - Both retriever and re-ranker parameters updated each step

Step 4: Inference
  - Apply retriever for first-stage candidate retrieval
  - Apply re-ranker for second-stage candidate ranking
```

### 5.2 Implementation Details

| Hyperparameter | Value |
|---|---|
| Framework | PaddlePaddle |
| Hardware | Up to 32 NVIDIA Tesla V100 (32GB) |
| Optimizer | Adam |
| Learning rate | $1e{-5}$ |
| Epochs | 3 |
| Batch size | 96 |
| Dropout (CE) | 0.1 |
| Positive:Hard Negative ratio (MSMARCO) | 1:127 |
| Positive:Hard Negative ratio (NQ) | 1:31 |

---

## 6. Datasets

| Dataset | Train Queries | Dev Queries | Test Queries | Corpus Size |
|---|---|---|---|---|
| **MSMARCO** | 502,939 | 6,980 | 6,837 | 8,841,823 passages |
| **Natural Questions (NQ)** | 58,812 | 6,515 | 3,610 | 21,015,324 passages |

**MSMARCO:** Queries from Bing search logs; passage ranking task derived from machine reading comprehension dataset.

**Natural Questions:** Real Google search queries; Wikipedia as passage corpus; DPR version used.

---

## 7. Evaluation Metrics

| Metric | Formula / Definition |
|---|---|
| **MRR@k** (Mean Reciprocal Rank) | $\text{MRR}@k = \frac{1}{\lvert Q \rvert} \sum_{q \in Q} \frac{1}{\text{rank of first positive passage}}$ (capped at $k$) |
| **Recall@k** | Proportion of queries for which top-$k$ retrieved passages contain at least one positive |

---

## 8. Results

### 8.1 Passage Retrieval Results (Table 2)

Selected comparison on MSMARCO Dev and NQ Test:

| Method | PLM | MSMARCO MRR@10 | MSMARCO R@50 | NQ R@5 | NQ R@20 | NQ R@100 |
|---|---|---|---|---|---|---|
| BM25 | — | 18.7 | 59.2 | — | 59.1 | 73.7 |
| DPR | BERT$_{\text{base}}$ | — | — | 78.4 | — | 85.4 |
| ANCE | RoBERTa$_{\text{base}}$ | 33.0 | — | — | 81.9 | 87.5 |
| ColBERT | BERT$_{\text{base}}$ | 36.0 | 82.9 | — | — | — |
| RocketQA | ERNIE$_{\text{base}}$ | 37.0 | 85.5 | 74.0 | 82.7 | 88.5 |
| PAIR | ERNIE$_{\text{base}}$ | 37.9 | **86.4** | 74.9 | 83.5 | **89.1** |
| **RocketQAv2** | ERNIE$_{\text{base}}$ | **38.8** | 86.2 | **75.1** | **83.7** | 89.0 |

**Key observations:**
- RocketQAv2 achieves highest MRR@10 (38.8) — dynamic listwise distillation helps ranking quality at top positions
- PAIR uses out-of-domain pre-training; RocketQAv2 uses only in-domain data yet matches or exceeds it
- Same backbone (ERNIE base) as DPR-E (32.5 MRR@10) but 6.3 point improvement → gains come from training method, not PLM

### 8.2 Passage Re-ranking Results (Table 3 — MSMARCO)

| Method | PLM | #Candidates | Retriever | MRR@10 |
|---|---|---|---|---|
| BM25 | — | — | — | 18.7 |
| ColBERT | BERT$_{\text{base}}$ | 1000 | BM25 | 34.9 |
| BERT$_{\text{large}}$ | BERT$_{\text{large}}$ | 1000 | BM25 | 36.5 |
| Multi-stage | BERT$_{\text{base}}$ | 1000 | BM25 | 39.0 |
| TFR-BERT | BERT$_{\text{large}}$ | 1000 | BM25 | 40.5 |
| RocketQA | ERNIE$_{\text{base}}$ | 50 | RocketQA | 40.9 |
| RocketQAv2 | ERNIE$_{\text{base}}$ | 50 | RocketQA | 41.8 |
| **RocketQAv2** | ERNIE$_{\text{base}}$ | **50** | **RocketQAv2 retriever** | **41.9** |

**Key finding:** Cascading RocketQAv2 re-ranker on top of RocketQAv2 retriever gives the best result (41.9) — the jointly trained pipeline synergizes. The re-ranker trained with BM25 candidates (1000) also achieves 40.1, competitive with models using larger PLMs.

---

## 9. Ablation Study (Table 4)

All variants evaluated on MSMARCO with 8 training instances per query:

| Method | MRR@10 | R@50 |
|---|---|---|
| **RocketQAv2 (full)** | **37.4** | **84.9** |
| w/ Static Distillation | 36.0 | 84.5 |
| w/ Pointwise (re-ranker) | 36.3 | 83.9 |
| w/o Denoised Instances | 36.3 | 84.9 |

### 9.1 Dynamic vs. Static Distillation

$\Delta$MRR@10 = **+1.4** (37.4 vs 36.0)

**Static distillation:** Re-ranker frozen; retriever receives knowledge in traditional KD manner. Performance drop confirms that allowing the re-ranker to adapt its distribution based on retriever feedback is essential — the static teacher becomes misaligned with the improving retriever.

### 9.2 Listwise vs. Pointwise Re-ranker Training

$\Delta$MRR@10 = **+1.1** (37.4 vs 36.3)

When the re-ranker uses pointwise loss, its relevance scores must be *normalized* (post-hoc listwise conversion) before being used to train the retriever. This mismatch between how scores are produced vs. how they're consumed degrades performance. A unified listwise objective produces distributions directly compatible with $\mathcal{L}_{\text{KL}}$.

### 9.3 Effect of Denoised Instances

$\Delta$MRR@10 = **+1.1** (37.4 vs 36.3), $\Delta$R@50 = 0

Denoised instances mainly improve top-rank precision (MRR@10) rather than recall (R@50). This makes sense: denoising removes false negatives that would otherwise mislead top-rank scoring, while recall depends more on coverage.

### 9.4 Effect of Number of Hard Negatives (Figure 4)

| Instances per Query | Retrieval MRR@10 | Re-ranking MRR@10 |
|---|---|---|
| 8 | ~36.4 | ~40.0 |
| 32 | ~36.9 | ~40.5 |
| 64 | ~37.2 | ~41.2 |
| 128 | ~37.7 | ~41.6 |
| 384 | ~38.4 | ~42.0 |

**Monotonic improvement** with more hard negatives — more instances better represent the full corpus distribution. The production MSMARCO setup uses 1:127 (positive:hard negative) ratio.

**No improvement from in-batch negatives** — hard negatives subsume the benefit.

---

## 10. Connection to Hinton KD Framework

RocketQAv2 is a **listwise, dynamic, bidirectional** extension of Hinton's distillation:

| Aspect | Hinton (2015) | RocketQAv2 |
|---|---|---|
| Teacher | Fixed large model | **Dynamically updating** re-ranker |
| Student | Fixed small model | **Dynamically updating** retriever |
| Transfer signal | Temperature-scaled softmax probabilities | Listwise-normalized relevance distributions |
| Loss | KL divergence (implicit via CE with soft targets) | **Explicit KL divergence** ($\mathcal{L}_{\text{KL}}$) + $\mathcal{L}_{\text{sup}}$ |
| Direction | One-way: teacher → student | **Two-way**: re-ranker ↔ retriever |
| Hard labels | Optional (weighted combination) | Always present via $\mathcal{L}_{\text{sup}}$ |
| Temperature | Controls softness of distribution | Implicit — softmax normalization over list |

### 10.1 The Listwise Softmax as Temperature-Free Distillation

Equations (2) and (3) apply **no explicit temperature** — normalizing over the candidate list naturally produces a soft distribution whose entropy depends on how spread out the raw scores are. A re-ranker that is uncertain (similar scores across passages) produces a high-entropy distribution → more information transferred to retriever. This is analogous to high-$T$ in Hinton.

---

## 11. Connection to Other Papers in This Reading List

### 11.1 vs. Shang et al. (Walmart, WWW '25)

| Dimension | Shang et al. | RocketQAv2 |
|---|---|---|
| Goal | Cross-encoder student that matches LLM teacher | Joint optimization of retriever + re-ranker |
| Distillation direction | LLM → BERT student | Re-ranker (CE) ↔ Retriever (DE) |
| Distillation signal | Margin-MSE on score differences | KL divergence on listwise distributions |
| Teacher frozen? | Yes — LLM generates pseudo-labels once | No — re-ranker updated throughout |
| Key insight | More unlabeled data → better student | Dynamic teacher + student better than static |

### 11.2 vs. Xia et al. (Meituan, WWW '26)

Both papers use KL-divergence-based alignment, but the Meituan paper uses it for **representation-level** alignment (InfoNCE on CLS vectors) within the same model, while RocketQAv2 uses it for **output distribution** alignment between two separate models.

### 11.3 Where RocketQAv2 Fits in the KD Taxonomy

```
Hinton 2015: Static, one-way, output-level, soft targets
     ↓
Hofstätter 2020 (Margin-MSE): Static, one-way, pairwise score-level
     ↓
RocketQAv2 2021: Dynamic, TWO-WAY, listwise distribution-level
     ↓
Shang 2025 (Walmart): Static, one-way, pairwise margin-level, massive scale
     ↓
Xia 2026 (Meituan/CRSD): Dynamic, one-way, representation-level, reasoning transfer
```

---

## 12. Quick Reference — Symbol Glossary

| Symbol | Meaning |
|---|---|
| $q$ | Query |
| $p$ | Passage (candidate document) |
| $p^+$ | Positive (relevant) passage |
| $p^-$ | Negative (irrelevant) passage |
| $\mathcal{P}_q$ | Instance list (candidate passage set) for query $q$ |
| $\mathcal{Q}$ | Query set |
| $M$ | Total corpus size (number of passages) |
| $k$ | Number of passages retrieved at Stage 1 |
| $m$ | Size of candidate list $\lvert \mathcal{P}_q \rvert$ |
| $E_P(\cdot)$ | Passage encoder (DE) |
| $E_Q(\cdot)$ | Query encoder (DE) |
| $s_{\text{de}}(q, p)$ | Dual-encoder raw similarity score (dot product) |
| $s_{\text{ce}}(q, p)$ | Cross-encoder raw relevance score |
| $\tilde{s}_{\text{de}}(q, p)$ | Listwise-normalized DE distribution |
| $\tilde{s}_{\text{ce}}(q, p)$ | Listwise-normalized CE distribution |
| $\mathcal{L}_{\text{KL}}$ | KL-divergence distillation loss (DE ← CE) |
| $\mathcal{L}_{\text{sup}}$ | Supervised listwise CE loss (CE ← ground truth) |
| $\mathcal{L}_{\text{final}}$ | Final joint loss $= \mathcal{L}_{\text{KL}} + \mathcal{L}_{\text{sup}}$ |
| $N$ | Number of training instances |
| MRR@k | Mean Reciprocal Rank at $k$ |
| R@k | Recall at $k$ |
| DE | Dual-Encoder (retriever architecture) |
| CE | Cross-Encoder (re-ranker architecture) |
