## Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation

| Field       | Details                                                                                                 |
| ----------- | ------------------------------------------------------------------------------------------------------- |
| **Title**   | Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation                |
| **Authors** | Sebastian Hofstätter, Sophia Althammer, Michael Schröder, Mete Sertkan, Allan Hanbury (TU Wien, Vienna) |
| **ArXiv**   | arXiv:2010.02666v2 \[cs.IR\] — 22 Jan 2021                                                              |
| **Code**    | https://github.com/sebastian-hofstaetter/neural-ranking-kd                                              |
| **Venue**   | arXiv 2021 (widely cited as foundational for pairwise KD in ranking)                                    |

---

## 1. Problem Statement & Core Observation

### 1.1 The Effectiveness-Efficiency Tension

Neural ranking is dominated by **BERT_CAT** (full cross-encoder: concatenate query + passage, run all Transformer layers, score CLS token). It achieves top effectiveness but has **950 ms query latency** — unusable for production.

Efficient alternatives sacrifice effectiveness for speed:

| Model | Approach | Query Latency | Effectiveness vs BERT_CAT |
|---|---|---|---|
| **BERT_DOT** | Dot product of CLS vectors | **23 ms** | ×0.87 |
| **ColBERT** | Late interaction: max-pooled term-level dot products | **28 ms** | ×0.97 |
| **PreTT** | First $b$ layers separate, then concatenate | **455 ms** | ×0.97 |
| **TK** | Shallow Transformer + Gaussian kernel pooling | **14 ms** | ×0.89 |

Knowledge distillation from BERT_CAT → efficient model should close this gap. But naive KD fails cross-architecture. **Why?**

### 1.2 The Score Range Problem (Figure 1)

Different architectures converge to **entirely different output score ranges** during training:

| Architecture | Positive Score (Avg) | Negative Score (Avg) |
|---|---|---|
| BERT_CAT | **Positive** (>0) | **Negative** (<0) |
| TK | Both **Negative** | More negative |
| BERT_DOT | **Large positive** | Large positive (lower) |
| ColBERT | **Large positive** | Large positive (lower) |

A loss that directly matches raw scores (e.g., pointwise MSE: $M_s(q,p^+) \approx M_t(q,p^+)$) forces the student into the teacher's score range — conflicting with its natural convergence and harming training.

**Core insight:** What matters in ranking is the **relative ordering**, not the absolute score values. The margin between positive and negative scores is architecture-invariant.

---

## 2. Model Architectures (Full Detail)

### 2.1 BERT_CAT — Teacher (Cross-Encoder)

Query $q_{1:m}$ and passage $p_{1:n}$ are **concatenated** with special tokens. All Transformer layers run jointly at query time:

$$\text{BERT}_{\text{CAT}}(q_{1:m}, p_{1:n}) = \text{BERT}(\text{[CLS}; q_{1:m}; \text{SEP}; p_{1:n}])_1 \cdot W_s \tag{1}$$

- Subscript $1$ selects the $\text{[CLS]}$ token representation
- $W_s$: single linear scoring layer
- **Cannot precompute passage representations** — must recompute per query → 950 ms latency
- Used as teacher only (too slow for production student)

### 2.2 BERT_DOT — Dual-Encoder Student

Two independent BERT computations — query encoder and passage encoder share no cross-attention:

$$\hat{q} = \text{BERT}(\text{[CLS}; q_{1:m}])_1 \cdot W_s$$
$$\hat{p} = \text{BERT}(\text{[CLS}; p_{1:n}])_1 \cdot W_s \tag{2}$$

Final score via dot product:

$$\text{BERT}_{\text{DOT}}(q_{1:m}, p_{1:n}) = \hat{q} \cdot \hat{p} \tag{3}$$

**Key advantage:** $\hat{p}$ can be precomputed for all passages → 23 ms latency + ANN nearest-neighbor retrieval at scale. Also known as **Tower-BERT**, **TwinBERT**, **BERT-Siamese** in the literature.

### 2.3 ColBERT — Late Interaction Student

Every query and passage **token** gets its own BERT representation. Query augmented with repeated MASK tokens (hyperparameter-controlled, set to 8):

$$\hat{q}_{1:m} = \text{BERT}(\text{[CLS}; q_{1:m}; \underbrace{\text{rep(MASK)}}_{8\times}]) \cdot W_s$$
$$\hat{p}_{1:n} = \text{BERT}(\text{[CLS}; p_{1:n}]) \cdot W_s \tag{4}$$

MaxSim aggregation — max-pool over passage terms per query term, then sum:

$$\text{ColBERT}(q_{1:m}, p_{1:n}) = \sum_{i=1}^{m} \max_{1..n} \hat{q}_{1:m}^T \cdot \hat{p}_{1:n} \tag{5}$$

Requires $n \times m$ dot products at query time — similar latency to BERT_DOT. Storage cost is $|T|$ (total term count in collection) rather than $|P|$ (passage count) → large index footprint.

### 2.4 PreTT — Split Transformer Student

Run the first $b$ BERT layers **separately** on query and passage, then concatenate and run remaining $\hat{b} - b$ layers jointly:

$$\hat{q}_{1:m} = \text{BERT}_{1:b}(\text{[CLS}; q_{1:m}])$$
$$\hat{p}_{1:n} = \text{BERT}_{1:b}(\text{[CLS}; p_{1:n}]) \tag{6}$$

$$\text{PreTT}(q_{1:m}, p_{1:n}) = \text{BERT}_{b:\hat{b}}([\hat{q}_{1:m}; \text{SEP}; \hat{p}_{1:n}])_1 \cdot W_s \tag{7}$$

Here: $b=3$ (concatenate after 3rd layer of 6-layer DistilBERT). First $b$ layers of passage computation can be cached — conceptually between BERT_DOT (no joint attention) and BERT_CAT (full joint attention).

### 2.5 TK — Transformer-Kernel (Non-BERT Student)

Not initialized from BERT. Uses **shallow Transformers** over pretrained word embeddings. Contextualization intensity controlled by gate $\alpha$:

$$\hat{q}_i = q_i \cdot \alpha + \text{TF}(q_{1:m})_i \cdot (1 - \alpha)$$
$$\hat{p}_i = p_i \cdot \alpha + \text{TF}(p_{1:n})_i \cdot (1 - \alpha) \tag{8}$$

Interaction via **kernel pooling** — Gaussian kernels act as a soft histogram over cosine similarity values:

$$K_{i,j}^k = \exp\!\left(-\frac{(\cos(\hat{q}_i, \hat{p}_j) - \mu_k)^2}{2\sigma^2}\right) \tag{9}$$

Final score sums log-pooled kernel activations:

$$\text{TK}(q_{1:m}, p_{1:n}) = \left(\sum_{i=1}^{m} \log\!\left(\sum_{j=1}^{n} K_{i,j}^k\right)\right) \cdot W_s \tag{10}$$

Fastest model (14 ms) — no BERT pre-training, standard 2-layer Transformer with 300-dim embeddings.

---

## 3. The Margin-MSE Loss (Core Contribution)

### 3.1 Training Setup

All models trained on **triples** $(q, p^+, p^-)$: query, one relevant passage, one non-relevant passage (sampled from BM25 top-1000 for MSMARCO).

Let $M_t$ = teacher model, $M_s$ = student model.

### 3.2 Margin-MSE Loss

Instead of matching raw scores, match the **margin** (score difference between positive and negative):

$$\mathcal{L}(Q, P^+, P^-) = \text{MSE}\!\left(M_s(Q,P^+) - M_s(Q,P^-),\; M_t(Q,P^+) - M_t(Q,P^-)\right) \tag{11}$$

where MSE over batch:

$$\text{MSE}(S, T) = \frac{1}{|S|} \sum_{s \in S,\, t \in T} (s - t)^2 \tag{12}$$

**Why margins?** Students are free to converge to their **natural scoring range** — only the relative ordering signal (margin magnitude and sign) is transferred from the teacher.

### 3.3 Special Property: Negative Margins

The Margin-MSE loss can produce **negative margins** — when the teacher assigns $M_t(q,p^-) > M_t(q,p^+)$. This means the teacher *reverses* the binary annotation ordering, indicating the original binary label was noisy.

- Happens in only **~few percent** of training pairs
- Teacher pairwise accuracy is **>98%** → negative margins represent genuine teacher insight
- These samples are **retained** (not filtered out) — they improve training by correcting noisy labels
- Binary relevance information is **discarded** by design — teacher margin subsumes it

### 3.4 Competing KD Losses (Ablation Baselines)

**Pointwise MSE** (Vakili Tahami 2020, Li 2020) — match individual scores:
$$\mathcal{L} = \text{MSE}(M_s(Q,P^+), M_t(Q,P^+)) + \text{MSE}(M_s(Q,P^-), M_t(Q,P^-)) \tag{13}$$
Flaw: forces student into teacher's score range.

**Weighted RankNet** — standard pairwise ranking loss, weighted by teacher margin magnitude:
$$\mathcal{L} = \text{RankNet}(M_s(Q,P^+) - M_s(Q,P^-)) \cdot \lVert M_t(Q,P^+) - M_t(Q,P^-)\rVert \tag{14}$$
Flaw: uses only the magnitude of the margin, discards fine-grained margin signal.

---

## 4. Teacher Architecture & Training Pipeline

### 4.1 Three Teacher Instances

| Teacher | Architecture | PLM Used |
|---|---|---|
| $T_1$ (single teacher) | BERT_CAT | BERT-Base |
| — | BERT_CAT | BERT-Large (Whole Word Masking) |
| — | BERT_CAT | ALBERT-Large |
| $T_2$ (ensemble) | BERT_CAT × 3 | **Mean of all three scores per example** |

**Why these three?** They use the same BERTCAT architecture but different pre-training — and Figure 5 shows their score margin distributions are **distinct** (different peaks, different variances), justifying the ensemble diversity.

### 4.2 Three-Step Training Pipeline (Figure 2)

```
Step ❶ — Teacher Training
  Train BERTCAT on MSMARCO collection labels with RankNet loss
  (standard pairwise learning-to-rank)

Step ❷ — Teacher Inference
  Use trained BERTCAT to score ALL training triples <q, p+, p->
  → Store teacher scores once to disk (ready-to-use package released)
  Teacher weights are NOT updated here — inference only

Step ❸ — Student Training
  For each student architecture (TK, ColBERT, PreTT, BERTDOT):
    Load stored teacher scores as labels
    Optimize student with Margin-MSE loss
    No changes needed to student architecture
```

**Decoupled design:** Teacher scores are architecture-agnostic labels — any student can reuse them without re-running teacher inference. This is why the authors released teacher score files as a community artifact.

---

## 5. Experimental Setup

### 5.1 Dataset

| Property | Value |
|---|---|
| Collection | MSMARCO-Passage |
| Corpus size | 8.8 million passages |
| Training triples | 40 million (sampled) |
| Eval set 1 | MSMARCO-DEV (49K queries, sparse judgments) |
| Eval set 2 | TREC-DL'19 (43 queries, dense graded relevance) |
| TREC binarization | Relevance ≥ 2 for MRR and MAP |
| Query length cap | 30 tokens |
| Passage length cap | 200 tokens |

### 5.2 Training Hyperparameters

| Parameter | Value |
|---|---|
| Framework | PyTorch + HuggingFace Transformers |
| First-stage retrieval | Anserini (BM25) |
| Optimizer | Adam |
| Learning rate (BERT layers) | $7 \times 10^{-6}$ |
| Learning rate (TK) | $10^{-5}$ |
| Batch size | 32 |
| Early stopping criterion | Best nDCG@10 on validation set |
| Student backbone | 6-layer **DistilBERT** (not BERT-Base) |
| ColBERT MASK augmentation | 8 MASK tokens per query |
| PreTT concatenation point | After layer 3 of 6 (DistilBERT) |
| TK configuration | 2 Transformer layers, 300-dim embeddings |

**Why DistilBERT over BERT-Base for students?** DistilBERT is half the runtime with close-to-BERT-Base accuracy — better efficiency-effectiveness tradeoff starting point for student training.

---

## 6. Loss Ablation Results (Table 2) — RQ1

All three student architectures, single teacher ($T_1$), MSMARCO-DEV:

| Model | KD Loss | nDCG@10 | MRR@10 | MAP@100 |
|---|---|---|---|---|
| **ColBERT** | Baseline (no KD) | .417 | .357 | .361 |
| | Weighted RankNet | .417 | .356 | .360 |
| | Pointwise MSE | .428 | .365 | .369 |
| | **Margin-MSE** | **.431** | **.370** | **.374** |
| **BERT_DOT** | Baseline | .373 | .316 | .321 |
| | Weighted RankNet | .384 | .326 | .332 |
| | Pointwise MSE | .387 | .328 | .332 |
| | **Margin-MSE** | **.388** | **.330** | **.335** |
| **TK** | Baseline | .384 | .326 | .331 |
| | Weighted RankNet | .387 | .328 | .333 |
| | Pointwise MSE | .394 | .335 | .340 |
| | **Margin-MSE** | **.398** | **.339** | **.344** |

**Ranking of KD losses:** Margin-MSE > Pointwise MSE > Weighted RankNet ≈ Baseline.

**Important caveat:** Even the baseline (no KD) already outperforms in several metrics just from training on the same MSMARCO data. KD provides additional gains on top.

---

## 7. Full Re-ranking Results (Table 3) — RQ2

Selected key results for single teacher ($T_1$) and ensemble ($T_2$):

| Model | Teacher | TREC nDCG@10 | TREC MRR@10 | MSMARCO nDCG@10 | MSMARCO MRR@10 |
|---|---|---|---|---|---|
| BM25 | — | .501 | .689 | .241 | .194 |
| TREC Best Re-rank | — | .738 | .882 | — | — |
| $T_1$: BERT-Base_CAT | — | .730 | .866 | .437 | .376 |
| $T_2$: Ensemble | — | .743 | .889 | .460 | .399 |
| **DistilBERT_CAT** | – | .723 | .851 | .431 | .372 |
| | T1 | .739 | .889 | .440 | .380 |
| | **T2** | **.747** | **.891** | **.451** | **.391** |
| **PreTT** | – | .717 | .862 | .418 | .358 |
| | **T1** | **.748** | **.890** | .439 | .378 |
| | T2 | .737 | .859 | **.447** | **.386** |
| **ColBERT** | – | .722 | .874 | .417 | .357 |
| | T1 | .738 | .862 | .431 | .370 |
| | **T2** | **.744** | **.878** | **.436** | **.375** |
| **BERT-Base_DOT** | – | .675 | .825 | .376 | .320 |
| | T1 | .677 | .809 | .378 | .321 |
| | **T2** | **.724** | **.876** | **.390** | **.333** |
| **DistilBERT_DOT** | – | .670 | .841 | .373 | .316 |
| | T1 | .704 | .821 | .388 | .330 |
| | **T2** | **.712** | **.862** | **.391** | **.332** |
| **TK** | – | .652 | .751 | .384 | .326 |
| | T1 | .669 | .813 | .398 | .339 |
| | **T2** | — | — | **.399** | **.341** |

### 7.1 Key Findings

**DistilBERT_CAT-T2 (.451 nDCG@10) outperforms its own teacher T1 (BERT-Base_CAT: .437)**. A distilled 6-layer model beats its 12-layer teacher. Ensemble soft targets act as a regularizer that outweighs raw parameter count.

**BERT-Base_DOT with T1 shows no improvement** (T1: .378 vs baseline: .376). Only T2 helps substantially. Hypothesis: BERT-Base is too powerful a student for a single teacher to improve via margin signal alone — the ensemble's diversity breaks the stalemate.

**DistilBERT_DOT consistently improves** from T1 then again from T2 — monotone improvements. Suggests DistilBERT's lower initial capacity leaves more room for KD to close the gap.

**T2 preferred overall**, except TK and PreTT on TREC-DL'19 where T1 occasionally wins (43 dense-judgment queries — high variance, small set).

---

## 8. Dense Retrieval Results (Table 4) — RQ3

Using BERT_DOT in **nearest-neighbor retrieval mode** (Faiss flat index, no BM25 first stage):

| Model | Teacher | Index Size | TREC nDCG@10 | TREC MRR@10 | TREC R@1K | MSMARCO nDCG@10 | MSMARCO MRR@10 | MSMARCO R@1K |
|---|---|---|---|---|---|---|---|---|
| BM25 | — | 2 GB | .501 | .689 | .739 | .241 | .194 | .868 |
| ANCE (BERT-Base_DOT) | — | — | .648 | — | — | — | .330 | .959 |
| TCT-ColBERT | — | — | .670 | — | .720 | — | .335 | .964 |
| RocketQA | — | — | — | — | — | — | .370 | .979 |
| **BERT-Base_DOT** | – | 12.7 GB | .593 | .757 | .664 | .347 | .294 | .913 |
| | T1 | | .631 | .771 | .702 | .358 | .304 | .931 |
| | **T2** | | **.668** | **.826** | **.737** | **.371** | **.315** | **.947** |
| **DistilBERT_DOT** | – | 12.7 GB | .626 | .836 | .713 | .354 | .299 | .930 |
| | T1 | | .687 | .818 | .749 | .379 | .321 | .954 |
| | **T2** | | **.697** | **.868** | **.769** | **.381** | **.323** | **.957** |

**DistilBERT outperforms BERT-Base** even in dense retrieval — despite half the layers. Suggests the retrieval task does not require more model capacity if the training signal (Margin-MSE from ensemble) is rich enough.

**Competitive with ANCE and TCT-ColBERT** despite using a much simpler training procedure (batch size 32 vs ANCE's 4,000 + dynamic index refresh, TCT-ColBERT's teacher-student coupling).

**Not as good as RocketQA** (MRR@10 .370 vs our .323) — RocketQA uses a more complex cross-encoder denoised negative pipeline. This gap is what motivates RocketQAv2's joint training approach.

---

## 9. Efficiency-Effectiveness Tradeoff Analysis (RQ4)

From Figures 3 & 4 (latency vs nDCG@10 scatter plot):

| Observation | Detail |
|---|---|
| **ColBERT-T2 and PreTT-T2 close or exceed BERT-Base_CAT** on TREC | No longer a compromise vs the teacher in effectiveness |
| **DistilBERT_CAT-T2 exceeds BERT-Base_CAT** on MSMARCO | Distilled smaller model beats non-distilled larger model |
| **TK and BERT_DOT** still lag behind but gap is **significantly smaller** | Latency 14–23 ms vs 950 ms, with reduced effectiveness cost |
| All T2 results **uniformly better than T1** on MSMARCO DEV | Ensemble diversity consistently helps at scale |

**Key takeaway:** Knowledge distillation with Margin-MSE and a teacher ensemble effectively **shifts the Pareto frontier** — models can be both faster and more effective than non-distilled counterparts.

---

## 10. Teacher Score Distribution Analysis (Section 6.1)

The three teacher models (Figure 5) show **different score margin distributions** despite sharing the same BERT_CAT architecture:

| Teacher | Score Margin Pattern |
|---|---|
| BERT-Base_CAT | Narrow distribution, peak ~8–10 |
| BERT-Large-WM_CAT | Broader distribution, peak ~12–15 |
| ALBERT-Large_CAT | Widest distribution, highest peak ~15–20 |

This diversity validates the ensemble: each teacher has a different "viewpoint" on relevance margins. The ensemble mean smooths these — more calibrated and informative than any single teacher.

**Ensemble construction:** Simple arithmetic mean of the three teacher scores per example. No learned weighting — simplicity is a feature.

---

## 11. Per-Query Teacher Impact Analysis (Section 6.2)

For both ColBERT and DistilBERT_DOT on TREC-DL'19 (43 queries):

| Direction | T1 (avg change) | T2 (avg change) |
|---|---|---|
| **Improved queries** | ~60% of queries improve | ~60% of queries improve |
| **Degraded queries** | ~33% of queries degrade | ~33% of queries degrade |
| **Avg improvement magnitude** (DistilBERT_DOT) | +10% nDCG@10 | **+13% nDCG@10** |
| **Avg degradation magnitude** (DistilBERT_DOT) | −6.8% nDCG@10 | **−7.2% nDCG@10** |
| **Avg improvement magnitude** (ColBERT) | +6% | **+9%** |
| **Avg degradation magnitude** (ColBERT) | −4.3% | **−7.8%** |

**T2 is more extreme in both directions** — bigger wins and slightly bigger losses. The net effect favors T2 in aggregate (Table 3). The degradations represent a **known limitation**: on a minority of queries, the ensemble's averaged signal may be less accurate than a single expert.

---

## 12. Connection to Other Papers in This Reading List

### 12.1 This Paper IS the Foundation for Shang et al. (Walmart, WWW '25)

Shang et al. directly cite and extend Margin-MSE:

| Aspect | Hofstätter (this paper) | Shang et al. (Walmart) |
|---|---|---|
| Distillation granularity | **Pairwise** — one $(p^+, p^-)$ pair per query | **Listwise** — all pairs $i < j$ over list $\mathcal{D}_q$ |
| Loss form | $\text{MSE}(\Delta^s, \Delta^t)$ over one pair | $\frac{2}{\lvert\mathcal{D}_q\rvert(\lvert\mathcal{D}_q\rvert-1)}\sum_{i<j}(\Delta^t - \Delta^s)^2$ over all pairs |
| Teacher | BERT_CAT (cross-encoder) | Mistral-7B / Llama2-7B (LLM) |
| Student | DistilBERT (6-layer) | BERT-Base (12-layer) |
| Teacher frozen? | Yes (offline score precomputation) | Yes (pseudo-label generation) |
| Dataset | MSMARCO (8.8M passages, 40M triples) | Walmart e-commerce (6M → 170M QIPs) |
| Domain | Open-domain QA / web search | E-commerce product search |

**The Margin-MSE loss is preserved intact in Shang et al.'s formulation** — they generalize from one pair to all $\binom{\lvert\mathcal{D}_q\rvert}{2}$ pairs, and swap the teacher from a BERT model to an LLM.

### 12.2 vs. RocketQAv2 (Ren et al.)

| Aspect | Hofstätter | RocketQAv2 |
|---|---|---|
| Distillation loss | Margin-MSE (pairwise margins) | KL divergence (listwise distributions) |
| Teacher frozen? | Yes | No — **dynamic, jointly updated** |
| Two tasks jointly? | No — student only | Yes — retriever + re-ranker jointly |
| Score normalization | Not needed (margin discards ranges) | Required (softmax normalization) |

Both papers solve the cross-architecture score range problem — Hofstätter via margins, RocketQAv2 via listwise softmax normalization.

### 12.3 vs. Hinton et al. (2015)

| Aspect | Hinton (2015) | Hofstätter (2021) |
|---|---|---|
| Domain | Classification (image, speech) | Passage ranking (retrieval) |
| Soft targets | Temperature-scaled class probabilities | Score margins between passage pairs |
| Temperature | Explicit $T$ parameter controls softness | No temperature — margin magnitude is the signal |
| KL divergence | Implicit (cross-entropy on soft targets) | Not used — MSE on scalar margin |
| Binary label use | Combined with hard labels | **Discarded** — margin fully replaces binary signal |

Hinton's key insight: **soft targets carry more information than hard labels**. Hofstätter's key insight: **margins are architecture-invariant soft signals** for ranking.

### 12.4 The Full KD-for-Ranking Evolution

```
Hinton (2015)
  Soft targets via temperature-scaled softmax — for classification
     ↓
Hofstätter (this paper, 2021)
  Margin-MSE — pairwise, architecture-invariant, offline teacher
     ↓ teacher frozen, pairwise
Shang et al. (Walmart, WWW '25)
  Margin-MSE listwise — all pairs in ranked list, LLM teacher, massive scale
     ↓ teacher frozen, listwise, LLM-scale teacher
RocketQAv2 (Ren et al., 2021/2023)
  KL-divergence listwise — dynamic teacher, joint retriever+reranker training
     ↓ dynamic teacher, listwise distribution, two-task joint
Xia et al. (Meituan, WWW '26)
  CRSD contrastive — same-model teacher/student, reasoning-capable teacher
```

---

## 13. Contributions Summary

1. **Margin-MSE loss** — cross-architecture KD that abstracts away score range differences
2. **Comprehensive cross-architecture study** — 5 ranking architectures (TK, ColBERT, PreTT, BERT_DOT, BERT_CAT) systematically compared
3. **Teacher ensemble** — 3-teacher BERT_CAT ensemble outperforms single teacher in most cases; score diversity from different PLMs is key
4. **Competitive dense retrieval** without specialized training (no ANCE dynamic index refresh, no in-batch negatives with huge batch sizes)
5. **Released teacher score files** — community artifact for the MSMARCO-Passage training set, enabling easy experimentation without re-running expensive inference

---

## 14. Symbol Glossary

| Symbol | Meaning |
|---|---|
| $q_{1:m}$ | Query of length $m$ tokens |
| $p_{1:n}$ | Passage of length $n$ tokens |
| $p^+$ | Relevant (positive) passage |
| $p^-$ | Non-relevant (negative) passage |
| $M_t$ | Teacher model (BERT_CAT) |
| $M_s$ | Student model (architecture varies) |
| $W_s$ | Learned linear scoring layer |
| $\hat{q}, \hat{p}$ | CLS-token encoded query/passage vector (BERT_DOT) |
| $\hat{q}_{1:m}, \hat{p}_{1:n}$ | Token-level encoded sequences (ColBERT, PreTT) |
| $\alpha$ | Contextualization gate (TK) |
| $\mu_k, \sigma$ | Gaussian kernel center and width (TK) |
| $K_{i,j}^k$ | Kernel activation for query term $i$, passage term $j$, kernel $k$ (TK) |
| $b, \hat{b}$ | Concatenation layer / total layers (PreTT) |
| $T_1$ | Single teacher: BERT-Base_CAT |
| $T_2$ | Teacher ensemble: mean of BERT-Base + BERT-Large-WM + ALBERT-Large |
| $\mathcal{L}$ | Training loss (Margin-MSE, Pointwise MSE, or Weighted RankNet) |
| MRR@k | Mean Reciprocal Rank at $k$ |
| nDCG@k | Normalized Discounted Cumulative Gain at $k$ |
| MAP@k | Mean Average Precision at $k$ |
| R@k | Recall at $k$ |
| MSMARCO-DEV | 49K sparse-judged queries (primary eval set) |
| TREC-DL'19 | 43 dense-judged queries (secondary eval set) |
