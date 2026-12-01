# Bi-Encoder Distillation from a Teacher Model

> Reference notes covering: key papers and losses, the scale mismatch problem and solutions, and how 5-class graded relevance (CORAL) distillation works with a bi-encoder.

---

## 1. Key Papers and Losses

### 1.1 Foundational — Cross-Encoder → Bi-Encoder

---

#### Margin-MSE — Hofstätter et al., ECIR 2020
> *"Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation"*

**Setup:**
- Teacher: BERT large fine-tuned as a cross-encoder (BERT_CAT) — takes `[CLS] query [SEP] passage [SEP]` as a single sequence, outputs a relevance score.
- Student: bi-encoder (BERT_DOT) — encodes query and passage independently, scores via dot product.

**The core observation:** cross-encoders are far more accurate but too slow for first-stage retrieval (~500ms per query vs ~2ms for a bi-encoder). The goal is to close the recall gap by teaching the student to mimic the teacher's *relative* judgements.

**Loss:**

$$
\mathcal{L}_{\text{MarginMSE}} = \text{MSE}\!\left(
  s_B(q,d^+) - s_B(q,d^-)
  \;,\;
  s_T(q,d^+) - s_T(q,d^-)
\right)
$$

**Why margins and not raw scores?** Teacher and student outputs are on completely different scales (cross-encoder logit vs dot product). MSE on raw scores would require the student to match an absolute value it has no structural reason to produce. The *difference* between a positive and negative score is scale-invariant — it encodes how much more the teacher prefers $d^+$ over $d^-$, regardless of what zero means. This is the key insight of the paper.

**Training details:**
- Hard negatives are mined with BM25 + the cross-encoder itself.
- Each training triple is $(q, d^+, d^-)$ with teacher scores for both.
- No in-batch negatives — purely pairwise.

**Results:** Student trained with Margin-MSE significantly outperforms one trained with standard contrastive loss on MSMARCO, approaching cross-encoder quality at bi-encoder speed.

---

#### TAS-B — Hofstätter et al., SIGIR 2021
> *"Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling"*

**Setup:** Same Margin-MSE loss, same teacher-student architecture as above. The entire contribution is in the **negative sampling strategy**, not the loss.

**The problem with random negatives:** randomly sampled negatives are easy — the model quickly learns to separate them and gradients vanish. BM25 hard negatives help, but all hard negatives in a batch may come from very different query topics, making gradient signal noisy.

**Topic-aware balanced sampling:**
1. Cluster all training queries using their BERT embeddings (k-means, ~1000 clusters).
2. Each training batch is constructed by sampling queries **from the same cluster** — they share a topic (e.g. all about running shoes).
3. In-batch negatives are now semantically related to the query → harder, more informative negatives.
4. The teacher scores all within-batch (q, d) pairs, providing soft margin targets.

**Key finding:** with the same Margin-MSE loss, topic-aware batching yields +3–5 MRR@10 points over random batching on MSMARCO. The sampling strategy matters more than the loss formula. This is a practically important takeaway for anyone training a retriever.

---

#### TCT-ColBERT — Lin et al., RepL4NLP 2021
> *"In-Batch Negatives for Knowledge Distillation with Tightly-Coupled Teachers for Dense Retrieval"*

**Setup:**
- Teacher: ColBERT (late-interaction model) — encodes query and passage independently but scores via MaxSim over token-level embeddings. More expressive than a bi-encoder but more expensive.
- Student: bi-encoder (dot product).
- The "tightly-coupled" name refers to using the teacher's passage encoder to initialise the student's passage encoder — warm start.

**The listwise KL formulation:** rather than comparing one (q, d+, d-) triple, score all $n$ documents in the batch against the query using both teacher and student, then match the resulting distributions:

$$
p_T(d_i \mid q) = \frac{\exp(s_T(q, d_i) / \tau)}{\sum_{j=1}^{n} \exp(s_T(q, d_j) / \tau)}
$$

$$
p_S(d_i \mid q) = \frac{\exp(s_S(q, d_i) / \tau)}{\sum_{j=1}^{n} \exp(s_S(q, d_j) / \tau)}
$$

$$
\mathcal{L} = \text{KL}(p_T \| p_S) = \sum_i p_T(d_i \mid q) \log \frac{p_T(d_i \mid q)}{p_S(d_i \mid q)}
$$

**Why this is better than pairwise:** a single batch of $n$ passages provides $O(n^2)$ implicit comparison pairs while computing only $n$ forward passes. The teacher's full ranking over the batch is preserved, not just the sign of one margin.

**Key result:** TCT-ColBERT closes most of the gap between a bi-encoder and ColBERT on MSMARCO Passage Ranking, at bi-encoder inference cost. The warm-start initialisation from the teacher is responsible for roughly half the gain.

---

#### RocketQA — Qu et al., NAACL 2021
> *"RocketQA: An Optimized Training Approach to Dense Passage Retrieval"*

**The problem this paper solves:** hard negatives mined by BM25 or ANN often include *false negatives* — passages that are actually relevant but not annotated. Training on these hurts.

**Cross-encoder as a denoiser (not classical distillation):**
1. Train an initial bi-encoder with in-batch negatives.
2. Use it to retrieve top-$k$ passages for each training query.
3. Run a cross-encoder over these candidates → score them.
4. **Keep only passages the cross-encoder scores as non-relevant** as hard negatives. Discard any passage the cross-encoder thinks is relevant (potential false negatives).
5. Retrain the bi-encoder on these denoised hard negatives.

**Cross-batch negatives:** passages from other GPUs in distributed training are shared and used as additional in-batch negatives. Effectively multiplies batch size by the number of GPUs without memory cost per GPU.

**Key result:** on NaturalQuestions and TriviaQA, RocketQA outperforms DPR by a large margin purely through better negative mining, without changing architecture or loss.

---

#### RocketQAv2 — Ren et al., EMNLP 2021
> *"RocketQAv2: A Joint Training Method for Dense Passage Retrieval and Passage Re-ranking"*

**Extension:** jointly trains the retriever (bi-encoder) and reranker (cross-encoder) by sharing hard negatives between them. The cross-encoder's scores over the retriever's top-$k$ candidates are used as soft labels for **listwise KL distillation** back into the retriever.

**The virtuous cycle:**
1. Retriever retrieves top-$k$ for each query.
2. Reranker scores them → produces a soft distribution $p_T$.
3. Retriever is updated to match $p_T$ (listwise KL).
4. Better retriever → better candidates → better reranker training signal.

**Dynamic hard negatives:** the hard negatives change each epoch as the retriever improves, providing a curriculum of increasingly difficult negatives. This is now standard practice.

---

#### ColBERTv2 — Santhanam et al., NAACL 2022
> *"ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction"*

**Setup:**
- Teacher: a strong cross-encoder (MiniLM-L-12 or BERT-large fine-tuned).
- Student: ColBERT v2 (late-interaction, but the distillation loss applies to bi-encoders too).
- Key addition: **residual compression** — passage representations are compressed from 128-dim float32 to 2-bit codes, reducing index size by ~6×.

**Distillation loss — soft cross-entropy:**

$$
\mathcal{L} = -\sum_{d \in \mathbf{D}} p_T(d \mid q) \log p_S(d \mid q)
$$

where $p_T$ is softmax over cross-encoder scores and $p_S$ is softmax over student scores. This is equivalent to KL divergence plus a constant entropy term — the cross-entropy form is slightly simpler to implement.

**Hard negative mining:** uses the previous version of the model (ColBERT v1) to retrieve candidates, then the cross-encoder to label them. Distillation then trains the new model on these labeled candidates.

**Key result:** ColBERTv2 with distillation matches or exceeds cross-encoder accuracy on several benchmarks at late-interaction (not full cross-encoder) cost. Demonstrates that the distillation framework is model-architecture agnostic.

---

#### SimLM — Wang et al., ACL 2022
> *"SimLM: Pre-Training with Representation Bottleneck for Dense Passage Retrieval"*

**Two innovations combined:**

**1. Pre-training (RepBERT bottleneck):** a replaced-language-modelling objective where the decoder must reconstruct masked tokens using only a fixed-size bottleneck representation — forces the encoder to pack all information into the embedding. This gives a much stronger initialisation than standard BERT for retrieval.

**2. Fine-tuning with KL + InfoNCE:**

$$
\mathcal{L}_\text{total} = \mathcal{L}_{\text{KL}} + \mathcal{L}_{\text{InfoNCE}}
$$

$$
\mathcal{L}_{\text{KL}} = \text{KL}(q_T \| q_S), \quad q = \text{softmax}(\mathbf{s}/\tau)
$$

The KL term aligns the student's list-level distribution with the cross-encoder teacher's. The InfoNCE term ensures the positive passage is separated from in-batch negatives — providing a contrastive gradient that the KL term alone doesn't supply when most negatives are easy.

**Temperature tuning:** experiments with $\tau \in \{1, 2, 5\}$. Higher $\tau$ softens the teacher distribution, making the KL loss less aggressive. $\tau = 1$ works best when the teacher is well-calibrated; $\tau = 2$ helps when teacher confidence is overfit.

**Key result:** state of the art on MSMARCO and BEIR at time of publication. The KL + InfoNCE combination is now essentially the default for dense retrieval distillation.

---

#### GPL — Wang et al., NAACL 2022
> *"Generative Pseudo Labeling for Unsupervised Domain Adaptation of Dense Retrieval"*

**Problem:** you have a new domain (e.g. medical, legal) with documents but no labelled query-passage pairs. How do you adapt a retriever?

**Pipeline:**
1. **Generate queries:** T5 (fine-tuned as a question generator) generates synthetic questions for each passage.
2. **Mine negatives:** MarginMSE-style hard negatives via BM25 + dense retrieval.
3. **Label with cross-encoder:** score each (synthetic\_query, passage+, passage-) triple using a cross-encoder.
4. **Distil with Margin-MSE:** train the bi-encoder student on these triples.

No human labels required. The cross-encoder acts as an oracle on synthetic data. This is directly applicable to your scenario if you have items but sparse query labels for a new category.

**Key result:** GPL significantly outperforms zero-shot transfer on 8 BEIR domains, sometimes exceeding supervised baselines that have domain labels.

---

#### RankDistil — Reddi et al., NeurIPS 2021
> *"RankDistil: Knowledge Distillation for Ranking"*

**Most principled approach for graded relevance.** Rather than matching score values or distributions, the loss directly optimises the **student's ranking quality** measured by a differentiable surrogate for NDCG or AP, using the teacher's grades as the ground-truth relevance.

**Loss:**

$$
\mathcal{L} = -\text{NDCG-Surrogate}(s_S, \hat{y}_T)
$$

The surrogate replaces the non-differentiable sort operation with a smooth approximation (e.g. NeuralNDCG, LambdaLoss, or ApproxNDCG). Teacher grades $\hat{y}_T \in \{0,1,2,3,4\}$ feed directly into the NDCG gain function $g(r) = (2^r - 1)$.

**Why this is ideal for graded relevance:** the NDCG gain function already encodes the ordinal scale — grade 4 contributes $2^4 - 1 = 15$ times the gain of grade 0. The loss is defined entirely in terms of rank ordering, so absolute score scale is irrelevant for both teacher and student.

**Practical note:** requires differentiable NDCG implementation. LambdaLoss (Jagerman et al.) or NeuralNDCG (Pobrotyn & Bartczak, 2021) are standard choices.

---

### 1.2 LLM → Bi-Encoder (recent)

---

#### Gecko — Google, 2024
> *"Gecko: Versatile Text Embeddings Distilled from Large Language Models"*

**Setup:**
- Teacher: Gemini (large generative LLM), used in two roles — as a *generator* and as a *scorer*.
- Student: a small bi-encoder (based on a 1B parameter model).

**The two-stage pipeline:**

**Stage 1 — Synthetic data generation:** for a corpus passage $d$, prompt Gemini to generate a task-diverse set of queries that $d$ would answer. This produces (synthetic\_query, passage) pairs across many task types (fact lookup, argument retrieval, code search, etc.) without any human annotation.

**Stage 2 — LLM-based relevance scoring and distillation:**
1. For each synthetic query, retrieve a set of candidate passages (positive + hard negatives via ANN).
2. Prompt Gemini to score each candidate's relevance to the query — effectively using it as a cross-encoder-level scorer.
3. Apply **listwise KL distillation** from Gemini's scores into the bi-encoder student.

**Key insight:** the LLM simultaneously *generates* and *labels* training pairs, removing the need for human annotation at any stage. The teacher's dual role (generator + scorer) is novel compared to earlier work where these were separate systems.

**Key result:** Gecko-1B matches or outperforms much larger embedding models (including text-embedding-ada-002 at 5× the size) on MTEB. Demonstrates that a strong LLM teacher can compress large-model knowledge into a small retriever.

---

#### DRAGON — Lin et al., 2023
> *"How to Train Your DRAGON: Diverse Augmentation Towards Generalizable Dense Retrieval"*

**Problem:** single-teacher distillation tends to overfit to the teacher's biases and the training distribution. Retrievers trained this way often degrade on out-of-domain queries (the core BEIR challenge).

**Progressive augmentation with multiple teachers:**
1. Start with a strong single teacher (cross-encoder).
2. Progressively add diverse augmentation sources: synthetic queries from multiple generators (T5, GPT-3), multiple negative miners (BM25, SPLADE, ColBERT), multiple cross-encoder scorers.
3. At each progressive stage, the current best student becomes a teacher for the next stage.

**Combined loss:**

$$
\mathcal{L}_\text{total} = \underbrace{\mathcal{L}_{\text{InfoNCE}}}_{\text{hard positive/negative}} + \underbrace{\mathcal{L}_{\text{KL}}}_{\text{teacher soft labels over diverse candidates}}
$$

**Key insight:** diversity of negatives matters more than depth (more negatives per query). A diverse set of mined negatives (BM25 + dense + generative) generalises far better than deeper mining from one source.

**Key result:** DRAGON establishes a new state of the art on BEIR zero-shot retrieval, significantly outperforming single-teacher distillation methods. Demonstrates that progressive multi-source augmentation is the correct recipe for generalisation.

---

### 1.3 Summary Table

| Paper | Teacher | Student | Loss | Key contribution |
|---|---|---|---|---|
| Hofstätter 2020 | Cross-encoder | Bi-encoder | Margin-MSE | Scale-invariant pairwise distillation |
| TAS-B 2021 | Cross-encoder | Bi-encoder | Margin-MSE | Topic-aware negative sampling |
| TCT-ColBERT 2021 | ColBERT | Bi-encoder | Listwise KL | Warm-start from teacher encoder |
| RocketQA 2021 | Cross-encoder | Bi-encoder | InfoNCE | Cross-encoder denoises hard negatives |
| RocketQAv2 2021 | Cross-encoder | Bi-encoder | Listwise KL | Joint retriever-reranker training |
| ColBERTv2 2022 | Cross-encoder | ColBERT | Soft cross-entropy ≈ KL | Residual compression + distillation |
| SimLM 2022 | Cross-encoder | Bi-encoder | KL + InfoNCE | RepBERT pretraining bottleneck |
| GPL 2022 | Cross-encoder | Bi-encoder | Margin-MSE | Synthetic QIPs, zero-label adaptation |
| RankDistil 2021 | Any | Any | NDCG-Surrogate | Rank-metric loss, scale-free |
| Gecko 2024 | LLM (Gemini) | Bi-encoder | Listwise KL | LLM generates and scores training data |
| DRAGON 2023 | Multiple | Bi-encoder | InfoNCE + KL | Progressive multi-source augmentation |

---

## 2. The Scale Mismatch Problem

When the teacher outputs a richer signal than a scalar, there is a fundamental incompatibility with the student's dot product output.

| | Teacher | Student |
|---|---|---|
| Output | $[p_0, p_1, p_2, p_3, p_4]$ (simplex) | $\cos(q,d) \in [-1,1]$ or $q \cdot d \in (-\infty,+\infty)$ |
| Semantics | probability over ordinal classes | geometric similarity |
| Scale | bounded, calibrated | unbounded / arbitrary |

Three dimensions of mismatch:
1. **Range** — teacher is bounded (probability simplex), student dot product is unbounded.
2. **Semantics** — teacher encodes a distribution over grades; student encodes geometric alignment.
3. **Dimensionality** — teacher outputs a 5-vector; student outputs a scalar.

Four families of solutions:

---

### Solution 1 — Pairwise Margins (avoid scale entirely)

**Used by:** Hofstätter (Margin-MSE), GPL, TAS-B

Convert the teacher's 5-class output to a scalar first (expected grade), then work on pairwise **differences**:

$$
\hat{y}_T = \sum_c c \cdot p_c = 0 \cdot p_0 + 1 \cdot p_1 + 2 \cdot p_2 + 3 \cdot p_3 + 4 \cdot p_4 \quad \in [0,4]
$$

$$
\mathcal{L} = \text{MSE}\!\left(
  s_S(q,d^+) - s_S(q,d^-)
  \;,\;
  \hat{y}_T(q,d^+) - \hat{y}_T(q,d^-)
\right)
$$

Margins are scale-invariant by construction. The student does not need to output values in $[0,4]$; it only needs to preserve the **ordering and relative gap magnitude** relative to the teacher. Teacher margin might be $3.8 - 1.2 = 2.6$; student margin might be $0.9 - 0.3 = 0.6$ — MSE brings these closer regardless of absolute scale.

**Practical strength:** requires no temperature tuning, no normalisation, trivial to implement. Strong baseline.
**Weakness:** only uses one positive/negative pair per update — ignores the full ordinal distribution.

---

### Solution 2 — Softmax Normalisation (project both into a distribution over documents)

**Used by:** TCT-ColBERT, SimLM, ColBERTv2, DRAGON, Gecko

For a query $q$ and a list of $n$ documents, both teacher and student scores are converted to a **distribution over that document list** via softmax. Now both live on the same $n$-dimensional simplex, regardless of their original scales:

$$
p_T(d_i \mid q) = \frac{\exp(\hat{y}_T(q,d_i)/\tau_T)}{\sum_j \exp(\hat{y}_T(q,d_j)/\tau_T)},
\qquad
p_S(d_i \mid q) = \frac{\exp(s_S(q,d_i)/\tau_S)}{\sum_j \exp(s_S(q,d_j)/\tau_S)}
$$

$$
\mathcal{L} = \text{KL}(p_T \| p_S) = \sum_i p_T(d_i \mid q) \log \frac{p_T(d_i \mid q)}{p_S(d_i \mid q)}
$$

**Temperatures $\tau_T$ and $\tau_S$ are the knobs that absorb the scale difference:**
- High $\tau$ → flatter distribution (less confident, softer signal).
- Low $\tau$ → peakier distribution (harder signal, emphasis on top-ranked docs).

In practice many papers set $\tau_T = \tau_S = 1$ and it works. SimLM experiments with $\tau \in \{1, 2, 5\}$. If your teacher is very confident (high-grade items have $p_4 \approx 0.9$), a higher $\tau_T$ prevents the KL term being dominated by a single document.

**Practical strength:** preserves the full ranking signal over the list; more data-efficient than pairwise.
**Weakness:** requires a meaningful list of candidates per query; random lists give weak signal.

---

### Solution 3 — Linear Projection Head (learn the scale mapping)

**Used by:** AugSBERT variants, Colmenares et al. 2022

Add a small trainable affine layer on top of the student's dot product:

$$
\tilde{s}_S(q,d) = w \cdot (q \cdot d) + b
$$

Train with MSE directly against the teacher scalar $\hat{y}_T$:

$$
\mathcal{L} = \text{MSE}\!\left(\tilde{s}_S(q,d),\; \hat{y}_T(q,d)\right)
$$

The projection learns $w$ and $b$ to put the student's output on the same numerical scale as the teacher. At inference, the projection is **discarded** — the raw dot product is a monotone linear transformation of $\tilde{s}_S$, so ranking order is preserved exactly.

**Practical strength:** simplest to implement; no temperature tuning; MSE is numerically well-behaved.
**Weakness:** requires the teacher to be well-calibrated (your CORAL model is, which helps). Sensitive to teacher score outliers.

---

### Solution 4 — RankDistil / NDCG Surrogate (rank-metric loss, no scale needed)

The teacher's grades $\hat{y}_T \in \{0,1,2,3,4\}$ feed directly into the NDCG gain function:

$$
g(r) = 2^r - 1 \quad \Rightarrow \quad g(4) = 15,\; g(3) = 7,\; g(2) = 3,\; g(1) = 1,\; g(0) = 0
$$

The loss optimises a differentiable surrogate for NDCG using these gains as ground truth. Absolute score scale is irrelevant — only rank order matters.

**Practical strength:** the only loss that directly optimises the metric you evaluate on; natural fit for graded labels.
**Weakness:** more complex to implement; gradients can be noisy with many zero-gain documents.

---

### Converting 5-Class CORAL Output to a Teacher Signal

```python
# Option A — Expected grade (most information-preserving, best for Margin-MSE)
y_hat = 0*p0 + 1*p1 + 2*p2 + 3*p3 + 4*p4      # ∈ [0, 4]

# Option B — P(relevant), binary collapse at threshold grade ≥ 2
p_rel = p2 + p3 + p4                             # ∈ [0, 1]

# Option C — Use full 5-class vector directly
# Requires an ordinal calibration head on the student side (see Section 3)
# OR use the 5-class probs as per-document weights in a listwise setting
```

---

### Decision Matrix

| Scenario | Recommended loss | Scale handling |
|---|---|---|
| Simple pairwise, easy to implement | Margin-MSE on expected grade | Margins are scale-free |
| Want soft ordinal signal, listwise | Listwise KL + temperature | Softmax normalises both sides |
| Teacher well-calibrated, want absolute matching | MSE + linear projection head | Head learns the mapping |
| Care about NDCG@k specifically | RankDistil surrogate | Rank-based, scale-free |
| Combine contrastive + distillation | KL + InfoNCE (SimLM-style) | Softmax on KL, contrastive on InfoNCE |

---

## 3. Using the Full 5-Class Vector (Option C) with a Bi-Encoder

The problem: you cannot compute KL between a 5-vector per document and a scalar per document. Both sides must be distributions of the same shape. Two ways to bridge this.

---

### Way 1 — Listwise: Form a distribution *over documents*

This is how Option C gets used in practice with a bi-encoder.

For query $q$ and a list of $n$ documents $\{d_1, \dots, d_n\}$:

**Teacher side** — convert each document's 5-class vector to a per-document relevance weight, then softmax over the list:

$$
w_i = \sum_c c \cdot p_c^i \quad \text{(expected grade)}
\qquad\Rightarrow\qquad
p_T(d_i \mid q) = \frac{\exp(w_i / \tau)}{\sum_j \exp(w_j / \tau)}
$$

Or skip the expected-grade step and use top-grade probability directly, then renormalise:

$$
p_T(d_i \mid q) = \frac{p_3^i + p_4^i}{\sum_j (p_3^j + p_4^j)}
$$

The second form is more aggressive — it gives near-zero weight to grade-0 and grade-1 documents and puts all mass on grades 3–4. Useful when your training list contains many low-quality documents.

**Student side** — softmax over dot products:

$$
p_S(d_i \mid q) = \frac{\exp(s_S(q,d_i)/\tau)}{\sum_j \exp(s_S(q,d_j)/\tau)}
$$

**Loss:**

$$
\mathcal{L} = \text{KL}(p_T(\cdot \mid q) \;\|\; p_S(\cdot \mid q))
$$

Both sides are now distributions over the **same $n$ documents** — same shape, same space. The 5-class vector's ordinal information is used to construct importance weights that the student's dot products are pushed to match.

```python
import torch
import torch.nn.functional as F

# teacher_scores: (batch, n_docs) — expected grade from CORAL output
# student_scores: (batch, n_docs) — dot products from bi-encoder

tau = 1.0
p_T = F.softmax(teacher_scores / tau, dim=-1)    # distribution over docs
p_S = F.log_softmax(student_scores / tau, dim=-1)

loss = F.kl_div(p_S, p_T, reduction='batchmean')
```

---

### Way 2 — Ordinal Head: Map student scalar → 5-class distribution

Keep the bi-encoder's dot product for retrieval. Add a **thin ordinal head** during training only that maps the scalar to a 5-class distribution, mirroring the teacher's CORAL structure. Compute KL directly against the teacher's 5-class vector per (q, d) pair.

$$
\tilde{s} = q \cdot d \quad \text{(scalar from bi-encoder)}
$$

**CORAL-style ordinal head** — 4 learned thresholds, monotonically ordered:

$$
p_S(c \mid \tilde{s}) = \sigma(\tilde{s} - \theta_c) - \sigma(\tilde{s} - \theta_{c+1})
\quad \text{for } c \in \{0,1,2,3,4\}
$$

$$
\mathcal{L} = \text{KL}(\mathbf{p}_T \;\|\; \mathbf{p}_S)
$$

At inference, **discard the ordinal head** — only the dot product is used for retrieval. The head's sole job is to force the student's scalar to be ordinally consistent with the teacher's grade distribution during training.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class OrdinalHead(nn.Module):
    def __init__(self):
        super().__init__()
        # 4 raw parameters → strictly increasing thresholds via cumsum(softplus)
        self.raw = nn.Parameter(torch.zeros(4))

    def forward(self, score):
        # score: (batch,)
        thresholds = torch.cumsum(F.softplus(self.raw), dim=0)   # (4,) increasing
        cumprobs = torch.sigmoid(
            score.unsqueeze(-1) - thresholds                     # (batch, 4)
        )
        p0 = 1 - cumprobs[:, 0]
        p1 = cumprobs[:, 0] - cumprobs[:, 1]
        p2 = cumprobs[:, 1] - cumprobs[:, 2]
        p3 = cumprobs[:, 2] - cumprobs[:, 3]
        p4 = cumprobs[:, 3]
        return torch.stack([p0, p1, p2, p3, p4], dim=-1)         # (batch, 5)

# Training
head = OrdinalHead()
p_S = head(student_dot_product)       # (batch, 5)
# p_T: (batch, 5) — teacher's CORAL output [p0, p1, p2, p3, p4]
loss = F.kl_div(p_S.log(), p_T, reduction='batchmean')

# Inference — discard head, use dot product directly
scores = query_emb @ doc_emb.T
```

---

### Way 1 vs Way 2

| | Way 1 (Listwise) | Way 2 (Ordinal head) |
|---|---|---|
| Distribution shape | $n_\text{docs}$ (list-level) | 5 (grade-level, per doc) |
| Teacher info used | Expected grade or $p_3 + p_4$ weight | Full $[p_0 \dots p_4]$ |
| Inference change | None | Discard head |
| Negatives needed | Yes — need a meaningful list | No — pointwise |
| Preserves ordinal structure | Partially | Fully |
| Implementation complexity | Low | Medium |
| Most similar to | TCT-ColBERT, SimLM | CORAL distillation literature |

---

### Recommended Combined Loss

Use Way 2's ordinal KL as a per-pair **auxiliary loss** and Way 1's listwise KL as the **main ranking loss**. The ordinal head anchors the scalar's meaning in grade-space; the listwise KL shapes relative ordering across the candidate list:

$$
\mathcal{L}_\text{total} = \underbrace{\mathcal{L}_\text{listwise-KL}}_{\text{main: list-level ranking}} + \lambda \underbrace{\mathcal{L}_\text{ordinal-KL}}_{\text{aux: grade calibration}} + \mu \underbrace{\mathcal{L}_\text{InfoNCE}}_{\text{contrastive: hard negatives}}
$$

---

## 4. Recommended Setup for CORAL Teacher → Bi-Encoder Student

Given: DeBERTa teacher with CORAL loss (5-class ordinal output), BiEncoder student (dot product or cosine similarity), 3M labelled QIPs.

**Loss combination:**
- **Main loss**: Listwise KL with expected grade $\hat{y}_T = \sum_c c \cdot p_c$ as the teacher scalar, softmax over hard-negative lists.
- **Auxiliary loss**: Ordinal KL (Way 2 above) using the full $[p_0 \dots p_4]$ vector per (q, d) pair.
- **Contrastive term**: InfoNCE on hard negatives to maintain clear separation.

$$
\mathcal{L}_\text{total} = \underbrace{\text{KL}(p_T^{\text{list}} \| p_S^{\text{list}})}_{\text{listwise KL}}
+ \lambda \underbrace{\text{KL}(\mathbf{p}_T^{\text{grade}} \| \mathbf{p}_S^{\text{grade}})}_{\text{ordinal KL (aux)}}
+ \mu \underbrace{(-\log p_S(d^+ \mid q, \mathbf{D}^-))}_{\text{InfoNCE}}
$$

**Negative sampling**: topic-aware batching (TAS-B style) — queries from the same semantic cluster share a batch for harder in-batch negatives.

**Temperature**: sweep $\tau \in \{0.5, 1.0, 2.0\}$ for the listwise KL; start at $\tau = 1.0$.

**Training curriculum**: start with easy negatives (BM25), progressively add ANN hard negatives as the model improves (DRAGON-style). Rebuild the ANN index every $N$ steps.

---

#distillation #biencoder #dense-retrieval #knowledge-distillation #CORAL #ranking #ml-training