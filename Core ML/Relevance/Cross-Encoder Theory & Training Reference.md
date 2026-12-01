# Cross-Encoder Theory & Training Reference


> Tags: #retrieval #cross-encoder #reranking #ordinal-regression #coral #ml-theory

A dense reference for the theory behind cross-encoder rerankers, CORAL ordinal loss, hard-negative mining, and the two-stage IR pipeline. Grounded in what we are doing here but mathematically complete enough to reason about alternatives.

---

## 1. What a Cross-Encoder Is

A **cross-encoder** concatenates the query and document into a single input sequence and runs one transformer over both:

$$

s(q, d) = w^\top h_{\text{CLS}}\!\left([\texttt{CLS},\ q,\ \texttt{SEP},\ d,\ \texttt{SEP}]\right)

$$
where $h_{\text{CLS}} \in \mathbb{R}^D$ is the last-layer hidden state at the `[CLS]` position and $w \in \mathbb{R}^D$ is the learned ranking head. The entire transformer runs **full bidirectional self-attention** across all $|q| + |d|$ tokens simultaneously.

Compare to a **biencoder**, which encodes independently:

$$

s(q, d) = \langle f_\theta(q),\ g_\phi(d) \rangle

$$
The biencoder's representations are computed before either side sees the other. The cross-encoder sees both simultaneously — every query token can attend to every document token at every layer. This is the source of both its quality advantage and its computational cost.

> [!info] The two-stage cascade

> The cross-encoder sits at stage 3 of the retrieval pipeline:
> $$\text{corpus } (10^8) \xrightarrow{\text{bi-encoder ANN}} \text{top-}K_1 (10^3) \xrightarrow{\text{pre-rank}} \text{top-}K_2 (10^2) \xrightarrow{\text{cross-encoder}} \text{top-}k (10)$$
> At $K_2 = 100$, the cross-encoder only scores 100 documents per query. The biencoder's job is to ensure the correct answer is in those 100 — the cross-encoder's job is to put it at rank 1.

### Quality gap 

A biencoder achieves ~8–12 pts lower pairwise accuracy than a cross-encoder on the same data. This is not a training failure — it is a structural consequence of the information bottleneck: the biencoder must compress matching information into a fixed vector *before* seeing the other side. Our measured gap from the example:

| model                                      | pairwise_acc | ndcg@10 |
| ------------------------------------------ | ------------ | ------- |
| bge-reranker-v2-m3 CORAL r1 (no hard negs) | 0.8676       | 0.9629  |
| DeBERTa-v3-large CORAL r1 + hard negs      | 0.8895       | 0.9680  |
| bge-m3 biencoder r1 (MSE)                  | ~0.757       | ~       |


---

## 2. Backbone Architectures

### BERT-family recap

Input: `[CLS] token₁ token₂ ... [SEP] token_{m+1} ... [SEP]`

Each transformer layer runs:
$$

H' = \text{LayerNorm}(X + \text{MHA}(X)), \qquad H = \text{LayerNorm}(H' + \text{FFN}(H'))

$$
with scaled dot-product attention:
$$

\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V

$$
The $\sqrt{d_k}$ prevents softmax saturation as head dimension grows.

### DeBERTa-v3-large (current best EN backbone)

Disentangled attention: scores are decomposed into content-to-content, content-to-position, and position-to-content terms:
$$

A_{ij} \propto H^c_i (H^c_j)^\top + H^c_i (P^r_{i|j})^\top + P^r_{j|i} (H^c_j)^\top

$$
where $P^r$ are relative position embeddings. The cross terms (`content × position`) make DeBERTa particularly strong at "this word, in this relative position, matters here" — exactly what a reranker needs to distinguish "cheap laptop" from "laptop case" when a query says "cheap".

Pretraining: Replaced-Token Detection (ELECTRA-style). A small generator proposes token replacements; DeBERTa classifies every token as original or replaced. This uses 100% of tokens for gradient (vs 15% for BERT MLM), giving ~3–4× sample efficiency.

### BGE-Reranker-v2-m3 (current multilingual backbone)

Architecture: XLM-RoBERTa-large (560M, 100+ languages). Pretrained on MSMARCO + multilingual cross-encoder data. Key difference from DeBERTa: capacity is shared across 100+ languages, so per-language EN quality is lower. Our r1 gap: −2.2 pts pairwise_acc vs DeBERTa r1 (with hard negatives).

Use case: when French (CA) or Spanish (MX) coverage is needed without separate per-locale models. Zero-shot multilingual transfer is the value proposition.

> [!warning] Backbone pretraining creates a strong prior

> `bge-reranker-v2-m3` was pre-trained as a cross-encoder ranker on MSMARCO. You are fine-tuning a prior, not training from scratch. This is why convergence is fast (steps 2k–5k) and why small LR (1e-5) is critical — large LR destroys the pretrained relevance head.

  
---

## 3. Loss Functions

### 3.1 Pointwise MSE 

$$

\mathcal{L}_\text{MSE} = (s - y)^2, \qquad y = \frac{\text{rating}}{4} \in \{0, 0.25, 0.5, 0.75, 1.0\}

$$

**Why this fails on imbalanced ordinal data**: With 78.9% of rows at label=1.0, a constant predictor $s \equiv \bar{y} \approx 0.91$ achieves $\text{MSE} \approx \text{Var}(Y) \approx 0.13$ for free. More critically, the label=0 class (0.5% of rows) contributes nearly zero gradient — the shared weight vector gets pulled by the majority class and the predicted mean score ordering can invert: $\mathbb{E}[s \mid y=0] > \mathbb{E}[s \mid y=0.25]$. We observed exactly this.

### 3.2 BCE 

$$

\mathcal{L}_\text{BCE} = -\bigl[y \log \sigma(s) + (1-y) \log(1 - \sigma(s))\bigr]

$$
With `pos_weight = N_- / N_+` to compensate for class imbalance. Calibrated: $\sigma(s) \to P(y=1 \mid q, d)$.

**Why this plateaus**: BCE is pointwise — each row is an independent binary classification. It has no knowledge that two rows share a query, so it cannot directly optimise within-query ordering (`pairwise_acc`). MiniLM stalled at `pairwise_acc ≈ 0.667` with BCE; switching to BPR broke the plateau.

### 3.3 BPR 

For a query $q$ with positive $d^+$ and negative $d^-$:
$$

\mathcal{L}_\text{BPR} = -\log \sigma(s_+ - s_-)

$$
Directly optimises within-query ordering. Uncalibrated (threshold ≠ 0). BPR with $N=1$ negative is the 2-element case of InfoNCE.

**Why we moved past it**: variance is high when negatives are easy — most pairs are already ordered correctly, contributing near-zero gradient. Hard negatives help, but CORAL's ordinal structure is strictly stronger for a 5-level label.

### 3.4 CORAL: Rank-Consistent Ordinal Regression (current loss)

  CORAL (Cao, Mirjalili & Raschka 2020) is the confirmed best loss for this task. For $K=5$ ordinal levels (ratings 0–4), define $K-1=4$ binary tasks:

$$

r_k(q,d) = \mathbf{1}[y_{q,d} \geq k], \qquad k \in \{1, 2, 3, 4\}

$$

All four tasks share the **same backbone logit** $s = w^\top h_\text{CLS}$, with only a learned per-threshold scalar bias $b_k$:

$$

P(y \geq k \mid q, d) = \sigma(s + b_k)

$$
The loss is the mean of $K-1$ independent binary cross-entropies:
$$

\mathcal{L}_\text{CORAL}(s, y) = -\frac{1}{K-1} \sum_{k=1}^{K-1} \Bigl[ r_k \log \sigma(s + b_k) + (1-r_k) \log(1 - \sigma(s + b_k)) \Bigr]

$$
> [!info] Rank-consistency guarantee

> If the biases satisfy $b_1 > b_2 > b_3 > b_4$, then $P(y \geq 1) > P(y \geq 2) > P(y \geq 3) > P(y \geq 4)$ for *any* fixed $(q, d)$ — the predicted cumulative probabilities are monotone by construction. This cannot happen with independent binary heads.

  
**Why CORAL fixes the label=0 inversion**: Task $k=1$ has targets $r_1 = 0$ for label=0 rows and $r_1 = 1$ for everything else. This is a dedicated BCE classifier with its own gradient, independent of label frequency. The 0.5% of label=0 rows now contribute a full BCE gradient to task 1 on every step, regardless of the 78.9% majority pulling the shared score upward. The shared score can move towards high-relevance rows while $b_1$ shifts downward to correctly classify label=0 as $P(y \geq 1) \approx 0$.

**Inference**: only the raw backbone logit $s$ is used for reranking. The biases are not needed — they only shift the per-threshold probability. **Zero inference overhead** vs MSE.

**Bias initialisation**: linearly from $+(K-2)/2$ down to $-(K-2)/2$ (for $K=5$: $[+1.5, +0.5, -0.5, -1.5]$), giving rank-consistent priors from step 0. Biases are placed in the no-weight-decay group.

**Expected teacher output for distillation**:
$$

\hat{t} = \mathbb{E}\!\left[\frac{Y}{K-1} \,\middle|\, q, d\right] = \frac{1}{K-1} \sum_{k=1}^{K-1} P(Y \geq k \mid q, d) = \frac{1}{K-1} \sum_{k=1}^{K-1} \sigma(s + b_k) \in [0, 1]

$$
This is what `teacher_score` in the biencoder training data represents. At $K=5$: $\hat{t} = 0.25 \cdot \sigma(s+b_1) + 0.25 \cdot \sigma(s+b_2) + 0.25 \cdot \sigma(s+b_3) + 0.25 \cdot \sigma(s+b_4)$, or equivalently weighted: $1.0 \cdot P(\text{Excellent}) + 0.75 \cdot P(\text{Good}) + 0.5 \cdot P(\text{Ok}) + 0.25 \cdot P(\text{Bad}) + 0.0 \cdot P(\text{Irrelevant})$.

> [!tip] CORAL vs MSE vs BPR: empirical gains

---

## 4. Class Imbalance

Our label distribution is heavily skewed: ~79% Excellent (label=1.0), 0.5% Irrelevant (label=0). This creates two problems:

**Problem 1 — gradient starvation of rare classes**: MSE and BCE both weight samples by frequency; the model's optimal shortcut is to predict the majority class. Fix: CORAL's per-threshold tasks isolate rare-class gradient.

**Problem 2 — trivial negative dominance**: even with balanced labels, random negatives are usually trivially easy (large $s_+ - s_-$ from epoch 1). The model earns near-zero gradient from them and appears to train well while not actually improving the hard part of the ranking. Fix: hard-negative mining (§5).

**`pos_weight`** (for BCE path): $w_+ = \min(N_- / N_+, c)$ with cap $c=10$. Theoretically equivalent to oversampling positives by $w_+$. Cheap — one constant, no data manipulation.

**Negative subsampling** (`neg_subsample_ratio`): drop random negatives until `|N| = ratio · |P|`. Empirically a free wall-time win at equal quality — the random easy negatives weren't contributing meaningful gradient. Motivates hard-negative mining: if random negatives are useless, replace them with targeted ones.

---

## 5. Hard-Negative Mining

The most impactful data intervention for a cross-encoder. A **hard negative** is an item the current model scores high but that has low true relevance.
### Why hard negatives matter

Under the BPR or CORAL gradient, the gradient from a negative $d^-$ is proportional to $\sigma(s_- - s_+)$. For a random negative: $s_- \ll s_+ \Rightarrow \sigma(\cdot) \approx 0$ — near-zero gradient. For a hard negative: $s_- \approx s_+ \Rightarrow \sigma(\cdot) \approx 0.5$ — maximum gradient. Hard-negative mining **raises the effective batch size** without raising compute.

### The mining loop (ANCE pattern)

```
1. Train model M₀ (random negatives).

2. For each query: score all (q, d_neg) pairs with M₀, take top-K by score.

These are the hard negatives — items M₀ thinks are relevant but aren't.

3. Train M₁ with positives + mined hard negatives.

4. Repeat if budget allows (M₁ → mine → M₂).

```
This is `mine_hard_negatives.py`. Typical K: 5–15 per query.

> [!warning] False negatives in mined sets

> Items never seen by raters may genuinely be relevant but unlabelled — they appear as hard negatives but are false negatives. Mitigation: remove any item that appears as a labelled positive for that query from the negative pool. We do this in `build_triples`.

> [!warning] Distribution drift

> Hard negatives mined from $M_0$ become stale as $M_1$ trains — $M_1$'s hard negatives are different from $M_0$'s. Full iterative mining (re-mine every epoch) multiplies wall time. In practice one round of mining (r0 → r1) gives the majority of the gain.

### Easy-negative balance

Pure hard-negative training can overfit to the margin and forget base discrimination. Standard fix: keep 10–30% random negatives in the mined training set on top of the mined hard ones.
### Cross-encoder vs biencoder mining contrast

| | biencoder | cross-encoder |

|---|---|---|

| In-batch negatives | free ($B-1$ per query) | impossible (needs full forward per pair) |

| Mining loop cost | ANN over full corpus, cheap | score $K$ candidates per query, expensive |

| Mining model | bi-encoder ANN | cross-encoder or bi-encoder as proxy |

| Typical K | 200 | 5–15 |


The cross-encoder cannot use in-batch negatives because computing $s(q_i, d_j)$ requires a fresh forward pass per pair. Hard-negative mining is therefore the primary mechanism for signal concentration.

---
## 6. Evaluation Metrics

### Ranking metrics (primary for cross-encoders)

**Pairwise accuracy**: for all pairs $(d^+, d^-)$ with label$(d^+) >$ label$(d^-)$ for the same query:
$$

\text{PairAcc} = \frac{1}{|\mathcal{P}|} \sum_{(d^+, d^-) \in \mathcal{P}} \mathbf{1}[s(q, d^+) > s(q, d^-)]

$$
Equivalent to AUROC on per-query ranking. The primary metric for a reranker — it asks "does the model correctly order every relevant vs. irrelevant pair?"

**NDCG@k** (Normalised Discounted Cumulative Gain):
$$

\text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}, \qquad \text{DCG@}k = \sum_{i=1}^k \frac{2^{r_i} - 1}{\log_2(i+1)}

$$
Graded relevance with position discount — an Excellent item at rank 1 is worth more than a Good item at rank 1. The standard metric in TREC/MS-MARCO evaluations. Use k=5 and k=10.

**Spearman ρ**: rank correlation between predicted scores and true labels within each query group. A model-agnostic check on monotone ordering; insensitive to absolute score scale. Useful as a diagnostic but not a checkpoint selection criterion.


**MAE** (Mean Absolute Error): $\mathbb{E}[|s - y|]$ after clipping $s$ to $[0,1]$. Measures absolute calibration. Useful to detect a constant-predictor failure mode (MAE plateau at $\approx \text{Var}(Y)^{1/2}$) but not directly relevant for reranking.

### Retrieval metrics (secondary — inherited from upstream)

**Recall@k**: fraction of relevant items in the biencoder's top-$k$ output. This is the biencoder's metric, not the cross-encoder's. The cross-encoder's job starts after retrieval. It is still useful to report as a sanity check that the cross-encoder is not breaking recall.

> [!tip] Primary metric for checkpoint selection

> Use `pairwise_acc` as the checkpoint selection criterion for the cross-encoder. It directly optimises within-query ordering for all label pairs. `ndcg@10` is a good secondary check — a model with high `pairwise_acc` and low `ndcg@10` may be correctly ordering but placing relevant items too low in rank.

> [!warning] pairwise_acc ≠ recall

> A cross-encoder with `pairwise_acc = 0.89` does not imply high recall — it is operating on a pre-filtered candidate set and ranking *within* it. The biencoder controls recall; the cross-encoder controls ranking quality on the survivors.

  
---

## 7. Training Dynamics

### Learning rate and warmup

We use linear warmup + cosine decay (same schedule as the biencoder):

$$

\eta(t) = \begin{cases} \eta_\text{max} \cdot t / t_\text{warmup} & t \leq t_\text{warmup} \\ \eta_\text{min} + \tfrac{1}{2}(\eta_\text{max} - \eta_\text{min})(1 + \cos(\pi \cdot \tfrac{t - t_\text{warmup}}{T - t_\text{warmup}})) & t > t_\text{warmup} \end{cases}

$$
`lr=1e-5`, warmup 10% of total steps. The pretrained relevance head is fragile — large early gradients can corrupt the pre-trained ordering geometry. DeBERTa-v3 converged to its best checkpoint at ~step 2000 because the pretrained head already has ~99% of the work done.
### AdamW weight decay

Biases and LayerNorm parameters are placed in the **no-decay group** (weight_decay=0). All other parameters use weight_decay=0.01. This is the standard transformer fine-tuning recipe. CORAL biases must be in the no-decay group.

### Batch size and sequence length

`batch=32`, `seq=512`. At 512 tokens, a (query, document) pair fills most of the context window. Longer sequences help for verbose documents but increase memory quadratically via attention.

### Gradient checkpointing and AMP

With `bge-reranker-v2-m3` (560M), full fine-tuning on H100 80GB requires gradient checkpointing at `batch=32, seq=512`. AMP with `bfloat16` is stable on A100/H100.

### Epoch count and early stopping

  3 epochs with patience=22 (on the quick-val) is the default. Our r1 showed best at epoch 2 — epoch 3 regressed (−0.003 `pairwise_acc`). Quick-val `pairwise_acc` is noisy within epoch; rely on full-val at epoch boundaries for checkpoint selection.

> [!warning] Quick-val vs full-val discrepancy

> During r1 training, quick-val `pairwise_acc` oscillated 0.837–0.864 within epoch 3 while full-val showed a clean 0.8683. Quick-val is a stratified subsample — it has higher variance for multi-level ordinal metrics. Use full-val for final checkpoint decisions.

---

## 8. The Two-Stage System End-to-End

The cross-encoder and biencoder are not independent — they form a production system with a shared quality ceiling.

**Recall bottleneck**: if the biencoder's `recall@K` is 0.97, the cross-encoder operates on a candidate set missing 3% of relevant items by construction. No reranking can recover them. The biencoder's recall is the hard ceiling on end-to-end NDCG.

**Reranking budget**: the cross-encoder scores $K$ candidates. At $K=100$ and `recall@100=0.991`, the system retrieves 99.1% of all relevant items; the cross-encoder then places them. The choice of $K$ is the primary knob for the latency/quality trade-off.

**Teacher-student relationship**: the cross-encoder is used as a **teacher** to train the biencoder. The biencoder learns to approximate the cross-encoder's ranking signal, not raw human labels. This is why `teacher_score` in the biencoder training data is the CORAL expected value $\hat{t} = \mathbb{E}[Y/(K-1)]$ from the cross-encoder, not the original rating.

> [!info] Information flow in the pipeline

> ```
> Human ratings → cross-encoder CORAL training → teacher_score parquet
> ↓
> biencoder KL distillation → ANN index
> ↓
> production: ANN retrieval → cross-encoder rerank
> ```
> The cross-encoder sits at two points: (1) as a teacher during biencoder training, (2) as the live reranker. Improving the cross-encoder improves both the biencoder (via better teacher scores) and the final reranked output.

---

## 9. Backbone Comparison and Selection

| backbone | pairwise_acc | ndcg@10 | params | languages | notes |

|---|---:|---:|---:|---|---|

| DeBERTa-v3-large CORAL + hard-neg | **0.8895** | **0.9680** | 435M | EN only | current production |

| bge-reranker-v2-m3 CORAL r1 | 0.8676 | 0.9629 | 560M | 100+ | no hard negs yet |

| MiniLM-L12 CORAL v3 | 0.8529 | 0.9578 | 33M | EN | inference budget |

**Why DeBERTa leads**: disentangled attention + RTD pretraining is purpose-built for English token-level reasoning. XLM-RoBERTa-large spreads capacity across 100 languages; DeBERTa concentrates it on EN.

**When to use bge-reranker-v2-m3**: when FR (CA) or ES (MX) coverage is required. Expected r2 recovery from hard-negative mining: +0.5–1.0 pts `pairwise_acc`. If the post-hard-neg gap vs DeBERTa remains >1 pt, bge's multilingual capacity comes at a structural quality cost for EN.

**When to use MiniLM**: latency-sensitive paths (high-QPS real-time serving). 33M parameters → ~10× faster inference than DeBERTa. Quality is ~4 pts lower on `pairwise_acc`.

---

## 10. CORAL as a Teacher Signal

The cross-encoder is trained once on human ratings, then used indefinitely to **generate soft teacher scores** for downstream biencoder distillation. This is important to understand:

**Why soft CORAL scores dominate hard binary labels for distillation**:

1. **Ordinal calibration**: $\hat{t} = \mathbb{E}[Y/(K-1)]$ encodes the full uncertainty over the 5-level label. A pair with `rating=2` (Ok) has $\hat{t} \approx 0.5$, not a hard 0 or 1.

2. **Consistent within-query ranking**: the cross-encoder has seen query and document together, giving within-query comparisons that are self-consistent. Raw human labels may have annotator inconsistency.

3. **Label noise reduction**: annotators disagree ~15% of the time on adjacent levels. The cross-encoder has smoothed over this noise during its own training.

4. **Dark knowledge**: $P(y=3) = 0.12$ tells the biencoder that this item is "almost Good" — information lost if only the hard label 3 is passed.

> [!tip] Updating teacher scores after cross-encoder improvements

> After each cross-encoder round (r1 → r2 with hard negatives), re-score the training data to update `teacher_score`. The biencoder trained on r2 teacher scores will be strictly better than one trained on r1 teacher scores, because the teacher's ordering is more accurate. This is the systematic improvement loop: better cross-encoder → better teacher signal → better biencoder.

---
## 12. SOTA Models and Approaches

### Architecture taxonomy (2024–2025)

Cross-encoder rerankers have diverged into three families with very different quality/cost profiles:

| family                             | mechanism                                            | quality ceiling    | inference cost               |
| ---------------------------------- | ---------------------------------------------------- | ------------------ | ---------------------------- |
| **BERT-family** (this codebase)    | CLS logit over [q; d]                                |                    | $O(\|q\|+\|d\|)$ per pair    |
| **Generative (seq2seq / decoder)** | generate "true"/"false" token, use log-prob as score | SOTA on TREC/BEIR  | 2–10× slower                 |
| **LLM listwise**                   | prompt an LLM to rank a list of N docs in one call   | SOTA but expensive | $O(N \cdot \|d\|)$ per query |

### BERT-family rerankers

**`naver/trecdl22-crossencoder-debertav3`** — our current EN production backbone. DeBERTa-v3-large fine-tuned on TREC-DL 2022 judgments. Established TREC leaderboard SOTA for encoder-only models in 2022–2023.

**`BAAI/bge-reranker-v2-m3`** — our multilingual backbone. XLM-RoBERTa-large fine-tuned on MSMARCO + multilingual pairs. Part of the BGE family (also includes `bge-reranker-v2-gemma` — a 2B generative reranker).

**`cross-encoder/ms-marco-MiniLM-L-6-v2`** (22M) and `L-12-v2` (33M) — the standard pre-ranker checkpoints. MSMARCO fine-tuned MiniLM. `L-12` reaches MRR@10=0.393 on MSMARCO dev vs 0.404 for large models — within 1 pt at <10% of the params.

**`mixedbread-ai/mxbai-rerank-large-v1`** and **`jina-reranker-v2-base-multilingual`** — community-trained encoder rerankers competitive with BGE-reranker; both based on XLM-RoBERTa with MSMARCO + hard-neg pretraining. Jina v2 adds flash-attention and supports 8K sequences.

**`Alibaba-NLP/gte-reranker-modernbert-8b`** — ModernBERT backbone (decoder with bidirectional attention, RoPE, FlashAttention-2, 8K context). State of the art for encoder-family rerankers on BEIR as of mid-2024. This is the "r5" target in our roadmap.

### Generative rerankers

**MonoT5** (Nogueira et al. 2020): fine-tune T5 to generate the token "true" or "false" given `Query: {q} Document: {d} Relevant:`. Score = $\log P(\text{``true''})$. This reframes relevance as a text-generation problem — the decoder attends to both query and document jointly just like a cross-encoder, but benefits from T5's seq2seq pretraining on a much richer set of tasks.

$$

s(q, d) = \log P_\theta(\text{``true''} \mid \text{``Query: } q \text{ Document: } d \text{ Relevant:''})

$$

MonoT5-3B reached TREC 2019/2020 SOTA at the time of publication. Inference is 3–5× slower than a BERT cross-encoder of comparable encoder depth because the decoder must run even for a single-token output.

**RankLLaMA** (Ma et al. 2023): fine-tune a causal LLM (LLaMA-2) as a pointwise reranker. The LLM generates "Yes" or "No" and the log-prob of "Yes" is the score. Benefits from the LLM's world knowledge and instruction-following for nuanced relevance judgments (e.g. "does this answer the question?"). On BEIR: ~1–2 pts NDCG@10 above MonoT5-3B.

> [!warning] Generative reranker inference cost

> A 3B generative reranker scoring 100 candidates per query at 100 QPS requires ~33 GPUs vs ~3 for a DeBERTa cross-encoder at the same throughput. The quality gain (~1–2 pts NDCG@10) is real but the latency and cost are prohibitive for most production deployments without quantization + speculative decoding.

### LLM listwise rerankers

**RankGPT** (Sun et al. 2023): prompt GPT-4 to rank a list of $N$ documents in a single call using a "sliding window" permutation prompt. The LLM outputs a re-ordered list of doc IDs. No fine-tuning needed — zero-shot with GPT-4. Quality: SOTA on TREC-DL 2019/2020 with GPT-4, but ~$0.05/query at 100 candidates.

**RankZephyr / FIRST** (Pradeep et al. 2023): fine-tune a 7B LLM (Zephyr) on the RankGPT outputs (distillation of listwise GPT-4 ranking into a smaller model). FIRST additionally conditions on the full list in a single pass using a "First Relevant Document" prompt. Open-weight, competitive with GPT-4 RankGPT at ~10× lower cost.

The listwise approach's advantage over pointwise: the model ranks all $N$ documents in one context window, so it can compare them directly ("Document A is more relevant than B because..."). Pointwise cross-encoders score each document independently and can't make direct comparisons.

### SetRank and multi-document attention

A middle ground: **SetRank** conditions the cross-encoder on $N$ (query, document) pairs simultaneously. All documents attend to each other, so the model can learn "given that document A scored high, document B is relatively less relevant." This closes the listwise gap without requiring a generative LLM. Not yet production-common; the main blocker is $O(N \cdot L)$ sequence length for attention.

### ColBERT v2 (pre-ranker role)

As covered in the biencoder theory doc, ColBERT's MaxSim late-interaction is the dominant pre-ranker choice:

$$

s(q, d) = \sum_{i \in q} \max_{j \in d} \langle \hat{h}^q_i,\ \hat{h}^d_j \rangle

$$
ColBERT v2 with PLAID indexing scores top-1000 candidates in ~20ms. Its quality sits between a biencoder and a full cross-encoder — approximately equivalent to MiniLM-L6 on pairwise_acc but with much faster inference over large candidate sets.

### Key papers

| paper                                         | contributions                                             |
| --------------------------------------------- | --------------------------------------------------------- |
| **BERT for re-ranking** (Nogueira & Cho 2019) | established CLS-logit cross-encoder reranking recipe      |
| **MonoT5** (Nogueira et al. 2020)             | generative reranking via T5 seq2seq; TREC-DL SOTA 2020    |
| **DeBERTa-v3** (He et al. 2021)               | disentangled attention + RTD; SOTA encoder for EN ranking |
| **ColBERT v2** (Santhanam et al. 2022)        | late-interaction pre-ranker; PLAID compression            |
| **RankGPT** (Sun et al. 2023)                 | zero-shot listwise LLM reranking                          |
| **RankLLaMA** (Ma et al. 2023)                | LLaMA-2 pointwise reranker; BEIR SOTA for open-weight     |
| **FIRST / RankZephyr** (Pradeep et al. 2023)  | distilled open-weight listwise reranker from GPT-4        |
| **BGE-M3** (Chen et al. 2024)                 | bge-reranker-v2-m3; unified multilingual cross-encoder    |
| **ModernBERT** (Warner et al. 2024)           | RoPE + FlashAttn2 + 8K context; new encoder SOTA base     |
| **CORAL** (Cao et al. 2020)                   | rank-consistent ordinal regression; our active loss       |

### Where our models sit on the SOTA ladder
```

LLM listwise (RankZephyr 7B) ← ~NDCG@10 0.985 on TREC-DL 19 (expensive)

↕ ~2–3 pts

Generative (MonoT5-3B) ← ~0.965

↕ ~1 pt

DeBERTa-v3 CORAL + hard-neg ← ~0.968 on our data ← current production

↕ ~2 pts

bge-reranker-v2-m3 CORAL r1 ← ~0.963 (no hard negs)

↕ ~1 pt

MiniLM-L12 CORAL ← ~0.958 ← pre-ranker candidate

↕ ~5 pts

bge-m3 biencoder r2 ← no NDCG yet ← upstream retriever

```
> [!tip] The next quality jump

> Moving from DeBERTa to a generative reranker (MonoT5-3B or RankLLaMA-7B) is the next architectural step — expect +1–2 pts NDCG@10 at 3–5× inference cost. The correct path is: (1) establish DeBERTa ceiling with full hard-neg mining, (2) quantize to int8 to reclaim latency headroom, (3) swap to generative reranker in the reclaimed budget.