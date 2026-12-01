s# Biencoder Theory & Training Reference
 
> Tags: #retrieval #biencoder #distillation #dense-retrieval #ml-theory

A dense reference for the theory behind biencoders, distillation, and retrieval training. Grounded in what we are doing here but mathematically complete enough to reason about alternatives.

---

## 1. What a Biencoder Is

A **biencoder** (dual-encoder) factorises the scoring function into two independent encoders:
$$

s(q, d) = \langle f_\theta(q),\ g_\phi(d) \rangle

$$

where $f_\theta : \mathcal{Q} \to \mathbb{R}^D$ and $g_\phi : \mathcal{D} \to \mathbb{R}^D$ are transformer encoders (here $\theta = \phi$, shared weights), and $\langle \cdot, \cdot \rangle$ is the dot product. With L2-normalised embeddings this equals cosine similarity:
$$

s(q,d) = \frac{f(q)^\top g(d)}{\|f(q)\| \cdot \|g(d)\|} \in [-1, 1]

$$

**The key computational property**: $g(d)$ is independent of $q$. Every document in the corpus can be pre-encoded once and stored in an ANN index. At query time only $f(q)$ is computed — $O(1)$ w.r.t. corpus size via MIPS (Maximum Inner Product Search).

A **cross-encoder** instead computes:
$$

s(q, d) = h_\psi([q; d])

$$
where $[q; d]$ is the concatenated token sequence and $h_\psi$ runs full self-attention across both. This is $O(N)$ at query time — every candidate must be scored individually.

> [!info] The two-stage pipeline

> **Stage 1** — Biencoder ANN retrieval: retrieve top-$K$ candidates in $\sim$1ms over billions of items.

> **Stage 2** — Cross-encoder re-ranks top-$K$: expensive but only over $K$ items.

> At $K=100$, if `recall@100 ≥ 0.99` the cross-encoder always has the correct answer in its input. The biencoder's absolute ranking quality is irrelevant — only its recall matters.

---
## 2. The Quality Gap: Information Bottleneck

  The quality ceiling of a biencoder is a direct consequence of the **information bottleneck**: to score query $q$ against document $d$, all information relevant to the match must be compressed into a single vector $f(q) \in \mathbb{R}^D$ *before* $d$ is observed (and vice versa).

  Formally, define the mutual information between the query representation and the relevance label:
$$

I(f(q);\ y \mid d) \leq I(q;\ y \mid d)

$$
  The data processing inequality guarantees the biencoder's representation carries no more information than the raw query — but compressing to $D$ dimensions loses information that is *conditioned on* $d$. A cross-encoder has no such constraint because its representation of $q$ is computed *after* seeing $d$.

  **Empirical consequence** (from dense retrieval literature):
- SOTA biencoder $\approx$ SOTA cross-encoder $- 8$–$12$ pts on pairwise accuracy
- With hard negatives, gap narrows to $5$–$8$ pts
- Gap on `recall@100` is typically $<1$ pt because retrieval is an easier task than ranking

---
## 3. Loss Functions

### 3.1 Pointwise MSE (r1, archived)

  Given teacher score $t_i \in [0,1]$ and student score $s_i = \langle f(q), g(d_i) \rangle$:
$$

\mathcal{L}_\text{MSE} = \frac{1}{BN} \sum_{b=1}^B \sum_{i=1}^N (s_{b,i} - t_{b,i})^2

$$

**Why this is weak**: The loss decomposes over individual pairs. The gradient at item $i$ has no knowledge of items $j \neq i$ in the same query group. The model can satisfy the loss by outputting $s_i \approx t_i$ globally (constant shift + scale) without learning any ordering. It is equivalent to a regression problem in embedding space with no ranking structure.

### 3.2 Listwise KL Distillation 

For query $b$ with $N$ items, define the teacher soft distribution at temperature $T$:
where,

$t_{b,i}$​ is the **teacher score** for query b, item i
$s_{b,i}$​ is the **student cosine similarity** for query b, item i

$$

p^T_i = \frac{\exp(t_{b,i}/T)}{\sum_{j=1}^N \exp(t_{b,j}/T)}, \qquad q^T_i = \frac{\exp(s_{b,i}/T)}{\sum_{j=1}^N \exp(s_{b,j}/T)}

$$

The loss is the KL divergence from student to teacher, scaled by $T^2$:
$$

\mathcal{L}_\text{KL} = T^2 \cdot \frac{1}{B} \sum_{b=1}^B \text{KL}(p^T_b \| q^T_b) = T^2 \cdot \frac{1}{B} \sum_{b=1}^B \sum_{i=1}^N p^T_{b,i} \log \frac{p^T_{b,i}}{q^T_{b,i}}

$$

The $T^2$ scaling comes from the gradient analysis. The gradient of $\mathcal{L}_\text{KL}$ w.r.t. the student logit $s_{b,i}$ is:
$$

\frac{\partial \mathcal{L}_\text{KL}}{\partial s_{b,i}} = \frac{T^2}{T} (q^T_{b,i} - p^T_{b,i}) = T(q^T_{b,i} - p^T_{b,i})

$$

Without the $T^2$ scaling, as $T \to \infty$ (maximally soft), the gradient $\to 0$ — no learning despite maximum information transfer. The scaling keeps the gradient magnitude $O(1)$ regardless of $T$.     

> [!tip] Temperature intuition

> - $T \to 0$: hard targets — one-hot on the best item, all gradient concentrated there

> - $T = 1$: standard softmax teacher

> - $T \to \infty$: uniform distribution — gradient signal on every item equally

> - Practical range: $T \in [1.5, 4.0]$. We use $T=2.0$.

**Why listwise KL dominates MSE**: The gradient of $\mathcal{L}_\text{KL}$ w.r.t. $s_{b,i}$ depends on the *relative* position of $s_{b,i}$ vs. the full distribution. If the student over-ranks item $i$ relative to the teacher, $q^T_{b,i} > p^T_{b,i}$ and the gradient pushes $s_{b,i}$ down. MSE has no such relative signal — its gradient $\partial \mathcal{L}_\text{MSE} / \partial s_{b,i} = 2(s_{b,i} - t_{b,i})$ is purely absolute.




### 3.3 In-Batch InfoNCE / Multiple Negatives Ranking Loss 

  With $B$ queries in a batch, let $e^+_b = g(d^+_b)$ be the embedding of query $b$'s positive item (highest teacher-scored). The InfoNCE loss is:
$$

\mathcal{L}_\text{CE} = -\frac{1}{B} \sum_{b=1}^B \log \frac{\exp(\langle f(q_b), e^+_b \rangle / \tau)}{\sum_{j=1}^B \exp(\langle f(q_b), e^+_j \rangle / \tau)}

$$
  where $\tau \ll T$ (we use $\tau = 0.05$). The denominator sums over $B$ items: the diagonal is the positive, off-diagonal are $B-1$ implicit negatives from other queries.

**Gradient analysis**: The gradient of $\mathcal{L}_\text{CE}$ w.r.t. $f(q_b)$ is:
$$

\frac{\partial \mathcal{L}_\text{CE}}{\partial f(q_b)} = \frac{1}{\tau} \left( \sum_{j=1}^B \hat{p}_{bj} \cdot e^+_j - e^+_b \right)

$$

where $\hat{p}_{bj} = \text{softmax}(\langle f(q_b), e^+_j \rangle / \tau)_j$. This is a weighted sum of negative embeddings minus the positive — the classic *push-pull* of metric learning. Each step moves $f(q_b)$ toward $e^+_b$ and away from all negative embeddings.

**InfoNCE as a lower bound on mutual information**: Formally,
$$

I(f(q); g(d^+)) \geq \log B - \mathcal{L}_\text{CE}

$$

  Maximising $B$ (batch size) tightens the bound — this is why larger batches improve contrastive learning. CLIP used $B = 32{,}768$.

**Combined loss (r2)**:
$$

\mathcal{L} = \lambda_\text{KL} \cdot \mathcal{L}_\text{KL} + \lambda_\text{CE} \cdot \mathcal{L}_\text{CE}

$$
with $\lambda_\text{KL} = 1.0$, $\lambda_\text{CE} = 0.1$.

  
### 3.4 Pairwise / Margin Loss (BPR, TripletLoss)

Given a positive $d^+$ and negative $d^-$ for query $q$:
$$

\mathcal{L}_\text{margin} = \sum_{(q, d^+, d^-)} \max\!\left(0,\ \delta - s(q, d^+) + s(q, d^-)\right)

$$

The margin $\delta > 0$ enforces a gap. Efficient only with curated (positive, negative) triplets; constructing these requires a mining step. Less sample-efficient than listwise losses because it only observes one comparison per step.

  
### 3.5 ListNet (SOTA alternative)

ListNet (Cao et al. 2007) defines a probability over the full permutation $\pi$ of $N$ items using the Plackett-Luce model:

$$

P(\pi \mid \mathbf{s}) = \prod_{i=1}^N \frac{\exp(s_{\pi(i)})}{\sum_{j=i}^N \exp(s_{\pi(j)})}

$$

  The loss is the KL divergence between teacher and student permutation distributions. This is strictly stronger than per-query softmax KL (§3.2) because it captures the full joint ordering, not just the marginal at each rank. However, computing the full permutation sum is $O(N!)$ — in practice only the top-1 marginal is used (top-one probability model), which reduces to the softmax KL in §3.2 plus a correction term. BGE v1.5 uses this.


---

  
## 4. Hard Negatives: Theory and Practice

### 4.1 Why hard negatives dominate training signal

Consider the gradient of $\mathcal{L}_\text{CE}$ from a single negative $j$:

$$

\frac{\partial \mathcal{L}_\text{CE}}{\partial f(q_b)} \propto \hat{p}_{bj} \cdot e^+_j

$$

For a **random negative** (items from unrelated queries): $\langle f(q_b), e^+_j \rangle \approx 0$ (near-orthogonal in high dimensions by concentration of measure) $\Rightarrow \hat{p}_{bj} \approx 0$ $\Rightarrow$ **near-zero gradient**. Easy negatives contribute almost nothing to learning after the first few epochs.

For a **hard negative** (semantically similar but irrelevant): $\langle f(q_b), e^+_j \rangle \gg 0$ $\Rightarrow \hat{p}_{bj}$ is large $\Rightarrow$ **large gradient**. The model is strongly pushed to distinguish the query from this near-miss.

This is the **variance collapse** problem: without hard negatives, all negative embeddings cluster near zero relative to the query, and the gradient signal degrades to noise.

### 4.2 Mining Procedure

```

for each query q in training set:

C = ANN_top_K(bienc_r1, q, corpus, K=200) # retrieve with current biencoder

scores = teacher.score(q, C) # cross-encoder scores each candidate

H = {c ∈ C : score(c) < τ_neg} # τ_neg = 0.25–0.30

add H to training data for query q

```

> [!warning] Training instability from too many hard negatives

> If $|H| \gg |P|$ (positives), the loss becomes dominated by hard negatives and the model may collapse — pushing all embeddings apart without learning a coherent space. Standard ratio: 1–3 hard negatives per positive. Use a curriculum: start with random negatives, introduce hard negatives after epoch 1.

**False negatives**: ANN retrieval may return items that are genuinely relevant but unlabelled. These should be filtered using the teacher score (keep only items where $\text{teacher\_score} < \tau_\text{neg}$) — the teacher is a better judge than the binary label.

### 4.3 r2 Simplified Mining (Oversampling from Rated Set)

In r2 we do not mine from the full corpus. Instead, within each query group in the existing rated data, we oversample items with $\text{teacher\_score} < 0.25$:

- 2 of 16 slots per sample reserved for Bad-tier items
- Falls back to random sampling if the query group has no Bad-tier items
- **Limitation**: bounded by what was already rated — misses the long tail of truly irrelevant items in the full catalogue
- **Advantage**: zero extra compute, immediate improvement for queries that do have rated Bad items

True corpus-level ANN mining is r3.

---

## 5. Negative Selection Bias in Engagement Data

Training data from search logs has **survivorship bias**: the production ranker filters the full catalogue to a top-$K$ candidate set before items are shown. Items never shown are never rated.

Formally, let $\mathcal{C} \subset \mathcal{D}$ be the set of shown candidates for query $q$. The training distribution is:
$$

p_\text{train}(d \mid q) = p(d \mid d \in \mathcal{C}_q)

$$

but the inference distribution is:

$$

p_\text{inference}(d \mid q) = p(d \mid d \in \mathcal{D})

$$

These are different distributions. The model is never trained to score items outside $\mathcal{C}_q$, but at inference it must rank items from the full catalogue.

**Consequence**: for any item $d \notin \bigcup_q \mathcal{C}_q$ (never shown), the model has no gradient signal and will produce an arbitrary score. In production this manifests as:

- Tail items (long-tail catalogue) being systematically mis-ranked
- High offline `recall@100` on rated data that does not translate to production recall (because production candidate pool is much larger)

> [!warning] Offline recall ≠ online recall

> Our `recall@100 = 0.991` is computed on the *rated* val split — items already in the production candidate set. True production recall requires ANN retrieval over the full multi-million item catalogue and is generally lower.

**Mitigations**:

1. **Negative oversampling** (r2): corrects the within-query imbalance but not the corpus-coverage gap
2. **In-batch random negatives** (r2): items from other queries are genuinely out-of-distribution for the current query — provides some cross-query negative signal
3. **ANN mining from full corpus** (r3): the only true fix — retrieves items that are in the corpus but were never shown, scores them with the teacher, uses the low-scoring ones as hard negatives

---

## 6. Knowledge Distillation Theory

The framework (Hinton et al. 2015): a **teacher** model $T$ with output distribution $p^T$ and a **student** model $S$ with output distribution $q^S$. Train the student to minimise:

$$

\mathcal{L} = (1 - \alpha) \cdot \mathcal{L}_\text{hard}(q^S, y) + \alpha \cdot T^2 \cdot \text{KL}(p^T \| q^S)

$$

where $y$ is the hard label and $\alpha$ weights the soft-label component. In our case $\alpha = 1$ (no hard label component — we use teacher scores only) and the task-specific loss is the listwise KL.


**Why soft labels are strictly better than hard labels**:

1. **Dark knowledge**: The teacher's full output distribution encodes similarity structure. $P(\text{cat} \mid \text{image of dog}) = 0.01$ from a teacher tells the student that cats and dogs are more similar to each other than to trucks — information lost in the hard label 0/1.
2. **Variance reduction**: Hard labels have Bernoulli variance $y(1-y)$. Soft labels from a teacher have lower variance $\propto \text{Var}[p^T_i]$, which is small when the teacher is confident and larger when uncertain. This is an implicit form of label smoothing.
3. **Calibration transfer**: The teacher's ordinal CORAL scores $E[y/(K-1)] = \sum_{k} P(\text{class} \geq k) / (K-1)$ are self-consistent within a query group — the teacher compared items against each other during its own training. Raw human labels may have annotator inconsistency.

**In our setting**: teacher is a CORAL cross-encoder. Its output:

$$

\hat{t} = \sum_{k=0}^{K-1} \frac{k}{K-1} \cdot P(Y = k \mid q, d) = \frac{1}{K-1} \sum_{k=1}^{K-1} P(Y \geq k \mid q, d)

$$
where $P(Y \geq k) = \sigma(\text{logit} - b_k)$, $b_k$ are the CORAL threshold biases stored in `coral_bias.pt`.


---

## 7. Pooling Strategies

All methods compress the sequence of $L$ token embeddings $\{h_1, \ldots, h_L\} \in \mathbb{R}^{L \times D}$ into a single vector $\mathbf{v} \in \mathbb{R}^D$.

**CLS pooling**: $\mathbf{v} = h_0$ (the `[CLS]` token). Valid only for models where the pretraining objective explicitly routes global information into $h_0$ (BERT MLM with NSP, bge-m3 retrieval pretraining). The model learns to use $h_0$ as an aggregation token through its attention pattern.

**Mean pooling**: $\mathbf{v} = \frac{1}{L} \sum_{i=0}^L h_i$ (sometimes masked to exclude padding). More robust to sequence length variation — longer sequences don't dilute the CLS vector. Used by e5, GTE, most sentence-transformer models.

**Weighted mean**: $\mathbf{v} = \sum_i \alpha_i h_i$ where $\alpha_i \propto \exp(\text{MLP}(h_i))$ or attention weights from a learned query vector. Adds a small parameter overhead; used in some NV-Embed variants.

> [!warning] Pooling is tied to pretraining

> bge-m3 was pretrained with contrastive objectives that route matching information into the CLS token. **Switching to mean pooling post-hoc loses 2–5 pts** because the non-CLS tokens were not trained to carry global matching signal. The same applies in reverse for e5 (mean-pooled during pretraining).

**Multi-vector (ColBERT)**: $\mathbf{V} \in \mathbb{R}^{L \times D}$ — retain all token vectors. Scoring is:

$$

s(q, d) = \sum_{i \in q} \max_{j \in d} \langle \hat{h}^q_i, \hat{h}^d_j \rangle

$$

This is the MaxSim operator. It recovers term-level matching that single-vector biencoders lose. Quality gain: ~5–10 pts pairwise_acc over single-vector, at the cost of a 30–50× larger index.

---


## 8. SOTA Models

### E5 Family (Wang et al. 2022–2024, Microsoft)

Training recipe: massive weakly-supervised contrastive pretraining on $\sim$1B (query, passage) pairs from web data, followed by supervised fine-tuning on a curated mix.

Loss: standard InfoNCE with hard negatives mined from BM25 + a previous-round model. Instruction prefixes (`"query: "` / `"passage: "`) are baked into fine-tuning data — without them, the model's CLS token does not produce task-adapted representations and quality drops 2–4 pts.

`e5-mistral-7b`: replaces the encoder with a decoder (Mistral 7B) with causal mask replaced by bidirectional attention. Uses the last token's embedding as the representation. Scale advantage: 7B parameters vs 560M for encoder models; strong few-shot generalisation from LLM pretraining. On MTEB English: ~70.4 avg (vs bge-m3 ~68.2).

### BGE-M3 (Chen et al. 2024, BAAI)

Three retrieval modes from a single model:

1. **Dense** (our use case): CLS vector, single-vector biencoder
2. **Sparse**: bag-of-words-style lexical weights from MLM head — complementary to dense
3. **ColBERT-style multi-vector**: MaxSim over all token vectors

Training: three-stage.

- Stage 1: RetroMAE self-supervised pre-training (encoder reconstruction objective)
- Stage 2: massive multilingual contrastive pre-training
- Stage 3: fine-tuning with listwise KL distillation + hard negatives mined with an earlier checkpoint

The unified training allows hybrid retrieval: dense + sparse scores fused at query time, with ColBERT as an optional re-ranker without a separate model. We use only the dense head.

### ColBERT v2 (Santhanam et al. 2022, Stanford)

Training: standard contrastive on (query, positive) pairs with hard negatives mined from a BM25 + ColBERT v1 retrieval run. Then distillation from a cross-encoder into the per-token scores via KL on the MaxSim distribution.

PLAID indexing (Santhanam et al. 2022): compresses the per-token index by clustering token vectors and storing cluster IDs + residuals. Reduces index size from 50× back to ~4× vs single-vector, while retaining 95% of the quality gain.

### NV-Embed-v2 (NVIDIA 2024)

Architecture: decoder LLM (Mistral 7B) with:

- Bidirectional attention (removes causal mask)
- Latent attention pooling: a small cross-attention module with $K$ learned query vectors attends to all token hidden states, then the $K$ vectors are mean-pooled

$$

\mathbf{v} = \text{MeanPool}\!\left(\text{CrossAttn}(\mathbf{Q}_\text{learned}, \mathbf{H})\right)

$$

This separates pooling from the backbone architecture, allowing arbitrary pooling strategies without retraining the LLM.

MTEB overall: ~72.3 (state of the art as of late 2024).

### Key Papers

| Paper                                  | Contribution                                                                                                   |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| **DPR** (Karpukhin et al. 2020)        | established biencoder training recipe for open-domain QA; BM25 hard negatives                                  |
| **Sentence-BERT** (Reimers 2019)       | siamese biencoder for semantic similarity; MNRL loss; sentence-transformers library                            |
| **SimCSE** (Gao et al. 2021)           | dropout as minimal augmentation for contrastive learning; proved InfoNCE ↔ alignment + uniformity              |
| **ANCE** (Xiong et al. 2021)           | async hard negative mining — refresh negatives from a checkpointed model every $M$ steps                       |
| **RocketQAv2** (Ren et al. 2021)       | joint training of biencoder + cross-encoder; cross-encoder scores directly supervise biencoder via listwise KL |
| **ColBERT v2** (Santhanam et al. 2022) | multi-vector retrieval + cross-encoder distillation + PLAID compression                                        |
| **BGE-M3** (Chen et al. 2024)          | unified dense/sparse/ColBERT; multilingual; three-stage training                                               |
| **E5-mistral** (Wang et al. 2024)      | LLM encoder; instruction following; weak supervision at scale                                                  |
  

---


## 9. Evaluation Metrics

### Retrieval metrics (primary for biencoders)

**Recall@k**: fraction of relevant items in the top-$k$ retrieved:

$$

\text{Recall@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{|\text{Rel}(q) \cap \text{Top}_k(q)|}{|\text{Rel}(q)|}

$$

where $\text{Rel}(q) = \{d : \text{label}(q,d) \geq \tau\}$ and $\text{Top}_k(q)$ are the top-$k$ items by biencoder score.


**Precision@k**: fraction of top-$k$ items that are relevant:

$$

\text{Precision@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{|\text{Rel}(q) \cap \text{Top}_k(q)|}{k}

$$

Note the precision-recall trade-off: larger $k$ increases recall and decreases precision. For a 2-stage pipeline, the relevant target is $\text{Recall@}K$ where $K$ is the re-ranker budget.


**MRR@k** (Mean Reciprocal Rank):

$$

\text{MRR@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}(d^+_q)}\ \mathbf{1}[\text{rank}(d^+_q) \leq k]

$$

where $d^+_q$ is the first relevant item in the ranked list. Measures how early the first hit appears.

  
### Ranking metrics (secondary for biencoders, primary for cross-encoders)

**NDCG@k** (Normalised Discounted Cumulative Gain):

$$

\text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}, \qquad \text{DCG@}k = \sum_{i=1}^k \frac{2^{r_i} - 1}{\log_2(i+1)}

$$

where $r_i$ is the relevance of the $i$-th ranked item and IDCG is the ideal (perfect) ordering. NDCG handles graded relevance — an Excellent item at rank 1 is worth more than a Good item at rank 1.

  
**Pairwise accuracy**: for all pairs $(d^+, d^-)$ with $\text{label}(d^+) > \text{label}(d^-)$:

$$

\text{PairAcc} = \frac{1}{|\mathcal{P}|} \sum_{(d^+, d^-) \in \mathcal{P}} \mathbf{1}[s(q, d^+) > s(q, d^-)]

$$

This is equivalent to the AUROC for a per-query ranking. It is the primary metric for cross-encoders but the **wrong primary metric for a retrieval model** — a biencoder can have low pairwise_acc while still achieving high recall@100.

  

**Teacher agreement@k**:

$$

\text{TAgr@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{|\text{TeacherTop}_k(q) \cap \text{StudentTop}_k(q)|}{k}

$$

Directly measures how much of the cross-encoder's ranking the biencoder preserves. This is the end-to-end quality metric for a 2-stage system where the cross-encoder re-ranks the biencoder's output.

> [!tip] Metric selection for checkpoint saving

> Use `recall@50` as the primary metric for checkpoint selection. It directly optimises for the 2-stage pipeline target: does the relevant item appear in the candidate set passed to the re-ranker? `pairwise_acc` and `NDCG` are useful diagnostic metrics but wrong optimisation targets.

---

## 10. Training Dynamics and Practical Tips

### Batch size and contrastive learning

The InfoNCE loss is an unbiased estimator of $I(f(q); g(d^+))$ with $B-1$ negative samples. Its variance is $O(1/B)$ — larger batches give a better approximation to the true mutual information lower bound. The gradient signal from hard negatives grows as $B$ grows because there is higher probability of sampling a hard negative from a larger pool.

Practical limits on GPU memory: with bge-m3 (570M), seq=512, grad_ckpt=True on 40GB A100:

- `batch_queries=16`, `items_per_query=16` → ~18GB
- Gradient accumulation over $G$ steps simulates batch size $G \times 16$ without extra memory

### Temperature sensitivity

In the combined loss $\mathcal{L} = \mathcal{L}_\text{KL}(T=2.0) + \lambda_\text{CE} \cdot \mathcal{L}_\text{CE}(\tau=0.05)$, the two temperatures serve different purposes:

- $T = 2.0$ (KL): controls how much the teacher's uncertainty is propagated. High $T$ spreads gradient across all $N$ items per query.
- $\tau = 0.05$ (InfoNCE): controls the sharpness of the in-batch discrimination. Very small $\tau$ creates a near-hard-max, forcing extreme separation in embedding space. Too small → training instability (NaN from overflow in `exp`).

### Gradient checkpointing

Activations for a transformer layer of size $(B \cdot N, L, D)$ cost $O(BNL D)$ bytes. With $\text{layers}=28$ for bge-m3, gradient checkpointing recomputes activations during the backward pass rather than storing them — trades $\sim 20$% step time for $\sim 24\times$ activation memory reduction.

  
### Learning rate schedule

We use linear warmup + cosine decay:

$$

\eta(t) = \begin{cases} \eta_\text{max} \cdot t / t_\text{warmup} & t \leq t_\text{warmup} \\ \eta_\text{min} + \tfrac{1}{2}(\eta_\text{max} - \eta_\text{min})(1 + \cos(\pi \cdot \tfrac{t - t_\text{warmup}}{T - t_\text{warmup}})) & t > t_\text{warmup} \end{cases}

$$

Warmup is critical for fine-tuning — the pretrained embedding space is fragile in early steps. Without warmup, large initial gradients corrupt the embedding geometry and quality never recovers.

### Catastrophic forgetting

Fine-tuning on English domain-specific data risks erasing the multilingual capacity of bge-m3 learned during pretraining. Mitigations:

1. Low LR ($\leq 2 \times 10^{-5}$) — already applied
2. Partial unfreezing — freeze bottom 12 of 28 layers, fine-tune top 16 + pooler
3. Replay buffer — mix a small fraction of multilingual pretraining data into each batch

---

  
## 11. Roadmap

| round | change | expected gain |

|---|---|---|

| **r1** | baseline MSE distillation, random sampling | floor established |

| **r2** | listwise KL + InfoNCE + neg oversampling | +3–6 pts recall@50 |

| **r3** | ANN hard negative mining from full corpus | +2–4 pts recall@50 |

| **r4** | gradient accumulation → effective batch ×4 | +1–2 pts (better InfoNCE) |

| **r5** | asymmetric encoder (separate $f_\theta$, $g_\phi$) | +1–2 pts; larger model |

| **r6** | ColBERT-style multi-vector head | +5–10 pts; 30× larger index |

| **r7** | partial encoder unfreezing (top 8 layers) | +1–3 pts; risk of forgetting |

  
  

---

  

