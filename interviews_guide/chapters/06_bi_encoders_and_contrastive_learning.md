---
title: "06 - Bi-encoders and Contrastive Learning"
tags: [interviews, retrieval, two-tower, contrastive-learning, embeddings, negative-sampling, recommendation]
---

# 06. Bi-encoders and contrastive learning

[Contents](../README.md) | [Previous: Lexical and learned sparse retrieval](./05_lexical_and_learned_sparse_retrieval.md) | [Next: ANN search and vector indexing](./07_ann_search_and_vector_indexing.md)

> *A two-tower model learns exactly what its negatives teach it, and nothing its negatives forgot to ask.*

## Why this matters at Staff and Principal level

The two-tower model is the workhorse of modern retrieval: semantic search, candidate generation for feeds, ads targeting, people-you-may-know, query-to-ad matching, multimodal search. Its architecture is almost trivially simple: encode the query, encode the item, take a dot product. All of the difficulty lives in the training signal: what counts as a positive, what the negatives are, how sampling distorts the softmax, how temperature shapes the geometry, and how the learned space survives contact with an ANN index, a changing catalogue and a model refresh that invalidates every stored embedding.

At Staff level the bar is mechanistic command of the loss. A candidate should derive why in-batch negatives bias toward popular items and how the logQ correction fixes it, explain what temperature does to gradients, reason about hard negatives and false negatives with numbers, and design a distillation pipeline from a cross-encoder. At Principal level the questions become about systems and economics: embedding versioning and backfill cost across a billion-item corpus, whether to have one foundation embedding or many task-specific ones, and how to evolve the representation stack over years without freezing the organisation.

Where senior candidates plateau: they know "use in-batch negatives and a big batch" but cannot say why big batches help, what the softmax over the batch is estimating, or why the model they trained over-recommends head items. They treat hard negative mining as a pure win and are surprised when quality drops due to false negatives. They underestimate the operational cost of changing an embedding model.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Loss mechanics | Writes InfoNCE; uses in-batch negatives | Derives sampled softmax bias and logQ; reasons about temperature gradients and false negatives | Connects loss design to product outcomes such as popularity bias, coverage and freshness |
| Negatives | Random and in-batch | Mixed negatives, ANCE-style dynamic hard negatives, denoising, memory queues | Designs negative strategy as a data pipeline with cost, staleness and labelling budget |
| Architecture and features | Standard towers | Asymmetric towers, feature design, Matryoshka, multi-interest | One vs many embeddings; foundation models across surfaces |
| Production | Trains and exports embeddings | Index compatibility, ANN effects, evaluation against downstream ranker | Versioning, backfill economics, migration strategy, organisational contracts |
| Evaluation | Recall@K on held-out | Exposure-aware evaluation, slice analysis, online ablations | Metric programmes linking embedding quality to business outcomes |

## Primer: what you must own

### The two-tower model

A bi-encoder maps query (or user, context) $x$ and item (document, ad) $y$ independently:

$$
s(x, y) = \frac{f_\theta(x)^\top g_\phi(y)}{\tau},
$$

with $f$ and $g$ the towers (shared or separate weights), embeddings typically L2-normalised (cosine) or unnormalised (inner product), and $\tau$ a temperature. Because the score factorises, $g(y)$ is precomputed for the whole corpus and indexed for maximum inner product search (see [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md)). The price of factorisation: no early interaction between query and item tokens or features, so fine-grained matching (negation, exact constraints, cross features like "price relative to this user's typical spend") is hard. Cross-encoders recover that at a cost; see [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md).

DPR (Karpukhin et al., 2020) is the canonical text version: two BERT encoders, [CLS] embeddings, dot product, trained with in-batch negatives plus one BM25 hard negative per query. The YouTube and Google two-tower recommendation papers (Covington et al., 2016; Yi et al., 2019) are the canonical recommendation versions, with user features (watch history, demographics, context) and item features (ids, content, creator).

### The softmax view and InfoNCE

Retrieval is a classification over the corpus: given $x$, which item $y$ is the positive? The ideal objective is the full softmax

$$
P(y \mid x) = \frac{\exp(s(x,y))}{\sum_{y' \in \mathcal{C}} \exp(s(x,y'))},
$$

with $\mathcal{C}$ the full corpus ($10^6$ to $10^9$ items), infeasible to normalise. We approximate the denominator with a sample of negatives. The **InfoNCE** loss with one positive $y^+$ and negatives $\{y_j^-\}_{j=1}^{K}$:

$$
\mathcal{L} = -\log \frac{\exp(s(x,y^+))}{\exp(s(x,y^+)) + \sum_{j=1}^{K} \exp(s(x, y_j^-))}.
$$

InfoNCE (van den Oord et al., 2018) is a lower bound on mutual information: $I(X;Y) \ge \log(K+1) - \mathcal{L}$. More negatives tighten the bound, which is one theoretical reason larger batches help; the practical reason is that more negatives include more informative ones and better approximate the full softmax.

**Gradient structure.** With $p_j$ the softmax probability over the $K+1$ candidates:

$$
\frac{\partial \mathcal{L}}{\partial s(x,y^+)} = p_+ - 1, \qquad \frac{\partial \mathcal{L}}{\partial s(x,y_j^-)} = p_j.
$$

Each negative is pushed away in proportion to its current probability. Easy negatives (low score) contribute almost nothing; the gradient is dominated by the hardest negatives in the sample. This is why random negatives become uninformative quickly and why hard negatives help, and also why false negatives (which score high because they are actually relevant) are so damaging.

### In-batch negatives

For a batch of $B$ (query, positive item) pairs, compute the $B \times B$ score matrix $S = Q I^\top / \tau$; row $i$'s positive is column $i$, and the other $B-1$ columns are negatives. One matrix multiply gives $B-1$ negatives per query for free, since item embeddings are already computed.

```python
import torch
import torch.nn.functional as F

def in_batch_softmax_loss(q, d, tau=0.05, log_q=None):
    """q, d: [B, D] L2-normalised query and positive-item embeddings.
    log_q: optional [B] log sampling probability of each in-batch item (logQ correction)."""
    logits = q @ d.T / tau  # [B, B]
    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)  # subtract log Q(y_j) for every column j
    labels = torch.arange(q.size(0), device=q.device)
    return F.cross_entropy(logits, labels)
```

Subtleties:

- **Duplicates in batch.** If item $j$ appears as the positive for two queries in the same batch, one row treats a true positive as a negative. For head items in recommendation this is common; mask duplicate item ids (set logits to $-\infty$ for columns with the same item id as the row's positive, except the diagonal).
- **Symmetric loss.** For symmetric tasks (CLIP, query-query similarity) add the item-to-query direction: average of row-wise and column-wise cross-entropy.

### Sampling bias and the logQ correction

In-batch negatives are not uniform over the corpus: an item appears in a batch in proportion to its frequency as a positive in the training stream, $Q(y)$. Popular items are over-represented as negatives. The sampled softmax is then a biased estimator of the full softmax.

Derivation (sampled softmax with importance correction, Bengio and Senecal; Jean et al., 2015; applied to two towers by Yi et al., 2019). Write the full softmax denominator as an expectation under a proposal $Q$:

$$
Z(x) = \sum_{y} e^{s(x,y)} = \mathbb{E}_{y \sim Q}\left[\frac{e^{s(x,y)}}{Q(y)}\right] \approx \frac{1}{K}\sum_{j=1}^{K} \frac{e^{s(x,y_j)}}{Q(y_j)} = \frac{1}{K} \sum_{j=1}^{K} e^{s(x,y_j) - \log Q(y_j)}.
$$

So each sampled negative's logit should be corrected to $s(x,y_j) - \log Q(y_j)$. (The constant $1/K$ shifts all logits equally and cancels in the softmax.) Applying the same correction to the positive's logit is standard in sampled softmax and keeps the estimator consistent; in practice Yi et al. apply $s^c(x,y) = s(x,y) - \log p_y$ to every in-batch logit including the positive.

Intuition: without correction, popular items appear as negatives far more often than under the full softmax, so the model learns to push them down. At the population optimum, the uncorrected logits satisfy $s(x,y) \approx \log P(y \mid x) - \log Q(y) + c(x)$: a pointwise-mutual-information-like score that penalises each item by its log popularity. Corrected training recovers $\log P(y \mid x)$ up to a per-query constant.

Which one you want at serving is a product decision. PMI-like scores favour niche, specific items (good for discovery, often worse for short-term engagement); true conditionals favour popular items. Many teams find the corrected model better for engagement and then add explicit popularity control elsewhere. The thing nobody tells you: the "popularity bias" you see may come from the correction or from its absence, and you must check which regime your system is in before "fixing" it.

**Estimating $Q(y)$ in a stream.** Yi et al. propose a streaming frequency estimator: for each item hash $h(y)$ keep arrays $A[h]$ (last step seen) and $B[h]$ (estimated gap between occurrences); on seeing $y$ at step $t$, update $B[h] \leftarrow (1-\alpha) B[h] + \alpha (t - A[h])$, $A[h] \leftarrow t$; estimate $Q(y) \approx 1/B[h]$ (per-step probability, times batch size for per-batch probability). Count-min-sketch style multiple hashes reduce collisions. It adapts to distribution shift (trending items).

### Mixed negative sampling

In-batch negatives only cover items that appear as positives; items never engaged (the long tail, new items) are never negatives, so the model never learns to push them down and they can score spuriously high at serving (they live in unexplored regions of the space). **Mixed negative sampling** (Yang et al., 2020) adds a second set of negatives sampled uniformly (or from a different distribution) from the whole corpus, shared across the batch:

- in-batch negatives: popularity-distributed, logQ-corrected
- uniform corpus negatives: $B'$ items embedded each step, appended as extra columns for every row, with their own $Q$ in the correction (uniform $Q = 1/|\mathcal{C}|$)

This calibrates the whole index, which is essential because ANN serving searches the entire corpus, not the training distribution.

### Temperature

With normalised embeddings, $s \in [-1/\tau, 1/\tau]$. Temperature sets the sharpness:

- **Small $\tau$ (0.01 to 0.05)**: sharp softmax, the gradient concentrates on the hardest negatives (Wang and Liu, 2021: temperature controls the penalty on hard negatives). Yields uniform, well-separated embeddings, better at fine distinctions; more sensitive to false negatives and label noise.
- **Large $\tau$ (0.1 to 1)**: softer, more tolerant of semantically similar negatives, less uniform space.

Without normalisation, the model can scale norms to change effective temperature, which can destabilise training and couple popularity with norm (popular items grow large norms and dominate MIPS). Learnable temperature (as in CLIP, parameterised as $\log(1/\tau)$ and clipped) is common. Typical: text retrieval $\tau \approx 0.01$ to 0.05 with cosine; CLIP learned to $\approx 0.01$.

Alignment and uniformity (Wang and Isola, 2020): contrastive losses asymptotically optimise alignment (positives close) plus uniformity (embeddings spread on the hypersphere). This lens explains collapse (no uniformity) and why too-small $\tau$ can over-spread semantically similar items.

### Hard negatives

Negatives that score high but are not positives carry most of the gradient. Sources:

- **BM25 negatives** (DPR): top lexical results that are not the answer.
- **Static mined negatives**: retrieve with a trained model, take ranks e.g. 10 to 100 excluding positives, retrain.
- **Dynamic / ANCE** (Xiong et al., 2021): periodically refresh an ANN index of the corpus with the current checkpoint and mine negatives from it asynchronously; negatives stay hard as the model improves. Cost: re-encoding the corpus every few thousand steps (expensive for large corpora; ANCE used an asynchronous refresher with staleness).
- **Recommendation hard negatives**: impressed-but-not-engaged items (shown, skipped), items from the same category as the positive, items retrieved by the current model but not engaged.

**False negatives** are the central risk. In MS MARCO, many "negatives" mined from top ranks are actually relevant (labels are sparse: about one judged positive per query). RocketQA (Qu et al., 2021) estimated a large fraction of top-ranked hard negatives were false negatives and used a cross-encoder to denoise: drop mined negatives the cross-encoder scores as highly relevant. Other mitigations: sample negatives from a band (e.g., ranks 30 to 200 rather than 1 to 10), use positive-aware filtering (score margin thresholds), or distil soft labels from a cross-encoder instead of hard 0/1 labels.

Recommendation-specific: "shown but not clicked" is a weak negative (user may not have noticed it; position bias). Use with low weight and position-aware filtering.

Curriculum: start with random and in-batch negatives (to learn coarse structure), then add hard negatives; starting with very hard negatives from scratch can cause collapse or slow convergence.

### More negatives without more memory

**Cross-batch memory / MoCo queue.** Keep a FIFO queue of item embeddings from recent batches and use them as extra negatives. MoCo (He et al., 2020) encodes queue entries with a slowly updated momentum encoder ($\theta_k \leftarrow m\theta_k + (1-m)\theta_q$, $m \approx 0.999$) so the queue is consistent. Cross-Batch Memory (Wang et al., 2020) uses the online encoder's past embeddings directly, relying on slow drift ("feature drift" is small after early training). Queues give tens of thousands of negatives cheaply; staleness is the cost. Apply logQ correction to queue items too.

**Gradient caching** (Gao et al., 2021, GradCache). Contrastive loss couples all examples in a batch, so you cannot simply split a batch across micro-batches with gradient accumulation (the negatives would change). GradCache:

1. Forward all queries and items in chunks *without* building graphs; collect embeddings.
2. Compute the full-batch loss on embeddings; backprop to get $\partial \mathcal{L} / \partial e$ for every embedding; cache these.
3. Re-run each chunk's forward *with* graph and backprop the cached embedding gradients through the encoder: $\nabla_\theta \mathcal{L} = \sum_i \frac{\partial \mathcal{L}}{\partial e_i} \frac{\partial e_i}{\partial \theta}$.

Exact large-batch gradients with memory of one chunk, at the cost of about one extra forward pass. Data-parallel all-gather of embeddings across GPUs is the other standard trick: each GPU computes its local embeddings, all-gathers to form a global batch of negatives (gradient flows only through local embeddings unless you use a differentiable all-gather).

```python
import torch
import torch.nn.functional as F

def gradcache_step(q_enc, d_enc, q_inputs, d_inputs, chunk, tau, optimizer):
    # 1. embeddings without graph
    with torch.no_grad():
        q_emb = torch.cat([q_enc(x) for x in q_inputs.split(chunk)])
        d_emb = torch.cat([d_enc(x) for x in d_inputs.split(chunk)])
    q_emb.requires_grad_(True)
    d_emb.requires_grad_(True)
    # 2. full-batch loss on embeddings, cache embedding gradients
    logits = F.normalize(q_emb, dim=-1) @ F.normalize(d_emb, dim=-1).T / tau
    loss = F.cross_entropy(logits, torch.arange(len(q_emb), device=logits.device))
    loss.backward()
    gq, gd = q_emb.grad.split(chunk), d_emb.grad.split(chunk)
    # 3. re-forward with graph per chunk, backprop cached gradients
    optimizer.zero_grad()
    for x, g in zip(q_inputs.split(chunk), gq):
        q_enc(x).backward(g)
    for x, g in zip(d_inputs.split(chunk), gd):
        d_enc(x).backward(g)
    optimizer.step()
    return loss.item()
```

(Assumes tensor inputs; with dropout, the RNG state must be replayed in step 3 to keep it exact.)

### Distillation from cross-encoders

Cross-encoders are much more accurate but cannot index. Distil their judgments into the bi-encoder:

- **Margin-MSE** (Hofstätter et al., 2020): for triples $(q, d^+, d^-)$, match score margins:

$$
\mathcal{L}_{\text{MarginMSE}} = \left( \left(s_S(q,d^+) - s_S(q,d^-)\right) - \left(s_T(q,d^+) - s_T(q,d^-)\right) \right)^2.
$$

Margins remove the need for the student and teacher scores to share a scale.

- **Listwise KL**: for a candidate list per query (positives, hard negatives), match the teacher's softmax distribution: $\text{KL}(p_T \,\|\, p_S)$ with temperatures for each. Captures relative preferences among many candidates, including graded "partially relevant" structure that hard labels destroy, and naturally handles false negatives (the teacher gives them high probability).

Teacher scores are computed offline for mined candidates; RocketQAv2 and others train teacher and student jointly. Distillation is generally the single largest quality lever for bi-encoders after hard negatives. In recommendation, the "teacher" is often the production ranker, and the retriever is trained on ranker scores over logged candidate sets (see [Retrieval system architecture](./04_retrieval_system_architecture.md)).

### Tower and feature design

**Asymmetric towers.** Query side runs online per request under tight latency; item side runs offline in batch. So make the item tower large (rich content encoders, many features) and the query tower small, or vice versa when user histories are long but items are simple. In text retrieval, asymmetric models with a small query encoder and large document encoder retain most quality at much lower query latency.

**Feature design, recommendation.**

- User tower: user id embedding (careful: memorises, cold-start), aggregated history (mean pooled or attention-pooled item embeddings of recent engagements, often sharing item embeddings with the item tower), sequence encoders (transformer over last $N$ events), context (time, device, locale, surface), demographics.
- Item tower: item id embedding (hash buckets for huge catalogues), content embeddings (text, image, video), creator or seller id, category, age, popularity features (carefully; they leak popularity into the embedding), language.
- **No cross features**: anything requiring both user and item must be either dropped or approximated.

**Pitfalls.** Item id embeddings dominate head items and are untrained for new items; use dropout on id features and content features as a fallback. Popularity features in the item tower can make the embedding norm encode popularity (with inner product scoring), which is a hidden popularity prior. Leakage: features computed after the engagement event.

**Multi-interest users.** A single user vector averages interests; the ANN neighbourhood of an average is often nothing the user wants. Multi-interest models (MIND, ComiRec) produce $K$ user vectors (capsule routing or self-attention), each retrieving separately; training picks the interest vector closest to the target item.

### Embedding dimension and Matryoshka

Dimension trades quality against memory, ANN latency and bandwidth. Typical: 64 to 256 for recommendation, 384 to 1024 for text. Diminishing returns are steep; rank of the useful signal is often low.

**Matryoshka Representation Learning** (Kusupati et al., 2022) trains so that prefixes of the embedding are themselves good embeddings: apply the loss at several prefix lengths $m \in \{32, 64, 128, 256, 768\}$ and sum:

$$
\mathcal{L}_{\text{MRL}} = \sum_{m \in \mathcal{M}} c_m \, \mathcal{L}\left(f(x)_{1:m}, g(y)_{1:m}\right).
$$

Uses: a short prefix for coarse ANN search and the full vector for re-scoring; choosing dimension per deployment without retraining; adaptive retrieval cost. Prefixes must be renormalised if using cosine.

### Anisotropy and collapse

**Anisotropy**: pretrained transformer embeddings occupy a narrow cone; average cosine between random sentences can be 0.6 or more, so cosine similarity is poorly discriminative (Ethayarajh, 2019). Contrastive fine-tuning fixes it by enforcing uniformity; post-hoc fixes include whitening (mean-centre and apply a PCA whitening transform) and BERT-flow.

**Dimensional collapse**: embeddings occupy a low-rank subspace even without full collapse (Jing et al., 2022). Diagnose by the singular value spectrum of a batch of embeddings: rapid decay means wasted dimensions. Causes: strong augmentation-free objectives, too-large temperature, projection heads, too few negatives. **Complete collapse** (all embeddings identical) happens in non-contrastive setups without negatives or with bugs (e.g., all negatives masked). Monitoring: effective rank (exponential of the entropy of normalised singular values), mean pairwise cosine, norm distributions.

### Multilingual and multimodal

**CLIP** (Radford et al., 2021): image and text towers, symmetric InfoNCE over a batch of 32k pairs with learned temperature, trained on 400M pairs. The same recipe underlies product image search, multimodal ads retrieval and video retrieval. Engineering lessons: huge batches matter, data quality and deduplication matter more than architecture, modality gap (image and text embeddings occupy separate cones) persists and affects mixed-modality indexes.

Multilingual: start from multilingual encoders (mBERT, XLM-R, LaBSE-style), train with parallel data (translation pairs as positives) to align languages, then task data. Watch for language bias in retrieval (the model prefers same-language documents even when cross-lingual ones are better), and per-language quality on low-resource languages.

### Domain adaptation

Pretrained dense retrievers degrade out of domain (BEIR showed many falling below BM25). Options, in rough order of cost: continued pretraining on in-domain text with contrastive objectives (Contriever-style cropping), synthetic query generation (GPL: generate queries with T5 or an LLM, mine negatives, label with a cross-encoder margin; InPars and Promptagator use LLMs to generate queries), fine-tuning on in-domain labels, and hybrid with BM25 as a robust fallback. LLM-generated synthetic data is now the dominant practical approach when labels are scarce, with filtering (round-trip consistency: does the generated query retrieve its source document?) as the quality gate.

### Embedding versioning and backfill

Each model version defines an incompatible space. Upgrading means re-encoding every item (backfill) and swapping the index atomically along with the query tower. Costs:

- **Compute**: 1B items through a 100M-parameter text encoder at ~5,000 items per second per GPU is $2 \times 10^5$ GPU-seconds, about 56 GPU-hours; with a 1B-parameter encoder or long documents, 10 to 100x that.
- **Index build**: hours for billion-scale graph indexes.
- **Dual serving**: during migration, two indexes and two query towers live side by side (2x memory).
- **Downstream consumers**: rankers using retrieval embeddings as features, clustering, analytics, other teams' models trained on these embeddings. Each must be retrained or fed compatible embeddings. This is often the dominant cost.

Mitigations: backward-compatible training (train the new model with a loss that aligns new query embeddings to old item embeddings so partial backfill works, as in "backward compatible representation learning", Shen et al., 2020), learned transformation between versions (a linear map from old to new space for stale items, usually lossy), incremental backfill prioritised by traffic, and a release cadence that batches upgrades.

### Evaluation

Offline: Recall@K and MRR on held-out positives; recall against the downstream ranker; slice by popularity bucket (head vs tail), freshness, query class, language. Watch for temporal leakage: split by time, not randomly. For recommendation, beware that held-out engagements are exposure-biased (see [Retrieval system architecture](./04_retrieval_system_architecture.md)). Check embedding health: effective rank, norm distributions, popularity correlation of scores. Evaluate through the ANN index, not only with exact search: a model that wins with brute force can lose after quantisation if its space is less ANN-friendly. Online: A/B as a candidate source, with source-level diagnostics. More in [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

## Question bank

The questions escalate from the loss to negatives to systems economics; the strongest signal usually comes from probing the candidate's own production experience with negatives.

### Foundations

#### Q06.1 — Why the two-tower factorisation
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Why do retrieval systems use bi-encoders rather than cross-encoders for the first stage, and what does the factorisation cost in quality?

**Listen for:**

- Precomputable item embeddings and sublinear MIPS
- No early interaction: loses fine-grained matching and cross features
- Quantified latency difference
- Distillation and reranking as compensation

<details markdown="1">
<summary>Model answer</summary>

A cross-encoder computes $s(x,y) = h(x \oplus y)$ jointly; scoring $N$ items costs $N$ forward passes per query. A bi-encoder computes $s(x,y) = f(x)^\top g(y)$; $g(y)$ is precomputed for the corpus, and at query time we compute one $f(x)$ and run ANN search, sublinear in $N$. For 100M documents, a cross-encoder would cost $10^8$ BERT passes per query; a bi-encoder costs one encoder pass plus a millisecond-scale ANN lookup.

Cost of factorisation: all information about $y$ must be compressed into one vector independent of the query, and the interaction is a single inner product. It cannot represent query-specific attention to parts of the document, exact constraints, negation, numeric comparisons or user-item cross features. Empirically, cross-encoders beat bi-encoders by several nDCG points in-domain and more out-of-domain. Inner products in $d$ dimensions also have limited capacity to represent arbitrary top-$k$ sets (a sign-rank style argument: some relevance patterns need high dimension).

Compensation: use bi-encoders for recall at depth (hundreds to thousands), rerank with cross-encoders; distil cross-encoder knowledge into the bi-encoder; use late interaction (ColBERT) as a middle ground.

</details>

**Follow-ups:**

- What is late interaction and where does it sit on this trade-off? (Per-token vectors with MaxSim; more storage, more expressive.)

**Red flags:**

- Cannot explain why item embeddings can be precomputed.

#### Q06.2 — In-batch negatives
`Level: Foundations` · `Type: Coding` · `Time: ~10 min`

**Ask:** Implement an in-batch softmax loss for a two-tower model in PyTorch. Then tell me two bugs that commonly appear in production versions.

**Listen for:**

- Correct $B \times B$ logits, diagonal labels, temperature
- Normalisation choice
- Duplicate items in batch (false negatives)
- Popularity bias without logQ
- Distributed all-gather for more negatives

<details markdown="1">
<summary>Model answer</summary>

```python
import torch
import torch.nn.functional as F

def in_batch_loss(q, d, item_ids, tau=0.05):
    q = F.normalize(q, dim=-1)
    d = F.normalize(d, dim=-1)
    logits = q @ d.T / tau
    same_item = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    eye = torch.eye(len(q), dtype=torch.bool, device=q.device)
    logits = logits.masked_fill(same_item & ~eye, float("-inf"))
    labels = torch.arange(len(q), device=q.device)
    return F.cross_entropy(logits, labels)
```

Common bugs:

1. **Duplicate positives** in the batch treated as negatives (fixed above by masking by item id). For head items, a batch of 4,096 may contain the same item several times.
2. **No sampling-bias correction.** In-batch items are sampled proportionally to positive frequency; without subtracting $\log Q(y)$, the model learns a PMI-like score. Whether that is a bug depends on the product, but it is usually unintended.
3. **Distributed training without all-gather.** Each GPU sees only its local batch as negatives; the effective number of negatives is the per-GPU batch.
4. **Temperature with unnormalised embeddings**, letting norms explode.
5. **Labels misaligned after shuffling or deduping** the item side.

</details>

**Follow-ups:**

- How do you add uniform corpus negatives? (Extra columns with their own logQ.)

**Red flags:**

- Builds the negatives with a Python loop, or labels on the wrong axis.

#### Q06.3 — Temperature
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** What does the temperature in InfoNCE do, and how would you choose it?

**Listen for:**

- Sharpness of softmax, concentration of gradient on hard negatives
- Interaction with normalisation; range of logits
- Uniformity vs tolerance to semantically similar negatives and false negatives
- Learnable temperature; typical ranges

<details markdown="1">
<summary>Model answer</summary>

With cosine similarity in $[-1,1]$, logits lie in $[-1/\tau, 1/\tau]$. The gradient on negative $j$ is its softmax probability $p_j \propto \exp(s_j/\tau)$. Small $\tau$ makes $p_j$ concentrate on the highest-scoring negatives, so the loss behaves like a hard-negative-focused objective; large $\tau$ spreads gradient across all negatives, approaching a mean-difference objective.

Small $\tau$: more uniform embedding distribution, sharper discrimination, better at fine-grained retrieval; but more sensitive to false negatives (a relevant item mislabelled as negative gets huge gradient) and noisy labels. Large $\tau$: smoother, more tolerant, but embeddings less separated, poorer top-rank precision. Too large with cosine also bounds the achievable loss: even perfect separation yields only $e^{2/\tau}$ odds.

Choice: tune on a validation recall metric; typical 0.01 to 0.1 for cosine. Or learn it (parameterise $\log(1/\tau)$, clip to avoid instability, as in CLIP). If using unnormalised dot products, temperature is partly absorbed into norms; normalising and having explicit $\tau$ is more stable.

</details>

**Follow-ups:**

- How does temperature interact with hard negative mining? (Both increase focus on hard negatives; combining very small $\tau$ with very hard mined negatives amplifies false-negative damage.)

**Red flags:**

- "Temperature just scales the loss."

#### Q06.4 — Dot product, cosine, and what the norm is secretly doing
`Level: Foundations` · `Type: Concept` · `Time: ~6 min`

**Ask:** Your two-tower model scores with a raw dot product. A colleague proposes L2-normalising both towers and scoring with cosine plus a temperature. What changes, what do you gain, what do you lose, and how would you decide?

**Listen for:**

- The decomposition $\langle q, d\rangle = \lVert q\rVert \lVert d\rVert \cos\theta$ and the observation that the item norm acts as a query-independent prior.
- That unnormalised training lets popular items grow large norms, so the norm absorbs popularity and dominates retrieval.
- That cosine needs a temperature, because logits bounded in $[-1, 1]$ cannot produce a peaked softmax.
- Awareness that ANN index choice (inner product vs. cosine/L2) must match the training score.

<details markdown="1">
<summary>Model answer</summary>

Write the score as

$$
s(q, d) = \langle q, d\rangle = \lVert q\rVert \, \lVert d\rVert \, \cos\theta_{qd}.
$$

For a fixed query, $\lVert q\rVert$ is a constant and does not change the ranking, but it does scale the logits, so it behaves like a per-query learned inverse temperature. The item norm $\lVert d\rVert$ is different: it multiplies every query's score for that item, so it acts as a query-independent prior. Under a softmax loss with in-batch negatives, items that appear as positives often get pushed to large norms because that is the cheapest way to raise their logit everywhere. The thing nobody tells you is that this is often why a dot-product model "looks great" on head-heavy offline metrics and then serves the same 2,000 popular items to everyone.

Normalising both towers removes both effects. Scores live in $[-1, 1]$, so the softmax needs an explicit temperature $\tau$ (typically 0.02 to 0.1) to become peaked: with $\tau = 1$ the gap between the best and a random item is at most $e^{2} \approx 7.4\times$, far too flat to learn from. With $\tau = 0.05$ the same cosine gap becomes $e^{40}$.

What you gain:

- Popularity no longer leaks in through the norm; relevance has to be expressed through direction. Tail recall usually improves.
- Training is more stable; logits cannot blow up, and mixed precision is safer.
- Cosine, inner product and L2 distance become equivalent rankings on the unit sphere, so any ANN index type works, and quantisation errors are bounded.

What you lose:

- A free, learned popularity/quality prior. In recommendation that prior is often genuinely useful. If you remove it, either add it back explicitly (a separate scalar bias term combined at ranking time, or a logQ-style correction you deliberately keep partial) or accept a head-recall drop.
- Per-query confidence: unnormalised $\lVert q\rVert$ encodes how peaked the query's distribution is; with a global $\tau$ every query gets the same sharpness.

How to decide: run both, and slice the evaluation. Report recall@K separately for head, torso and tail items and for head and tail queries, plus coverage (fraction of catalogue ever retrieved) and the correlation between item norm and item frequency in the dot-product model. If that correlation is high and tail recall is poor, normalise. A common production compromise is cosine for the retrieval embedding plus an explicit, separately-tuned popularity term in the downstream ranker, which keeps the prior visible and controllable instead of buried in a norm.

Finally, the index must match the training metric. Training with dot product and serving from a cosine HNSW index silently throws away the norm signal; training with cosine and serving inner product on unnormalised exports is a bug if anything in the pipeline forgets to normalise.

</details>

**Follow-ups:**

- How would you measure whether item norms are encoding popularity? (Spearman correlation between $\lVert d\rVert$ and log training frequency.)
- Why might you want to make $\tau$ learnable, and what can go wrong if you do?
- Your ANN library only supports L2. How do you serve a dot-product model? (Augment vectors with an extra dimension so max inner product becomes nearest neighbour.)

**Red flags:**

- Claims cosine and dot product are "basically the same" without mentioning norms.
- Normalises without adding a temperature and cannot explain why training stalls.
- Ignores the train/serve metric mismatch in the ANN index.

#### Q06.5 — Back-of-envelope: what does a full re-embed cost?
`Level: Foundations` · `Type: Estimation` · `Time: ~8 min`

**Ask:** You have 1 billion documents averaging 256 tokens. Estimate the GPU-hours to re-embed the corpus with (a) a 110M-parameter BERT-base bi-encoder and (b) a 7B-parameter LLM-based embedder, and the storage for the resulting vectors at a few precisions. What decisions does this arithmetic drive?

**Listen for:**

- The rule of thumb of roughly $2N$ FLOPs per token for a forward pass of an $N$-parameter model.
- A realistic utilisation figure rather than peak hardware FLOPs.
- Storage as $\text{docs} \times \text{dim} \times \text{bytes}$, with a quantisation ladder.
- Turning numbers into decisions: refresh cadence, model size, whether to backfill at all.

<details markdown="1">
<summary>Model answer</summary>

**Compute.** A forward pass costs about $2N$ FLOPs per token, where $N$ is the parameter count; at 256 tokens the attention term is small relative to the MLPs, so ignore it.

For BERT-base, $N \approx 1.1\times10^{8}$:

$$
1\times10^{9}\ \text{docs} \times 256\ \text{tokens} \times 2.2\times10^{8}\ \tfrac{\text{FLOP}}{\text{token}} \approx 5.6\times10^{19}\ \text{FLOP}.
$$

An A100-class GPU has about 312 TFLOP/s of dense bf16 peak; encoder inference with padding, tokenisation and I/O typically reaches 30-40% of that, so take roughly $1.2\times10^{14}$ FLOP/s. That gives $5.6\times10^{19} / 1.2\times10^{14} \approx 4.7\times10^{5}$ s, about **130 GPU-hours**. On 64 GPUs that is a couple of hours: cheap enough to re-embed weekly, or on every model release.

For a 7B embedder, the per-token cost is $1.4\times10^{10}$ FLOP, about 64 times more: roughly $3.6\times10^{21}$ FLOP, or **8,000-9,000 GPU-hours**. On 64 GPUs that is about five and a half days. That changes the operating model: you cannot casually iterate on the document tower, and every model update is a scheduled, budgeted backfill.

**Storage.** For $10^{9}$ vectors:

| Representation | Bytes/vector | Total |
|---|---|---|
| 768-d fp32 | 3,072 | ~3.1 TB |
| 768-d fp16 | 1,536 | ~1.5 TB |
| 768-d int8 | 768 | ~770 GB |
| 256-d int8 (Matryoshka truncation) | 256 | ~256 GB |
| PQ, 64 bytes | 64 | ~64 GB |
| Binary 1,024-bit | 128 | ~128 GB |

A 4096-d LLM embedder in fp16 is 8 KB per vector, about 8 TB before any index overhead, which is why such models are nearly always paired with dimension truncation or quantisation.

**Query side** is usually not the bottleneck: at 20k QPS with 16-token queries, BERT-base needs about $20{,}000 \times 16 \times 2.2\times10^{8} \approx 7\times10^{13}$ FLOP/s, under one GPU at realistic utilisation, though latency SLOs and batching dictate more replicas. A 7B query encoder at the same load needs tens of GPUs and adds real latency, which pushes toward asymmetric designs: large document tower offline, small query tower online, aligned by distillation.

**Decisions this drives:**

- Freshness: with a cheap encoder, new documents are embedded in streaming; with an expensive one, you batch and accept lag, or use a small model for fresh items until the next backfill.
- Versioning: if a backfill takes days, the old and new embedding spaces must coexist, so you need dual indexes or a compatibility-trained model (see [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md)).
- Model choice: a 1-2 point recall gain from the 7B model has to pay for roughly 60 times the backfill cost and the index memory; often a distilled mid-size encoder is the right answer.

</details>

**Follow-ups:**

- How would you cut the 7B backfill time by half without a new model? (Sequence packing, length-sorted batching, fp8, truncating long docs, skipping unchanged docs via content hashing.)
- If only 3% of documents change per day, what is the steady-state embedding cost?
- What index memory overhead does HNSW add on top of the raw vectors?

**Red flags:**

- Uses peak FLOPs as if achievable, or is off by more than an order of magnitude.
- Never converts the numbers into a refresh or versioning decision.
- Forgets that index structures add memory beyond raw vectors.

### Depth

#### Q06.6 — Derive the logQ correction
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Derive why in-batch sampled softmax is biased and how the logQ correction fixes it. Then tell me what the uncorrected model learns, and whether you would always correct.

**Listen for:**

- Importance sampling estimate of the partition function
- Corrected logits $s - \log Q$
- Uncorrected learns a PMI-like score penalising popular items
- Streaming estimation of $Q$; per-batch vs per-example probability
- Product judgement about which score is desired

<details markdown="1">
<summary>Model answer</summary>

Target: maximise $\log P(y^+ \mid x) = s(x,y^+) - \log Z(x)$ with $Z(x) = \sum_{y \in \mathcal{C}} e^{s(x,y)}$. The gradient is $\nabla s(x,y^+) - \mathbb{E}_{y \sim P(\cdot \mid x)}[\nabla s(x,y)]$, requiring an expectation under the model distribution over the whole corpus.

Sampled softmax approximates the expectation using samples from a proposal $Q$. By importance sampling,

$$
Z(x) = \mathbb{E}_{y \sim Q}\left[\frac{e^{s(x,y)}}{Q(y)}\right],
$$

so the sampled estimate uses weights $e^{s(x,y_j) - \log Q(y_j)}$. Equivalently, compute the softmax over corrected logits $s^c(x,y_j) = s(x,y_j) - \log Q(y_j)$ (the $1/K$ constant cancels). With $Q$ the in-batch sampling distribution (frequency of the item as a positive in the stream), this is the logQ correction.

Without correction, consider the population optimum. The uncorrected sampled softmax treats in-batch samples as if they were uniform; at optimum, the logits satisfy approximately $s(x,y) = \log P(y \mid x) - \log Q(y) + c(x)$. The model learns $\log \frac{P(y \mid x)}{Q(y)}$, a pointwise-mutual-information-like score: popular items are penalised by their log popularity. With correction, $s(x,y) \to \log P(y \mid x) + c(x)$.

Estimating $Q$: streaming frequency estimation with hashed arrays (Yi et al.), or offline counts over the training window. Use the probability that the item appears in a batch; for in-batch sampling with large batches, $1 - (1-p_y)^B \approx B p_y$, whose log differs from $\log p_y$ by the constant $\log B$, which cancels.

Should you always correct? The corrected model estimates the true conditional, which is popularity-heavy; the uncorrected model is a discovery-oriented PMI score. In my experience, correction usually improves engagement-oriented recall metrics and A/B results for candidate generation (as Yi et al. report), but if the product values discovery or long-tail exposure, partial correction ($s - \alpha \log Q$, $\alpha \in [0,1]$) is a useful knob. Decide by A/B, and know which regime you are in before someone "fixes popularity bias" in the wrong direction.

</details>

**Follow-ups:**

- How does the correction change with mixed negatives? (Each negative source has its own $Q$; uniform negatives use $\log(1/|\mathcal{C}|)$, effectively a constant shift between sources that matters.)
- What happens when $Q$ estimates are stale for trending items? (Under-correction for suddenly popular items; streaming estimators with decay.)

**Red flags:**

- Gets the direction of the bias wrong and cannot reason it out.
- Cannot connect to importance sampling.

#### Q06.7 — Hard negatives and false negatives
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your bi-encoder for QA retrieval plateaus. You add hard negatives mined from your own model's top-10 and quality drops. Explain why and fix it.

**Listen for:**

- False negatives: unlabelled relevant passages in top ranks
- Mining band choice and denoising with a cross-encoder
- Distillation with soft labels as an alternative
- Mixing hard with in-batch/random to retain global structure
- Staleness and refresh cadence

<details markdown="1">
<summary>Model answer</summary>

The top-10 of a reasonable retriever is full of passages that are actually relevant but unlabelled. MS MARCO-style datasets have about one labelled positive per query; RocketQA found a large share of top-ranked "negatives" were relevant upon inspection. Training with them as negatives pushes relevant passages away, which with InfoNCE is especially damaging because high-scoring negatives receive the largest gradients (and more so at low temperature). The model learns contradictory signals and degrades.

Fixes:

1. **Mine from a band**, e.g., ranks 30 to 200, which are hard but less likely to be relevant.
2. **Denoise with a cross-encoder**: drop mined negatives with cross-encoder relevance above a threshold (or with a score within a margin of the positive).
3. **Distil instead of hard-labelling**: use cross-encoder scores as soft targets (margin-MSE or listwise KL); a false negative then gets a high target score rather than being pushed away.
4. **Mix**: keep in-batch and random negatives for global structure; hard negatives are 1 to 7 per query.
5. **Curriculum**: start with in-batch, then add hard negatives after convergence.
6. **Refresh**: re-mine with the improved model (ANCE-style), with the same denoising.
7. **Temperature**: slightly higher $\tau$ when hard negatives are noisy.

Validate by manually labelling a sample of mined negatives to estimate the false-negative rate; that number is the most useful diagnostic.

</details>

**Follow-ups:**

- In recommendations, what is the analogue of false negatives? (Items the user would like but never saw; shown-not-clicked due to position.)

**Red flags:**

- "Use harder negatives" without addressing false negatives.

#### Q06.8 — Mixed negative sampling for recommendation retrieval
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your two-tower candidate generator trained with in-batch negatives retrieves strange long-tail items for some users in production, though offline recall looks fine. Why, and how do you fix the training?

**Listen for:**

- In-batch negatives never include never-engaged items; their embeddings are unconstrained
- Offline evaluation also only covers engaged items
- Mixed negative sampling with uniform corpus negatives and correct $Q$
- Feature-based tail item embeddings vs id embeddings
- Evaluation over full-corpus retrieval through ANN

<details markdown="1">
<summary>Model answer</summary>

In-batch negatives are drawn from items that appear as positives. Items with no or very few engagements never appear as negatives, so nothing pushes them away from users; their embeddings (especially id embeddings, randomly initialised and rarely updated, or content-derived embeddings that drift unconstrained) can land anywhere, including close to many user vectors. At serving, ANN searches the entire corpus, including these items. Offline recall over held-out engagements does not notice because the evaluation candidates are again engaged items, or because evaluation is over a sampled candidate set.

Fixes:

1. **Mixed negative sampling.** Each step, sample $B'$ items uniformly from the full corpus (or from the index population), embed them with the item tower, and add them as shared negatives for every query, with logQ correction using uniform probability. This calibrates scores across the corpus.
2. **Feature design.** For tail items, rely on content features rather than id embeddings; apply id-dropout during training so the content path is trained to stand alone.
3. **Evaluation.** Evaluate recall with full-corpus retrieval through the production ANN index, and add a "junk rate" metric: fraction of retrieved items with very low popularity and low ranker scores, or manual review of tail retrievals.
4. **Guardrails at serving.** Minimum-quality filters for eligibility; but fixing training is the real fix.

</details>

**Follow-ups:**

- How many uniform negatives do you need? (Hundreds to a few thousand shared negatives per batch are cheap; tune on full-corpus recall.)

**Red flags:**

- Only adds a popularity filter at serving.

#### Q06.9 — Scaling the number of negatives
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** You want 65,000 negatives per query for a text bi-encoder, but you can fit a batch of 512 per GPU on 8 GPUs. Give me three ways to get there and their trade-offs.

**Listen for:**

- All-gather across GPUs (4,096 negatives)
- GradCache for exact large batches with chunked recompute
- Memory queue (MoCo or cross-batch memory) with staleness
- Pre-computed static negatives
- Diminishing returns and false-negative rate rising with more negatives

<details markdown="1">
<summary>Model answer</summary>

1. **All-gather embeddings across GPUs.** 8 x 512 = 4,096 in-batch negatives. Gradients flow through local embeddings only unless using a differentiable all-gather, which is usually fine. Not enough alone.
2. **GradCache.** Process a global batch of 65k by chunking: embed without graphs, compute the loss and embedding gradients, re-forward chunks with graphs and backprop cached gradients. Exact full-batch gradients; costs one extra forward pass (~30% more compute) and needs RNG replay for dropout. Combined with all-gather: 8 GPUs x 8,192 per GPU via chunking.
3. **Memory queue.** Keep a queue of 65k item embeddings from previous steps. MoCo uses a momentum encoder for consistency; cross-batch memory uses past online embeddings after warm-up. Cheap; staleness can hurt early in training and with high learning rates. Apply logQ correction to queue items (their sampling distribution is the same stream).
4. **Static precomputed negatives** from an index refreshed periodically (ANCE): hard rather than many.

Trade-offs: more random negatives yield diminishing returns once the batch contains enough informative ones; the number of false negatives in-batch grows linearly with batch size (more chance of near-duplicates), so dedupe and filtering matter more at 65k. CLIP-style training shows large batches help considerably when the data is diverse; for narrow-domain text retrieval, a few thousand negatives plus good hard negatives often match 65k random ones.

</details>

**Follow-ups:**

- Why can't you use plain gradient accumulation? (The loss couples examples; micro-batches would see different negatives.)

**Red flags:**

- Proposes gradient accumulation as equivalent.

#### Q06.10 — Distillation from a cross-encoder
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Design a distillation pipeline from a cross-encoder teacher to a bi-encoder student. Which loss, what data, and what can go wrong?

**Listen for:**

- Candidate generation for distillation (student's own retrieval, BM25, multiple sources)
- Margin-MSE vs listwise KL and their properties
- Teacher calibration and temperature
- Combining with hard labels; data volume
- Teacher errors and capacity gap

<details markdown="1">
<summary>Model answer</summary>

Data: for a large set of queries (logged plus synthetic), retrieve candidates using the current student and BM25 (top 50 to 200 each). Score all (query, candidate) pairs with the teacher offline; this is the expensive step, e.g., 10M queries x 64 candidates = 640M cross-encoder passes, a few thousand GPU-hours with a base-size teacher, which is affordable and reusable.

Loss options:

- **Margin-MSE** on (q, d+, d-) triples: matches teacher margins, scale-free, simple. Works well with one positive and sampled negatives.
- **Listwise KL**: per query, softmax over the student scores of the $n$ candidates vs softmax over teacher scores (with temperature $T_t$); captures full relative ordering among candidates, uses all teacher information, naturally handles false negatives. Usually the stronger choice when you have many candidates per query.
- Combine with in-batch contrastive loss on hard labels for global structure (distillation covers only the mined candidate set).

What can go wrong:

- **Teacher errors propagate**, especially out of domain. Audit teacher accuracy on judged data.
- **Teacher scale and temperature**: cross-encoder logits may be over- or under-confident; tune $T_t$ on validation.
- **Capacity gap**: a bi-encoder cannot represent some cross-encoder distinctions; distillation pushes it to approximate; diminishing returns beyond a point. Ensembles of teachers help.
- **Candidate distribution mismatch**: distil over the distribution the student will face at serving (full-corpus retrieval), not just over BM25 candidates.
- **Staleness**: when the student changes, its retrieved candidates change; re-mine and re-score periodically.

</details>

**Follow-ups:**

- In recommendations, who is the teacher? (Production ranker over logged candidate sets.)

**Red flags:**

- Pointwise MSE on raw teacher scores without considering scale.

#### Q06.11 — Diagnosing embedding collapse
`Level: Senior` · `Type: Debugging` · `Time: ~10 min`

**Ask:** After a training change, recall drops sharply, and you notice that the average cosine between random item embeddings rose from 0.05 to 0.7. What happened and how do you diagnose and fix it?

**Listen for:**

- Collapse or anisotropy; reduced uniformity
- Diagnostics: singular value spectrum, effective rank, norm stats
- Causes: masked negatives bug, temperature too high, learning rate, normalisation change, new feature dominating
- Fixes and regression tests

<details markdown="1">
<summary>Model answer</summary>

Mean cosine of 0.7 means embeddings are clustered in a narrow cone: partial collapse. Retrieval then depends on small differences, ANN quantisation destroys them, and recall falls.

Diagnose:

1. **Spectrum.** Compute singular values of a centred embedding matrix of 10k items; effective rank $\exp(H(\sigma/\|\sigma\|_1))$. A drop from, say, 100 to 10 confirms dimensional collapse.
2. **Loss check.** Is the contrastive loss decreasing normally? If loss is low but collapse happened, negatives may be ineffective (e.g., masking bug that masks all negatives, labels mismatched so the task is trivial).
3. **Diff the change.** Temperature raised or learnable temperature diverged; normalisation removed; a new dominant feature (e.g., a constant-ish feature with large scale) swamping the tower; a projection head with small output; learning rate too high causing a degenerate solution; a data bug where many positives are the same item.
4. **Per-tower check.** Are query embeddings also collapsed? A collapsed item tower with a healthy query tower suggests item feature issues.

Fix the root cause; add regression tests to training: effective rank, mean pairwise cosine, norm distribution, and full-corpus recall must pass thresholds before export. Post-hoc whitening can mitigate anisotropy temporarily, but training fixes are better.

</details>

**Follow-ups:**

- Can a model with mean cosine 0.7 still rank well? (In principle, rankings depend on relative differences; but ANN and quantisation suffer.)

**Red flags:**

- Suggests only lowering learning rate without diagnosis.

#### Q06.12 — In-batch loss when the batch contains duplicates
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Your recommendation training batches are sampled from click logs, so a popular item often appears as the positive for several queries in the same batch, and the same user sometimes appears twice. Write an in-batch softmax loss that handles these collisions correctly, and make it symmetric (query-to-item and item-to-query).

**Listen for:**

- Recognising that a duplicated item is labelled as a negative for the other rows, which is a false negative that punishes the right answer.
- Masking by item ID (not by position) and choosing between "mask out" and "treat as extra positive".
- Using a large negative constant rather than `-inf` when a row could be fully masked, to avoid NaNs.
- Knowing the reverse direction has its own collision pattern (duplicate queries).

<details markdown="1">
<summary>Model answer</summary>

With batch size $B$, query embeddings $Q \in \mathbb{R}^{B\times d}$ and item embeddings $D \in \mathbb{R}^{B\times d}$, the standard loss uses logits $S = QD^\top/\tau$ and cross-entropy with labels on the diagonal. If item $j$ equals item $i$ for $i \ne j$, then column $j$ in row $i$ is the same item as the positive but is scored as a negative. Under a Zipfian click distribution and $B = 4096$, the head item can appear dozens of times per batch, so this is not a corner case: it actively pushes popular positives down.

Two correct fixes:

1. **Mask:** remove off-diagonal columns whose item ID equals the row's positive ID.
2. **Multi-positive:** treat all matching columns as positives and average the log-likelihood over them (supervised-contrastive style).

Masking is simpler and keeps one positive per row; I default to it.

```python
import torch
import torch.nn.functional as F

def in_batch_loss(q, d, q_ids, d_ids, tau=0.05, log_q=None):
    # q, d: [B, dim], L2-normalised; q_ids, d_ids: [B] int64
    logits = q @ d.T / tau                                  # [B, B]
    if log_q is not None:                                   # optional sampling-bias correction
        logits = logits - log_q[None, :]
    B = q.size(0)
    eye = torch.eye(B, dtype=torch.bool, device=q.device)
    neg_fill = torch.finfo(logits.dtype).min / 2            # avoid -inf -> NaN

    # query -> item: mask columns that are the same item as this row's positive
    same_item = d_ids[None, :] == d_ids[:, None]
    l_q2d = logits.masked_fill(same_item & ~eye, neg_fill)
    labels = torch.arange(B, device=q.device)
    loss_q2d = F.cross_entropy(l_q2d, labels)

    # item -> query: mask rows that are the same query as this column's query
    same_query = q_ids[None, :] == q_ids[:, None]
    l_d2q = logits.T.masked_fill(same_query & ~eye, neg_fill)
    loss_d2q = F.cross_entropy(l_d2q, labels)

    return 0.5 * (loss_q2d + loss_d2q)
```

Points worth saying out loud:

- The mask compares IDs, not embeddings. Comparing embeddings would also catch near-duplicates, but at the risk of masking genuine hard negatives.
- `finfo.min / 2` instead of `-inf`: if a row were fully masked, `-inf` everywhere produces NaN. With the diagonal always unmasked that cannot happen here, but the habit protects you when someone adds extra masks later.
- The logQ term is subtracted per column. With duplicates, the sampling probability estimate must still reflect the item's true batch frequency; masking duplicates does not remove the need for the correction. Masking applies to the logits used for the false-negative columns; the correction changes how the remaining negatives are weighted.
- For the reverse direction, the meaningful collisions are duplicate queries (the same user twice), not duplicate items. In recommendation the reverse loss is often down-weighted or dropped because "which user clicked this item" is a much less well-posed question than the forward one.
- With multiple GPUs, gather $D$ and `d_ids` across workers before building the mask, or collisions across shards slip through.

If I used the multi-positive variant instead, the per-row loss becomes

$$
\ell_i = -\frac{1}{|P(i)|}\sum_{p\in P(i)} \log \frac{\exp(S_{ip})}{\sum_{j}\exp(S_{ij})},
$$

where $P(i)$ is the set of columns with the same item ID as row $i$'s positive. It gives popular items more gradient mass, which is sometimes what you want and sometimes the popularity bias you are trying to fight.

</details>

**Follow-ups:**

- How does the duplicate rate scale with batch size under a Zipf distribution, and when does it start to matter?
- Should the same user clicking two different items in one batch be masked in the forward direction? (Usually not masked as negatives in item space, but arguably those are false negatives too.)
- How would you unit-test this function?

**Red flags:**

- Masks by position or not at all and says "it averages out".
- Uses `-inf` and does not think about NaNs.
- Forgets the cross-device gather when building masks.

#### Q06.13 — Loss keeps falling, full-corpus recall does not
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** You doubled the batch size and trained a new bi-encoder. In-batch training loss and in-batch accuracy are clearly better than the baseline. Full-corpus recall@100 against a 50M-item index is flat, and on the tail-query slice it is slightly worse. Walk me through how you debug it.

**Listen for:**

- That in-batch metrics measure discrimination against a small, popularity-biased negative set, not against the whole corpus.
- Checking the evaluation pipeline before blaming the model: index freshness, normalisation, tower version mismatch.
- Specific model-side hypotheses: missing or wrong logQ, temperature drift, shortcut features, duplicates and false negatives.
- A plan that isolates ANN error from model error with brute-force search.

<details markdown="1">
<summary>Model answer</summary>

First, the framing: in-batch loss is a proxy. Each row ranks its positive against $B-1$ negatives drawn roughly in proportion to popularity. Full-corpus recall ranks it against 50M items, most of which are tail items that are almost never in-batch negatives. A model can get much better at separating popular items from each other while getting no better, or worse, at pushing down the long tail. So divergence is expected in principle; the job is to find which mechanism is responsible.

I would go in this order, cheapest and most common first.

**1. Rule out the evaluation pipeline.**

- Recompute recall with exact (brute-force) search on a 1M-item sample. If exact recall improved but ANN recall did not, the index is the problem: the new embedding distribution may suit the HNSW or IVF-PQ parameters worse (higher intrinsic dimension, different norm spread). Check ANN recall against exact top-100.
- Confirm both towers in eval are from the same checkpoint, that the index was rebuilt, and that normalisation is applied identically at train and export time. A query tower from step N and a document index from step N-k is a surprisingly common bug.

**2. Check the sampling-bias correction.** Doubling the batch changes per-batch item frequencies. If logQ is estimated per batch or with a streaming counter tuned to the old batch size, the correction is now wrong, and the model under-penalises popular items. Symptom: the new model's retrieved set has higher average popularity and lower coverage. Measure mean log-frequency of top-100 results versus baseline.

**3. Check temperature.** If $\tau$ is learnable, look at its trajectory. A larger batch can let $\tau$ shrink further, making the model overconfident about fine distinctions among head items while the tail geometry stays crude. Fix $\tau$ at the baseline value and retrain as an ablation.

**4. Check duplicates and false negatives.** A larger batch means more duplicate positives per batch. Without ID masking, popular items get pushed against themselves; the loss still falls because the rest of the batch gets easier, but the geometry around the head degrades.

**5. Look for shortcuts.** If any feature leaks the label within a batch (a request ID, a timestamp bucket shared by a query and its positive, a position feature), in-batch accuracy can be near-perfect while the model learns nothing transferable. Ablate features one at a time and check whether in-batch accuracy collapses while full recall barely moves.

**6. Look at the tail slice specifically.** Tail queries regressing suggests the model is spending capacity on head discrimination. Mixed negative sampling (adding uniformly sampled corpus negatives) directly targets this; if the baseline had it and the new run's batch doubling diluted its share, that alone explains the result.

**7. Instrument better offline metrics.** Add a periodic full-corpus (or large uniform-sample) recall evaluation during training, so you see the divergence point rather than discovering it at the end. In my experience this single change saves more wasted GPU-weeks than any modelling trick.

The likely culprits, in descending order of frequency: stale or mismatched index, wrong logQ after the batch change, then learnable temperature and missing duplicate masking.

</details>

**Follow-ups:**

- How would you compute logQ so it is robust to batch-size changes?
- Exact recall improved by 2 points but HNSW recall did not. What index parameters do you retune first?
- What offline metric would you trust as a go/no-go for an online test?

**Red flags:**

- Trusts in-batch accuracy as a model-quality metric.
- Jumps straight to architecture changes without validating the eval pipeline.
- Cannot explain why larger batches change the effective negative distribution.

### Staff

#### Q06.14 — Feature design for a user tower
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Design the user and item towers for a two-tower candidate generator for an e-commerce home page with 50M items and 200M users. Cover features, how history is encoded, cold start and what you deliberately leave out.

**Listen for:**

- History encoders with shared item embeddings; recency; sequence models
- Multi-interest outputs
- Item content features, id embeddings with dropout, hashing
- No user-item cross features; popularity features handled carefully
- Training-serving consistency and latency

<details markdown="1">
<summary>Model answer</summary>

User tower inputs:

- Recent engagement sequence (last 100 to 500 views, carts, purchases), each item represented by the item tower's id plus content embedding (shared parameters, so history and candidates live in the same space), with event type and time-since embeddings. Encoder: attention pooling or a small transformer; target-aware attention is impossible (no candidate in the user tower), so use multi-interest outputs (4 to 8 vectors via multi-head attention pooling) to avoid averaging distinct interests.
- Long-term aggregates: category and brand affinity distributions, price-band preferences.
- Context: time of day, device, locale, surface, session signals (last query).
- User id embedding: optional; it memorises heavy users but is useless for new ones and costs 200M rows; prefer hashed or drop it, relying on history.
- Cold start: new users have context and onboarding signals only; train with history dropout so the tower degrades gracefully.

Item tower:

- Item id embedding (hash to ~10 to 50M buckets, or exact ids for head items) with dropout so content features learn to stand alone.
- Content: title text embedding, image embedding (frozen pretrained, precomputed), category hierarchy, brand, price bucket, seller.
- Freshness: item age bucket.
- Popularity features: tempting but they inject a popularity prior into the embedding (with dot product the norm grows); if used, prefer cosine scoring and let the ranker handle popularity.

Deliberately excluded: any cross feature (user-item price fit, "user bought from this seller"), real-time inventory (filter at serving), and features unavailable at the same timestamp during training (leakage).

Serving: user tower runs per request (~2 to 5 ms on CPU or GPU) or nearline per session; item embeddings re-computed daily plus on change. Train-serving consistency: compute history features through the same pipeline used online.

</details>

**Follow-ups:**

- How do you train multi-interest outputs? (Pick the interest vector with max score against the target for the loss; or soft attention.)
- What changes for a search two-tower? (Query text dominates; user features as secondary.)

**Red flags:**

- Puts user-item cross features into a tower.
- Ignores cold start.

#### Q06.15 — Matryoshka and dimension choice
`Level: Staff` · `Type: Design` · `Time: ~10 min`

**Ask:** Your text embeddings are 1,024-d and the index for 2B passages is too expensive. Leadership asks for 256-d. How do you decide, and what techniques let you avoid retraining every time?

**Listen for:**

- Memory math and ANN latency scaling
- Quality vs dimension curve; diminishing returns
- Matryoshka training; prefix renormalisation
- Alternatives: PCA, quantisation (PQ, int8, binary) instead of dimension reduction
- Two-stage: short vector search, long vector re-score

<details markdown="1">
<summary>Model answer</summary>

Memory: 2B x 1024 x 4 bytes = 8.2 TB float32; at 256-d, 2 TB; with int8, 512 GB; with PQ at 64 bytes, 128 GB. Dimension reduction and quantisation are complementary; often quantisation of a larger vector beats a smaller float vector at the same bytes, so compare at equal memory, not equal dimension.

Decide with the quality-cost curve: recall@100 (through the actual ANN index) and end-to-end metric after reranking, for dimensions 128 to 1,024 and for several quantisation schemes at equal bytes per vector. Then pick the knee.

Matryoshka: train with the loss summed over prefixes (e.g., 64, 128, 256, 512, 1024). Prefixes become useful embeddings, with small loss vs dedicated models of that size. Then the dimension is a deployment knob: a 256-d prefix for ANN, the full 1,024-d (from a separate store, or SSD) for re-scoring the top 1,000. Renormalise prefixes if using cosine.

Alternatives without retraining: PCA to 256 (often decent, but worse than MRL at low dimensions), product quantisation, binary embeddings with re-scoring (32x compression, surprisingly strong with re-scoring from int8 or float vectors).

My recommendation: MRL-trained model, 256-d prefix with int8 or PQ in the ANN, full-precision re-scoring on top-$k$; verify on the end-to-end metric.

</details>

**Follow-ups:**

- Does MRL hurt full-dimension quality? (Slightly or not at all, reported small.)

**Red flags:**

- Compares at equal dimension rather than equal bytes.

#### Q06.16 — Domain adaptation with no labels
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** You must deploy dense retrieval on a new enterprise corpus of 5M internal documents with no labelled queries. What is your plan?

**Listen for:**

- BM25 baseline and hybrid as safety net
- Synthetic query generation with LLMs, filtering by round-trip consistency
- Hard negatives and cross-encoder pseudo-labels (GPL-style)
- Continued contrastive pretraining on corpus
- Small human-judged evaluation set as the gate

<details markdown="1">
<summary>Model answer</summary>

1. **Evaluation first.** Write or collect 200 to 500 realistic queries (from search logs if any, from subject-matter experts, or from user interviews) and judge top results pooled from several systems. This set gates every decision.
2. **Baselines.** BM25 with good analyzers; an off-the-shelf general embedding model. Measure both. Out of domain, BM25 is often competitive.
3. **Synthetic queries.** Prompt an LLM to generate 3 to 5 queries per passage in the style of real users (few-shot with the hand-written queries). Filter by round-trip consistency: keep a query only if its source passage ranks in the top-$k$ under a strong retriever or cross-encoder.
4. **Hard negatives and pseudo-labels.** Mine negatives with BM25 and the base embedding model; score (query, positive, negative) with a cross-encoder to get margins; train with margin-MSE (GPL). This handles false negatives gracefully.
5. **Optional continued pretraining** on the corpus with a contrastive cropping objective if domain language is very specialised.
6. **Hybrid** with BM25 via RRF or learned fusion, and a cross-encoder reranker.
7. **Iterate** with real usage logs once launched: clicks as weak labels, periodic judgement rounds.

Also handle enterprise specifics: access control (filter by permissions inside retrieval), freshness, and document structure (chunking).

</details>

**Follow-ups:**

- How do you detect that synthetic queries are unrealistic? (Distribution comparison with real queries: length, specificity; evaluation on real set.)

**Red flags:**

- Fine-tunes on synthetic data without a real evaluation set.

#### Q06.17 — Popularity bias and the logged-data trap
`Level: Staff` · `Type: Debugging` · `Time: ~12 min`

**Ask:** After launching a new two-tower model with logQ correction, the share of impressions going to the top 1% of items rose from 30% to 42%. Engagement is up 0.5%, but the content team is alarmed. Explain the mechanism and what you would do.

**Listen for:**

- Correction recovers conditional likelihood, which is popularity-heavy
- Trade-off between engagement and diversity; partial correction
- Measure long-term effects, creator side
- Controls in retrieval (quotas, popularity-stratified retrieval) and ranking
- Decision framed with stakeholders and metrics

<details markdown="1">
<summary>Model answer</summary>

The old model, trained without correction, learned PMI-like scores $\log P(y \mid x) - \log Q(y)$, which down-weight popular items. The corrected model learns $\log P(y \mid x)$, which favours items with high base rates. Hence head items got more retrieval share, and the ranker, which also likes them, promoted them. Short-term engagement rose; concentration rose.

What to do:

1. **Quantify both sides.** Engagement +0.5% vs concentration metrics (top-1% share, catalogue coverage, Gini), creator-side outcomes (new creators reaching thresholds), and long-term user metrics in a holdout.
2. **Introduce a knob.** Partial correction $s - \alpha \log Q$ in training, or at serving a popularity-penalised score $s(x,y) - \beta \log Q(y)$ when retrieving (equivalent to augmenting the query and item embeddings with one extra dimension: append $-\beta \log Q(y)$ to the item vector and $1$ to the query vector, so the ANN index handles it).
3. **Structural fixes.** A separate tail or fresh source with its own quota; exploration budget.
4. **Decide with stakeholders.** Present the Pareto frontier (engagement vs concentration at several $\alpha$ or $\beta$); pick a point with explicit agreement, and set concentration guardrails for future launches.

</details>

**Follow-ups:**

- Show that adding a scalar bias can be folded into MIPS. (Augment vectors with an extra dimension.)

**Red flags:**

- Treats either "engagement up" or "diversity down" as automatically decisive.

#### Q06.18 — Should we move to an LLM-based embedder?
`Level: Staff` · `Type: Trade-off` · `Time: ~15 min`

**Ask:** Since 2023 the top of public embedding leaderboards has been taken over by decoder-LLM-based embedders in the 1.5B to 8B range, trained with instructions and synthetic data. Your production search retrieval uses a 110M-parameter bi-encoder fine-tuned on your click logs. A team wants to replace it with an open 7B embedder because it scores much higher on public benchmarks. How do you evaluate the proposal, and what architecture would you actually ship?

**Listen for:**

- Scepticism about public leaderboards as a proxy: domain mismatch, benchmark contamination, and the fact that they are not trained on your clicks.
- Understanding what is different about LLM embedders: pooling (last-token or latent attention), instruction prefixes, causal vs. bidirectional attention, synthetic training data.
- Quantified cost: document backfill, query latency, index size at high dimension.
- An asymmetric or distillation design rather than a binary swap.

<details markdown="1">
<summary>Model answer</summary>

I treat this as three questions: is it better *on our task*, what does it cost, and is there a design that captures most of the gain for a fraction of the cost.

**Is it better on our task?** Public benchmark averages blend dozens of tasks (classification, clustering, STS, retrieval) on public corpora. Several leading models were trained on data that overlaps the benchmarks or on synthetic data generated to look like them. None were trained on our query distribution, our document format, or our notion of relevance. So the first step is an offline bake-off on our own labelled sets: recall@K for the retrieval stage on head, torso and tail queries, on fresh content, on long documents, and on non-English traffic. Compare three arms: the current fine-tuned model, the 7B model zero-shot (with a sensible instruction prefix), and the 7B model fine-tuned on our logs. In my experience, a well-fine-tuned small in-domain model often matches a zero-shot giant on head queries; the large model wins on tail, long-form, rare-intent and multilingual queries where world knowledge matters. That pattern tells you where the value is.

Implementation details matter in the bake-off. These models typically use last-token or latent-attention pooling rather than mean pooling, expect a task instruction on the query side but not the document side, and some were converted to bidirectional attention during training. Getting any of these wrong silently costs several points and produces a misleading comparison.

**What does it cost?** From back-of-envelope numbers: re-embedding a billion 256-token documents with 7B parameters is roughly 60 times the BERT-base cost, thousands of GPU-hours per backfill. Default output is often 3,584 to 4,096 dimensions, so index memory rises 5 times or more unless you truncate (many are Matryoshka-trained) or quantise. On the query side, a 7B forward pass on 16 tokens is tens of milliseconds on a GPU, against a few milliseconds on CPU for the small model, and needs a GPU fleet sized for peak QPS.

**What would I ship?** Rarely the straight swap. The options, in order of how often they win:

1. **Teacher, not server.** Use the 7B model (fine-tuned on our data) as a teacher to generate scores and hard negatives, and distil into the existing small bi-encoder. This recovers a large share of the gain at zero serving cost change.
2. **Asymmetric towers.** Large model on the document side, offline, and a small query tower trained to map into the same space via embedding-alignment distillation. Query latency stays low; you pay the backfill and index memory.
3. **Second retrieval source.** Serve the large model as an additional candidate generator for slices where it wins (tail, long queries, multilingual), merged before ranking. Traffic routing caps cost.
4. **Full swap,** if the domain gain is large and broad, the GPU budget exists, and the latency SLO allows it.

Whatever wins, ship it with the same versioning discipline as any embedding change, and evaluate online on the slices where offline gains concentrated, not only on the global metric. Related: [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md) and [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).

</details>

**Follow-ups:**

- How would you train the small query tower to live in the large model's document space?
- The 7B model is licensed for research only, or has an unclear training-data provenance. Does that change your plan?
- How would you detect that the public benchmark result is inflated by contamination?

**Red flags:**

- Accepts a leaderboard average as evidence for a production swap.
- Does not mention instruction prefixes or pooling and then reports the model "underperformed".
- Frames the decision as swap or no swap, with no distillation or asymmetric option.

#### Q06.19 — New items never get retrieved
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** In a marketplace two-tower retrieval system, the item tower uses an item-ID embedding plus content features (title text, category, price, seller). Items listed in the last 48 hours receive about one-tenth the retrieval impressions their content quality would predict, and sellers are complaining. Diagnose the cause and design the fix, including how you would know it worked.

**Listen for:**

- The mechanism: an untrained or randomly initialised ID embedding dominating the item vector for new items.
- Feature-level dropout of the ID embedding during training so the content path learns to stand alone.
- Freshness of the serving pipeline: how quickly new items reach the index at all.
- Exploration and feedback-loop awareness: an item that is never retrieved never gets the clicks that would train its ID.
- Measurement on a cohort of new items, not on global metrics.

<details markdown="1">
<summary>Model answer</summary>

There are usually two problems stacked on each other, one in the model and one in the pipeline, and a feedback loop that keeps them in place.

**Model mechanism.** During training, every item in the logs has an ID embedding that has received gradient, and for popular items that embedding carries most of the signal; the content path learns to be a small correction. A new item's ID either hashes into a bucket shared with unrelated items or gets a freshly initialised vector. Either way the ID contribution is noise of roughly the same magnitude as a trained embedding, and the content path was never trained to carry the item on its own. The resulting vector lands somewhere arbitrary, typically far from any query cluster. To confirm: for a sample of new items, compute retrieval rank for a set of clearly matching queries with the full item vector versus with the ID component zeroed. If zeroing the ID improves rank, this is the cause.

**Pipeline mechanism.** Check the time from listing to being searchable in the ANN index. If the index is rebuilt nightly, a 48-hour-old item may have been retrievable for only a day. Plot impressions against item age in hours; a step at the rebuild time is the signature.

**Feedback loop.** An item with a bad vector gets few impressions, so few clicks, so its ID embedding never trains, so it stays bad. Popular items keep accumulating gradient. Left alone, this hardens the incumbency of established sellers, which is a marketplace health problem as well as a relevance one.

**Fixes, in combination:**

1. **ID dropout.** During training, replace the ID embedding with a learned "unknown" vector (or zero) for a fraction $p$ of examples, typically 10-30%, and always for items below a minimum interaction count. This forces the content path to produce a usable embedding alone, and at serving time new items use the content-only path.
2. **Gated blend by maturity.** Let the item vector be $v = g(n)\,v_{\text{id}} + (1-g(n))\,v_{\text{content}}$, where $n$ is the item's interaction count and $g$ rises from 0 to 1 as evidence accumulates. Simple and interpretable; it makes the cold-to-warm transition explicit.
3. **Streaming index inserts.** Embed new items at listing time using the content path and insert into the index incrementally (most ANN systems support online inserts or a small fresh-items side index merged at query time). Target minutes, not a day.
4. **Exploration budget.** Reserve a small share of retrieval slots or a separate candidate source for new items, with impressions allocated by predicted quality and uncertainty. This breaks the feedback loop deliberately rather than hoping the model does.
5. **Evaluation set for cold items.** Build an offline evaluation where the positives are items held out entirely from training, so cold-start quality is measured rather than assumed.

**Knowing it worked.** Track a new-item cohort: impressions, click-through and conversion in the first 1, 24 and 72 hours, against a quality-matched cohort of established items. Run an A/B test with seller-side metrics (share of new listings reaching a first sale within a week) alongside buyer-side metrics, because exploration costs a little short-term buyer engagement, and leadership needs to see that trade-off explicitly. Guard-rail: global relevance metrics must not drop beyond an agreed threshold.

</details>

**Follow-ups:**

- How do you choose the ID-dropout rate, and what does too high a rate cost for head items?
- Would you use hashed IDs with a shared bucket or no ID at all for the long tail? What are the collision effects?
- How would you stop sellers from gaming an exploration budget for new listings (relisting the same item)?

**Red flags:**

- Proposes "just retrain more often" without addressing the content path or the feedback loop.
- Never checks index freshness.
- Measures success with global recall instead of a new-item cohort.

### Principal

#### Q06.20 — Embedding versioning at organisational scale
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your item embedding is consumed by 14 downstream systems: three retrievers, five rankers as features, ads targeting, clustering for analytics, and others. Every model upgrade requires a coordinated migration that takes a quarter. Design the strategy that lets you improve the embedding monthly.

**Listen for:**

- Contracts: versioned embeddings, registry, deprecation policy
- Backward-compatible training or learned adapters
- Parallel publishing of versions with overlap windows
- Distinguish consumers that need compatibility from those that can retrain automatically
- Cost model for backfill and dual serving; ownership

<details markdown="1">
<summary>Model answer</summary>

Problem: the embedding is a shared interface with no versioning discipline. Every improvement is a breaking change.

Strategy:

1. **Embedding registry and contracts.** Every embedding has a version, schema, lineage (training data window, model), quality report, and a deprecation date. Consumers declare dependencies. Publishing a new version never overwrites an old one; old versions are served for an overlap window (e.g., 60 days).
2. **Classify consumers.**
   - *Retrievers using both towers*: must switch query and item sides atomically; they own blue-green index deployment.
   - *Rankers using embeddings as features*: retrain automatically on the new version via pipelines that take the version as a parameter; validate offline; flip.
   - *Analytics and clustering*: tolerate change with re-run.
   - *External or slow consumers*: get a compatible version.
3. **Backward-compatible training.** Train new versions with an extra loss that keeps new embeddings compatible with old ones (Shen et al., 2020: new query embeddings scored against old gallery embeddings should still work; enforce via an influence loss through the old classifier or contrastive alignment). Compatible versions can be rolled out without full backfill; full backfill happens lazily. Compatibility constrains improvement, so allow periodic breaking versions (e.g., twice a year).
4. **Adapters.** For consumers that cannot retrain quickly, publish a learned linear or small MLP mapping from new to old space; accept a small quality loss.
5. **Automation.** Backfill pipeline as a product: re-embed 1B items in hours, build indexes, run validation suites (recall probes, effective rank, consumer offline metrics), canary.
6. **Cost model.** Monthly backfill compute plus dual-serving memory during overlap vs value of monthly improvements. If the embedding improves ranker AUC by 0.1% per month and that is worth more than the ~2x index memory for 1 month, monthly makes sense; otherwise quarterly breaking plus monthly compatible.
7. **Ownership.** A representation platform team owns the registry, backfill, compatibility training and SLOs; consumers own their migration within the window.

</details>

**Follow-ups:**

- What happens to a ranker trained on v3 features if retrieval moves to v4? (Nothing directly unless it uses retrieval scores as features; but candidate distribution changes; monitor.)

**Red flags:**

- "Just retrain everything every time."
- No notion of compatibility or overlap.

#### Q06.21 — One foundation embedding or many
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Should the company invest in a single foundation user and item embedding shared across search, feed, notifications and ads, or let each surface train its own two-tower? Make the case, including research bets and how you would measure success.

**Listen for:**

- Transfer benefits (data sharing, cold start, cost) vs negative transfer and objective mismatch
- Architecture: shared backbone plus surface-specific heads or adapters
- Governance and versioning burden (ties to previous question)
- Measured pilot with explicit criteria
- Privacy and policy constraints, especially ads

<details markdown="1">
<summary>Model answer</summary>

My position: a shared foundation backbone with surface-specific heads, introduced through a measured pilot, not a mandate.

Why shared: every surface sees a slice of user behaviour; a foundation model trained on all of it sees more and handles cold start better (a user new to the feed but active in search). Compute and storage of one large model amortises across surfaces. Consistent representations simplify cross-surface features and analytics.

Why not one embedding for all: objectives differ (search relevance, feed engagement, ad conversion), and a single vector optimised for one objective is suboptimal for another; negative transfer is real, especially for small surfaces dominated by a large surface's data. Ads has policy, privacy and auditability constraints (some signals cannot be used for ads targeting), so data flow must be governed.

Architecture: a large sequence model over cross-surface events producing a general user representation (and item representations), trained with multi-task objectives (next-event prediction across surfaces). Each surface trains a light tower head (or adapters) on top, plus its own surface-specific features. Version the backbone carefully (registry, compatibility).

Research bets: generative sequential recommenders as the backbone; semantic IDs shared across surfaces; LLM-derived item representations. Budget them as options with milestones.

Pilot: two surfaces, six months, success criteria defined upfront: surface metric lift of at least X% vs their own two-tower at equal serving cost; cold-start metric improvements; no regression on the larger surface; operational cost. Kill or expand based on results.

Success at scale: number of surfaces adopting voluntarily, aggregate lift, reduced duplicated training cost, time-to-launch for a new surface.

</details>

**Follow-ups:**

- The largest surface's team refuses because they would lose control of their model. How do you handle it? (Heads remain theirs; backbone SLA; prove value on smaller surfaces first.)

**Red flags:**

- Pure centralisation or pure fragmentation without trade-offs.

#### Q06.22 — Post-mortem: the silent embedding regression
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** For six months, a recommendation two-tower model was retrained weekly with improving offline recall each time, yet the cumulative online impact was negative when compared against a long-term holdout. Write the post-mortem.

**Listen for:**

- Offline metric computed on logged, self-generated data: feedback loop
- Evaluation distribution shifting with the model; non-stationary benchmark
- Missing fixed evaluation sets and holdouts; launch criteria
- Systemic fixes: exploration data, fixed benchmarks, long-term holdouts, metric validation

<details markdown="1">
<summary>Model answer</summary>

Root cause: the offline benchmark was not fixed. Each week's evaluation set was the most recent week's engagements, which were produced by the previous model's retrievals. A model that better reproduced the previous model's choices scored higher. Offline recall measured self-consistency, not quality. Each weekly launch had a small A/B, often underpowered, and was approved on offline recall plus non-negative short-term metrics; small negative effects accumulated, alongside reduced diversity that hurt long-term retention.

Contributing factors: no long-term holdout reviewed regularly; no exploration traffic for unbiased evaluation; recall measured only on engaged items (exposure-biased); the A/B tests measured one week, missing slow effects.

Fixes:

1. **Fixed and unbiased evaluation sets**: labels from exploration traffic (randomised slots), refreshed but not generated by the model under test; plus recall against the ranker on logged candidate pools.
2. **Metric validation**: track the correlation between offline deltas and online deltas across launches; a metric that does not predict online outcomes is retired.
3. **Long-term holdouts** reviewed monthly, with authority to roll back cumulative changes.
4. **Launch policy**: weekly retrains that are pure refreshes (same model, new data) go through automated checks; model changes need powered A/B tests.
5. **Ecosystem metrics** as guardrails.

Meta-lesson: in closed-loop systems, offline metrics on logged data drift toward measuring the system itself. A Principal's job is to institute measurement that cannot be gamed by the system's own outputs.

</details>

**Follow-ups:**

- How much exploration traffic do you need? (Enough for stable estimates on key slices; often 1 to 2% with propensity logging.)

**Red flags:**

- Blames a single model change.

#### Q06.23 — Vendor embedding API or in-house encoders?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Several product teams have started calling a third-party hosted embedding API for semantic search, RAG and deduplication; it was fast to adopt and quality is decent. Your platform team wants to standardise on in-house open-weight encoders instead. You are asked to set the company position for the next three years. What do you recommend and why?

**Listen for:**

- Recognition that embeddings are persistent state: every stored vector is tied to one model version, so a vendor model change or deprecation forces a full re-embed.
- Cost modelling at the company's actual volumes, including backfills, not just per-call price.
- Data governance: sending customer content to a third party, residency, retention.
- A tiered or staged policy rather than a single global answer, with clear criteria for moving between tiers.
- An abstraction layer that makes the decision reversible.

<details markdown="1">
<summary>Model answer</summary>

My position: a tiered policy, with in-house ownership for anything that is core to ranking quality or stores large vector corpora, and vendor APIs allowed for low-volume, low-sensitivity, fast-moving use cases behind a common interface.

**Why embeddings are different from other API calls.** A text-generation call is stateless; you can switch vendors tomorrow. An embedding is persisted into an index, and every vector is only comparable with vectors from the same model version. If the vendor retires a model, changes it silently, or raises prices, you must re-embed everything you have stored, on their timeline. At a few hundred million documents that is a project, not a config change. The lock-in is not contractual; it is geometric.

**Cost.** Per-token pricing looks cheap until you multiply by corpus size times the number of re-embeds over three years, plus query traffic. Compare against owning: a BERT-to-1B-class open encoder re-embeds a billion short documents in hundreds to low thousands of GPU-hours. At high volume, owning is usually several times cheaper; at low volume, the fixed cost of a platform team (training, serving, on-call, evaluation) dominates and the API wins. I would ask finance and platform for the crossover volume and publish it.

**Quality.** Off-the-shelf embeddings are generic. For our core search and recommendation retrieval, fine-tuning on our own clicks and relevance labels is where the large gains live, and most hosted APIs either do not allow fine-tuning or do not let you own the resulting weights. For a generic RAG prototype over internal docs, generic is fine.

**Governance and risk.** Sending customer content to a third party raises consent, residency and retention questions; legal and security must sign off per data class. There is also concentration risk: one vendor outage takes down every dependent feature at once.

**The policy:**

- **Tier 1, owned:** core search, recommendation and ads retrieval; any corpus above an agreed size; any regulated or customer-confidential data. In-house encoders, fine-tuned, with the platform's versioning and backfill tooling.
- **Tier 2, vendor allowed:** prototypes, internal tools, low-volume features, with a documented exit plan and a cap on stored vectors.
- **Graduation trigger:** when a Tier 2 use crosses the volume or criticality threshold, it migrates. Teams know the rule up front.

**Make it reversible.** A thin internal embedding service fronts both vendor and in-house models, records the model version with every vector, and supports dual-writing during migrations. Teams call the service, not the vendor. This is cheap to build and turns a future switch from a crisis into a scheduled backfill.

**Org.** This needs a small platform team (encoder training, serving, evaluation harness, version registry) and a clear owner for the policy. I would fund it explicitly and measure it by adoption, cost per million embeddings, and time-to-migrate for a model upgrade. I would also re-review the position yearly: open-weight quality has moved fast since 2023, and the crossover may shift either way.

</details>

**Follow-ups:**

- The vendor announces its current embedding model will be retired in six months. Walk me through the migration for a team with 400M stored vectors.
- How would you prevent the internal embedding service from becoming a bottleneck that slows teams down?
- What evidence would make you reverse the policy toward vendors?

**Red flags:**

- Treats it as a pure per-call price comparison.
- Does not recognise that stored vectors bind you to a model version.
- Gives a single company-wide mandate with no tiers, no exit plan, and no review cadence.

#### Q06.24 — Where should the next three years of retrieval investment go?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You own retrieval across search and recommendations. The current stack is a two-tower dense retriever plus lexical retrieval, feeding a learned ranker. Proposals on your desk: (a) keep scaling the bi-encoder with LLM teachers and bigger data, (b) move to late interaction, (c) invest in generative retrieval with semantic IDs, (d) let an LLM reranker over a wider candidate set do the heavy lifting. You can fund roughly two of these seriously. How do you decide, and what do you fund?

**Listen for:**

- A decision framework anchored on where the current system loses: recall ceiling, ranking errors, freshness, cost.
- Honest maturity assessment of each option for their scale and catalogue churn.
- Portfolio thinking: one bet that compounds reliably, one option with higher variance, explicit kill criteria.
- Awareness that the bi-encoder remains the cheapest high-recall first stage and that the other options often complement rather than replace it.
- Org and platform implications: who builds what, what infrastructure becomes shared.

<details markdown="1">
<summary>Model answer</summary>

I start by locating the loss, because each option fixes a different failure mode.

**Step 1: diagnose the headroom.** Run a loss attribution on a labelled sample of bad sessions. For each, determine whether the good result was (i) not retrieved by any source, (ii) retrieved but ranked low, or (iii) not in the index (freshness). Also estimate the oracle: recall@1000 of the union of current sources against relevance judgments. If recall is the ceiling, invest upstream; if retrieved-but-misranked dominates, retrieval scaling will not help.

**Step 2: map options to failure modes and cost.**

- **(a) Scale the bi-encoder with LLM teachers.** Attacks recall directly. Lowest risk: same serving path, same index, gains ship incrementally, and every improvement in teachers or synthetic data compounds. Costs: GPU for teacher labelling and backfills. This is the default that rarely loses.
- **(b) Late interaction.** Better fine-grained matching, especially for long or compositional queries, and better out-of-domain robustness. Costs: storing per-token vectors multiplies index size by one to two orders of magnitude before compression; serving complexity rises. Worth it for text-heavy search with long documents; less so for ID-heavy recommendation.
- **(c) Generative retrieval with semantic IDs.** Promising in recommendation, where semantic-ID sequence models have shown gains and unify retrieval with sequential modelling. Weaknesses: catalogue churn (new items need IDs, and ID reassignment is a versioning problem), harder to constrain and debug, and evidence at very large, fast-changing catalogues is still thinner than for dense retrieval. High variance, potentially high payoff.
- **(d) LLM reranking over wider candidates.** Attacks misranking, not recall; it cannot rerank what was never retrieved. Latency and cost scale with candidate count. Often best used as a teacher for the ranker and retriever rather than in the serving path for all traffic.

**Step 3: fund a portfolio.** For a typical large search-plus-recommendation org I would fund:

1. **(a) as the core bet,** structured as a platform: an LLM-teacher labelling pipeline, hard-negative mining, synthetic query generation, and evaluation shared by search and recommendation. This also produces the teacher labels that (d) would have provided, so we capture much of (d)'s value offline.
2. **(c) as the option bet** in recommendation, where the fit is best: a team of moderate size, a 12-month milestone of beating the two-tower on a defined surface in an online test, and kill criteria agreed in advance (no online win at parity cost, or unmanageable ID churn).

I would not fund (b) broadly, but would allow a small, scoped experiment on the long-document search vertical if the loss attribution shows compositional-query failures concentrated there.

**Step 4: org and governance.** Shared teacher and evaluation infrastructure prevents each team from building its own. Quarterly reviews against the agreed metrics; the option bet gets a clear "graduate, extend or stop" decision at month 12. I would communicate the reasoning broadly, because the teams whose proposals were not funded need to see that the decision was evidence-led and revisitable.

The deeper principle: the first stage should stay cheap, broad and robust; spend sophistication where the diagnosed loss is. See [Generative retrieval](./09_generative_retrieval.md) and [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md).

</details>

**Follow-ups:**

- The loss attribution shows 70% of failures are retrieved-but-misranked. How does your funding change?
- How would you design the kill criteria for the generative retrieval bet so they cannot be gamed?
- A senior leader wants (d) in production next quarter for a demo. How do you respond?

**Red flags:**

- Picks the most fashionable option without diagnosing where the current system loses.
- Treats the options as mutually exclusive replacements rather than complementary stages.
- No kill criteria, milestones, or plan for shared infrastructure.

## Case study / design exercise

**Prompt.** Build a semantic product search retriever for a marketplace with 300M listings in 12 languages, 30k peak QPS, query p99 budget for retrieval of 40 ms. Existing system is BM25 only. You have 2 years of query-click-purchase logs and budget for 64 GPUs for training.

**Constraints to provide on request.** 10% of listings change daily; 2M new per day; ranker can take 800 candidates; listing images available; median query length 3 tokens.

**Expected phases.**

1. Objectives, positives and negatives (10 min): click vs add-to-cart vs purchase as positives; weighting; negatives mix.
2. Architecture (10 min): query tower (multilingual, small for latency), item tower (text, image, attributes; large), embedding dimension, MRL.
3. Training (10 min): in-batch with logQ, uniform negatives, hard negatives denoised, distillation from cross-encoder or ranker; large batch strategy.
4. Serving and freshness (5 min): index, delta, version management.
5. Evaluation and launch (5 to 10 min): per-language, per-query-class slices, hybrid with BM25, A/B.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Training signal | Positives and negatives well defined; logQ; hard negatives | Explicit false-negative control; distillation; multi-objective positives tied to business value |
| Architecture | Two towers with sensible features; dimension choice | Asymmetric towers sized from latency math; MRL; multilingual alignment strategy |
| Systems | Index and refresh plan | Versioning and backfill economics; delta index; compatibility |
| Evaluation | Recall and A/B | Slices by language and query class, hybrid guardrails, recall against ranker, long-term holdout |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Signal.** Positives: purchases (weight 1.0), add-to-cart (0.5), long clicks (0.2), as sample weights or repeated positives. Negatives: in-batch with logQ correction (all-gather across 64 GPUs to 16k+), 2k uniform corpus negatives per step, 3 hard negatives per query mined from the current model at ranks 20 to 200 and denoised with a multilingual cross-encoder.

**Architecture.** Query tower: distilled multilingual encoder of ~30M parameters with 6 layers, about 3 ms on CPU for short queries; item tower: larger multilingual text encoder plus frozen image embedding plus category and attribute embeddings, ~300M parameters, run offline. 512-d MRL-trained output; 128-d prefix served in the ANN index with int8 quantisation, 512-d used for re-scoring the top 2,000.

**Training.** Stage 1: in-batch plus uniform negatives on click logs. Stage 2: add hard negatives and listwise KL distillation from a cross-encoder over mined candidates. Temperature learned, clipped to [0.01, 0.1]. Time-based split for evaluation.

**Serving.** 300M x 128 int8 = 38 GB per replica, fits in memory; sharded 4-way for latency, replicated for 30k QPS. Daily base rebuild; delta index for 2M new and changed listings per day; tombstones. Query and item towers versioned together; blue-green index swaps.

**Evaluation.** Per-language and per-query-class recall@800 against the ranker, purchase recall; hybrid with BM25 (union to 800); identifier-query guardrail; A/B with revenue per search, null-result rate, reformulation rate.

</details>

## Rapid-fire round

1. Gradient of InfoNCE with respect to a negative's logit?
2. What does InfoNCE lower-bound?
3. Why does plain gradient accumulation fail for contrastive loss?
4. What does the uncorrected in-batch model learn?
5. Why add uniform negatives?
6. What does small temperature emphasise?
7. What is ANCE's key idea?
8. What is the most common source of false negatives in MS MARCO-style mining?
9. Margin-MSE matches what?
10. What does Matryoshka training enable?
11. How do you detect dimensional collapse?
12. Why must the query tower and item index share a version?
13. How do you fold a per-item bias into MIPS?
14. What is the modality gap?

<details markdown="1">
<summary>Answers</summary>

1. Its softmax probability $p_j$.
2. Mutual information between query and positive, bounded by $\log(K+1)$.
3. The loss couples all examples in the batch; micro-batches would use different negatives.
4. A PMI-like score $\log P(y \mid x) - \log Q(y)$.
5. To push down never-engaged items that in-batch negatives never cover, calibrating the full corpus.
6. The hardest negatives (gradient concentrates on high-scoring negatives).
7. Mine hard negatives from an asynchronously refreshed ANN index built with the current model.
8. Unlabelled relevant passages in the top ranks.
9. The teacher's score margin between positive and negative.
10. Using embedding prefixes as lower-dimensional embeddings without retraining.
11. Singular value spectrum and effective rank of a batch of embeddings; mean pairwise cosine.
12. Embeddings from different model versions are not in the same space.
13. Append the bias as an extra item dimension and a constant 1 to the query vector.
14. Image and text embeddings in CLIP-like models occupy separate regions of the sphere.

</details>

## Preparation notes for candidates

- Derive the logQ correction from importance sampling until you can do it on a whiteboard in two minutes, including which direction the bias goes.
- Implement a two-tower model with in-batch negatives, logQ, uniform negatives and hard negatives on a public dataset (MovieLens for recommendations, MS MARCO for text); measure each ingredient's effect.
- Know the false-negative story with an estimated rate and the fixes.
- Have numbers ready: backfill compute for 1B items, memory per dimension, typical temperatures.
- Traps: claiming bigger batches always help without mentioning false negatives; forgetting that offline recall on logs is exposure-biased; ignoring versioning cost.

## Further reading

- Karpukhin et al., 2020, *Dense Passage Retrieval for Open-Domain Question Answering* — the canonical text bi-encoder with in-batch negatives.
- Yi et al., 2019, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* — logQ correction and streaming frequency estimation.
- Yang et al., 2020, *Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations* — uniform plus in-batch negatives.
- Xiong et al., 2021, *Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval* (ANCE) — dynamic hard negatives.
- Qu et al., 2021, *RocketQA* — denoised hard negatives and cross-batch negatives.
- Hofstätter et al., 2020, *Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation* — margin-MSE.
- Gao et al., 2021, *Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup* — GradCache.
- He et al., 2020, *Momentum Contrast for Unsupervised Visual Representation Learning* (MoCo) — momentum encoder and queue.
- van den Oord et al., 2018, *Representation Learning with Contrastive Predictive Coding* — InfoNCE.
- Wang and Isola, 2020, *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere*.
- Wang and Liu, 2021, *Understanding the Behaviour of Contrastive Loss* — temperature and hardness.
- Kusupati et al., 2022, *Matryoshka Representation Learning*.
- Radford et al., 2021, *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
- Wang et al., 2022, *GPL: Generative Pseudo Labeling for Unsupervised Domain Adaptation of Dense Retrieval*.
- Shen et al., 2020, *Towards Backward-Compatible Representation Learning*.
- Li et al., 2019, *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall* (MIND).
