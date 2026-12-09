---
title: "27 - Self-supervised and Representation Learning"
tags: [interviews, self-supervised-learning, representation-learning, contrastive-learning, embeddings, recommendation, foundation-models]
---

# 27. Self-supervised and representation learning

[Contents](../README.md) | [Previous: Reinforcement learning for recommendation](./26_reinforcement_learning_for_recommendation.md) | [Next: Multimodal and generative models](./28_multimodal_and_generative_models.md)

> *Labels tell a model what you wanted last quarter; structure in the data tells it what will still be true next year.*

## Why this matters at Staff and Principal level

Every retrieval and recommendation stack eventually discovers that labels are the scarcest resource it has. Clicks cover a sliver of the catalogue, conversions cover a sliver of the clicks, and new items, new markets and new surfaces have none at all. Self-supervised learning (SSL) is the discipline of manufacturing a training signal from the data itself: two views of the same thing should agree, a masked part should be predictable from the rest, a sequence should be consistent with its own perturbations. Done well, it produces representations that transfer across tasks, rescue the long tail, and become the shared substrate on which a dozen product teams build. Done badly, it produces a beautiful loss curve and an embedding that has quietly collapsed onto twelve useful dimensions out of 256.

At Staff level the bar is mechanism. A candidate should explain why contrastive learning needs negatives and non-contrastive methods do not, derive the alignment-uniformity decomposition of InfoNCE, say precisely what the stop-gradient in SimSiam is doing, explain why MAE masks 75 percent of patches while BERT masks 15 percent of tokens, and diagnose dimensional collapse from a singular value plot. They should be able to translate image-centric SSL into the world of IDs, sequences and sparse features, where "augmentation" has no obvious meaning.

At Principal level the questions are about leverage and contracts. Should the company invest in one foundation embedding serving search, feed, ads and notifications? Who owns it, how is it versioned, how do 40 downstream consumers survive a model refresh without a synchronised backfill of billions of vectors? When is SSL a research bet worth two headcount-years and when is it a distraction from simply collecting better labels?

Where senior candidates plateau: they can recite SimCLR, MoCo and BYOL but cannot say what invariance their augmentations encode or whether the downstream task needs that invariance. They treat a linear-probe gain as a product win. They add an SSL auxiliary loss to a ranker, see offline AUC tick up on tail slices, and never ask why the head moved down online. And they have never thought about what happens to every stored embedding when the encoder changes.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism | Knows InfoNCE, SimCLR, MLM | Derives alignment-uniformity, explains collapse avoidance in BYOL, SimSiam, Barlow Twins, VICReg | Reasons about which inductive biases an objective imposes and whether the product needs them |
| Augmentation and views | Uses library augmentations | Designs views for IDs, sequences, graphs and tabular features; understands invariance cost | Frames view design as a product specification of what should and should not matter |
| Evaluation | Reports linear probe | Uses probe, kNN, fine-tune, effective rank, anisotropy and slice metrics together | Ties representation metrics to downstream business outcomes and decides what gates a release |
| Production | Trains and exports an encoder | Handles compatibility, backfill, auxiliary-loss weighting, cold-start routing | Owns a multi-consumer embedding platform with versioning contracts and migration economics |
| Strategy | Applies SSL when told | Identifies where labels are the bottleneck and SSL pays | Makes multi-year bets on foundation embeddings versus task-specific models, build versus buy |

## Primer: what you must own

### What makes a representation good

A representation is a map $f: \mathcal{X} \to \mathbb{R}^d$. "Good" only has meaning relative to a family of downstream tasks $\mathcal{T}$. Three working definitions matter in interviews:

1. **Linear separability.** For tasks of interest, a linear model on $f(x)$ performs well. This is what the linear probe measures. It rewards representations that have already disentangled the relevant factors into directions.
2. **Invariance and equivariance.** $f$ is invariant to a transformation $t$ if $f(t(x)) = f(x)$; equivariant if $f(t(x)) = \rho(t) f(x)$ for some known action $\rho$ in representation space. Invariance discards information; equivariance keeps it in a structured way. Colour-jitter invariance is great for object classification and fatal for "find me this dress in red". Every SSL objective encodes a choice here, usually implicitly through augmentations.
3. **Transfer and sample efficiency.** The representation lowers the number of labels needed for a new task. Formally, if $f$ makes the downstream optimal predictor simple (low-norm linear), generalisation bounds scale with that norm rather than with the raw input complexity (Arora et al., 2019, give the contrastive version of this argument under a latent-class model).

The thing nobody tells you is that these pull against each other. Maximal invariance gives clean clusters and great linear probes on the pretraining-aligned task and destroys information needed by some other task. A foundation embedding for many surfaces must therefore be *less* invariant than a single-task one, which is why masked modelling (which keeps more information) often transfers more broadly while contrastive objectives probe better.

A useful information-theoretic picture: let $V_1, V_2$ be two views. Contrastive objectives maximise a lower bound on $I(f(V_1); f(V_2))$. The ideal representation keeps the information shared by the views (assumed task-relevant) and discards view-specific nuisance. That is only correct if your augmentation design makes the shared information equal the task information (Tian et al., 2020, *What Makes for Good Views for Contrastive Learning*).

### The families at a glance

```mermaid
flowchart TD
    SSL[Self-supervised objectives] --> C[Contrastive - SimCLR MoCo InfoNCE]
    SSL --> NC[Non-contrastive - BYOL SimSiam Barlow VICReg]
    SSL --> M[Masked modelling - BERT MAE BEiT]
    SSL --> P[Latent prediction - JEPA]
    SSL --> CL[Clustering and distillation - SwAV DINO]
    C --> R[Recsys - CL4SRec SGL feature masking]
    NC --> R
    M --> R
```

| Family | Signal | Collapse prevention | Typical strength |
|---|---|---|---|
| Contrastive | Positive pair vs negatives | Negatives repel | Strong linear probe, retrieval geometry |
| Non-contrastive | Two views agree | Asymmetry, stop-grad, or variance and decorrelation terms | No negatives needed, small batches |
| Masked modelling | Reconstruct masked input | Reconstruction target is the data itself | Broad transfer, fine-tuning, scales well |
| Latent prediction | Predict target embeddings of masked regions | EMA target plus masking | Semantic features without pixel detail |
| Clustering | Consistent cluster assignment across views | Equipartition or centering | Strong kNN, emergent segmentation |

### Contrastive learning

**SimCLR** (Chen et al., 2020). For a batch of $N$ examples, create two augmented views each, encode with backbone $h = f(x)$ and projection head $z = g(h)$, L2-normalise, and apply NT-Xent: for positive pair $(i, j)$,

$$
\ell_{i,j} = -\log \frac{\exp(z_i^\top z_j / \tau)}{\sum_{k \ne i}^{2N} \exp(z_i^\top z_k / \tau)}.
$$

Each anchor has $2N-2$ negatives. Findings that still matter: (a) composition of augmentations matters more than any single one; random crop plus colour distortion was essential because without colour jitter the network solves the task with colour histograms; (b) the projection head matters, and the representation *before* the head transfers better, because the head absorbs the invariances the loss forces (it throws away colour, orientation, and so on); (c) large batches (4096-8192) and long training help, because negatives are drawn from the batch. ResNet-50 linear probe on ImageNet reached about 69 percent top-1, versus about 76 percent supervised.

**MoCo** (He et al., 2020) decouples the number of negatives from the batch size: keys come from a momentum encoder $\theta_k \leftarrow m\theta_k + (1-m)\theta_q$ with $m = 0.999$ and are stored in a FIFO queue of 65,536. The momentum encoder keeps keys in the queue approximately consistent; with $m = 0.9$ training is unstable, and with no momentum (copying the query encoder) it fails, because queued keys come from rapidly changing encoders. MoCo v2 added SimCLR's MLP head and augmentations. The same queue trick appears in retrieval as cross-batch memory (see [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md)).

**Temperature.** With $p_k$ the softmax weight on negative $k$, the gradient of the loss with respect to anchor $z_i$ is

$$
\frac{\partial \ell_i}{\partial z_i} = \frac{1}{\tau}\Big(\sum_{k} p_k z_k - z_j\Big).
$$

Small $\tau$ sharpens $p_k$ onto the hardest negatives (a hardness-aware loss) and enlarges gradients; large $\tau$ treats negatives uniformly. Too small and you over-penalise false negatives (semantically similar samples that happen to be different instances), breaking semantic clusters; too large and uniformity is weak. Wang and Liu (2021) call this the uniformity-tolerance dilemma. Typical values: 0.1-0.2 for images, 0.05 for sentence embeddings (SimCSE), 0.1-0.3 for recsys auxiliary losses, or learned as in CLIP.

### Alignment and uniformity

Wang and Isola (2020) decompose contrastive learning into two properties on the unit hypersphere:

$$
\mathcal{L}_{\text{align}} = \mathbb{E}_{(x,y)\sim p_{\text{pos}}} \lVert f(x) - f(y) \rVert_2^{\alpha}, \qquad
\mathcal{L}_{\text{uniform}} = \log \mathbb{E}_{x,y \sim p_{\text{data}}} e^{-t\lVert f(x) - f(y) \rVert_2^2},
$$

usually with $\alpha = 2$, $t = 2$. Alignment says positives are close; uniformity says the embedding distribution spreads over the sphere and preserves as much information as possible. The key result: as the number of negatives $M \to \infty$, the normalised InfoNCE loss satisfies

$$
\mathcal{L}_{\text{NCE}} - \log M \;\to\; -\frac{1}{\tau}\mathbb{E}_{\text{pos}}\big[f(x)^\top f(y)\big] + \mathbb{E}_{x}\Big[\log \mathbb{E}_{y^-}\, e^{f(x)^\top f(y^-)/\tau}\Big].
$$

The first term is alignment (for unit vectors $\lVert u - v \rVert^2 = 2 - 2u^\top v$). The second is minimised by the uniform distribution on the sphere, a uniformity term. This explains several practical facts in one stroke: why negatives are needed (without the second term, the trivial constant map is optimal), why the number of negatives matters (the second term is estimated better), and why the two metrics are a cheap diagnostic you can compute on any embedding table without labels.

### Non-contrastive learning: avoiding collapse without negatives

Without negatives, $f(x) = c$ minimises any "two views agree" loss. Four mechanisms prevent it.

**BYOL** (Grill et al., 2020). Online network (encoder, projector, *predictor* $q$) and target network (encoder, projector) updated as an EMA of the online weights. Loss: $\lVert \bar{q}(z_\theta) - \bar{z}'_\xi \rVert^2$ on normalised vectors, symmetrised, with no gradient through the target. Reached about 74 percent linear probe on ResNet-50 without negatives, and was more robust to batch size and to removing colour jitter than SimCLR.

**SimSiam** (Chen and He, 2021) showed the EMA is not essential: a shared encoder, a predictor on one branch, and a **stop-gradient** on the other suffice. Remove stop-grad and the output collapses within a few epochs (per-channel std of normalised output goes to zero). Their interpretation is an alternating optimisation, similar to EM or k-means:

$$
\min_{\theta,\eta}\; \mathbb{E}_{x,T}\big\lVert f_\theta(T(x)) - \eta_x \big\rVert^2,
$$

where $\eta_x$ is a per-image target. Fixing $\theta$, the optimal $\eta_x = \mathbb{E}_T[f_\theta(T(x))]$; fixing $\eta$, update $\theta$. Stop-grad implements the "fix $\eta$" step with a one-sample estimate; the predictor approximates the expectation over augmentations. Tian, Chen and Ganguli (2021) analysed the linear case: the predictor's eigenspace aligns with the correlation matrix of the online representation, and the dynamics have non-collapsed stable fixed points provided the predictor learns faster or is set by the correlation matrix (DirectPred). This remains a partially understood area; say so in interviews.

**Barlow Twins** (Zbontar et al., 2021). Compute the cross-correlation matrix $\mathcal{C}$ between batch-standardised embeddings of the two views ($d \times d$, averaged over the batch) and push it to identity:

$$
\mathcal{L}_{\text{BT}} = \sum_i (1 - \mathcal{C}_{ii})^2 + \lambda \sum_i \sum_{j \ne i} \mathcal{C}_{ij}^2, \qquad \lambda \approx 5 \times 10^{-3}.
$$

Diagonal terms give invariance; off-diagonal terms decorrelate dimensions, preventing both complete collapse (standardisation makes a constant output undefined/penalised) and dimensional collapse (redundant dimensions are penalised). Works with modest batches and benefits from very wide projectors (8192).

**VICReg** (Bardes, Ponce and LeCun, 2022) makes the three forces explicit:

$$
\mathcal{L} = \lambda\, s(Z, Z') + \mu\,[v(Z) + v(Z')] + \nu\,[c(Z) + c(Z')],
$$

$$
v(Z) = \frac{1}{d}\sum_{j=1}^{d} \max\!\big(0,\, \gamma - \sqrt{\mathrm{Var}(z^j) + \epsilon}\big), \qquad c(Z) = \frac{1}{d}\sum_{i \ne j} [\mathrm{Cov}(Z)]_{ij}^2,
$$

with $s$ the mean squared distance between paired embeddings, $\gamma = 1$, and defaults $\lambda = \mu = 25$, $\nu = 1$. The variance hinge forbids collapse directly (each dimension must keep std at least $\gamma$ across the batch); the covariance term forbids redundancy. It needs no stop-grad, EMA, predictor, or weight sharing, which makes it attractive for heterogeneous two-branch setups (user tower versus item tower, text versus image) where symmetry tricks do not apply.

The unifying view: contrastive methods spread *samples* apart (sample-contrastive), Barlow and VICReg spread *dimensions* apart (dimension-contrastive). Garrido et al. (2023) show the two are closely related under appropriate normalisation; the practical differences come from hyperparameters and projector width more than from the principle.

### Masked modelling

**BERT MLM** (Devlin et al., 2019) masks 15 percent of tokens (of which 80 percent become [MASK], 10 percent random, 10 percent unchanged, to reduce pretrain-finetune mismatch) and predicts them with a softmax over the vocabulary. Language is dense in information per token, so a low mask ratio already makes the task hard.

**MAE** (He et al., 2022) masks 75 percent of image patches, encodes *only the visible 25 percent* with a ViT encoder, and reconstructs pixels (per-patch normalised) with a lightweight decoder. Two consequences: the task cannot be solved by interpolating neighbouring patches, because images are spatially redundant; and encoder compute drops by roughly 3-4x, which makes huge models affordable. MAE linear probes are mediocre (around 68 percent for ViT-L) but fine-tuning is excellent (ViT-H about 87.8 percent on ImageNet). This gap is a useful interview fact: masked modelling learns rich but not linearly organised features; contrastive learns linearly separable but more invariant features.

**BEiT** (Bao et al., 2022) predicts discrete visual tokens from a pretrained tokenizer (dVAE) instead of pixels, making image pretraining look like BERT. Later variants used semantic teacher features as targets, sliding toward the latent-prediction family.

For recsys, masked modelling appears as BERT4Rec (mask items in a user's sequence and predict them) and as masked feature reconstruction for tabular inputs. The same mask-ratio logic applies: interaction sequences are noisy and redundant, so ratios of 20-50 percent are common.

### Latent prediction: JEPA

Joint-Embedding Predictive Architectures (I-JEPA, Assran et al., 2023) take a context block of the input, encode it, and predict the *target encoder's embeddings* of masked target blocks, with the target encoder an EMA of the context encoder. No pixel reconstruction, no hand-crafted augmentation. The argument: reconstructing pixels wastes capacity on unpredictable low-level detail (texture, noise); predicting in latent space lets the model ignore what is unpredictable and focus on semantics. Collapse is prevented by the same EMA-plus-asymmetry mechanism as BYOL, which means it inherits BYOL's partially understood stability. The recsys analogue is predicting the embedding of a future engagement window rather than the exact next item ID, which is closer to what PinnerFormer-style dense all-action objectives do (Pancha et al., 2022).

### Clustering and self-distillation

**SwAV** (Caron et al., 2020) computes soft cluster assignments ("codes") of one view against $K$ learnable prototypes (3000 for ImageNet) and predicts them from the other view. Codes are computed with three Sinkhorn-Knopp iterations that enforce **equipartition** (each prototype used equally in the batch), which is exactly what blocks the trivial solution of assigning everything to one cluster. SwAV also introduced **multi-crop**: two 224-pixel global views plus several 96-pixel local views, adding cheap views that enforce local-to-global consistency.

**DINO** (Caron et al., 2021) is self-distillation: student and EMA teacher both output a $K$-dimensional softmax; the student matches the teacher's output via cross-entropy, with the teacher seeing only global crops. Collapse avoidance uses two opposing forces: **centering** (subtract an EMA of the batch mean from teacher logits, which discourages one dimension dominating but pushes toward uniform output) and **sharpening** (low teacher temperature, about 0.04-0.07 versus student 0.1, which pushes toward one-hot). Each alone collapses, in different ways; together they balance. DINO ViTs produced strong kNN classifiers and attention maps that segment objects without supervision. DINOv2 (Oquab et al., 2023) scaled this with curated data (about 142M images selected by retrieval against curated sets) and became a de facto off-the-shelf visual feature.

### SSL for recommendation

Recsys inputs are IDs, sequences, graphs and sparse categorical features, not pixels. SSL here is almost always an **auxiliary loss** added to the supervised objective: $\mathcal{L} = \mathcal{L}_{\text{main}} + \lambda \mathcal{L}_{\text{ssl}}$, with $\lambda$ typically 0.05-0.5.

- **CL4SRec** (Xie et al., 2022) applies contrastive learning to user behaviour sequences with three augmentations: **item crop** (keep a contiguous sub-sequence, ratio $\eta$), **item mask** (replace a fraction $\gamma$ with a mask token), **item reorder** (shuffle a sub-sequence of length ratio $\beta$). Two augmented views of the same user are positives; other users in the batch are negatives. It improves SASRec-style models notably on sparse datasets. Follow-ups (CoSeRec) added informative augmentations: substitute or insert correlated items rather than random ones, because random masking of a 5-item sequence destroys most of the signal.
- **SGL** (Wu et al., 2021) adds a graph contrastive loss to LightGCN with node dropout, edge dropout, or random walk (layer-wise edge dropout) to produce two graph views; the same node in both views is a positive. Its gains concentrate on low-degree (long-tail) users and items, and its InfoNCE term counteracts the popularity bias of plain graph convolution. A later finding (SimGCL, Yu et al., 2022) is uncomfortable and instructive: adding small random noise to embeddings, with no graph augmentation at all, matched or beat SGL, suggesting that much of the benefit came from the **uniformity** term rather than from the augmentation semantics.
- **Feature-masking SSL for two-tower models** (Yao et al., 2021, *Self-supervised Learning for Large-scale Item Recommendations*). The item tower receives two views of the same item made by masking complementary feature subsets; an InfoNCE loss with in-batch negatives aligns them. Random feature masking lets the model cheat through correlated features (genre and sub-genre), so they propose **Correlated Feature Masking**: compute pairwise mutual information between feature fields, pick a seed feature, and mask it together with its most correlated half, so the two views carry genuinely different information. They also use a different data distribution for the SSL branch (uniform over items) than the main branch (impression-weighted), so tail items get SSL gradient. Gains were largest on tail items and with less training data, which is the canonical "where SSL helps" result.

```mermaid
flowchart LR
    I[Item features] --> A[Mask set A]
    I --> B[Mask set B complementary]
    A --> T1[Item tower]
    B --> T2[Item tower shared weights]
    T1 --> L[InfoNCE in-batch]
    T2 --> L
    Q[Query tower] --> M[Main retrieval loss]
    T1 --> M
```

### Foundation embeddings across surfaces

The industrial pattern: one embedding per entity (user, item, query, creator, ad) learned once, consumed by many models. Pinterest moved from PinSage (graph-based pin embeddings, Ying et al., 2018) to ItemSage (multimodal product embeddings serving several surfaces, Baltescu et al., 2022) and PinnerFormer (a user embedding trained to predict a window of future engagements rather than the next action, Pancha et al., 2022), each used as features by many downstream rankers and retrievers. Meta and others run similar shared user and content embedding platforms.

Why it works: entity semantics are mostly task-independent; amortising expensive pretraining across N consumers; cold-start coverage via content features; consistency across surfaces. Why it fails: the shared embedding optimises a proxy, so it is mediocre for each task compared with an end-to-end model; consumers bake in dependence and resist upgrades; one regression propagates everywhere. The usual compromise is **foundation embedding as a feature** (frozen or slowly refreshed) plus **task-specific heads or fine-tuned adapters**, and multi-task pretraining across surface objectives rather than pure SSL. Chapter [User modeling and embeddings](./13_user_modeling_and_embeddings.md) covers the user side in more depth.

### Evaluating representations

| Protocol | What it measures | Caveat |
|---|---|---|
| Linear probe | Linear separability of target classes | Favours invariant, contrastive features; ignores nonlinearly accessible information |
| kNN (k = 20, cosine) | Local neighbourhood quality, no training | Closest proxy for retrieval use; sensitive to anisotropy and hubness |
| Fine-tuning | Quality as an initialisation | Expensive; can mask poor features if labels are plentiful |
| Few-shot probe | Sample efficiency | High variance; use many seeds |
| Downstream online | The only truth | Slow, confounded by ranker re-tuning |

**Anisotropy.** Embeddings occupy a narrow cone: average cosine similarity between random pairs is far from zero (Ethayarajh, 2019, found values above 0.9 in upper layers of GPT-2). Cosine similarity then mostly reflects the shared mean direction. Diagnose by mean pairwise cosine and by the variance explained by the first principal component. Remedies: mean-centring and whitening post hoc, contrastive fine-tuning (SimCSE dramatically improves uniformity), or a uniformity regulariser.

**Dimensional collapse.** Embeddings do not collapse to a point but to a low-dimensional subspace. Jing et al. (2022) show contrastive learning itself can cause this: strong augmentation plus the implicit low-rank bias of deep linear networks shrinks some singular values to zero, and the projector hides it. Diagnose with the singular value spectrum of the centred embedding matrix $Z \in \mathbb{R}^{n \times d}$ and the **effective rank** (Roy and Vetterli, 2007), used as the label-free RankMe metric by Garrido et al. (2023):

$$
p_k = \frac{\sigma_k}{\sum_j \sigma_j}, \qquad \operatorname{erank}(Z) = \exp\Big(-\sum_k p_k \log p_k\Big).
$$

A 256-dimensional embedding with effective rank 20 is wasting capacity and usually hurting tail retrieval, because tail distinctions live in the small directions. Track it per training run alongside alignment and uniformity.

### Scaling SSL

Early evidence (Goyal et al., 2019; Kolesnikov et al., 2019) showed SSL quality depends strongly on model capacity: pretext tasks that look useless on small ResNets become competitive with wider networks. Masked modelling and self-distillation scale with model and data much as supervised learning does, with data curation (DINOv2) mattering as much as raw quantity; SSL on uncurated web data underperforms SSL on curated data of a tenth the size. In recsys, the analogous evidence is that generative sequential pretraining on user histories (next-action prediction, which is self-supervised) shows power-law-like scaling in compute when the model is large enough (Zhai et al., 2024, *Actions Speak Louder than Words*, on HSTU). Treat specific exponents as setting-dependent.

### Compatibility across versions

When the encoder changes, every stored embedding (gallery, item index, cached user vectors, downstream features) is invalid. Full backfill of 2 billion items at 0.5 ms each on GPU is about 280 GPU-hours, plus index rebuild, plus every consumer retraining. **Backward-compatible training** (BCT, Shen et al., 2020) trains the new model with an extra loss that makes new embeddings work with the *old* classifier or old embedding space:

$$
\mathcal{L}(\phi_{\text{new}}) = \mathcal{L}_{\text{task}}(\phi_{\text{new}}, w_{\text{new}}) + \lambda\, \mathcal{L}_{\text{task}}(\phi_{\text{new}}, w_{\text{old}}),
$$

with $w_{\text{old}}$ frozen. Compatibility criterion: cross-model retrieval (new query against old gallery) must beat old-old retrieval, so that you can switch queries immediately and backfill the gallery lazily. In two-tower retrieval the analogue is training the new query tower against the frozen old item tower as an auxiliary objective, or learning a lightweight transformation $\psi: \text{old} \to \text{new}$ applied to stored vectors. The cost is a ceiling: the new space is tethered to the old one, and successive compatible versions accumulate the old geometry's limitations, so plan periodic "breaking" versions with full backfills.

### When SSL helps and when it does not

SSL pays when labels are scarce relative to input complexity (tail items, new markets, new surfaces), when the downstream tasks are many and share structure, and when content features exist that carry signal beyond IDs (cold start). It adds little when the supervised signal is abundant and aligned with the target (head items in a mature CTR model with billions of daily impressions), when the augmentations encode invariances the task does not have, or when the SSL objective competes for capacity with the main loss. The most common production result is "tail metrics up, head flat or slightly down"; whether that ships is a product decision about the value of the tail.

## Question bank

Seventeen questions, from mechanism through to platform strategy. Interviewers should pick two or three per loop and escalate through the follow-ups rather than covering breadth.

### Foundations

#### Q27.1 — What makes a representation good
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** You are handed two 128-dimensional item embeddings from different teams. Without running an A/B test, how would you decide which is the better representation, and what does "better" even mean?

**Listen for:**

- "Better" is defined relative to a family of downstream tasks, not in the abstract.
- Mentions linear separability, neighbourhood quality, invariance versus equivariance, and sample efficiency on new tasks.
- Proposes label-free diagnostics (alignment, uniformity, effective rank, anisotropy) alongside task probes.
- Recognises that invariances can be harmful for some consumers.

<details markdown="1">
<summary>Model answer</summary>

A representation is good for a set of tasks if it makes those tasks easy: few labels and a simple model reach high quality. So the first step is to name the consumers: retrieval by cosine, a CTR ranker that takes the embedding as a feature, a category classifier, a dedup system.

Then evaluate along four axes:

1. **Task probes.** Train a logistic regression on frozen embeddings for several labelled tasks (category, brand, price bucket, engagement propensity). Use the same probe budget and regularisation sweep for both embeddings. Report learning curves at 1 percent, 10 percent, 100 percent of labels, because sample efficiency is where representations differ most.
2. **Neighbourhood quality.** kNN with cosine (k = 10-50) for the same labels; recall@K on held-out co-engagement pairs. This is closest to retrieval use and is sensitive to geometry the linear probe ignores.
3. **Geometry diagnostics without labels.** Alignment on known positive pairs (co-purchased, same product different listing), uniformity $\log \mathbb{E}\, e^{-2\lVert u - v\rVert^2}$, mean pairwise cosine (anisotropy), effective rank of the centred matrix. An embedding with effective rank 15 out of 128 and mean cosine 0.6 will underperform in ANN retrieval regardless of its probe accuracy.
4. **Invariance audit.** Check what the embedding is invariant to. If two variants of a dress in red and blue map to cosine 0.99, that is great for dedup and bad for "show me this in red". Construct pairs that differ in one attribute and measure distance; this is an equivariance test.

Finally, slice everything: head versus tail items, new items, each locale. A representation that wins on average but loses on the tail is usually the worse one for a platform embedding, because tail is where consumers have no other signal.

</details>

**Follow-ups:**

- The probes disagree: A wins linear probe, B wins kNN. What does that tell you? *(A is more linearly organised but has worse local geometry; B may have nonlinear but locally consistent structure. Choose based on consumer: retrieval wants B.)*
- How do you avoid the probe itself biasing the comparison? *(Same regularisation sweep, standardised inputs, report the best of a sweep for each.)*
- Can a representation be too invariant? *(Yes; give an example from your own domain.)*

**Red flags:**

- Picks one offline metric and declares a winner.
- Never asks who the consumers are.

#### Q27.2 — SimCLR, MoCo and why negatives matter
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Explain how SimCLR and MoCo each obtain negatives, why contrastive methods need negatives at all, and what the projection head is for.

**Listen for:**

- Without negatives, a constant embedding minimises the positive-only loss.
- SimCLR: in-batch negatives, so batch size controls negative count; MoCo: queue plus momentum encoder decouples them.
- Why the momentum encoder must be slow (key consistency).
- The projection head absorbs invariances; transfer from the pre-head layer.

<details markdown="1">
<summary>Model answer</summary>

Contrastive objectives pull two views of the same instance together and push other instances apart. The pull alone is minimised by mapping everything to one point; the push (negatives) is what forces the representation to retain distinguishing information. In the alignment-uniformity view, negatives implement the uniformity term.

**SimCLR** takes a batch of $N$, creates $2N$ views, and for each anchor uses the other $2N-2$ views as negatives in an NT-Xent softmax with temperature. The number of negatives is tied to batch size, hence batches of 4096-8192 and large accelerator pods; LARS optimiser for stability. The cost scales with batch size in both memory and compute.

**MoCo** keeps a FIFO queue of encoded keys (65,536), so each query sees many negatives with a normal batch of 256. The keys must be comparable with each other even though they were encoded at different steps. Using the query encoder directly for keys fails because the encoder changes quickly and the queue becomes inconsistent. The momentum update $\theta_k \leftarrow 0.999\,\theta_k + 0.001\,\theta_q$ makes the key encoder change slowly; at 0.999 the effective averaging window is about 1000 steps, comparable to the queue turnover of $65536/256 = 256$ steps, so queued keys come from nearly the same encoder. MoCo also uses shuffled BN to stop the model cheating via batch statistics leaking between positive pairs.

**Projection head.** SimCLR found that the representation before a 2-layer MLP head transfers better (by more than 10 points linear probe) than the output after it. The loss demands invariance to augmentations; the head can discard information like colour and orientation so the backbone does not have to. The head is a sacrificial layer that soaks up the invariances most specific to the pretext task.

</details>

**Follow-ups:**

- In retrieval two-towers, which of these tricks transfer? *(Cross-batch memory is MoCo's queue; stale embeddings are the same consistency problem.)*
- What happens with a batch of 256 in SimCLR? *(Works, but several points worse; longer training partly compensates.)*
- Why might BN leak information between positive pairs? *(Intra-batch statistics let the model find the partner via batch-specific signatures.)*

**Red flags:**

- Thinks MoCo's momentum is the optimiser momentum.
- Cannot say what a negative contributes mechanically.

#### Q27.3 — Derive alignment and uniformity
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** Show that, with normalised embeddings and many negatives, InfoNCE decomposes into an alignment term and a uniformity term. Then tell me how you would use the two terms as diagnostics.

**Listen for:**

- Writes InfoNCE with $M$ negatives and separates numerator and denominator.
- Uses the law of large numbers on the denominator: $\frac{1}{M}\sum \to \mathbb{E}$.
- Uses $\lVert u - v\rVert^2 = 2 - 2u^\top v$ to connect dot products to distances.
- Explains that uniformity is minimised by the uniform distribution on the sphere.
- Practical use: plot alignment versus uniformity across checkpoints and hyperparameters.

<details markdown="1">
<summary>Model answer</summary>

With unit-norm $f$, positive pair $(x, y)$, negatives $y^-_1, \dots, y^-_M$:

$$
\mathcal{L} = \mathbb{E}\left[-\log \frac{e^{f(x)^\top f(y)/\tau}}{e^{f(x)^\top f(y)/\tau} + \sum_{i=1}^{M} e^{f(x)^\top f(y_i^-)/\tau}}\right].
$$

Split the log:

$$
\mathcal{L} = -\frac{1}{\tau}\mathbb{E}\big[f(x)^\top f(y)\big] + \mathbb{E}\Big[\log\Big(e^{f(x)^\top f(y)/\tau} + \sum_{i} e^{f(x)^\top f(y_i^-)/\tau}\Big)\Big].
$$

Subtract $\log M$ and write the sum as $M$ times its empirical mean. As $M \to \infty$, the positive term inside the log becomes negligible relative to the sum (it is bounded by $e^{1/\tau}$ while the sum grows linearly with $M$), and the empirical mean converges to the expectation:

$$
\mathcal{L} - \log M \to -\frac{1}{\tau}\mathbb{E}_{\text{pos}}\big[f(x)^\top f(y)\big] + \mathbb{E}_x\Big[\log \mathbb{E}_{y^-} e^{f(x)^\top f(y^-)/\tau}\Big].
$$

The first term is alignment: since $\lVert f(x) - f(y)\rVert^2 = 2 - 2 f(x)^\top f(y)$, maximising the dot product equals minimising squared distance between positives. The second term is a log-mean-exp of similarities to random samples; using the same identity it equals $\mathbb{E}_x \log \mathbb{E}_{y^-} e^{-\lVert f(x) - f(y^-)\rVert^2 / 2\tau}$ plus a constant, which is a Gaussian-kernel potential. Wang and Isola show its minimiser over distributions on the sphere is the uniform distribution (for $d \ge 2$, asymptotically). Hence uniformity.

**Diagnostics.** Compute, on a held-out set:

- $\mathcal{L}_{\text{align}} = \mathbb{E}\lVert f(x) - f(y)\rVert^2$ on positive pairs.
- $\mathcal{L}_{\text{uniform}} = \log \mathbb{E}\, e^{-2\lVert f(x) - f(y)\rVert^2}$ on random pairs.

Lower is better for both. Collapse shows as alignment near 0 with uniformity near 0 (all points together; the maximum value of the uniformity loss is 0). A model with weak positives shows good uniformity, poor alignment. Plotting checkpoints on the alignment-uniformity plane separates temperature effects (smaller $\tau$ improves uniformity, eventually hurts alignment of semantically similar items) from augmentation effects. Both terms are label-free, so they work as release gates for embeddings in domains without a labelled probe, though they say nothing about whether the positives themselves are the right notion of similarity.

</details>

**Follow-ups:**

- Why does more negatives help, in terms of this decomposition? *(Better Monte Carlo estimate of the uniformity expectation; with few negatives the bound is loose and the estimator noisy.)*
- What does SimGCL's result tell you through this lens? *(Uniformity was doing most of the work in graph CL for recsys.)*
- Is perfect uniformity desirable? *(No; semantically similar items should cluster. It conflicts with tolerance to false negatives.)*

**Red flags:**

- Treats the decomposition as exact for finite $M$.
- Cannot connect dot products to distances on the sphere.

#### Q27.4 — Masked modelling: why 15 percent for text and 75 percent for images
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** BERT masks 15 percent of tokens; MAE masks 75 percent of patches. Explain the difference, and what mask ratio you would start with for a user's item-interaction sequence.

**Listen for:**

- Information density and redundancy: text tokens are semantically dense; image patches are spatially redundant.
- With low mask ratios, image reconstruction is solvable by local interpolation, so features stay low-level.
- MAE's compute trick: the encoder only processes visible patches.
- Contrast: MAE fine-tunes well but linear-probes poorly.
- Reasoned starting ratio for sequences, with the plan to sweep.

<details markdown="1">
<summary>Model answer</summary>

The mask ratio sets task difficulty, and the right difficulty depends on how redundant the signal is. In text, each token carries a lot of semantic information and neighbouring tokens do not determine it; masking 15 percent already produces a hard, semantic prediction problem, and masking much more destroys the context needed to predict anything (later work found somewhat higher ratios, around 40 percent, can work for large models, so 15 is a convention not a law). BERT's 80/10/10 split (mask, random, keep) reduces the mismatch that the [MASK] token never appears in fine-tuning.

Images are highly redundant: a masked patch is largely predictable from its neighbours by interpolation. At 15 percent masking the model learns texture continuation, not objects. At 75 percent, contiguous regions are missing and the model must infer global structure. MAE also exploits this for compute: the encoder sees only 25 percent of patches (no mask tokens in the encoder), so pretraining is roughly 3x faster and enables ViT-H-scale models; a small decoder reconstructs normalised pixels.

A cost: MAE features are not linearly organised (ViT-L linear probe in the high 60s versus high 80s after fine-tuning). Reconstruction keeps lots of information but does not pull semantic classes into linear directions.

For interaction sequences: they are noisier than text (accidental clicks) yet redundant (repeat consumption, near-duplicate items in a session). I would start around 20-30 percent with a sweep to 50, mask contiguous spans as well as single items so that the model cannot copy the adjacent repeat, and always ensure at least one visible item per sequence. Short sequences (fewer than 5 items) need a lower ratio or exclusion, otherwise the context is gone.

</details>

**Follow-ups:**

- Why does MAE normalise pixel targets per patch? *(Removes low-frequency brightness, focuses on structure; improved accuracy.)*
- How would you mask tabular features? *(Field-level masking, correlated groups, per Yao et al.)*
- What does BERT4Rec gain or lose versus next-item prediction? *(Bidirectional context and more training signal per sequence; leakage risk and mismatch with causal serving.)*

**Red flags:**

- "Images need more masking because they are bigger."
- No awareness of the probe versus fine-tune gap.

#### Q27.5 — Evaluating an embedding without a product launch
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** You have three candidate item encoders and no time for an online test. Walk me through how you would compare them offline: linear probe, kNN, and anything else. What would make you distrust the numbers?

**Listen for:**

- Knows what each protocol rewards: probe favours linear separability, kNN reflects neighbourhood quality and is the closest proxy for retrieval.
- Freezes the encoder, fixes probe training budget and regularisation, uses the same splits and seeds across candidates.
- Mentions anisotropy and hubness as reasons kNN can mislead, and checks mean pairwise cosine.
- Slices by item popularity and freshness rather than reporting one number.
- Knows offline representation metrics are a filter, not a launch decision.

<details markdown="1">
<summary>Model answer</summary>

I would run a small battery, each answering a different question, on frozen encoders with identical data.

1. **Linear probe** on two or three labelled tasks the business actually has (category, a conversion-propensity bucket, a quality label). Logistic regression on frozen embeddings, L2 swept on validation, same budget for all candidates. Report accuracy and calibration. This tells me whether the relevant factors are linearly accessible, which is what a downstream ranker consuming the embedding as a dense feature will mostly exploit.
2. **kNN retrieval** with cosine, $k$ around 10-50, on held-out co-engagement pairs: for an item, are its co-clicked or co-purchased items in its nearest neighbours? Recall@k and nDCG@k. This is the closest offline analogue to using the embedding in an ANN index, and it needs no training, so it cannot be gamed by probe tuning.
3. **Label-free geometry.** Mean pairwise cosine over random pairs (anisotropy), variance explained by the first principal component, effective rank of the centred embedding matrix, and alignment and uniformity if positives are defined. These catch failure modes that task metrics hide.
4. **Slices.** Every metric by popularity decile, item age and content type. Foundation embeddings usually win or lose in the tail; the head is dominated by ID memorisation in downstream models anyway.
5. **Few-shot probe** with 1 percent of labels and many seeds, if the stated purpose is cold-start or new tasks.

What makes me distrust the numbers:

- **Anisotropy.** If mean random-pair cosine is 0.8, cosine kNN is dominated by the shared direction; one candidate may look worse purely because it was not centred. I compare after mean-centring (and optionally whitening) as well as raw, and serve whichever I evaluate.
- **Hubness.** In high dimensions a few points appear in many neighbour lists. Measure the skew of the k-occurrence distribution; a hubby space inflates recall for popular items and fails the tail.
- **Leakage.** If the co-engagement pairs used for kNN evaluation were also used as positives in pretraining, kNN measures memorisation. Time-split.
- **Probe-protocol bias.** MAE-style encoders lose linear probes and win fine-tuning; if the production consumer is a deep ranker that fine-tunes or adds MLP layers, an MLP probe is the fairer comparison.
- **Dimension mismatch.** A 768-dimensional encoder beats a 128-dimensional one on a probe partly through capacity; compare at the serving dimension (after PCA or Matryoshka truncation).

The decision rule I would state: offline metrics choose which one or two candidates get an online test; they do not ship anything. The online-offline gap for representation changes is wide because downstream models re-tune around the new feature (see [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md)).

</details>

**Follow-ups:**

- One encoder wins the probe and loses kNN. What does that tell you? *(Factors are linearly present but neighbourhoods are distorted, often by anisotropy or a few high-variance dimensions; try centring and whitening.)*
- How would you evaluate a user embedding with no labelled task? *(Future-engagement retrieval: rank the user's next-week items against a sampled catalogue.)*
- Why is the probe a weak predictor of downstream ranker gains? *(Rankers already have ID features; the embedding's value is in its residual information beyond what IDs memorise.)*

**Red flags:**

- Reports a single aggregate number with no slices.
- Treats linear-probe accuracy as evidence of a product win.

#### Q27.6 — InfoNCE, mutual information and the log N ceiling
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** People say contrastive learning "maximises mutual information". State the InfoNCE bound, explain what the $\log N$ term means in practice, and tell me what value the loss should take at initialisation with a batch of 4,096.

**Listen for:**

- The bound $I(X;Y) \ge \log N - \mathcal{L}_{\text{InfoNCE}}$, with $N$ the number of candidates including the positive.
- The bound saturates at $\log N$, so the estimator cannot certify more than $\log N$ nats however good the encoder is.
- Loss at random init is about $\log N$; for $N = 4096$ that is about 8.3 nats. A useful sanity check.
- Awareness that MI maximisation is not the real explanation of why the representations are good.

<details markdown="1">
<summary>Model answer</summary>

Take a query $x$, its positive $y^+$, and $N-1$ negatives, scored by a critic $f(x,y)$, usually a scaled cosine similarity. The InfoNCE loss is

$$
\mathcal{L} = -\,\mathbb{E}\left[\log \frac{e^{f(x,y^+)}}{\sum_{j=1}^{N} e^{f(x,y_j)}}\right].
$$

This is cross-entropy for an $N$-way classification problem: pick the positive out of the candidate set. Oord et al. (2018) showed that

$$
I(X;Y) \ge \log N - \mathcal{L}.
$$

The optimal critic is proportional to $\log \frac{p(y \mid x)}{p(y)}$, the pointwise mutual information, which is why the "MI maximisation" framing exists.

Three practical consequences.

**1. The ceiling.** $\mathcal{L} \ge 0$, so the bound can never exceed $\log N$. With $N = 4096$, $\log N \approx 8.3$ nats. If the true mutual information between two views is larger, and for two crops of the same high-resolution image it can be very large, InfoNCE cannot measure it. It can still learn useful features. This is one reason larger $N$ helped SimCLR and why MoCo added a queue: more candidates means a looser cap and, more importantly, harder negatives in the denominator.

**2. A free debugging number.** At initialisation the scores are nearly uniform, so the loss is about $\log N$. If your loss starts well below $\log N$, something is leaking. Typical causes are a positive that is trivially identifiable or a bug in the labels. If the loss stays stuck at $\log N$, gradients are not flowing, the temperature is far too high, or the positive index is wrong. With 4,096 candidates, expect about 8.3 at step 0. If you see 0.5 at step 100, be suspicious before you celebrate.

**3. MI is not the objective that matters.** Tschannen et al. (2020) showed that tighter MI estimators can give *worse* representations, and that the encoder architecture and the critic's inductive bias drive most of the quality. The better lens is alignment and uniformity on the hypersphere, covered earlier in this chapter. The MI story is a useful bound, not a design principle.

A recent wrinkle is SigLIP (Zhai et al., 2023). It replaces the softmax with independent sigmoid losses per pair, so there is no normalisation across the batch and no $\log N$ structure. Batch size then matters much less for stability, and the paper reports diminishing returns beyond about 32k. When candidates say "bigger batch is always better", that is the counter-example.

</details>

**Follow-ups:**

- Your loss at step 0 is 3.1 with $N = 4096$. What do you check first?
- Why does a MoCo queue of 65k stale keys help even though the keys come from an older encoder?
- What changes in the bound when the negatives are sampled non-uniformly, for example by popularity?

**Red flags:**

- Believes a lower InfoNCE loss always means a better downstream representation.
- Cannot state the expected loss at initialisation.
- Thinks the bound grows without limit as training progresses.

#### Q27.7 — What the temperature actually does
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** In a contrastive loss with cosine similarity divided by a temperature $\tau$, what happens at $\tau = 1$ versus $\tau = 0.05$? Give me a number that shows why $\tau = 1$ barely trains with 4,096 candidates.

**Listen for:**

- Cosine similarity is bounded in $[-1, 1]$, so logits are bounded in $[-1/\tau, 1/\tau]$.
- A back-of-envelope showing that at $\tau = 1$ the positive cannot win much probability mass.
- Low $\tau$ focuses the gradient on the hardest negatives. That helps uniformity but punishes false negatives.
- A learnable temperature, as in CLIP, needs a clamp.

<details markdown="1">
<summary>Model answer</summary>

Logits are $s_j = \cos(z, z_j)/\tau$. Because the cosine is bounded, the temperature sets the *dynamic range* of the softmax.

**The number.** At $\tau = 1$, take the best case: the positive has cosine $1$ and all 4,095 negatives have cosine $-1$. Then

$$
p^+ = \frac{e^{1}}{e^{1} + 4095\,e^{-1}} \approx \frac{2.72}{2.72 + 1506} \approx 0.0018.
$$

Even a perfect geometry assigns the positive under 0.2 percent of the mass. The loss is stuck near 6.3 nats and keeps pushing every vector to the extremes. Training is weak and saturates. At $\tau = 0.05$ the logits span $\pm 20$, and a positive that is clearly closer than the negatives can take almost all of the mass. That is why practical values sit between 0.03 and 0.2, and why CLIP learns $\log(1/\tau)$ starting from $\tau = 0.07$ and clamps the logit scale at 100.

**The gradient view.** For an anchor, the gradient of the loss with respect to negative $j$'s similarity is $p_j/\tau$, where $p_j$ is its softmax weight. Lowering $\tau$ sharpens $p$, so almost all the repulsive gradient goes to the few nearest negatives. Wang and Liu (2021) show that the temperature is effectively a hardness knob:

- **Low $\tau$:** strong uniformity and fine-grained separation. But semantically similar items that happen to be negatives, the false negatives, get pushed apart hard. In recsys, two near-identical products or two songs by the same artist are exactly those items. Training also becomes less stable.
- **High $\tau$:** the repulsion is spread over everything, so the model tolerates near-duplicates. But local structure is coarser and the embedding may cluster too tightly, which hurts nearest-neighbour retrieval.

**Production symptoms.**

- $\tau$ too low: the loss is noisy, retrieval of near-duplicates is oddly poor, and the cosine of positive pairs stays modest while hard negatives sit far away.
- $\tau$ too high: the loss plateaus early and the embedding has low effective rank under a tight cosine distribution. Every candidate scores between 0.6 and 0.8, so ANN recall falls.
- Learnable $\tau$ that runs away: the logit scale hits its clamp within a few thousand steps. That usually means the task is too easy or something is leaking.

The thing nobody tells you is that $\tau$ interacts with batch size and with any logQ correction you add. Retune it whenever you change either one. A temperature tuned at batch 1k is not right at batch 64k.

</details>

**Follow-ups:**

- Why does the gradient carry an explicit factor of $1/\tau$, and what does that do to your effective learning rate?
- You switch from random to mined hard negatives. Which way should $\tau$ move?
- How would you set a temperature for the serving-time scores if a downstream calibrator consumes them?

**Red flags:**

- Treats temperature as a cosmetic scaling with no effect on which negatives matter.
- Cannot explain why bounded cosine similarity makes $\tau = 1$ a bad choice.
- Learns $\tau$ without any clamp or monitoring.

### Depth

#### Q27.8 — Why non-contrastive methods do not collapse
`Level: Senior` · `Type: Concept` · `Time: ~15 min`

**Ask:** BYOL, SimSiam, Barlow Twins and VICReg use no negatives, yet the constant function minimises "two views agree". For each, tell me precisely what stops collapse, and which you would pick for a user-tower versus item-tower setup.

**Listen for:**

- Two distinct mechanism classes: architectural asymmetry (predictor, stop-gradient, EMA) versus explicit regularisation of the embedding statistics.
- SimSiam: removing stop-grad collapses; the EM-like alternating interpretation.
- Barlow Twins: cross-correlation to identity; standardisation plus off-diagonal penalty blocks complete and dimensional collapse.
- VICReg: variance hinge per dimension, covariance penalty, invariance term; no weight-sharing needed.
- Honest that BYOL and SimSiam stability is only partially explained theoretically.

<details markdown="1">
<summary>Model answer</summary>

Collapse comes in two forms: **complete** (all outputs identical) and **dimensional** (outputs span a low-dimensional subspace). Methods prevent one or both through one of two routes.

**Route 1: asymmetry in the optimisation (BYOL, SimSiam).** The loss itself still has the collapsed minimum; the training dynamics avoid it.

- *BYOL.* The online branch has an extra predictor $q$; the target branch is an EMA of the online encoder and projector, receives no gradient, and moves slowly ($\tau$ from 0.996 rising to 1). The online network chases a slowly moving target it cannot directly alter, so the gradient never points toward "make both constant together".
- *SimSiam.* The EMA is unnecessary; stop-gradient plus predictor suffices. Remove the stop-grad and the per-dimension std of the $\ell_2$-normalised output falls to zero within a few epochs; remove the predictor and it also collapses. Chen and He's interpretation is alternating optimisation of $\lVert f_\theta(T(x)) - \eta_x\rVert^2$: with $\theta$ fixed, the optimal target is $\eta_x = \mathbb{E}_T f_\theta(T(x))$, which is what the stop-grad branch provides as a one-sample estimate; the predictor learns to approximate the expectation over augmentations. Tian et al. (2021) analysed linear networks and showed the predictor aligns with the eigenbasis of the representation's correlation matrix and that non-collapsed fixed points exist and are reachable under the right relative learning rates. It is not a complete theory for deep nonlinear nets; I would say that out loud.

**Route 2: regularise the batch statistics (Barlow Twins, VICReg).** The loss has no collapsed minimum.

- *Barlow Twins.* Standardise each dimension across the batch for both views, compute cross-correlation $\mathcal{C}_{ij}$, and penalise $\sum_i (1-\mathcal{C}_{ii})^2 + \lambda\sum_{i\ne j}\mathcal{C}_{ij}^2$. A constant output cannot have $\mathcal{C}_{ii}=1$ (zero variance), and redundant dimensions produce off-diagonal correlation. So both forms of collapse are penalised.
- *VICReg.* Separates the forces: invariance (MSE between paired embeddings), variance (hinge keeping each dimension's batch std at least $\gamma=1$), covariance (squared off-diagonal covariance). The variance term alone prevents complete collapse; covariance prevents dimensional collapse. Each branch is regularised independently.

**Choice for user tower versus item tower.** The two branches are different networks with different inputs, so weight-sharing, a shared EMA and symmetric predictors do not apply naturally. VICReg is the natural fit: it was explicitly designed to work without shared weights, and its per-branch variance and covariance terms keep each tower from collapsing independently. I would still keep in-batch softmax as the main retrieval loss, because recommendation retrieval needs *ranking against negatives*, not just agreement; the non-contrastive term is an auxiliary regulariser or a pretraining stage, with $\mu$ and $\nu$ tuned so the variance hinge is active but not dominating.

Practical notes: Barlow and VICReg benefit from wide projectors (2048-8192); the covariance term is $O(d^2)$ per batch, which matters at 8192. Batch size needs to be large enough that batch statistics are stable, typically 256 or more.

</details>

**Follow-ups:**

- Does BYOL secretly use negatives through batch norm? *(An early hypothesis; BYOL works with group norm plus weight standardisation, so BN is not essential, though it helps.)*
- What does dimensional collapse look like in a BYOL run and how would you catch it? *(Singular value spectrum of embeddings; effective rank drops while loss looks fine.)*
- Write the VICReg variance term for a batch. *(Per-dimension std, hinge at gamma, mean over dimensions.)*

**Red flags:**

- "The EMA prevents collapse" with no mention of predictor or stop-grad, and no awareness that SimSiam removes the EMA.
- Claims Barlow Twins uses negatives.

#### Q27.9 — Clustering and self-distillation: SwAV and DINO
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** SwAV and DINO both turn representation learning into predicting a distribution over $K$ prototypes. Explain how each avoids the trivial solution, and tell me whether you would use either for item embeddings in a catalogue of 50 million products.

**Listen for:**

- SwAV: swapped prediction of codes; Sinkhorn-Knopp equipartition is the anti-collapse mechanism.
- DINO: EMA teacher, centering and sharpening as opposing forces; each alone collapses.
- Multi-crop as a cheap way to add views and enforce local-to-global consistency.
- Translating to products: prototypes as an emergent taxonomy; equipartition conflicts with skewed category sizes.
- Notes DINO features are strong for kNN, which matters for retrieval.

<details markdown="1">
<summary>Model answer</summary>

**SwAV.** Each view's normalised embedding $z$ is scored against $K$ learnable prototypes $c_1,\dots,c_K$. For a batch, the code matrix $Q$ (soft assignments) is computed by solving an entropy-regularised optimal-transport problem that maximises $\operatorname{Tr}(Q^\top C^\top Z)$ subject to each prototype receiving an equal share of the batch. Three Sinkhorn-Knopp iterations approximate it. Then the *other* view predicts these codes via a softmax over prototype scores, with cross-entropy. The equipartition constraint is what prevents collapse: assigning everything to one prototype is infeasible. Codes are computed without gradient, much like a target network. For small batches, SwAV keeps a queue of recent embeddings to make the equipartition estimate stable.

**DINO.** Student and teacher share architecture; the teacher is an EMA of the student. Both output $K$-dimensional logits (65,536 in the paper) turned into distributions with temperatures $\tau_s \approx 0.1$ and $\tau_t \approx 0.04$-$0.07$. The student minimises $-\sum_k P_t^{(k)} \log P_s^{(k)}$, seeing all crops while the teacher sees only the two global crops. Two forces:

- **Centering**: subtract an EMA of the batch-mean teacher logit, $c \leftarrow m c + (1-m)\,\overline{g_t(x)}$. This stops any single dimension dominating but on its own drives the teacher toward a uniform distribution.
- **Sharpening**: a low teacher temperature pushes toward one-hot outputs, which on its own collapses to one dimension.

Balanced, they leave the teacher output both confident and diverse. Monitoring the teacher's entropy and the KL between teacher and student during training tells you which side is winning.

**Multi-crop.** Two global crops plus several small local crops; local crops are cheap (96 pixels) yet add many views, and predicting the global-crop teacher output from a local crop forces local-to-global semantic consistency.

**For 50 million products.** Attractive aspects: prototypes become an emergent product taxonomy useful for diversity and for coarse retrieval; DINO-style features give excellent kNN neighbourhoods, which is exactly what an ANN-based similar-items surface consumes; and for product images, an off-the-shelf DINOv2 backbone is often the strongest starting point before any domain training. Concerns:

- **Equipartition versus skew.** Real catalogues are heavy-tailed: 30 percent of products may be phone cases. SwAV's equal-share constraint forces the model to split big categories into many prototypes and merge small ones, which can be fine (finer granularity where data is dense) but makes prototypes a poor stand-in for business taxonomy.
- **Views.** For images, standard crops work. For structured product attributes, crops have no meaning; I would use image plus text as two natural views and a DINO-style objective on the image side, with a contrastive image-text objective tying them, rather than inventing tabular "crops".
- **Near-duplicates.** Catalogues contain many near-identical listings; they become trivially easy positives and can dominate prototypes. Deduplicate before training.

My recommendation: start from a pretrained DINOv2 visual backbone, continue self-distillation on deduplicated product images for domain shift, and fuse with text and behavioural signals downstream; build in-house clustering-based SSL only if off-the-shelf features measurably fail on kNN co-purchase recall.

</details>

**Follow-ups:**

- What happens in DINO if you remove centering? *(Collapse to one dominant dimension; teacher entropy drops to near zero.)*
- How is SwAV's equipartition related to the uniformity term in contrastive learning? *(Both force the batch to use the whole representation space; equipartition does it at the cluster level.)*
- How would you pick $K$? *(Larger than the number of semantic classes; performance is fairly insensitive over a wide range; validate with kNN.)*

**Red flags:**

- Thinks the prototypes are fixed k-means centroids computed offline.
- Cannot name any anti-collapse mechanism in DINO.

#### Q27.10 — JEPA: predicting in latent space
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** I-JEPA predicts the embeddings of masked regions instead of the pixels. Why might that be better than MAE, what are the risks, and what is the analogue for user modelling?

**Listen for:**

- Reconstruction spends capacity on unpredictable low-level detail; latent targets can drop it.
- No hand-crafted augmentations; the inductive bias comes from the masking strategy (large target blocks, informative context).
- Collapse risk: target encoder is an EMA, inheriting BYOL-style asymmetric stability.
- Recsys analogue: predict a summary embedding of future engagement rather than the exact next item ID.
- Acknowledges evidence is still developing.

<details markdown="1">
<summary>Model answer</summary>

**Mechanism.** A context encoder processes a large visible block of the image. A target encoder, an EMA of the context encoder, processes the full image, and its output tokens at several target blocks become the regression targets. A narrow predictor, given the context embeddings plus positional mask tokens for each target block, predicts the target embeddings; the loss is L2 in latent space. Target blocks are fairly large (roughly 15-20 percent of the image each, several of them) so that the prediction is semantic rather than local.

**Why it can beat pixel reconstruction.** MAE must predict exact pixel values for masked patches; much of that is fundamentally unpredictable (texture, lighting noise), and the loss pays for it anyway. Predicting target-encoder features lets the target space abstract away what cannot be predicted, so capacity goes to semantics. Empirically I-JEPA reached competitive linear probes with less pretraining compute than MAE and contrastive baselines, and better linear probes than MAE, without colour or crop augmentation. It avoids invariances imposed by hand-crafted augmentations, which matters when the downstream task needs colour or position.

**Risks.**

- **Collapse.** The loss has a trivial minimum (constant targets). Stability depends on EMA asymmetry and the predictor, like BYOL; it is empirically robust but not well understood. Monitor embedding variance and effective rank.
- **Target drift.** Targets move during training, so loss values are not comparable across runs and are a weak progress signal; rely on probes.
- **Masking strategy is the inductive bias.** Bad block sizes reproduce MAE's interpolation problem (too small) or make the task impossible (too large).
- **Evidence base.** Mostly vision so far; claims of general superiority are debated.

**Recsys analogue.** Next-item prediction with a softmax over 100 million items is the pixel-reconstruction of recommendation: it forces the model to predict which of several near-equivalent items the user happened to click. A latent-prediction alternative: encode the user's history up to time $t$ with a context encoder and predict an embedding of the engagement window $[t, t+\Delta]$ produced by a target (EMA or frozen item) encoder. PinnerFormer's dense all-action loss is in the same spirit (predict many future positives over a window rather than the single next action), and its motivation, stability for daily-refreshed embeddings, is exactly the abstraction argument. The trade-off: you lose the sharpness needed for retrieval of the exact next item, so it suits long-horizon user embeddings consumed as features more than candidate generators.

</details>

**Follow-ups:**

- Why use an EMA target rather than a frozen pretrained one? *(Frozen targets cap you at the teacher's quality; EMA lets targets improve, at the price of stability risk.)*
- How would you evaluate a JEPA-style user embedding? *(Retrieval of future-window items, probes for churn and category affinity, stability across daily refreshes.)*

**Red flags:**

- Describes JEPA as "MAE with a different loss" without the latent-target argument.
- Asserts JEPA is proven superior across domains.

#### Q27.11 — Diagnose dimensional collapse from singular values
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Our 256-dimensional item embedding has stable training loss, but tail retrieval recall has been sliding release over release. Write code that diagnoses dimensional collapse, tell me what plot you would look at, and what you would change if it is confirmed.

**Listen for:**

- Centres the embedding matrix before the SVD; uses singular values, not raw eigenvalues of an uncentred Gram matrix.
- Effective rank via entropy of normalised singular values; also a cumulative-energy threshold.
- Measures the backbone output, not only the projector output.
- Compares across releases and slices (head versus tail items).
- Knows the causes: strong augmentation, low-rank implicit bias, projector hiding collapse, popularity-dominated gradients.

<details markdown="1">
<summary>Model answer</summary>

```python
import torch


@torch.no_grad()
def spectrum_report(z: torch.Tensor, energy: float = 0.99) -> dict:
    """z: (n, d) embeddings from a representative sample, n >> d."""
    z = z.float()
    z = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(z)  # descending
    p = s / s.sum()
    p = p[p > 0]
    erank = torch.exp(-(p * p.log()).sum()).item()
    var = s.pow(2)
    cum = torch.cumsum(var, dim=0) / var.sum()
    k_energy = int((cum < energy).sum().item()) + 1
    return {
        "effective_rank": erank,
        f"dims_for_{int(energy * 100)}pct_variance": k_energy,
        "top1_variance_share": (var[0] / var.sum()).item(),
        "log_singular_values": s.clamp_min(1e-12).log10().tolist(),
    }


@torch.no_grad()
def anisotropy(z: torch.Tensor, n_pairs: int = 100_000) -> float:
    zn = torch.nn.functional.normalize(z.float(), dim=1)
    i = torch.randint(0, zn.shape[0], (n_pairs,))
    j = torch.randint(0, zn.shape[0], (n_pairs,))
    return (zn[i] * zn[j]).sum(dim=1).mean().item()
```

Run it on a fixed, stratified sample (say 200k items, equal parts head, torso, tail) for each release, on both the backbone output and the projector output if the model has one. `anisotropy` is computed on uncentred embeddings on purpose, since that is what cosine search sees.

**The plot.** Log singular value against index, one curve per release, overlaid. A healthy spectrum decays gradually; dimensional collapse shows as a cliff where the tail of the spectrum drops several orders of magnitude. I would also plot effective rank over training steps. If release N has effective rank 90 and release N+3 has 25 with similar loss, that is the diagnosis: the model is still separating the head along a few dominant directions, and tail distinctions, which live in small directions, are being squashed. Computing the spectrum separately for tail items makes it vivid.

**Likely causes.** Jing et al. (2022) identify two: augmentations strong enough that some feature directions are noise across views, so the gradient shrinks them; and the implicit low-rank bias of deep (even linear) networks whose weight matrices interact. In recsys, add popularity: in-batch softmax gradients are dominated by head items whose geometry can be captured in few dimensions, and increasing training data skew over releases makes it worse. A projector can hide all of this because it is the projector output that is uniform, while the backbone collapses.

**Fixes, in order of cheapness.**

1. Take the serving embedding from the backbone and check its spectrum, not the loss-side head.
2. Add a decorrelation or variance regulariser (VICReg-style covariance and variance terms, or Barlow-style off-diagonal penalty) on the serving embedding.
3. Weaken the augmentation that destroys information (often aggressive feature masking).
4. Correct sampling: logQ correction and a uniform-over-items auxiliary batch so tail items get gradient (as in Yao et al.).
5. Reduce the serving dimension honestly if effective rank stays low; a 64-dimensional embedding with effective rank 50 beats a 256-dimensional one with effective rank 25 on index cost and often on recall.

Add effective rank and tail-sliced kNN recall as release gates so the slide cannot recur silently.

</details>

**Follow-ups:**

- Why centre before SVD? *(Otherwise the mean direction dominates the first singular value, which is anisotropy, not collapse.)*
- Effective rank went up but recall went down. How? *(Noise dimensions can raise rank; rank is necessary, not sufficient.)*
- How does Matryoshka training interact with the spectrum? *(It concentrates variance in leading dimensions by design; judge rank per prefix length.)*

**Red flags:**

- Computes eigenvalues of the uncentred Gram matrix and calls the dominant one collapse.
- Looks only at loss curves.

#### Q27.12 — Augmentations for IDs, sequences and tabular features
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Crops and colour jitter make sense for images. Design the views for an SSL objective over (a) user behaviour sequences and (b) a 60-field tabular ad feature vector. For each augmentation, tell me what invariance you are buying and what it might cost.

**Listen for:**

- Frames each augmentation as a claim: "the representation should not change when X changes".
- Sequences: crop, mask, reorder, substitute or insert correlated items; awareness of short sequences.
- Tabular: field-level masking, correlated feature masking, feature dropout, noise on dense features; avoids masking that can be inverted by correlated fields.
- Knows SimGCL's lesson that much of the gain may come from uniformity, not semantics.
- Proposes measuring invariances explicitly rather than trusting intuition.

<details markdown="1">
<summary>Model answer</summary>

The rule I use: every augmentation is a product specification. "Item reorder" says "the order of a few recent interactions should not matter"; if your downstream task is next-item prediction in a strongly sequential domain (episodes of a series), that is false and you will pay for it.

**(a) Behaviour sequences.**

| Augmentation | Invariance bought | Cost |
|---|---|---|
| Crop contiguous span | Interest is stable across a window | Loses recency if the crop drops the end |
| Mask items | Robust to noisy or accidental clicks | Short sequences lose all signal |
| Reorder sub-span | Local order is noise | Wrong for strictly sequential content |
| Substitute with similar item | Near-equivalent items are interchangeable | Similarity source can leak popularity bias |
| Insert correlated item | Robustness to sparse histories | Can invent interests the user lacks |

Practical rules: augment by sequence length (crop and reorder for long sequences, insert and substitute for short ones, as CoSeRec-style methods do); never crop away the most recent item if serving predicts from the end; mask spans rather than single items when users have repeat consumption, otherwise the model copies the neighbour.

**(b) 60-field tabular ad features.** Fields include advertiser ID, campaign ID, creative ID, category, sub-category, landing domain, bid type, creative text tokens, dense quality scores.

- **Field masking**, replacing the field embedding with a learned mask embedding (not zero, which collides with real zero values). Invariance: the ad is still recognisable when some fields are missing, which is literally true at serving for new campaigns with missing stats.
- **Correlated feature masking** (Yao et al., 2021). Random masking lets the model reconstruct sub-category from category or campaign from creative. Compute pairwise mutual information between fields on a sample, pick a random seed field per example, mask it with the half of fields most correlated with it, and give the complementary set to the other view. Now the two views carry genuinely different evidence about the same ad.
- **Dense-feature noise.** Multiplicative noise or quantile jitter on CTR-history features; invariance to measurement noise. Cost: these features are often the most predictive, and invariance to their exact value is not what a ranker wants. Keep the noise small.
- **ID dropout.** Drop the creative ID so content fields must carry the signal. This is the cold-start augmentation: it trains the representation to work when the ID embedding is untrained.

**Measuring rather than guessing.** For each candidate augmentation, train with and without it and evaluate on slices where the invariance should help (new ads, short histories) and where it should hurt (head, highly sequential categories). Also run the SimGCL control: replace semantic augmentations by small random noise on embeddings. If the control matches, your augmentation semantics are not what is helping; the uniformity pressure is, and you can choose the cheaper method.

</details>

**Follow-ups:**

- How do you pick the masking ratio for 60 fields? *(Sweep around 0.3-0.5 of fields; correlated masking makes the effective ratio higher than the nominal one.)*
- Can the main task's labels define positives instead? *(Yes, supervised contrastive or co-engagement positives; you trade label-free coverage for semantic alignment.)*
- What is the risk of applying augmentations to the query tower in retrieval? *(Query-side invariances distort intent; typically augment the item side only.)*

**Red flags:**

- Copies image augmentations ("add Gaussian noise to IDs") without asking what invariance it encodes.
- Uses zero as the mask value for fields where zero is meaningful.

#### Q27.13 — Self-supervised auxiliary loss for a two-tower retriever
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your two-tower retrieval model is trained with in-batch softmax on clicks. Tail items, which have few clicks, are retrieved poorly. A colleague proposes adding a self-supervised feature-masking loss on the item tower. How does it work, why might it help the tail, and how would you tune it?

**Listen for:**

- The mechanism: two correlated-feature-masked views of the same item, encoded by the item tower, trained with an in-batch contrastive loss alongside the main retrieval loss.
- Why it helps the tail: the auxiliary loss gives every item, clicked or not, a training signal and pushes the item embedding space toward uniformity, so tail items are not collapsed into a crowded region.
- Correlated feature masking rather than independent masking, so the model cannot trivially reconstruct a masked field from a correlated one.
- Tuning: the loss weight, the temperature, the masking ratio, and which item distribution the auxiliary batch is drawn from (uniform over the catalogue, not click-weighted).

<details markdown="1">
<summary>Model answer</summary>

This is the recipe of Yao et al. (2021). For each item $i$ in an auxiliary batch, create two views by masking complementary groups of features (for example, view A keeps the category and seller fields and masks the text fields; view B the reverse), encode both views with the item tower $g$, and apply an InfoNCE loss with in-batch negatives:

$$
\mathcal{L}_{\text{ssl}} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp\left(s(g(x_i^{A}), g(x_i^{B}))/\tau\right)}{\sum_{j=1}^{N} \exp\left(s(g(x_i^{A}), g(x_j^{B}))/\tau\right)}
$$

The total loss is $\mathcal{L} = \mathcal{L}_{\text{retrieval}} + \alpha \mathcal{L}_{\text{ssl}}$.

**Why it helps the tail.** The retrieval loss only touches items that appear as positives or in-batch negatives, and both are click-weighted, so tail items receive few, weak gradients and their embeddings are poorly placed. The auxiliary batch is sampled *uniformly over the catalogue*, so tail items get gradients in every step. The contrastive term also has a uniformity effect: it spreads item embeddings over the sphere, so tail items are less likely to sit in the dense region near popular items. The paper reports the largest gains on tail slices and for cold items.

**Correlated masking.** If features are masked independently, the model can reconstruct "category" from "subcategory" and the task becomes trivial. Grouping correlated features (estimated by mutual information on the training data) and masking whole groups forces the tower to learn cross-group relations.

**Tuning.**

- $\alpha$: start around 0.1-0.3 and sweep; too large hurts head retrieval because the item space is pushed toward invariances the click task does not want.
- $\tau$: similar range to the main loss (0.05-0.2).
- Masking ratio: about half of the feature groups per view.
- Auxiliary batch distribution: uniform or tempered (popularity to a power less than one). Sampling it from the click distribution removes most of the benefit.
- Evaluate by slice: head, torso, tail and cold items. A good result is a clear tail gain with a neutral head.

</details>

**Follow-ups:**

- Should the auxiliary loss share the item tower or use a separate head? *Share the tower body, and optionally add a small projection head for the auxiliary loss so the retrieval embedding is not forced to be fully invariant.*
- Would you apply the same loss to the query tower? *Usually not; query-side invariances can erase intent. Test carefully if you do.*

**Red flags:**

- Sampling the auxiliary batch from clicked items only.
- Reporting only overall recall, where tail gains are invisible.

#### Q27.14 — Code an in-batch contrastive loss that is correct for recsys data
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** You are pretraining a user-sequence encoder against an item tower with in-batch negatives. Write the loss in PyTorch. Your batch comes from a Zipfian interaction log, so the same item ID can appear many times in a batch. Handle that, and correct for the fact that popular items are over-represented as negatives.

**Listen for:**

- L2-normalise, scaled dot product, then cross-entropy with the diagonal as the label.
- Mask off-diagonal columns whose item ID equals the row's positive ID. They are not negatives.
- LogQ correction: subtract $\log Q(\text{item})$ from every candidate logit, including the positive.
- Mentions a unit test and the expected loss at initialisation.

<details markdown="1">
<summary>Model answer</summary>

Two recsys-specific bugs hide in the textbook SimCLR loss.

**Duplicates.** With a Zipfian log, a head item can be 1 percent of interactions. In a batch of 8,192 rows it shows up about 80 times. Without masking, row $r$ treats the other 79 copies of its own positive as negatives. The gradient then pushes the user away from the item it just clicked, and pulls hardest on exactly the most popular items.

**Sampling bias.** In-batch negatives are drawn in proportion to popularity $Q(i)$, not uniformly. The model learns to down-score popular items to win the softmax, so serving-time retrieval under-recommends the head. The sampled-softmax correction (Yi et al., 2019) subtracts $\log Q(i)$ from each candidate's logit. It applies to the positive too, because the positive is also a sample from the same in-batch distribution.

```python
import torch
import torch.nn.functional as F


def in_batch_infonce(
    user_emb: torch.Tensor,        # [B, d]
    item_emb: torch.Tensor,        # [B, d], row r is user r's positive
    item_ids: torch.Tensor,        # [B] long
    log_q: torch.Tensor | None,    # [B] log sampling prob of each in-batch item
    tau: float = 0.05,
) -> torch.Tensor:
    u = F.normalize(user_emb, dim=-1)
    v = F.normalize(item_emb, dim=-1)
    logits = (u @ v.T) / tau                                  # [B, B]

    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)                  # per candidate column

    same_item = item_ids.unsqueeze(1) == item_ids.unsqueeze(0)
    diag = torch.eye(len(u), dtype=torch.bool, device=u.device)
    logits = logits.masked_fill(same_item & ~diag, float("-inf"))

    labels = torch.arange(len(u), device=u.device)
    return F.cross_entropy(logits.float(), labels)
```

Notes a strong candidate adds without being asked:

- **Why `-inf` is safe here.** The diagonal is never masked, so every row keeps at least one finite logit. Softmax and its gradient stay finite. Casting to float32 before the cross-entropy avoids bf16 overflow at small $\tau$.
- **Estimating $Q$.** Use a streaming count-min sketch or the frequency estimator from Yi et al. Compute $\log Q$ as the item's share of the training stream, not of the catalogue. A stale estimate is a silent bug, so log the distribution of corrections you apply.
- **Same user twice.** If user $A$ occupies rows $r_1$ and $r_2$ with positives $i_1$ and $i_2$, then $i_2$ is a false negative for row $r_1$. Mask on user ID too, or deduplicate users at batching time.
- **Sanity checks.** With random weights and no duplicates, the loss should be about $\log B$. A unit test should build a batch where row 0 and row 5 share an item ID and assert that the loss and gradients ignore column 5 for row 0. Perturbing `item_emb[5]` should leave row 0's loss unchanged.

**What changes for symmetric two-view SSL.** If both sides are views of the same entity, as in two augmented sub-sequences of one user, average the user-to-item and item-to-user cross-entropies. Mask on entity ID in both directions. LogQ is usually unnecessary there, because the batch is sampled over entities rather than over interactions.

</details>

**Follow-ups:**

- After adding logQ, head-item recall falls offline but online CTR rises. Explain both.
- How does this change when negatives are gathered across 64 GPUs?
- Would you mask near-duplicate items, such as the same product in two colours? What does that cost?

**Red flags:**

- Uses `labels = arange(B)` without considering repeated IDs.
- Applies logQ only to negatives, or adds it instead of subtracting it.
- Fills masked logits with 0, which is a perfectly valid competing score.

#### Q27.15 — The loss went to zero and the embedding is useless
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A contrastive pretraining run on session sequences reaches 99 percent in-batch positive accuracy within 2,000 steps. The loss falls from 9.0 to 0.1. The linear probe on downstream tasks is no better than random-init features. What happened, and how do you find it?

**Listen for:**

- Recognises a shortcut: the pretext task was solved by a trivial cue unrelated to semantics.
- Concrete leak candidates: overlapping views sharing exact tokens, position or timestamp features, IDs present in both views, BatchNorm statistic leakage, near-duplicates.
- A diagnostic method: ablate inputs, test single-feature retrieval, check against hard negatives.
- A fix that makes the pretext task require the signal you actually want.

<details markdown="1">
<summary>Model answer</summary>

A task that is solved that fast is too easy. The encoder found a feature that identifies the paired view without modelling anything useful. Contrastive learning optimises exactly what you ask for, and nothing more. The classic image example is colour histograms. Two crops of one photo share a colour distribution, so without colour jitter SimCLR learns histograms. Every domain has its own version.

**Usual suspects for sequence and tabular SSL.**

1. **Overlapping views.** Two views cut from the same session with 80 percent overlap share most of their exact item IDs. A bag-of-IDs hash matches them perfectly. Fix: make the crops disjoint or barely overlapping, or mask the shared tokens.
2. **Side features copied into both views.** Session ID, request ID, device fingerprint, timestamp bucket, or a user-level feature passed to both encoders. One shared high-cardinality field is enough. Fix: the views should share the *latent* you care about, not any raw identifier.
3. **Positional and temporal leakage.** Absolute timestamps or position indices let the model match views by time window. Use relative positions within a view.
4. **BatchNorm leakage.** If the two views of each item are encoded in the same BN batch, the model can communicate through batch statistics. MoCo introduced shuffled BN for this reason. Use LayerNorm, or shuffle and sync the statistics.
5. **Easy negatives.** If negatives come from other locales, languages or verticals, the model only needs to recognise locale. Then 99 percent accuracy means nothing.
6. **Duplicates and bots.** Scraper sessions that repeat the same sequence thousands of times give trivial positives.

**How to find it, in order.**

- **Single-feature probe.** Retrain, or simply score, using one input field at a time. If the session-ID embedding alone reaches 95 percent positive accuracy, you have your culprit. This takes an hour and usually ends the investigation.
- **Input ablation at evaluation.** Zero each field in the trained model and measure the drop in positive accuracy. A cliff on one field indicates a shortcut.
- **Hard-negative accuracy.** Re-evaluate with negatives from the same user, or the same category and time window. A genuine representation degrades gracefully. A shortcut drops to chance.
- **Spectrum.** Shortcut solutions often have low effective rank, because a few dimensions carry the identifying cue. Use the singular-value diagnostic from earlier in this chapter.
- **Loss at step 0.** If the very first loss is far below $\log N$, the leak is in the data, not something the model learned.

**Fixing it.** Remove the leaking fields from one view. Make the augmentations destroy the trivial cue, such as dropout of shared tokens or disjoint crops. Then add negatives that share the nuisance factors, so the cue no longer discriminates. Expect the pretext accuracy to fall to something like 40 to 70 percent. That is healthy. Track the downstream probe as the primary metric from the first day, not the pretext loss.

</details>

**Follow-ups:**

- How would you build a CI check that catches this class of bug before a week-long run?
- The probe is good on head users and random-level on new users. Is that also a shortcut?
- When is a "shortcut" actually the feature you want?

**Red flags:**

- Concludes the model is "overfitting" and adds weight decay.
- Treats pretext accuracy as a quality metric.
- Has no way to attribute the solution to specific inputs.

### Staff

#### Q27.16 — Backward-compatible embeddings
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** Your item embeddings power an ANN index with 2 billion items and are consumed by four downstream teams as features. Each time you retrain the embedding model, every consumer must backfill and retrain. How do you ship a better embedding model without forcing a synchronised migration?

**Listen for:**

- The compatibility problem: a new model's embeddings live in a different space, so mixing old and new vectors in one index, or feeding new vectors to a model trained on old ones, silently breaks.
- Backward-compatible training (BCT): train the new query or item encoder with an extra loss that makes its embeddings usable with the old model's classifier or old embedding space.
- Alternatives: learned transformations between spaces, versioned dual-writes, and staged backfills.
- The cost model: the cost of a 2-billion-item re-embedding and index rebuild versus the quality cost of the compatibility constraint.

<details markdown="1">
<summary>Model answer</summary>

**The problem.** An embedding is only meaningful relative to the model that produced it. If you retrain, the new vectors are in a rotated or otherwise different space. Mixing them with old vectors in the same index produces meaningless distances, and a downstream ranker trained on old vectors receives out-of-distribution features. Today this forces a lockstep migration: re-embed 2 billion items, rebuild the index, and have four teams retrain at the same time.

**Option 1: backward-compatible training.** Shen et al. (2020) train the new embedding model $\phi_{\text{new}}$ with its normal loss plus an influence loss that applies the *old* model's frozen classifier (or, in retrieval, the old embedding space) to the new embeddings:

$$
\mathcal{L} = \mathcal{L}_{\text{new}}(\phi_{\text{new}}) + \lambda\, \mathcal{L}_{\text{old}}\left(w_{\text{old}}, \phi_{\text{new}}\right)
$$

The new embeddings are then comparable to old ones: you can embed new queries with the new model and search an index of old item vectors, and backfill items lazily. The compatibility constraint costs some quality; the measured gain over the old model must exceed what remains after the constraint.

**Option 2: a learned transformation.** Train a small mapping $h$ from old to new space (or new to old) on a sample of items embedded by both models. Consumers that cannot migrate yet apply $h$; the index can be migrated shard by shard. This works well when the spaces are related by something close to a linear map and degrades otherwise.

**Option 3: versioned dual-write.** Produce both versions for a transition period, build a second index, run A/B tests per consumer, then retire the old version. This is the cleanest but the most expensive: at 2 billion items and 256 dimensions in fp16, each full copy is about 1 TB of vectors before index overhead, plus the GPU time to re-embed.

**Recommendation.** Use BCT for the retrieval path (query encoder updates often, item backfill is lazy), dual-write with a deprecation window for downstream feature consumers, and a published compatibility contract: every embedding version has an ID, consumers declare the versions they support, and the platform refuses mixed-version reads. Track an explicit "compatibility tax", the quality gap between the constrained and unconstrained new model. When it grows large, schedule a breaking release with a coordinated backfill.

</details>

**Follow-ups:**

- How do you test compatibility before launch? *Cross-model retrieval evaluation: new queries against old items, old queries against new items, and a mixed index, compared with same-model baselines.*
- What happens after three compatible generations? *Constraints accumulate and quality suffers; plan periodic breaking releases.*

**Red flags:**

- Mixing old and new vectors in one index without a compatibility mechanism.
- No version identifiers on embeddings.

#### Q27.17 — One embedding, many tasks
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** Leadership wants a single pretrained user embedding consumed by feed ranking, ads, notifications and search personalisation. How would you train and evaluate it so it is genuinely useful to all four, rather than mediocre for each?

**Listen for:**

- Objective design: a multi-objective or dense all-action prediction over future behaviour across surfaces, not one surface's label.
- Evaluation as a suite of downstream tasks with frozen and fine-tuned probes, with per-task acceptance thresholds.
- Consumption patterns: as a feature alongside task-specific features, not as a replacement.
- Freshness and serving: batch versus near-real-time updates, and the trade-off for each consumer.

<details markdown="1">
<summary>Model answer</summary>

**Objective.** Train a sequence encoder over the user's cross-surface history to predict *future* engagement over a window (for example, the next 14 days) across all action types and surfaces, as in Pinterest's PinnerFormer dense all-action loss. Predicting a window rather than the next action makes the embedding stable and long-horizon, which is what most consumers want from a pretrained feature. Add self-supervised terms (masked event prediction, contrastive views of the history) to improve coverage for sparse users. Weight surfaces so the largest surface does not dominate.

**Evaluation.** Define a benchmark suite owned jointly with consumers: for each of the four tasks, train a fixed lightweight probe on the frozen embedding and measure the task metric, then measure the gain when the embedding is added as a feature to the production model. Set acceptance criteria per task (for example, no regression on any task and a gain on at least two). Add slices: new users, sparse users, cross-surface users. Report embedding health metrics: effective rank, norm distribution, and stability over time (cosine similarity of the same user's embedding day over day).

**Consumption.** Consumers should use the embedding *alongside* their task-specific features. A shared embedding encodes general taste; each surface still needs its own context (query, ad bid, time of day). Ads may fine-tune a small adapter on top; feed ranking may use the frozen vector.

**Freshness.** A daily batch embedding is cheap and stable but misses session intent. Offer two products: a daily long-term embedding and a short-term sequence feature computed online by each consumer. Do not force one cadence on everyone.

**Governance.** Version the embedding, publish a compatibility policy, and run the benchmark suite on every candidate version so consumers can upgrade with evidence.

</details>

**Follow-ups:**

- One consumer regresses on the new version and the others gain. What do you do? *Ship as a new version, let that consumer pin the old version temporarily, and investigate; never force a regression for a shared asset.*
- How do you attribute business value to the shared embedding? *Sum the online gains each consumer measured when adopting it, minus the cost of the pipeline.*

**Red flags:**

- Training on one surface's labels and calling it general.
- Evaluating with a single generic metric instead of downstream tasks.

#### Q27.18 — Pretraining did not help
`Level: Staff` · `Type: Debugging` · `Time: ~10 min`

**Ask:** Your team spent a quarter pretraining a self-supervised item encoder on 500 million product images and descriptions. Fine-tuned in the ranking model, it gives no measurable gain over training from scratch. Diagnose why, and decide what to do next.

**Listen for:**

- The regime question: abundant labelled data for the target task erodes pretraining gains; gains concentrate in sparse slices.
- Checking slices (cold and tail items) before concluding there is no gain.
- Objective mismatch: invariances learned by the pretext task may conflict with what the ranker needs.
- Integration problems: frozen versus fine-tuned, learning rates, feature dominance by ID embeddings.

<details markdown="1">
<summary>Model answer</summary>

**Regime first.** The ranker is trained on billions of labelled interactions. With that much supervision, the main benefit of pretraining, better sample efficiency, is small on head items, which have abundant labels and strong ID embeddings. The gain should appear on cold and tail items. Slice the evaluation by item age and interaction count before concluding there is no gain; a neutral overall number can hide a large cold-start win.

**Objective mismatch.** Image augmentations such as colour jitter make the encoder invariant to colour, but colour may matter a lot for fashion purchases. Contrastive text-image alignment learns "what is this product", while the ranker needs "will this user engage with this product". Probe the embedding for the attributes the ranker needs (price tier, style, colour) with linear probes; missing attributes indicate a pretext mismatch.

**Integration.** Check whether ID embeddings dominate: if the model can memorise item IDs, it ignores content features for any item with history. Use ID dropout during training so the model learns to use content. Check the learning rate on the pretrained encoder (a full-size rate destroys the pretrained features; use a lower rate or freeze the encoder first). Check feature freshness: are embeddings for new items available at serving time, or are new items getting a default vector, which would erase exactly the cold-start gain?

**Decision.** If the cold-start slice shows a gain, ship the embedding as a cold-start feature and measure it online with a slice-aware metric such as new-item exposure and engagement. If not, change the pretext task toward the target (contrastive learning with co-engagement positives, or supervised fine-tuning on engagement), and set a stop criterion before investing another quarter.

</details>

**Follow-ups:**

- How would you have de-risked the quarter? *A two-week pilot on a smaller corpus with a cold-start slice evaluation and a linear-probe check before scaling.*

**Red flags:**

- Concluding "SSL does not work" from one overall metric.
- Fine-tuning the pretrained encoder at the ranker's full learning rate.

#### Q27.19 — Global negatives across 256 GPUs: cost and correctness
`Level: Staff` · `Type: Estimation` · `Time: ~15 min`

**Ask:** The team wants to go from 512 negatives per GPU to global in-batch negatives across 256 GPUs, with 512 rows per GPU and 256-dimensional embeddings. Size the memory, communication and compute. Tell me which implementation detail silently changes the objective, and whether the bigger batch is worth it.

**Listen for:**

- Global batch $B = 131{,}072$. Never materialise $B \times B$. Each GPU computes a local-by-global strip.
- Numbers for the strip memory, all-gather volume and logit FLOPs, with the conclusion that none of them dominates the encoder.
- `torch.distributed.all_gather` does not backpropagate. Know the difference between an exact and an approximate gradient.
- Duplicate IDs, false negatives and the temperature all scale with $B$. Returns diminish.

<details markdown="1">
<summary>Model answer</summary>

**Sizing.** Per-GPU rows $b = 512$, $W = 256$ GPUs, so $B = 131{,}072$, with $d = 256$.

- *Full matrix:* $B^2 \approx 1.7 \times 10^{10}$ logits, which is about 69 GB in fp32. Do not do this on one device.
- *Local strip:* each GPU scores its 512 queries against all 131k keys, $512 \times 131{,}072 \approx 6.7 \times 10^7$ logits, about 270 MB in fp32. With the softmax output and its gradient, budget about 1 GB. That is fine.
- *Communication:* all-gather the keys in bf16, $131{,}072 \times 256 \times 2 \approx 67$ MB per tower per step. In backward, the differentiable version does a reduce-scatter of the same size. At an effective 50 GB/s that is a few milliseconds per step.
- *Compute:* the strip costs $2 \cdot 512 \cdot 131{,}072 \cdot 256 \approx 3.4 \times 10^{10}$ FLOPs forward, about $10^{11}$ with backward. That is well under a millisecond on a modern accelerator.

So the cost argument against global negatives is weak. The risks are in correctness and in the data.

**The silent objective change.** `torch.distributed.all_gather` returns tensors with no autograd history. The common workaround gathers without gradients, then puts the local tensor back into its own slice so the local gradients survive. The query-side gradient is then exact, because every key is a constant for the query anyway. The key-side gradient is not exact. Each key still receives the full attraction from its own positive query, but it only receives repulsion from the 512 local queries, not from all 131k. The negative-side force on the keys is therefore about $1/W$ of what the loss says. Sometimes this works acceptably in practice, but it is a different objective and it changes the alignment-uniformity balance. Use a differentiable gather such as `torch.distributed.nn.functional.all_gather`, whose backward is a reduce-scatter, and accept the extra communication. Also check that you do not double-count gradients through DDP's averaging. The loss should be the mean over local rows, and DDP averages across ranks.

**Data effects that scale with $B$.**

- *Duplicates.* If a head item is 1 percent of the stream, it appears about 1,300 times in a 131k batch. You must gather item IDs too and mask duplicates globally, as in the single-GPU loss.
- *False negatives.* More candidates means more semantically equivalent "negatives". Retune the temperature, usually upwards slightly, and consider soft masking of near-duplicates.
- *LogQ.* The in-batch sampling distribution is now closer to the true stream distribution, which makes the correction more accurate, but it still has to be applied.

**Is it worth it?** Evidence from vision-language says the returns diminish. SigLIP reports saturation around 32k. In recsys, a few hundred well-mined hard negatives often beat 100k random ones. Run a sweep at 4k, 16k, 64k and 131k with fixed tokens seen and retuned $\tau$, and judge on downstream probes and online proxies, not on pretext loss. Cheaper alternatives are worth comparing: a cross-batch memory queue (MoCo or XBM style), which trades staleness for size; mixed negatives, combining in-batch with a uniformly sampled pool to fix the popularity skew; and GradCache (Gao et al., 2021), which decouples the contrastive batch from activation memory when the encoder is large.

</details>

**Follow-ups:**

- One rank is 20 percent slower. How does a global gather change the effect of stragglers?
- How would you verify numerically that your distributed gradient matches the single-device gradient?
- When would you prefer a queue of stale keys over a large synchronous batch?

**Red flags:**

- Plans to materialise the full $B \times B$ matrix.
- Assumes `all_gather` is differentiable, or has never checked.
- Argues for the larger batch on pretext-loss improvement alone.

#### Q27.20 — Masked, autoregressive or contrastive: picking the objective for a user-sequence foundation model
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** You are building one pretrained user-sequence encoder for feed ranking, retrieval and notifications. The team proposes BERT4Rec-style masked item prediction because "the paper beat SASRec". Make the call between masked, autoregressive next-item and contrastive sequence objectives, and defend it with evidence and production constraints.

**Listen for:**

- Knows the replication literature: much of BERT4Rec's reported advantage over SASRec came from SASRec being trained with a weak loss and too few negatives.
- Production constraints: a causal model supports incremental user-state updates, while a bidirectional one must recompute.
- Signal per sequence: autoregressive gets a loss at every position, masked only at the masked ones.
- Contrastive sequence objectives as an auxiliary loss for sparse users, not as the backbone.
- Evaluation pitfalls such as sampled metrics and leave-one-out leakage.

<details markdown="1">
<summary>Model answer</summary>

**Evidence first.** BERT4Rec (Sun et al., 2019) reported large gains over SASRec. Later replication work told a more careful story. Petrov and Macdonald (2022) found the gains inconsistent and highly sensitive to training length. Klenitskiy and Vasilev (2023) showed that SASRec trained with full cross-entropy over the catalogue, instead of one sampled negative with a binary loss, matches or beats BERT4Rec. The paper compared objectives *and* loss functions at the same time. The lesson for a Staff engineer: when two methods differ in three ways, find out which difference carries the result. Evaluation also matters. Sampled ranking metrics, where you rank the target among 100 random items, can reverse model orderings (Krichene and Rendle, 2020). Insist on full-catalogue metrics with a temporal split.

**Production constraints decide the rest.**

- **Serving and freshness.** A causal, autoregressive encoder lets you cache the user's state and update it incrementally as each event arrives, with a KV cache or a recurrent summary. A bidirectional masked model has to re-encode the whole sequence for every update, because each new event changes earlier positions' representations. For notifications and real-time feeds, that difference is decisive.
- **Training signal.** Next-item prediction gives a loss at every position. Masking at 15 to 20 percent gives a loss at only that fraction of positions per pass. On the same compute, the autoregressive model sees roughly 5 times more targets.
- **Task alignment.** All three downstream uses ask "what will this user engage with next?". Next-item prediction is that question. Masked infilling asks a question nobody serves.
- **Scaling.** Recent generative-recommender work, such as HSTU (Zhai et al., 2024), frames recommendation as causal sequence transduction over actions and reports quality that keeps improving with compute over a wide range. That is a reason to put the backbone bet on the autoregressive family, though the scaling results come from very large logs and may not transfer to smaller ones.

**Where contrastive fits.** Contrastive sequence objectives such as CL4SRec, with crop, mask and reorder augmentations, help most for short and sparse histories, where the next-item signal is thin. Use them as an auxiliary loss with a small weight, and gate the gain by user-activity bucket. As a backbone they inherit all the augmentation-design risk from earlier in this chapter. Reordering a sequence can destroy exactly the order information you need.

**My call.** Build a causal transformer trained on next-action prediction across multiple action types, with full or large sampled softmax and logQ correction. Add an auxiliary contrastive loss for sparse users and a masked objective only if a specific consumer needs infilling, such as session reconstruction. Evaluate with temporal splits and full-catalogue recall, sliced by history length. Show each consumer's gain over its current features before declaring the encoder a platform.

Trade-off I would state openly: bidirectional context is genuinely better for offline tasks such as user segmentation or lifetime-value models. If those become major consumers, run a separate bidirectional head from the same backbone rather than switching the backbone.

</details>

**Follow-ups:**

- How do you stop the autoregressive model from simply learning "repeat the last item"?
- Your multi-action sequence mixes clicks, purchases and skips. How do you weight the targets?
- What is the cost of incremental state updates if the sequence length is 8k events?

**Red flags:**

- Accepts the paper's comparison without asking about the loss and negatives.
- Ignores the serving difference between causal and bidirectional encoders.
- Evaluates on leave-one-out with 100 sampled negatives.

### Principal

#### Q27.21 — A company-wide foundation embedding programme
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** You are asked whether the company should invest in a multi-year programme to build foundation embeddings for users, items and queries, shared by search, recommendations and ads. Make the case for or against, and define how you would stage the investment.

**Listen for:**

- A value thesis grounded in where shared representations pay off: cold start, small surfaces, cross-surface transfer and reduced duplicated work.
- Honest costs: platform team, compute, versioning and backfill costs, and coupling risk across teams.
- Staged investment with gates and kill criteria.
- An organisational model: ownership, consumer contracts, and incentives for consumers to adopt.

<details markdown="1">
<summary>Model answer</summary>

**The case for.** Large surfaces already have strong task-specific models; they gain little from a shared embedding on their head traffic. The value is concentrated elsewhere: (1) cold start for new users, items and markets, (2) small surfaces that cannot afford their own representation learning, (3) cross-surface transfer (a user's search behaviour informing the feed), and (4) removing duplicated embedding pipelines across a dozen teams. A single high-quality item embedding also improves retrieval, deduplication, catalogue quality and ads targeting at the same time.

**The case against.** Shared embeddings create coupling: every version change ripples to every consumer. They can become a lowest-common-denominator representation that is mediocre for everyone. And they need a permanent platform team, compute for pretraining and backfills, and a compatibility programme.

**Recommendation and staging.**

1. **Pilot (two quarters):** item embeddings first, because items are shared across all surfaces and their content is rich. Pick two consumers with known cold-start pain. Gate: measurable online gains on cold-start slices for both consumers.
2. **Expand (two to four quarters):** user embeddings trained on cross-surface behaviour, offered as a feature; a benchmark suite and compatibility contract as described in Q27.17 and Q27.16. Gate: at least four consumers adopt voluntarily and report gains; pipeline cost is below the summed savings from retired duplicate pipelines plus measured gains.
3. **Platform (ongoing):** query embeddings, multimodal encoders, and regular version releases with backward-compatible training.

**Kill criteria.** If after the pilot neither consumer sees a gain on the targeted slices, stop and redirect the team. If adoption stays involuntary (mandated rather than chosen), treat it as a product failure of the platform.

**Organisation.** A central team owns pretraining, the benchmark suite and the release process; consumer teams own their fine-tuning and the decision to adopt; a quarterly review sets priorities based on consumer-reported value.

</details>

**Follow-ups:**

- The ads team asks for an ads-specific embedding instead. How do you respond? *Offer an adapter on the shared embedding first; build a separate one only if the benchmark shows a large gap.*
- How do LLM-based embeddings change this plan? *They make text and multimodal item understanding cheaper to build, but collaborative signals still require behavioural training; the platform should combine both.*

**Red flags:**

- A mandate without a measured pilot.
- Ignoring versioning and backfill costs.

#### Q27.22 — Self-supervised pretraining versus more labels
`Level: Principal` · `Type: Strategy` · `Time: ~12 min`

**Ask:** You have budget for one of two investments next year: a large self-supervised pretraining effort, or a programme that triples the volume of high-quality human relevance labels for search. How do you decide?

**Listen for:**

- Framing the decision by marginal value: where the current models are label-limited versus representation-limited.
- Cheap experiments that estimate both curves: learning curves over label volume, and pretraining gains on a small scale.
- Recognising complementarity and second-order effects: labels also improve evaluation, and pretraining also helps cold start and other surfaces.
- Time to impact and reversibility.

<details markdown="1">
<summary>Model answer</summary>

Estimate the marginal value of each before committing. For labels, plot the search relevance model's quality against label volume using subsamples (25%, 50%, 100% of current labels). If the curve is still steep, tripling labels will help; if it has flattened, more labels mainly buy better evaluation. For pretraining, run a small-scale pretraining (a tenth of the planned compute) and measure gains on the same metrics and on the slices that matter (tail queries, new markets).

Then weigh second-order effects. Labels have a durable benefit beyond training: better offline evaluation, judge calibration for LLM raters, and launch decisions. Pretraining benefits several surfaces and cold start, and its value compounds if it becomes a shared platform. Consider time to impact (labels produce gains within a quarter; pretraining may take two), and reversibility (a labelling programme can be scaled down quickly; a pretraining effort carries a platform commitment).

A common outcome is a split: a smaller label investment targeted at the slices where the learning curve is steepest and where evaluation is weakest (tail queries, new languages), combined with LLM-assisted labelling to multiply human labels, and a focused pretraining pilot. The Principal-level answer is not the choice; it is the measurement plan that makes the choice defensible and the explicit criteria for revisiting it after one quarter.

</details>

**Follow-ups:**

- How do LLM labellers change the trade-off? *They lower the cost per label sharply, which favours labels, but they need calibration against human gold sets.*

**Red flags:**

- Choosing by preference without estimating the learning curves.

#### Q27.23 — When self-supervised learning misleads
`Level: Principal` · `Type: Strategy` · `Time: ~10 min`

**Ask:** A research team reports that its new self-supervised embedding improves linear-probe accuracy on twelve internal benchmarks by 4 points on average. They want to replace the production embedding. What questions do you ask before approving the migration?

**Listen for:**

- Whether the benchmarks reflect production use (frozen probes versus fine-tuned consumers, the slices that matter).
- Leakage and contamination between pretraining data and benchmark data.
- Compatibility and migration costs, and an online test plan.
- Downstream effects such as popularity bias, fairness slices and stability over time.

<details markdown="1">
<summary>Model answer</summary>

Ask five things. **Relevance:** do linear probes predict production gains? Check the historical correlation between probe gains and online gains for previous embedding versions; if none exists, a 4-point probe gain is a hypothesis, not a result. **Leakage:** were benchmark items or users present in the pretraining data, and were the benchmarks used to select hyperparameters? **Slices:** does the gain hold on the slices consumers care about (cold items, tail queries, new markets), or is it concentrated on head items where production models are already strong? **Side effects:** does the new space change popularity concentration, exposure across creators, or embedding stability day over day? **Cost:** what is the backfill and migration cost for each consumer, and is the new model compatible with the old one?

Approve a staged path: an online A/B test with one or two consumers, a compatibility plan, and success criteria agreed beforehand. The research team gets credit for a promising result; production gets evidence before a costly migration.

</details>

**Follow-ups:**

- What would make you skip the online test? *Almost nothing for a shared embedding; at most, a shadow deployment with strong offline-online correlation history.*

**Red flags:**

- Approving a migration based only on probe accuracy.

#### Q27.24 — LLM embeddings versus in-house behavioural SSL: a three-year bet
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Off-the-shelf LLM-based embedding models now top public benchmarks. A VP asks whether to stop investing in the in-house self-supervised representation team and standardise on LLM embeddings for search, recommendation and ads. You have a catalogue of 2 billion items. Give the three-year plan, with numbers.

**Listen for:**

- Separates content semantics, which LLM embeddings do well, from collaborative and behavioural signal, which they do not see.
- Back-of-envelope cost of embedding the catalogue and the daily delta with a 7B-parameter model, plus the online query-side latency problem.
- Version churn: a vendor or open-model upgrade forces a full re-index and breaks compatibility for every consumer.
- A portfolio answer with explicit decision gates, not "both" as a hedge.
- Org consequences: what happens to the team and which capabilities must stay in-house.

<details markdown="1">
<summary>Model answer</summary>

**Frame the question.** Public benchmarks such as MTEB measure text semantics: topical similarity, paraphrase, question-answer matching. Our ranking problems are dominated by signals that are not in the text: quality, price sensitivity, taste, freshness, seller reliability, and the collaborative structure of "people who bought X bought Y". On head traffic, behavioural embeddings trained on billions of interactions usually beat content embeddings. On the long tail and for cold start, content embeddings win, because behaviour is absent. So the question is not which one to pick. It is where each one earns its cost, and who owns the integration.

**Numbers.** Embedding 2 billion items at about 200 tokens each is $4 \times 10^{11}$ tokens. A 7B-parameter encoder costs about $2 \times 7 \times 10^9 = 1.4 \times 10^{10}$ FLOPs per token, so the job is about $5.6 \times 10^{21}$ FLOPs. At an effective $4 \times 10^{14}$ FLOP/s per accelerator, which is about 40 percent utilisation of a current high-end GPU, that is about $1.4 \times 10^7$ GPU-seconds, or roughly 3,900 GPU-hours. That is affordable as a one-off. A daily delta of 20 million new or edited items is about 40 GPU-hours a day. Also affordable. The expensive parts are elsewhere:

- *Re-indexing on every model change.* Each upgrade means re-embedding everything, rebuilding the ANN index, and re-validating every downstream consumer. If you track the leaderboard, you will pay that cost two or three times a year.
- *Query side.* A 7B forward pass per search query at p99 under 20 ms is not realistic at scale. You will distil to a small query encoder, which brings back exactly the in-house training capability the VP proposed cutting.
- *Vendor APIs.* Data residency, rate limits, deprecation schedules, and a pricing curve you do not control.

**The plan.**

- *Year 1: adopt for the tail.* Use an open-weights LLM embedding model, frozen, as a content feature and as the cold-start retriever. Gate: measurable gains on new-item and long-tail slices with neutral head metrics. Keep the behavioural SSL backbone in production.
- *Year 2: adapt and fuse.* Fine-tune the content encoder contrastively on behaviour-derived pairs, such as co-engagement and query-click, and distil it into a serving-size model. Fuse content and behavioural towers, or derive semantic IDs from the fused space for generative retrieval. Gate: the fused model beats the pure-behaviour model on the head as well, or it stays a tail-only feature.
- *Year 3: own the representation contract.* One versioned embedding platform with backward-compatibility guarantees, a stable consumer API, and a re-index budget. Whether the encoder inside it is in-house or open-weights then becomes a replaceable decision.

**What not to cut.** The in-house team's core assets are not the encoder weights. They are the behavioural training data pipelines, the evaluation harness tied to business metrics, the compatibility and versioning discipline, and the distillation skills. Those are exactly what is needed to use LLM embeddings well. Re-scope the team from "build encoders" to "own the representation platform". Do not disband it. Disbanding it saves a dozen headcount and makes every surface dependent on a leaderboard that measures the wrong thing.

**What would change my mind.** If the fused model shows no head gain after year 2 and behavioural SSL improvements have flattened, shift budget towards LLM-native approaches such as generative retrieval with semantic IDs, and shrink the behavioural effort to maintenance.

</details>

**Follow-ups:**

- A rival claims a 4 percent gain from swapping in an LLM embedding. What do you ask before believing it?
- How do you prevent each surface from adopting a different embedding model?
- What is your policy for upgrading the base model when a better one ships?

**Red flags:**

- Decides from MTEB scores alone.
- Ignores query-side latency or re-indexing cost.
- Answers "keep both" without gates, owners or a stopping rule.

## Case study / design exercise

**Prompt.** A marketplace with 400 million listings (images, titles, descriptions, structured attributes) and 150 million monthly users has separate item embeddings in search, home-feed recommendations, ads and duplicate-listing detection. About 15% of listings are less than a week old and receive poor exposure. Design a self-supervised item representation programme that replaces the four embeddings, improves new-listing exposure, and can be upgraded without lockstep migrations. You have 45 minutes.

**Constraints and numbers.**

- Training compute budget: 256 GPUs for two weeks per major version.
- New listings: about 2 million per day; embeddings must be available within 10 minutes of listing creation.
- Index: 400 million vectors; serving memory budget of 200 GB per replica.
- Consumers: search retrieval, home-feed candidate generation, ads retrieval and duplicate detection.

**Expected phases.**

1. **Objective (10 min):** combine content self-supervision (image-text contrastive, masked attribute prediction) with behavioural signals (co-engagement positives) and explain why each is needed.
2. **Cold start (10 min):** content-only inference path, ID dropout, near-real-time embedding pipeline.
3. **Consumers and evaluation (10 min):** benchmark suite per consumer, slices for new listings, duplicate-detection precision.
4. **Versioning and serving (10 min):** dimensions and quantisation, compatibility via BCT or transformation, staged migration.
5. **Risks (5 min):** popularity bias, spam listings exploiting content similarity, cost.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
| --- | --- | --- |
| Objective | Combines content SSL and co-engagement contrastive learning with clear roles | Explains which consumers benefit from which signal and weights them deliberately |
| Cold start | Content-only path with ID dropout and a 10-minute pipeline | Couples cold-start embeddings with an exploration budget and measures exposure outcomes |
| Evaluation | Per-consumer benchmark with new-listing slices | Ties benchmark gains to historical online outcomes and sets adoption gates |
| Versioning | Version IDs and a compatibility mechanism | Defines a release cadence, a compatibility tax, and a breaking-release policy |
| Serving | Fits memory with quantisation and a sensible dimension | Uses nested (Matryoshka) dimensions so consumers choose their own cost point |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Objective.** A two-stage model. Stage 1: multimodal self-supervision over all 400 million listings: image-text contrastive alignment (a SigLIP-style loss), masked attribute prediction for structured fields, and correlated feature masking so the encoder learns cross-field relations. This gives every listing, including brand-new ones, a meaningful content embedding. Stage 2: contrastive fine-tuning with co-engagement positives (listings viewed or purchased together in sessions) with logQ correction, which injects collaborative signal that content alone cannot provide. Duplicate detection uses a separate projection head trained on labelled duplicate pairs, because "same item" and "related item" are different similarity notions.

**Cold start.** At inference, the encoder uses content features only; the listing ID embedding is added with dropout during training (for example, 50% of the time) so the encoder does not rely on it. A streaming pipeline embeds new listings on creation and inserts them into the indices within minutes. Recommendation and search reserve an exploration budget for new listings, and the programme measures new-listing exposure and conversion within seven days.

**Evaluation.** A benchmark suite with one task per consumer (search recall on relevance-judged queries, feed retrieval recall on held-out sessions, ads retrieval revenue proxy, duplicate-detection precision at fixed recall), sliced by listing age. Adoption requires no regression on any consumer and a gain on new-listing slices.

**Serving.** Train with Matryoshka losses at 64, 128 and 256 dimensions. At 128 dimensions with 8-bit scalar quantisation, 400 million vectors take about 51 GB, comfortably within the 200 GB budget with graph overhead; consumers with tighter budgets use the 64-dimension prefix with product quantisation.

**Versioning.** Each release carries a version ID; query-side encoders are trained with a backward-compatibility loss so new query embeddings work against old item indices while items are backfilled over a week. Every fourth release may break compatibility, with a coordinated backfill.

**Risks.** Spam listings may copy popular listings' images and text to borrow their embeddings; the duplicate-detection head and trust-and-safety signals should demote them. Monitor popularity concentration and seller-level exposure fairness. Track pretraining and backfill compute against the retired pipelines' cost.

</details>

## Rapid-fire round

1. What two properties do alignment and uniformity measure?
2. Why does SimCLR need large batches while MoCo does not?
3. What prevents collapse in BYOL and SimSiam?
4. What does VICReg's variance term do?
5. Why does MAE mask 75% of image patches while BERT masks 15% of tokens?
6. What does a JEPA predict?
7. How do you detect dimensional collapse?
8. Linear probe versus fine-tuning evaluation: which better reflects frozen-feature consumers?
9. What is backward-compatible training for?
10. Why is ID dropout useful for cold start?
11. What is a typical failure of image augmentations transferred to product data?
12. When does self-supervised pretraining help a recommender least?

<details markdown="1">
<summary>Answers</summary>

1. Alignment: positive pairs map close together. Uniformity: embeddings spread evenly over the hypersphere.
2. SimCLR draws negatives from the current batch; MoCo keeps a queue of negatives encoded by a momentum encoder, decoupling the number of negatives from the batch size.
3. The asymmetry of a predictor head combined with a stop-gradient (and, in BYOL, a momentum target network).
4. It keeps the standard deviation of each embedding dimension above a threshold across the batch, preventing collapse to a constant.
5. Images are highly redundant spatially, so a high masking ratio is needed to make reconstruction non-trivial; text is information-dense, so masking more destroys too much context.
6. The representation (latent embedding) of a masked or target region from the context, rather than its pixels or tokens.
7. Compute the singular value spectrum of a batch of embeddings; many near-zero singular values or a low effective rank indicates collapse.
8. The linear probe, because it evaluates the representation without changing it.
9. Making a new embedding model's outputs comparable with the old model's, so indices and consumers can migrate gradually.
10. It forces the model to rely on content features, which new items have, instead of ID embeddings, which they do not.
11. Colour or crop augmentations teach invariance to attributes, such as colour, that drive purchase decisions.
12. For head items and users with abundant labelled interactions, where supervised training already learns strong representations.

</details>

## Preparation notes for candidates

Own the collapse story end to end: why contrastive methods need negatives, why non-contrastive methods survive without them, and how to diagnose collapse with a singular value spectrum. Be able to derive the alignment and uniformity decomposition of InfoNCE. Then connect the theory to recommendation practice: feature-masking SSL for two-tower models, sequence augmentations, cold start, and the economics of shared embeddings.

The common trap is treating self-supervision as automatically beneficial. Strong candidates explain *where* it helps (sparse labels, cold start, many consumers) and *how* they would prove it (slice-based evaluation, probes correlated with online outcomes). Practise one design answer on embedding versioning, because it is where research meets production and where Staff and Principal interviews most often probe.

## Further reading

- Chen et al., 2020, *A Simple Framework for Contrastive Learning of Visual Representations (SimCLR)* — the canonical contrastive recipe and the importance of augmentations.
- He et al., 2020, *Momentum Contrast for Unsupervised Visual Representation Learning (MoCo)* — queues and momentum encoders.
- Wang and Isola, 2020, *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere* — the alignment and uniformity view.
- Grill et al., 2020, *Bootstrap Your Own Latent (BYOL)* and Chen and He, 2021, *Exploring Simple Siamese Representation Learning (SimSiam)* — non-contrastive learning without negatives.
- Zbontar et al., 2021, *Barlow Twins* and Bardes et al., 2022, *VICReg* — redundancy reduction and variance regularisation.
- Caron et al., 2020, *SwAV* and Caron et al., 2021, *Emerging Properties in Self-Supervised Vision Transformers (DINO)* — clustering and self-distillation.
- He et al., 2022, *Masked Autoencoders Are Scalable Vision Learners* — masked modelling for images.
- Assran et al., 2023, *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)* — latent prediction.
- Jing et al., 2022, *Understanding Dimensional Collapse in Contrastive Self-supervised Learning* — collapse diagnosis.
- Yao et al., 2021, *Self-supervised Learning for Large-scale Item Recommendations* — feature-masking SSL for two-tower models.
- Xie et al., 2022, *Contrastive Learning for Sequential Recommendation (CL4SRec)* and Wu et al., 2021, *Self-supervised Graph Learning for Recommendation (SGL)* — SSL for sequences and graphs.
- Pancha et al., 2022, *PinnerFormer: Sequence Modeling for User Representation at Pinterest* — long-horizon user embeddings for many consumers.
- Shen et al., 2020, *Towards Backward-Compatible Representation Learning* — compatible embedding upgrades.
- Kusupati et al., 2022, *Matryoshka Representation Learning* — nested embeddings for flexible cost points.
