---
title: "03 - Deep Learning Fundamentals"
tags: [interviews, deep-learning, optimization, normalization, attention, embeddings, mixture-of-experts, mixed-precision, scaling-laws]
---

# 03. Deep learning fundamentals

[Contents](../README.md) | [Previous: Linear algebra, optimization and information theory](./02_linear_algebra_optimization_and_information_theory.md) | [Next: Retrieval system architecture](./04_retrieval_system_architecture.md)

> *Most deep learning failures are signal-propagation failures wearing a different costume.*

## Why this matters at Staff and Principal level

Retrieval and ranking models at large companies are no longer small. A modern ranker combines terabyte-scale embedding tables, attention over hundreds of user actions, mixture-of-experts towers for multiple objectives, and is trained continually in mixed precision across hundreds of accelerators. When it breaks, it rarely breaks loudly. It drifts: an expert stops receiving traffic, a normalisation layer silently amplifies a rare feature, a bf16 accumulation loses the tail IDs, the user embedding collapses to a handful of directions. The engineers who catch these early are the ones who understand how signals and gradients propagate, not the ones who memorised architectures.

Senior candidates can explain BatchNorm and attention. They plateau when asked *why*: why does a transformer use LayerNorm, why does attention divide by $\sqrt{d_k}$, why do CTR models overfit after one epoch while language models do not, why does a bigger embedding dimension not help. Staff candidates reason from first principles about variance, conditioning and data distribution, and translate that into debugging playbooks. Principal candidates use the same understanding to make multi-year bets: where to spend compute (embeddings vs dense interaction vs sequence models), whether recommendation models obey scaling laws in their setting, and how to build the training reliability infrastructure that makes large models safe to iterate on.

The thing nobody tells you is that for most production rankers, the gap between a mediocre and an excellent team is not the architecture paper they implemented. It is the discipline of instrumentation: knowing the norm of every activation, the utilisation of every expert, the effective rank of every embedding, every day.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Depth of mechanism | Describes components (BN, LN, attention, dropout) | Derives initialisation, attention scaling, mixed-precision failure modes; predicts behaviour | Reasons about how mechanisms interact at scale and which will limit the next generation of models |
| Trade-off reasoning | Uses defaults from papers | Chooses normalisation, precision, MoE design given data and hardware | Allocates compute across embeddings, dense layers and sequence length using scaling evidence |
| Scope | One model | A model family and its training recipe | Architecture roadmap across retrieval and ranking for several years |
| Production judgement | Restarts on NaN | Builds debugging playbooks and health metrics | Funds training-reliability infrastructure; sets standards for reproducibility |
| Influence | Implements | Mentors on debugging and design | Shapes research bets and hardware-software co-design |

## Primer: what you must own

### Initialisation and signal propagation

For a linear layer $y = Wx$ with $n_{\text{in}}$ inputs, zero-mean independent weights and inputs:

$$
\mathrm{Var}(y_i) = n_{\text{in}}\,\mathrm{Var}(w)\,\mathbb{E}[x^2].
$$

To keep activation variance constant across layers, $\mathrm{Var}(w) = 1/n_{\text{in}}$. Applying the same argument to the backward pass gives $1/n_{\text{out}}$; Xavier/Glorot initialisation compromises with $2/(n_{\text{in}} + n_{\text{out}})$, appropriate for tanh-like activations. ReLU zeroes half its inputs, so $\mathbb{E}[\mathrm{ReLU}(z)^2] = \mathrm{Var}(z)/2$; He initialisation compensates with $\mathrm{Var}(w) = 2/n_{\text{in}}$.

The general lesson is that a deep network is a product of Jacobians; if their typical singular values are above 1, signals explode, below 1 they vanish. Initialisation, normalisation and residual connections are three tools for keeping that product near the identity.

Production notes:

- **Embedding tables** are usually initialised small (e.g., normal with std $0.01$ or uniform in $\pm 1/\sqrt{d}$); too large and random IDs dominate early interactions; too small with dot-product interactions and gradients vanish (gradient of $e_i^\top e_j$ with respect to $e_i$ is $e_j$).
- **Residual branches** are often initialised so the block starts near identity: zero-init the last layer of each residual branch, or scale by $1/\sqrt{2L}$ for $L$ layers (as in GPT-2-style init).
- **Output layers** for CTR: initialise the bias to $\log(\bar p/(1-\bar p))$, the base-rate logit. This removes a large early loss transient and a common early spike.

### Vanishing and exploding gradients; residual connections

For $h_{l+1} = f(h_l)$, $\partial L/\partial h_l = \partial L/\partial h_L\prod_{k=l}^{L-1} J_k$. Saturating nonlinearities (sigmoid, tanh) give $\lVert J\rVert < 1$ and gradients vanish; poorly scaled weights give explosion. Recurrent networks are the extreme case (the same $J$ multiplied many times).

Residual connections change the Jacobian of each block to $I + \partial F/\partial h$:

$$
\frac{\partial h_L}{\partial h_l} = \prod_{k=l}^{L-1}\left(I + \frac{\partial F_k}{\partial h_k}\right),
$$

which expands into a sum including the identity path, so gradients reach early layers undiminished. Residual networks behave like ensembles of paths of varying depth. In recommendation, residual connections appear in DCN-v2 cross layers ($x_{l+1} = x_0 \odot (W x_l + b) + x_l$) and in deep interaction towers for the same reason.

### Normalisation

- **BatchNorm** normalises each feature using batch statistics, then applies learnable scale and shift. Benefits: smoother loss landscape, tolerance to larger learning rates. Costs: depends on batch composition; train/inference mismatch (running averages); breaks with small or non-i.i.d. batches; awkward for variable-length sequences and for autoregressive decoding; leaks information across examples in a batch (a problem for contrastive learning, where it was found that BN can let the model "cheat").
- **LayerNorm** normalises across features within each example: $\mathrm{LN}(x) = \gamma\odot(x - \mu)/\sqrt{\sigma^2 + \epsilon} + \beta$. No batch dependence, identical at train and inference.
- **RMSNorm** drops mean-centring: $x/\sqrt{\frac1d\sum x_i^2 + \epsilon}\odot\gamma$. Cheaper, and empirically as good for transformers; standard in recent LLMs.

**Why LayerNorm for transformers.** Sequences have variable lengths and padding, so batch statistics over tokens are ill-defined; per-device batches in large models are small; inference processes one token at a time; and attention's outputs vary in scale per token. A per-example, per-token normaliser avoids all of these.

**Pre-LN vs Post-LN.** Post-LN ($x + F(x)$ then normalise) normalises the residual stream itself, which makes gradients at early layers depend on depth and requires careful warmup. Pre-LN ($x + F(\mathrm{LN}(x))$) keeps a clean identity path, trains stably without long warmup, and dominates in practice; its downside is that the residual stream norm grows with depth, so a final LN is needed and later layers' contributions can be diluted.

In CTR models, BN is still common on dense feature inputs (large batches, i.i.d.-ish data), and LN is common inside interaction and sequence modules.

### Dropout and regularisation

Inverted dropout zeroes each unit with probability $p$ during training and scales survivors by $1/(1-p)$, so expected activations match at inference where nothing is dropped. Interpretations: an implicit ensemble over subnetworks; noise injection that discourages co-adaptation. Interactions to know: dropout before BN shifts variance between train and inference; dropout on attention weights is common in NLP and less so in large-scale pretraining where data is abundant.

Other regularisers: weight decay (L2 or decoupled), early stopping, data augmentation, label smoothing, stochastic depth, and for embeddings, frequency-aware L2 and ID dropout.

Recommendation-specific: large CTR models with ID embeddings often show **one-epoch overfitting**: validation loss improves during the first pass and degrades sharply at the start of the second epoch. The mechanism is that ID embeddings memorise individual examples' user-item co-occurrences after a single exposure; the dense layers then fit those memorised embeddings. Industry practice is to train one pass over streaming data, which is also natural for continual training.

### Attention from first principles

Attention is content-based addressing: a query retrieves a weighted average of values, weighted by similarity to keys.

$$
\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
$$

**Why $\sqrt{d_k}$.** If the components of $q$ and $k$ are independent with mean 0 and variance 1, then $q^\top k = \sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$. Without scaling, logits have standard deviation $\sqrt{d_k}$ (about 11 for $d_k = 128$), the softmax saturates, and gradients through it vanish (they are proportional to $p_j(1-p_j)$ terms). Dividing by $\sqrt{d_k}$ restores unit variance at initialisation.

**Complexity.** For sequence length $n$ and model width $d$: computing $QK^\top$ is $O(n^2 d)$ time and $O(n^2)$ memory per head for the score matrix; projections are $O(nd^2)$. For $n \ll d$ the projections dominate; for long sequences the quadratic term dominates. FlashAttention computes exact attention with tiling and online softmax so the $n\times n$ matrix is never materialised: memory becomes $O(n)$, FLOPs are unchanged, and wall-clock improves because the kernel is memory-bandwidth bound. Linear and sparse attention variants reduce FLOPs at some cost in quality.

**Multi-head attention** splits $d$ into $h$ heads of size $d/h$, letting different heads attend to different relations at the same total cost. **Positional information** must be injected (sinusoidal, learned, relative, rotary), because attention is permutation-equivariant. In user modelling, the "position" is often time: relative time buckets or time-gap embeddings matter more than ordinal position.

**Attention in recommenders.** Target attention (as in DIN) uses the candidate item as the query over the user's behaviour sequence: cost $O(n)$ per candidate, scaling with candidates times sequence length. Self-attention over the sequence (as in SASRec, BERT4Rec, or long-sequence transformers) is computed once per user and cached across candidates. This distinction drives serving cost; see [User modeling and embeddings](./13_user_modeling_and_embeddings.md).

### Embedding tables and sparse gradients

An embedding lookup is a one-hot vector times a matrix; its gradient touches only the looked-up rows. Frameworks represent it as a sparse gradient (indices plus values) so the optimiser updates only those rows. Consequences:

- **Memory and communication** scale with the number of unique IDs in a batch, not with the table size.
- **Pooling**: multi-valued features (a user's last 50 categories) use `EmbeddingBag` with sum or mean pooling; the gradient is distributed to all contributing rows.
- **Hashing trick**: map unbounded IDs into $m$ buckets; collisions merge unrelated IDs. Collision rate for $N$ IDs into $m$ buckets is roughly $1 - e^{-N/m}$ for a given ID. Mitigations: multiple hash functions with summed embeddings, compositional (quotient-remainder) embeddings, frequency-based admission.
- **Mixed dimensions**: frequent IDs get larger dimensions; rare IDs small, projected up.
- **Optimiser**: row-wise Adagrad as in [Linear algebra, optimization and information theory](./02_linear_algebra_optimization_and_information_theory.md).

```python
import torch
import torch.nn as nn

table = nn.EmbeddingBag(num_embeddings=1_000_000, embedding_dim=64, mode="sum", sparse=True)
ids = torch.tensor([3, 17, 17, 42, 999_999])
offsets = torch.tensor([0, 2])  # bag 0: [3, 17], bag 1: [17, 42, 999999]
out = table(ids, offsets)       # shape [2, 64]
out.sum().backward()
print(table.weight.grad.is_sparse)  # True; only rows 3, 17, 42, 999999 carry gradient
opt = torch.optim.SparseAdam(table.parameters(), lr=1e-3)  # or a row-wise Adagrad implementation
opt.step()
```

### Mixture of experts

A sparse MoE layer has $E$ expert networks and a gating network $g(x) = \mathrm{softmax}(W_g x)$. Each token or example is routed to its top-$k$ experts; the output is the gate-weighted sum. Parameters grow with $E$, compute with $k$. Required machinery:

- **Load balancing**: without it, the router collapses onto a few experts (rich get richer). An auxiliary loss such as $E\sum_i f_i P_i$, where $f_i$ is the fraction of tokens routed to expert $i$ and $P_i$ the mean gate probability, encourages uniform use.
- **Capacity factor**: each expert processes at most $C = \text{factor}\times\text{tokens}/E$ tokens per batch; overflow tokens are dropped or passed through the residual.
- **Router stability**: router z-loss penalises large router logits; routing in fp32.

In recommendation, *dense* gated mixtures are common for multi-task learning: MMoE gives each task its own softmax gate over shared experts; PLE adds task-specific experts to reduce negative transfer. These are soft mixtures (all experts computed), so they are about task sharing, not compute efficiency. Details in [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md).

### Overparameterisation, double descent and generalisation

Classical bias-variance theory predicts test error rises once model capacity exceeds what the data supports. Deep networks often show **double descent**: test error falls, rises near the interpolation threshold (where the model can just fit the training set), then falls again as capacity grows further. Explanations involve implicit regularisation of gradient descent (it finds minimum-norm-like solutions among many interpolators) and averaging across many features. Double descent also appears in epochs and in data size at fixed model size.

Practical reading: bigger models with appropriate regularisation and enough data rarely hurt; the dangerous zone is near the threshold. For recommendation, the binding constraint is usually not parameter count but data properties: non-stationarity, feedback loops, and the memorisation capacity of ID embeddings. Generalisation must be measured on **future** data (temporal split), by cohort (new users, new items) and by traffic slice, because a random split leaks future co-occurrences into training.

### Mixed precision numerics

| Format | Exponent bits | Mantissa bits | Max value | Notes |
|---|---|---|---|---|
| fp32 | 8 | 23 | about 3.4e38 | Reference |
| fp16 | 5 | 10 | 65504 | Narrow range; needs loss scaling |
| bf16 | 8 | 7 | about 3.4e38 | fp32 range, low precision |
| fp8 E4M3 | 4 | 3 | 448 | Forward activations and weights |
| fp8 E5M2 | 5 | 2 | 57344 | Gradients |

Standard recipe: keep fp32 master weights and optimiser state; compute matmuls in bf16 or fp16 with fp32 accumulation; keep reductions, softmax, normalisation statistics and losses in fp32. In fp16, small gradients underflow (smallest normal about $6.1\times10^{-5}$, subnormals down to about $6\times10^{-8}$), so **loss scaling** multiplies the loss by $S$ (dynamically adjusted, skipping steps on overflow) and divides gradients by $S$ before the update. bf16's wide range removes the need for loss scaling, but its 8-bit significand (7 stored bits plus the implicit leading bit) means that adding a small update to a large weight can round to no change: $1 + 2^{-9}$ is not representable. That is why master weights stay in fp32, and why low-precision embedding storage uses stochastic rounding.

### Debugging training

A practical order of operations:

1. **Overfit a tiny batch.** If the model cannot drive loss near zero on 32 examples, the bug is in the model, loss or data wiring.
2. **Check the initial loss.** For balanced $K$-way classification it should be about $\log K$; for CTR with base-rate bias init, about the base-rate entropy. A wrong initial loss reveals scaling or label bugs.
3. **Verify the data.** Label rate per batch, feature distributions vs serving, leakage (features computed after the label), duplicates across train and validation.
4. **Instrument.** Per-layer activation and gradient norms, update-to-weight ratios, fraction of dead ReLUs (units with zero activation over a batch), saturation of sigmoid gates, attention entropy, expert utilisation, embedding norm percentiles.
5. **Loss spikes.** Check data first (replay the batch), then optimiser state (Adam epsilon, stale second moments), then learning-rate/sharpness, then numerics. Mitigate with clipping, z-loss, warmup, lower peak LR.
6. **NaNs.** Find the first op producing inf or NaN (anomaly detection mode, forward hooks); usual suspects are `log(0)`, division by a zero norm, `exp` overflow in fp16, `sqrt` of a negative due to rounding (variance computed as $\mathbb{E}[x^2] - \mathbb{E}[x]^2$), and corrupt input features.
7. **Dead units.** ReLU units whose pre-activations are always negative stop learning; caused by large LR or negative bias drift. Use leaky variants, GELU/SiLU, or better initialisation; monitor dead fraction.

### Scaling laws basics

For language models, loss follows approximate power laws in parameters $N$, data $D$ and compute $C$. A common parametric form (Hoffmann et al., 2022) is

$$
L(N,D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},
$$

with compute-optimal training using roughly 20 tokens per parameter in their fits; training compute is about $6ND$ FLOPs for dense transformers. Uses: predicting returns before training, allocating compute between model and data, and spotting broken runs (a run below the trend line is suspect).

For recommendation, the story is more nuanced: early studies found that scaling embedding tables saturates quickly and that classic DLRM-style models did not scale well in dense compute, while recent industrial work (for example Zhang et al., 2024, *Wukong*, and Zhai et al., 2024, on generative sequential transducers) reports power-law improvements when capacity is placed in dense interaction or sequence modules and trained on very large data. Treat recsys scaling laws as an empirical question per system: fit your own curves on small runs before committing hardware.

### Distillation basics

A student is trained to match a teacher's outputs (soft labels), often combined with ground-truth labels:

$$
\mathcal{L} = (1-\lambda)\,\mathrm{CE}(y, p_S) + \lambda\,\tau^2\,\mathrm{KL}\left(p_T^{(\tau)}\Vert p_S^{(\tau)}\right).
$$

Soft labels carry information about similarity between classes (dark knowledge) and reduce label noise. In ranking, the teacher may be a large ranker or a cross-encoder and the student a serving-size model or a bi-encoder; listwise or margin-based distillation objectives often work better than pointwise. Distillation is also how many teams use privileged features (available at training but not serving, such as post-click dwell) to improve a serving model. Detailed coverage in [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md).

### Representation collapse

Collapse is a family of failures where learned embeddings use far fewer degrees of freedom than available:

- **Complete collapse**: all embeddings converge to the same vector; seen in self-supervised methods without negatives or stop-gradient mechanisms.
- **Dimensional collapse**: embeddings span a low-dimensional subspace; the singular value spectrum decays sharply. Common in contrastive learning with weak augmentation or strong projection heads, and reported in large recommendation models where interaction with low-information fields drags embeddings into a low-rank subspace (Guo et al., 2023, on embedding collapse when scaling recommendation models).
- **Popularity collapse** in two-towers: item embeddings cluster by popularity rather than content.

Diagnose with the singular value spectrum and effective rank of a sample of embeddings; mitigate with negatives and uniformity terms, decorrelation losses (as in Barlow Twins or VICReg), multi-embedding designs, appropriate temperature, and avoiding over-strong regularisation.

```mermaid
flowchart TD
    A[Loss spike or NaN] --> B{Replay batch on older checkpoint}
    B -- high loss --> C[Data issue - inspect partition and features]
    B -- normal loss --> D{Update norms large on few tensors}
    D -- yes --> E[Optimizer state - epsilon and stale moments]
    D -- no --> F{Activations or logits growing}
    F -- yes --> G[Numerics - precision, z-loss, normalization]
    F -- no --> H[Sharpness vs learning rate - lower peak LR or decay]
```

## Question bank

The bank starts with mechanisms every strong ML engineer should derive, then moves to the failure modes of large production rankers, and ends with architecture and reliability strategy.

### Foundations

#### Q03.1 — Derive He initialisation
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** "Derive the variance of weights that keeps activation variance constant through a deep ReLU MLP. Then tell me how you'd initialise the output bias of a CTR model and why."

**Listen for:**

- Variance of a sum of products of independent zero-mean variables
- ReLU halves the second moment, giving $2/n_{\text{in}}$
- Mentions backward-pass variant and Xavier's compromise
- Base-rate logit bias init and its effect on early training

<details markdown="1">
<summary>Model answer</summary>

Layer $l$: $z^{(l)} = W^{(l)}a^{(l-1)}$, $a^{(l)} = \mathrm{ReLU}(z^{(l)})$, with weights i.i.d. zero-mean, independent of activations. Then

$$
\mathrm{Var}(z_i^{(l)}) = n_{\text{in}}\,\mathrm{Var}(w)\,\mathbb{E}[(a^{(l-1)})^2].
$$

Note the second moment, not variance, of the previous activation, because ReLU outputs are not zero-mean. If $z^{(l-1)}$ is symmetric around zero, $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac12\mathrm{Var}(z)$. So

$$
\mathrm{Var}(z^{(l)}) = \tfrac12 n_{\text{in}}\mathrm{Var}(w)\,\mathrm{Var}(z^{(l-1)}).
$$

Constant variance requires $\mathrm{Var}(w) = 2/n_{\text{in}}$: He (Kaiming) initialisation. The backward pass gives the analogous condition with $n_{\text{out}}$; either choice keeps both passes within a constant factor across depth. Xavier's $2/(n_{\text{in}}+n_{\text{out}})$ is derived for symmetric activations like tanh (linear regime near zero), without the ReLU factor of 2.

Output bias for CTR: set $b = \log(\bar p/(1-\bar p))$, e.g., $\log(0.02/0.98) \approx -3.89$ for 2% CTR. With zero bias the initial prediction is 0.5, the initial log-loss is $\log 2 \approx 0.69$ instead of about 0.098, and the first hundreds of steps are spent learning the base rate with large gradients that can disrupt embeddings and other layers. Base-rate init removes that transient.

</details>

**Follow-ups:**

- What changes with GELU or SiLU? (Similar factor, slightly different constant; in practice He init works.)
- Do these derivations matter with normalisation layers? (Less for forward stability, but still for residual branches and the early dynamics; zero-init residual outputs is still useful.)

**Red flags:**

- Uses variance instead of second moment without noticing ReLU's non-zero mean
- Thinks bias init is cosmetic

#### Q03.2 — Vanishing gradients and why residuals work
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** "Why do deep plain networks train poorly even with good initialisation, and what exactly do residual connections change, mathematically?"

**Listen for:**

- Product of Jacobians; singular values away from 1 compound exponentially
- Saturating nonlinearities and depth
- Residual Jacobian $I + \partial F/\partial h$; identity path for gradients
- Ensemble-of-paths intuition; residual stream as communication bus

<details markdown="1">
<summary>Model answer</summary>

Backpropagation multiplies Jacobians: $\partial L/\partial h_l = \partial L/\partial h_L\prod_{k=l}^{L-1}J_k$. Even with variance-preserving init, the singular values of each $J_k$ are spread around 1; the product's singular values spread exponentially with depth, so some directions explode and others vanish. Initialisation preserves average norm, not the conditioning of the product. Saturating activations push singular values below 1; as training moves weights away from init, the careful balance is lost.

With residuals, $h_{k+1} = h_k + F_k(h_k)$ and $J_k = I + \partial F_k/\partial h_k$. Expanding the product gives the identity plus sums of products of subsets of the $\partial F_k$ terms. The identity term carries the gradient from the loss to any layer unchanged, so early layers always receive signal. If each $\partial F_k$ is small (as it is at init if residual branches are zero-initialised or scaled), the network starts near identity and learns perturbations.

Two useful intuitions: (1) a residual network behaves like an ensemble of many shallower paths, most of the gradient flowing through relatively short ones; (2) in transformers, the residual stream is a shared communication bus that each block reads from and writes to, which is why its norm and the placement of normalisation matter so much.

</details>

**Follow-ups:**

- Why does Pre-LN train more stably than Post-LN? (Clean identity path; Post-LN normalises the stream, rescaling gradients at every block.)
- Do residuals fix exploding gradients? (Not by themselves; growth of residual stream norm can still occur; normalisation and branch scaling address it.)

**Red flags:**

- "ReLU solved vanishing gradients" as the full answer
- Cannot write the residual Jacobian

#### Q03.3 — BatchNorm, LayerNorm and RMSNorm
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** "Compare BatchNorm, LayerNorm and RMSNorm. Why do transformers use LayerNorm or RMSNorm, and where would you still use BatchNorm in a ranking model?"

**Listen for:**

- Axis of normalisation; train vs inference behaviour
- BN's dependence on batch composition: small batches, non-i.i.d. batches, sequence padding, leakage across examples
- LN per-example and per-token; RMSNorm drops centring, cheaper
- BN on dense input features in large-batch CTR training; caveat on distribution shift between training and serving

<details markdown="1">
<summary>Model answer</summary>

BN normalises each feature across the batch (and spatial positions in CNNs) using batch mean and variance at training time and running averages at inference. LN normalises each example across its features. RMSNorm divides by the root mean square across features with a learnable gain and no centring or bias.

Why transformers use LN or RMSNorm:

- Sequences have variable lengths and padding; batch statistics over tokens mix real and padded positions and vary with batch composition.
- Autoregressive inference processes one token at a time with batch size often 1; BN's batch statistics are unavailable and running averages mismatch.
- Large models use small per-device batches; BN statistics are noisy and synchronising them across devices is expensive.
- Per-token scale varies with attention outputs; a per-token normaliser handles it directly.

RMSNorm is cheaper (no mean, no bias) and performs about as well; the re-centring of LN appears to matter little in transformers.

BN in ranking models: CTR training uses very large batches of roughly i.i.d. examples, so BN on dense numeric features (counts, prices, ratios) is effective and common. Caveats: (1) serving uses running statistics, so if the serving distribution differs (e.g., a new traffic source), activations shift; (2) in streaming training, running statistics must track drift; (3) in contrastive or in-batch-negative training, BN leaks information between examples in the batch, which can create shortcuts. Inside attention or sequence modules use LN.

</details>

**Follow-ups:**

- What does BN do to the effective learning rate of the preceding layer's weights? (Scale-invariance: weight norm growth reduces effective LR; interacts with weight decay.)
- How do you handle numerical features with heavy tails before normalisation? (Log transform, quantile bucketing, or clipping.)

**Red flags:**

- Thinks LN normalises across the batch
- Proposes BN inside an autoregressive decoder

#### Q03.4 — Dropout, regularisation and one-epoch overfitting
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** "Explain inverted dropout and why we scale. Then: our CTR model's validation loss improves through epoch one and jumps at the start of epoch two. Dropout and weight decay don't help. What's happening?"

**Listen for:**

- Scaling by $1/(1-p)$ keeps expected activation equal at train and inference
- Identifies one-epoch overfitting tied to ID embeddings memorising
- Explains why dense-layer regularisation doesn't address it
- Practical response: single-pass training, embedding regularisation, frequency thresholds, temporal validation

<details markdown="1">
<summary>Model answer</summary>

Inverted dropout: during training multiply each activation by $m/(1-p)$ with $m\sim\mathrm{Bernoulli}(1-p)$. Then $\mathbb{E}[\tilde a] = a$, so at inference you use the network unchanged. Without the scaling, inference activations would be $1/(1-p)$ times larger than what downstream layers saw in training.

The CTR symptom is the well-documented one-epoch phenomenon (Zhang et al., 2022, on overfitting in deep CTR models). In epoch one, every example is new: the ID embeddings for that user and item are updated from data the model has not seen, much like online learning. At the start of epoch two, the model encounters examples whose user-item co-occurrences were already absorbed into the embeddings; the MLP adapts to these memorised embeddings and its function changes abruptly, fitting training co-occurrences while hurting generalisation. The issue lives in the interaction between high-capacity sparse embeddings and the MLP, so dropout on dense layers or weight decay on dense weights barely touch it.

What works:

- Train one pass over data (natural in streaming), and get more data instead of more epochs.
- Regularise embeddings directly: frequency-aware L2, embedding dropout, lower embedding learning rate, ID admission thresholds.
- Fewer or smaller ID features if dense content features carry the signal.
- Validate on a future time window, not a random split; random splits hide the problem because validation examples share co-occurrences with training.

</details>

**Follow-ups:**

- Why don't LLMs show the same effect in the first few epochs? (No per-example ID parameters; but repeated data does degrade them eventually.)
- Does dropout help at all in large CTR models? (Sometimes on wide MLP layers; generally a small effect compared to data volume.)

**Red flags:**

- "Add more dropout"
- Validates on random splits

#### Q03.5 — Back-of-envelope: will this model fit on the GPU?
`Level: Foundations` · `Type: Estimation` · `Time: ~8 min`

**Ask:** You want to fine-tune a 7B-parameter dense transformer with AdamW in bf16 mixed precision on 80 GB GPUs. Estimate the memory for weights, gradients and optimiser state, then reason about activations for a batch of 8 sequences of 4,096 tokens (32 layers, hidden size 4,096). How many GPUs do you need, and what levers change the answer?

**Listen for:**

- The roughly 16 bytes per parameter rule for mixed-precision Adam (bf16 weights and grads, fp32 master weights, two fp32 moments).
- Activations scale with batch × sequence × hidden × layers and usually dominate at long context.
- Knows the levers: ZeRO/FSDP sharding, activation checkpointing, gradient accumulation, LoRA, 8-bit optimisers.

<details markdown="1">
<summary>Model answer</summary>

**Static state.** With standard mixed precision and AdamW, each parameter costs:

- bf16 weight: 2 bytes
- bf16 gradient: 2 bytes
- fp32 master weight: 4 bytes
- fp32 first moment $m$: 4 bytes
- fp32 second moment $v$: 4 bytes

That is 16 bytes per parameter, so $7 \times 10^9 \times 16 \approx 112$ GB before a single activation is stored. It does not fit on one 80 GB card, full stop.

**Activations.** A useful rule of thumb (Korthikanti et al., 2022) for a transformer layer without recomputation is roughly

$$
\text{bytes per layer} \approx s \, b \, h \left(34 + 5 \frac{a \, s}{h}\right)
$$

with sequence $s$, micro-batch $b$, hidden $h$ and heads $a$. With FlashAttention the quadratic $5as/h$ term disappears because the attention matrix is never materialised, leaving about $34\,sbh$ bytes. Here $s b h = 4096 \times 8 \times 4096 \approx 1.34 \times 10^8$, so about 4.6 GB per layer and about 146 GB across 32 layers. Activations, not weights, are the dominant term.

**Plan.**

1. Shard static state with FSDP / ZeRO-3 across $N$ GPUs: 112/N GB each. On 8 GPUs that is 14 GB.
2. Activations shard by data parallelism automatically (each GPU holds its micro-batch). With 8 GPUs and micro-batch 1 per GPU, about 18 GB per GPU.
3. Activation checkpointing keeps only layer inputs ($2sbh$ bytes per layer) and recomputes the rest, cutting activations by more than 10x (about 146 GB down to about 9 GB here) for about 30% more compute.

So one 8-GPU node works comfortably with FSDP plus micro-batch 1, and you reach an effective batch of 8 via gradient accumulation if you have fewer GPUs.

**Levers ranked by what they cost you.**

- Gradient accumulation: free in memory, costs wall-clock.
- Activation checkpointing: about a third more compute.
- 8-bit optimiser states: saves 6 bytes/param, small quality risk.
- LoRA: trainable state drops to well under 1% of parameters; frozen weights need only 2 bytes/param, so 14 GB fits on one card. Changes what you can learn.
- CPU offload: last resort, PCIe bandwidth becomes the bottleneck.

The thing nobody tells you: people budget for weights, discover activations at 3 a.m., then add checkpointing and wonder why throughput fell by a third. Do the activation maths first.

</details>

**Follow-ups:**

- How does the picture change for a recommender with a 2 TB embedding table and a 50M-parameter dense tower?
- Why does Adam need fp32 moments even when weights are bf16?
- What does tensor parallelism buy that FSDP does not?

**Red flags:**

- Counts only 2 bytes per parameter and forgets optimiser state.
- Ignores activations or claims they are independent of sequence length.
- Reaches for CPU offload before checkpointing or accumulation.

#### Q03.6 — Softmax cross-entropy: gradient and a stable implementation
`Level: Foundations` · `Type: Coding` · `Time: ~10 min`

**Ask:** Derive the gradient of softmax cross-entropy with respect to the logits. Then write a numerically stable forward pass in plain PyTorch (no `F.cross_entropy`) and explain why the naive `log(softmax(z))` breaks in fp16/bf16.

**Listen for:**

- The clean result $\partial L / \partial z = p - y$.
- The log-sum-exp trick: subtract the max before exponentiating.
- Why fused log-softmax is better than softmax followed by log: underflow to 0 gives $\log 0 = -\infty$.

<details markdown="1">
<summary>Model answer</summary>

**Derivation.** For logits $z \in \mathbb{R}^K$, softmax $p_i = e^{z_i} / \sum_j e^{z_j}$ and one-hot target $y$:

$$
L = -\sum_i y_i \log p_i = -z_c + \log \sum_j e^{z_j}
$$

where $c$ is the true class. Differentiating:

$$
\frac{\partial L}{\partial z_k} = -\mathbb{1}[k=c] + \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k - y_k
$$

The gradient is bounded in $[-1, 1]$ per coordinate, never saturates while the prediction is wrong, and is exactly why softmax plus cross-entropy is the default pairing: the Jacobian of softmax and the $1/p$ from the log cancel. Pairing softmax with squared error loses that cancellation and gives vanishing gradients on confident mistakes.

**Stable implementation.**

```python
import torch

def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # logits: [B, K], target: [B] int64
    z = logits.float()                              # do the reduction in fp32
    m = z.max(dim=-1, keepdim=True).values          # shift for stability
    lse = m.squeeze(-1) + torch.log(torch.exp(z - m).sum(dim=-1))
    true_logit = z.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (lse - true_logit).mean()
```

Subtracting the max is exact because $\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}$; after the shift the largest exponent is $e^0 = 1$, so nothing overflows and the sum is at least 1, so the log is finite.

**Why naive breaks.** fp16 overflows above about 65,504, so $e^{z}$ overflows for $z > 11$. bf16 has fp32 range but only 8 bits of mantissa, so summing many exponentials loses precision badly. In both, a small probability can underflow to exactly zero and `log(0)` gives `-inf`, then `inf - inf` gives NaN in the backward pass. Computing $z_c - \text{lse}$ directly never forms tiny probabilities.

**Production notes.**

- For a large vocabulary or a sampled-softmax retrieval loss with millions of candidates, the logit tensor itself is the memory problem; fused or chunked cross-entropy kernels compute lse in blocks and never materialise full probabilities.
- Label smoothing changes the gradient to $p - \tilde{y}$ with $\tilde{y} = (1-\epsilon) y + \epsilon / K$, which caps how far logits are pushed and helps calibration on noisy labels, but hurts when you later use the scores as calibrated probabilities (CTR).
- Always upcast the reduction to fp32 even if the matmul ran in bf16.

</details>

**Follow-ups:**

- Derive the same gradient for binary cross-entropy with a sigmoid. What is `BCEWithLogitsLoss` doing that `BCELoss(sigmoid(x))` is not?
- How does in-batch sampled softmax change the gradient, and what correction does logQ apply? See [./06_bi_encoders_and_contrastive_learning.md](./06_bi_encoders_and_contrastive_learning.md).
- What is z-loss and why do large models add it?

**Red flags:**

- Cannot produce $p - y$ or gets the sign wrong.
- Subtracts the mean instead of the max, or thinks the shift changes the result.
- Computes softmax then log in half precision and calls it done.

### Depth

#### Q03.7 — Attention from scratch
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** "Implement multi-head scaled dot-product attention with a padding mask in PyTorch. Explain the $\sqrt{d_k}$ factor and the time and memory complexity, and say how this changes for target attention over a user's behaviour sequence in a ranker."

**Listen for:**

- Correct shapes, head split and merge, masking with large negative before softmax
- Variance argument for $\sqrt{d_k}$
- $O(n^2 d)$ time, $O(n^2)$ memory per head; FlashAttention changes memory and IO, not FLOPs
- Target attention: candidate as query, $O(n)$ per candidate, cost scales with candidates; caching
- Masking edge cases: fully masked rows

<details markdown="1">
<summary>Model answer</summary>

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        # x: [B, n, d]; key_padding_mask: [B, n], True where padded
        B, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, n, self.h, self.dk).transpose(1, 2) for t in (q, k, v))  # [B, h, n, dk]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)                       # [B, h, n, n]
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1).nan_to_num(0.0).to(v.dtype)    # fully masked rows -> 0
        ctx = (attn @ v).transpose(1, 2).reshape(B, n, d)
        return self.out(ctx)

if __name__ == "__main__":
    m = MultiHeadAttention(64, 4)
    x = torch.randn(2, 5, 64)
    mask = torch.tensor([[False] * 5, [False, False, False, True, True]])
    print(m(x, mask).shape)  # torch.Size([2, 5, 64])
```

**$\sqrt{d_k}$.** With $q_i, k_i$ independent, mean 0, variance 1, $\mathrm{Var}(q^\top k) = d_k$. For $d_k=64$ the logits have std 8; softmax saturates to near one-hot, and its Jacobian $\mathrm{diag}(p) - pp^\top$ approaches zero, so gradients vanish. Scaling restores unit variance at init. (Learned scales or QK-normalisation are alternatives used in some large models to control logit growth during training.)

**Complexity.** Projections $O(nd^2)$; scores and weighted sum $O(n^2 d)$ time; score matrix $O(hn^2)$ memory. FlashAttention tiles the computation with an online softmax, never materialising the $n\times n$ matrix: memory $O(n)$ beyond inputs, same FLOPs, much less HBM traffic, hence faster. In production use `F.scaled_dot_product_attention`, which dispatches to fused kernels.

**Target attention in rankers.** The query is the candidate item embedding, keys and values are the user's $n$ past behaviours: $O(nd)$ per candidate, so cost is (candidates) $\times n\times d$ per request. With 1,000 candidates and $n = 1{,}000$ that is $10^6 d$ multiply-adds per request, the dominant serving cost. Mitigations: precompute and cache the projected keys and values for the user once per request; restrict to the last few hundred behaviours or retrieve relevant behaviours by category (search-based interest modelling); compress long histories offline into user embeddings. Self-attention over the user sequence is candidate-independent, so it can be computed once per request or even offline.

**Fully masked rows** (e.g., new users with empty history) produce NaN from softmax over all $-\infty$; handle with `nan_to_num`, a learned "empty" token, or a default embedding.

</details>

**Follow-ups:**

- Why compute the softmax in fp32? (Exponent range and accumulation precision for long rows.)
- How would you add causal masking? (Upper-triangular mask with $-\infty$ before softmax.)
- What does multi-query or grouped-query attention save? (KV cache memory and bandwidth in decoding; less relevant for rankers.)

**Red flags:**

- Masks after softmax
- Claims FlashAttention reduces FLOPs to linear

#### Q03.8 — Embedding tables at scale
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** "We have 5 billion user IDs, 1 billion item IDs and hundreds of categorical features. Design the embedding layer: sizing, hashing, gradients and optimizer, and the failure modes you'd monitor."

**Listen for:**

- Memory arithmetic and the decision not to give every ID its own row
- Hashing collisions, multi-hash or compositional embeddings, admission/eviction by frequency
- Sparse gradients; sharding (row/table-wise) and all-to-all; row-wise Adagrad
- Mixed dimensions by frequency; ID vs content features for cold start
- Monitoring: hit rates, collision rates, norm distributions, per-frequency metrics

<details markdown="1">
<summary>Model answer</summary>

**Sizing.** 6B IDs at $d=64$ fp32 is $6\times10^9\times256$ B $\approx 1.5$ TB before other features and optimiser state. Most of those IDs are rare: a few percent of users generate most impressions. Rows for IDs with a handful of events are noise sinks that also cause overfitting.

**Design:**

- **Admission and eviction.** Allocate a dedicated row only after an ID has been seen $k$ times (count-min sketch), evict rows unused for $T$ days. Unadmitted IDs fall back to a shared hashed table or to content-derived embeddings.
- **Hashing for the long tail.** Hash into $m$ buckets; with $N$ distinct tail IDs, the probability a given ID shares a bucket is about $1 - e^{-N/m}$. Use two hash functions and sum embeddings, or quotient-remainder compositional embeddings, which make full collisions rare at small memory cost.
- **Mixed dimensions.** Head IDs at 128-d, torso 64, tail 16, projected to a common width.
- **Users vs items.** For users, ID embeddings are often less valuable than sequence-derived representations (recent behaviours); consider replacing the user ID table with a sequence encoder and a small ID embedding for heavy users.
- **Gradients and sharding.** Gradients are sparse; shard large tables row-wise across devices, small tables table-wise, exchange lookups with all-to-all; dense layers data-parallel. Deduplicate IDs within a batch before lookup to cut communication.
- **Optimiser.** Row-wise Adagrad for tables with tuned initial accumulator; AdamW for dense.
- **Precision.** fp16 or int8 storage for cold rows, with fp32 accumulators only where needed; stochastic rounding.

**Monitoring:** admission rate and table fill per feature; collision rate estimates; per-feature embedding norm percentiles over time (exploding norms flag bad updates); fraction of lookups hitting the fallback; log-loss stratified by ID frequency bucket and by ID age; cache hit rate for tiered storage; and for serving, embedding freshness lag between training and inference.

</details>

**Follow-ups:**

- How do you test whether a feature's ID table is worth its memory? (Ablation with hashed reduced table; marginal NE per GB.)
- What happens to a user's embedding when they are evicted and return? (Cold restart; fall back to sequence and content features; consider warm-start from neighbours.)

**Red flags:**

- Plans a 1:1 row per ID without frequency considerations
- Uses dense gradients for embedding tables

#### Q03.9 — Mixed precision failure modes
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** "We moved our ranker from fp32 to bf16 training. Throughput doubled, overall log-loss is the same, but metrics on long-tail items regressed and embedding updates look 'stuck'. Explain, and contrast with what would have gone wrong in fp16."

**Listen for:**

- bf16's 8-bit significand: small updates to larger weights round away
- Tail rows get few, small updates, so they are hit hardest
- Fixes: fp32 master weights or optimiser-held copies, stochastic rounding, Kahan summation
- fp16: range problems (gradient underflow, activation overflow), loss scaling
- Keep reductions, softmax, norms in fp32

<details markdown="1">
<summary>Model answer</summary>

bf16 has 8 exponent bits (fp32's range) but only 7 stored mantissa bits. The spacing of representable numbers near a value $w$ is about $w\cdot2^{-7}$. If the update $\Delta w$ is smaller than half that spacing, $w + \Delta w$ rounds back to $w$. With a learning rate of $10^{-3}$ and embedding values around 0.05, many updates are below $0.05 \times 2^{-8} \approx 2\times10^{-4}$, so they vanish. Head IDs receive many large updates per step (aggregated gradients) and still move; tail IDs receive occasional small updates that are rounded away systematically, so they appear stuck. Global log-loss is dominated by head traffic, which hides the regression.

Fixes:

- Keep fp32 master copies of weights (standard for dense layers); for huge tables where fp32 copies are too expensive, use **stochastic rounding** when writing bf16, so updates survive in expectation: round up with probability proportional to the remainder.
- Alternatively keep a small fp32 or bf16 "error-feedback" buffer (Kahan-style compensation) per row.
- Increase the embedding learning rate only as a last resort; it changes the dynamics for head rows too.
- Evaluate by ID frequency bucket whenever precision changes.

In fp16 the failure would differ: the range is the issue, not precision. Max 65504 means activations or logits can overflow to inf (attention logits, large dot products, exponentials), and small gradients underflow below about $6\times10^{-8}$ to zero. Dynamic loss scaling (multiply the loss by $S$, unscale gradients before the step, reduce $S$ on overflow and skip the step) handles gradients; the forward pass still needs fp32 for softmax, normalisation statistics and losses. fp16 has 10 mantissa bits, so the update-rounding problem is less severe than bf16's, though still present for fp16 storage.

Rules regardless of format: accumulate matmuls in fp32; keep optimiser state in fp32; compute losses, softmax, log-sum-exp and normalisation statistics in fp32; and monitor counts of skipped steps and inf/NaN per tensor.

</details>

**Follow-ups:**

- Where does fp8 training add risk? (Per-tensor scaling and amax history; outlier activations; mostly used for matmuls with careful scaling.)
- How would you prove the rounding hypothesis quickly? (Log the fraction of updates that leave the weight unchanged per table and frequency bucket.)

**Red flags:**

- Thinks bf16 has the same problems as fp16 (range)
- Uses loss scaling as the fix for bf16 precision

#### Q03.10 — Mixture of experts: sparse and multi-task
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** "Explain how a sparse MoE layer works and why it needs load balancing. Then contrast it with MMoE as used in multi-task recommendation. When would you use each?"

**Listen for:**

- Top-$k$ routing; parameters scale with experts, compute with $k$
- Router collapse; auxiliary balancing loss; capacity factor; token dropping
- MMoE: soft per-task gating over shared experts; addresses task conflict, not compute
- Expert collapse in MMoE too (gates degenerate); PLE as a fix
- Serving implications: memory, all-to-all communication, batching variability

<details markdown="1">
<summary>Model answer</summary>

**Sparse MoE.** Replace a dense feed-forward block with $E$ experts and a router $g(x) = \mathrm{softmax}(W_g x)$. Each input goes to its top-$k$ experts ($k$ = 1 or 2); output $= \sum_{i\in\text{top-}k} g_i(x)E_i(x)$ (renormalised). Parameters grow by $E\times$, compute per input by only $k\times$. This is how very large language models raise capacity at fixed FLOPs.

Load balancing is essential because routing is self-reinforcing: an expert that gets more inputs gets more gradient, improves, and attracts more inputs. The router collapses to a few experts, wasting the rest. Fixes: an auxiliary loss such as $\alpha E\sum_i f_iP_i$ (fraction routed times mean router probability, minimised at uniform), noise in router logits, capacity limits per expert (overflow tokens dropped or passed via residual), router z-loss for numerical stability, and expert-choice routing (experts pick top inputs, guaranteeing balance).

**MMoE.** For $T$ tasks (CTR, CVR, dwell, like), shared experts $E_1..E_n$ are all computed; each task $t$ has its own gate $g_t(x)$, a softmax over experts, and a task tower on $\sum_i g_{t,i}(x)E_i(x)$. The goal is to let tasks share where they agree and specialise where they conflict, reducing negative transfer compared with a fully shared bottom. It is dense: compute grows with $n$. Gates can still collapse (one expert dominating for all tasks, making it equivalent to shared-bottom); PLE adds task-specific experts alongside shared ones and progressive extraction layers, which tends to reduce this.

**When to use:**

- Sparse MoE: you need much more capacity at fixed serving FLOPs, have abundant data, and can afford memory and the engineering for routing (expert parallelism, all-to-all). In ranking it is attractive for heterogeneous traffic (many surfaces, languages, verticals) where experts can specialise.
- MMoE or PLE: multi-objective ranking with partially conflicting tasks; modest numbers of experts; standard for CTR/CVR/engagement multi-task models.

Serving caveats for sparse MoE: memory holds all experts; latency variance from uneven routing; batch-dependent routing can make outputs depend on batch composition if capacity drops occur, which is undesirable for ranking consistency.

</details>

**Follow-ups:**

- How would you detect expert collapse in MMoE? (Gate entropy per task, expert utilisation, correlation of expert outputs.)
- Why might token dropping be unacceptable in ranking? (Dropped candidates get degraded scores non-deterministically.)

**Red flags:**

- Thinks MMoE saves compute
- No awareness of load balancing

#### Q03.11 — Finding the source of NaNs
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** "Training produces NaN loss after about 40,000 steps, reproducibly from the same checkpoint. Walk me through exactly how you'd find the cause, and list the usual culprits in ranking and retrieval models."

**Listen for:**

- Reproducibility from checkpoint is a gift: bisect steps, replay batch
- Tools: anomaly detection, forward and backward hooks checking finiteness per module, gradient norms
- Separates data-originated NaNs from numerics
- Culprits: log of zero, normalising zero vectors, exp overflow, sqrt of negative variance, division by zero counts, fully masked attention, bad features
- Fix and guard: assert-finite on inputs, safe ops, skip and log bad batches

<details markdown="1">
<summary>Model answer</summary>

Procedure:

1. **Load the checkpoint just before failure and replay deterministically.** Find the first step where loss or any gradient is non-finite. Save that batch.
2. **Check inputs first.** Assert all input features are finite and in expected ranges. A NaN or inf in a raw feature (division by zero in a feature pipeline, a corrupt log line) is the most common cause in production. If the batch contains it, the fix is upstream, plus input validation.
3. **Find the first non-finite op.** Register forward hooks on every module asserting finiteness of outputs; run the batch; the first module to fail is the culprit. For the backward pass, `torch.autograd.detect_anomaly()` reports the forward op whose backward produced NaN. Check parameters too: an earlier step may have written an inf into a weight without producing NaN loss until now.
4. **Inspect the culprit's inputs**: magnitudes, zeros, masks.

Usual culprits:

- `log(sigmoid(x))` or `log(softmax(x))` computed separately: underflow to $\log 0$.
- L2 normalisation of a zero vector (empty bag of embeddings, new user): $x/\lVert x\rVert$ with norm 0. Use `F.normalize` with eps.
- Attention with all keys masked: softmax over all $-\infty$ gives NaN.
- fp16 overflow in `exp`, in large dot products, or in variance computations; `sqrt` of a slightly negative variance from $\mathbb{E}[x^2] - \mathbb{E}[x]^2$.
- Ratio features computed in-graph: clicks over impressions with zero impressions.
- Optimiser: Adam with tiny $\sqrt{\hat v}$ producing a huge step that pushes a weight to inf; then the next forward overflows.
- Custom losses with `1/x` terms or `pow` with fractional exponents of negatives.

Fix the root cause, then add guards: input validation in the data loader, safe ops (eps in norms and divisions, clamps before exp), finite-check on the loss with skip-and-log, gradient clipping, and an alert counting skipped steps. A silent skip without alerting just hides a pipeline bug.

</details>

**Follow-ups:**

- The NaN does not reproduce from the checkpoint. What then? (Non-determinism: async data order, atomics in kernels; log batch IDs and per-step stats; enable deterministic mode on a replica.)
- Why can a NaN appear only in distributed training? (All-reduce of an inf from one worker; one shard's bad data.)

**Red flags:**

- Lowers the learning rate without locating the op
- Adds `nan_to_num` on the loss and moves on

#### Q03.12 — Overparameterisation and generalisation in recommenders
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** "Explain double descent. Then reconcile it with the experience that making our ranking model's MLP four times wider did nothing, and doubling embedding dimension made it worse."

**Listen for:**

- Interpolation threshold; implicit regularisation; double descent in model size, epochs, data
- Recsys bottlenecks differ: data noise, non-stationarity, memorisation via IDs, interaction structure
- Larger embeddings increase memorisation and collapse risk; effective rank may not grow
- Capacity must go where signal is: feature interactions and sequences, with data scaled accordingly
- Evaluation on future data and cohorts

<details markdown="1">
<summary>Model answer</summary>

Double descent: as model capacity grows, test error first follows the classical U-shape, peaks around the interpolation threshold (where the model can just fit the training data, and the fitted solution is highly sensitive to noise), then decreases again in the overparameterised regime, where gradient descent selects among many interpolating solutions one with small norm or simple structure. It appears as a function of parameters, of training epochs, and even non-monotonically in data size at a fixed model. Label noise amplifies the peak.

Why wider and bigger did not help our ranker:

- **The MLP is not the bottleneck.** In many CTR models, the information is in features and their interactions; a plain MLP is an inefficient learner of multiplicative interactions (which is why explicit cross layers and attention exist). Widening it adds capacity in a form that does not match the signal.
- **Embedding dimension increases memorisation.** Larger ID embeddings increase the ability to memorise user-item co-occurrences, worsening one-epoch overfitting and staleness under non-stationarity. Also, embeddings often exhibit dimensional collapse: doubling $d$ may not raise effective rank at all, just adding noise dimensions; Guo et al. (2023) argue that interactions with low-information fields constrain embedding rank, so scaling $d$ alone fails.
- **Data is not i.i.d. or stationary.** The test distribution is tomorrow's traffic, shaped by the deployed model. Gains from capacity show up only if training data volume and freshness scale too.
- **Label noise** in clicks is high; we may be near an effective interpolation regime for the noisy subset of IDs.

What I would do: measure effective rank of embeddings before and after; plot quality vs data size and model size on small runs (mini scaling curves); move capacity into interaction modules (DCN-v2, attention over sequences) and into multi-embedding designs; evaluate on future windows and by user and item frequency cohort.

</details>

**Follow-ups:**

- What does the effective rank metric look like when collapse occurs? (Small relative to $d$; spectrum drops sharply after a few components.)
- Is there evidence ranking models scale with compute? (Yes, in recent industrial reports where capacity is in dense interaction or sequence modules and data grows with model.)

**Red flags:**

- "Bigger is always better" or "bigger always overfits" without nuance
- Validates on random splits

#### Q03.13 — Why warmup, and why AdamW instead of Adam with L2
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** A new ranking model diverges in the first 500 steps unless you add learning-rate warmup. Explain mechanistically why warmup helps with Adam. Then explain the difference between Adam with L2 regularisation and AdamW, and which you would use for embedding tables versus dense layers.

**Listen for:**

- Early second-moment estimates are noisy and small, so the effective step $\eta / \sqrt{\hat v}$ is unreliable; warmup protects the period before $v$ settles.
- Early gradients are large and correlated; post-LN and deep nets amplify the first few updates.
- In Adam, an L2 term is rescaled by $1/\sqrt{\hat v}$, so frequently updated weights are decayed less; AdamW decouples decay from the adaptive scaling.
- No weight decay (or a very different setting) on embeddings, biases and norm gains.

<details markdown="1">
<summary>Model answer</summary>

**Why warmup.** Adam's update is

$$
\theta_{t+1} = \theta_t - \eta \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

Three things go wrong at step one without warmup:

1. **Variance of the adaptive ratio.** After bias correction, $\hat v_t$ is estimated from very few samples. Liu et al. (2020, RAdam) showed the variance of $1/\sqrt{\hat v_t}$ is huge early on, so some coordinates get steps far larger than intended. Warmup is a cheap way to keep the step small until $v$ is a decent estimate.
2. **Sign-like updates.** When $\hat m \approx g$ and $\hat v \approx g^2$, the update is roughly $\eta \cdot \text{sign}(g)$, a full-size step on every coordinate regardless of how small its gradient is. At random init, where loss curvature is highest, that is too much.
3. **Architecture amplification.** In post-LayerNorm transformers and deep residual stacks, early updates to later layers change the output scale a lot (Xiong et al., 2020). Pre-LN reduces but does not eliminate the need.

A practical reading: warmup length should cover the time for $v$ to stabilise, roughly $1/(1-\beta_2)$ steps, so about 1,000 steps for $\beta_2 = 0.999$. A short linear warmup plus cosine or inverse-sqrt decay is the standard recipe.

**Adam + L2 versus AdamW.** With L2, you add $\lambda \theta$ to the gradient, which then flows through the adaptive denominator:

$$
\Delta \theta = -\eta \frac{\hat m_t + \lambda \theta}{\sqrt{\hat v_t} + \epsilon}
$$

Parameters with large historical gradients (large $\hat v$) are decayed less, and parameters with small gradients are decayed more. That is the opposite of what regularisation should do and makes $\lambda$ entangled with the learning rate. AdamW (Loshchilov and Hutter, 2019) applies decay directly:

$$
\theta_{t+1} = \theta_t - \eta \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda \theta_t \right)
$$

Now every weight shrinks at rate $\eta \lambda$ per step, independent of gradient history.

**Embeddings versus dense.** For sparse embeddings, AdamW decay applied to every row every step is wrong twice over: it is expensive (touches the whole table) and it shrinks rare-ID rows that receive no gradient, slowly erasing them. Production recsys stacks use sparse optimisers (Adagrad / row-wise Adagrad, lazy Adam) and either no decay or decay applied only on the rows touched in the batch, often frequency-aware. For dense layers use AdamW with decay on matrices, and exclude biases and LayerNorm/RMSNorm gains.

**Debugging habit.** If warmup "fixes" divergence, still check the gradient norm curve. A model that needs 10,000 steps of warmup usually has an init or normalisation bug, not an optimiser problem.

</details>

**Follow-ups:**

- What does raising $\epsilon$ in Adam from $10^{-8}$ to $10^{-6}$ do, and when have you seen it matter?
- Why does the optimal weight decay depend on training length under AdamW?
- Why is row-wise Adagrad so popular for embedding tables?

**Red flags:**

- "Warmup is just a heuristic" with no mechanism.
- Believes L2 and weight decay are identical under Adam.
- Applies dense weight decay to a billion-row embedding table.

#### Q03.14 — Gradient accumulation does not match the large batch
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** To save memory, an engineer replaces batch size 4,096 with micro-batch 512 and 8 accumulation steps. They expected identical training. Instead offline NDCG drops 0.4% and the loss curve is visibly different. List the reasons accumulation is not equivalent, and how you would prove which one it is.

**Listen for:**

- Loss normalisation: averaging per micro-batch then summing, versus averaging over the full batch, especially with variable-length sequences or masked tokens.
- BatchNorm statistics are computed over 512 not 4,096.
- In-batch negatives: a contrastive loss sees 511 negatives instead of 4,095.
- Learning-rate schedule and step counting tied to micro-steps; gradient clipping applied per micro-step; dropout and RNG differences are noise, not bias.

<details markdown="1">
<summary>Model answer</summary>

Accumulation is exactly equivalent only if the loss is a sum of per-example terms that do not interact, normalised by the global count, and every per-step operation runs once per optimiser step. Each item below breaks one of those conditions.

**1. Loss normalisation.** The common bug:

```python
for micro in micro_batches:
    loss = loss_fn(model(micro.x), micro.y)   # mean over micro-batch
    (loss / accum_steps).backward()
```

This is correct only if every micro-batch contributes the same number of loss terms. With token-level losses on padded sequences, or masked labels, the mean over a micro-batch with 100 valid tokens and one with 10,000 valid tokens are weighted equally. The fix is to sum losses and divide by the total valid count across the whole accumulated batch. This exact bug was found and fixed in widely used fine-tuning libraries in 2024, so it is not hypothetical.

**2. Batch-coupled layers.** BatchNorm computes statistics per forward pass, so the micro-batch sees noisier statistics and the running averages differ. Swap to LayerNorm, or use synchronised/ghost BN deliberately.

**3. In-batch negatives.** For a two-tower or any contrastive loss, the batch is part of the loss definition. 512 negatives instead of 4,095 is a weaker, differently biased objective; this alone can explain a ranking metric drop. Fix with a cross-micro-batch negative cache or gradient caching (Gao et al., 2021, GradCache), which recovers the exact large-batch contrastive gradient.

**4. Per-step operations at the wrong granularity.** Check that `optimizer.step()`, `scheduler.step()`, gradient clipping and EMA updates happen once per accumulated step, not per micro-step. Clipping each micro-gradient separately is not the same as clipping the sum. A scheduler stepped 8x too often finishes its decay one-eighth of the way through training.

**5. Things that are only noise.** Dropout masks and data order change the trajectory but not the expectation. These explain run-to-run variance, not a consistent 0.4% drop.

**How to prove it.**

1. Determinism test: one batch, dropout off, fp32. Compute gradients with full batch and with accumulation, compare with `torch.allclose`. If they differ, it is (1), (2) or (3) and you can bisect by layer.
2. Log the number of valid tokens/examples per micro-batch; if variance is high, suspect normalisation.
3. Log LR and clip events per optimiser step; compare with the baseline curve.
4. Measure seed variance of NDCG on the baseline. If 0.4% is within two standard deviations of seed noise, there may be nothing to fix.

The thing nobody tells you: in recommender training, the in-batch-negative issue is the most common real culprit, and it is invisible to a gradient-equality test on a pointwise loss.

</details>

**Follow-ups:**

- How does GradCache make large-batch contrastive training fit in memory exactly?
- With FSDP, where does the gradient reduce-scatter happen during accumulation, and how do you avoid syncing on every micro-step?
- Would you scale the learning rate when the effective batch changes?

**Red flags:**

- Asserts accumulation is always mathematically identical.
- Does not think of in-batch negatives in a retrieval context.
- Proposes tuning hyperparameters before running a gradient equality check.

### Staff

#### Q03.15 — Representation collapse in a two-tower model
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** "Our user tower embeddings, 256-dimensional, have effective rank around 12. Retrieval recall plateaued months ago. How did this happen and what would you change?"

**Listen for:**

- Defines effective rank and how to measure (singular value entropy on a sample)
- Mechanisms: weak negatives, popularity shortcut, temperature too high, over-regularisation, input features dominated by a few signals, projection head structure
- Distinguishes dimensional collapse from legitimate low-dimensional structure
- Remedies: harder and more varied negatives, uniformity or decorrelation losses, multi-interest user embeddings, feature diversity
- Validates by tying rank to recall slices, not treating rank as the goal

<details markdown="1">
<summary>Model answer</summary>

**Measure properly.** Sample 100k user embeddings, centre them, compute singular values $\sigma_i$, normalise $\bar\sigma_i = \sigma_i/\sum\sigma_j$, effective rank $= \exp(-\sum\bar\sigma_i\log\bar\sigma_i)$. Rank 12 of 256 means most variance is in about a dozen directions. Compare with item embeddings and with a model from a year ago.

**Likely mechanisms:**

1. **Easy negatives.** In-batch negatives drawn by popularity are mostly easy to separate along a few coarse directions (language, broad category, activity level). Once those are separated, gradients vanish; nothing pushes the model to use more dimensions.
2. **Shortcut features.** If a few user features (country, device, activity level) explain much of the positives, the tower maps users along those axes. Sequence features may be underused because they need more training to exploit.
3. **Temperature too high** spreads gradient uniformly and favours coarse separation; too low and false negatives create pressure, but rarely collapse.
4. **Single-vector bottleneck.** Users have multiple interests; a single vector averages them to a centroid, which lies in a low-dimensional region close to popular content.
5. **Regularisation or normalisation choices** that shrink variance, such as strong L2, or a final layer with a low-rank bottleneck.

**Changes:**

- Harder negatives: mixed negatives (in-batch plus uniform plus mined hard negatives from the current index, filtered for false negatives), with logQ correction.
- A uniformity or decorrelation regulariser on the batch: e.g., VICReg-style variance and covariance terms, or a uniformity loss $\log\mathbb{E}[e^{-t\lVert u - u'\rVert^2}]$.
- Multi-interest user representations (several vectors per user, max-sim at retrieval) to remove the averaging bottleneck.
- Feature dropout on dominant shortcut features to force use of sequence features.
- Re-tune temperature after negatives change.

**Validation:** effective rank is a diagnostic, not a target. Track recall@k for users with diverse histories and for niche interests; collapse fixes should show their gains there. Beware that adding a decorrelation term can raise rank by spreading noise; confirm with retrieval metrics.

</details>

**Follow-ups:**

- How can stop-gradient methods like BYOL avoid collapse without negatives? (Predictor plus momentum target creates dynamics that avoid trivial solutions; still subject to dimensional collapse.)
- Could low effective rank be fine? (If the task is genuinely low-dimensional; check whether recall improves when rank is raised.)

**Red flags:**

- Just increases the embedding dimension
- Has no measurement plan

#### Q03.16 — Distilling a large ranker for serving
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** "We trained a ranker that is 10x bigger than we can serve and it wins +1.2% NE offline. Design the distillation into a servable model. What do you distil, on what data, and how do you know it worked?"

**Listen for:**

- Teacher signal choice: logits, calibrated probabilities, listwise orderings, intermediate representations
- Data: training logs plus unlabelled or broader candidate sets (including unshown candidates) for coverage
- Loss mix with ground truth; temperature; multi-task heads
- Teacher freshness and serving co-dependency; cost of running teacher in training
- Evaluation: NE gain retained, calibration, slices, online A/B

<details markdown="1">
<summary>Model answer</summary>

**What to distil.** For a pointwise CTR ranker, distil the teacher's logits with a pointwise loss (BCE with soft targets, or MSE on logits) alongside the hard label. For ranking quality, add a listwise term: within each request, KL between teacher and student softmax distributions over candidates at a temperature. Intermediate representation matching (e.g., the user-sequence embedding) helps when the student has the same structure but fewer layers. For multi-task teachers, distil each head.

**Data.** Logged impressions are biased toward what the production model showed. Distilling on the teacher's scores for **unshown candidates** (from the retrieval stage) gives the student signal across the candidate distribution it will actually rank at serving time; this is one of the biggest wins of distillation because the teacher acts as a label generator for counterfactual items. Use fresh data: in streaming setups, the teacher scores data in near real time, or teacher and student train jointly (co-training), with the teacher a few hours ahead.

**Loss.** $\mathcal{L} = \mathrm{BCE}(y, p_S) + \lambda_1\mathrm{BCE}(p_T, p_S) + \lambda_2\,\mathrm{KL}_{\text{list}}$, with $\lambda$ tuned on validation NE. Keep the hard label term: teachers carry their own biases, and calibration must be anchored to observed outcomes.

**Costs and system design.** Teacher inference on all training data can cost more than training the student. Options: score a sample, cache teacher logits in the training data pipeline, or co-train (shared bottom, teacher-only extra layers) so the teacher is cheap. Make teacher failure non-catastrophic: if teacher labels are stale or missing, fall back to hard labels.

**Did it work?**

- Fraction of NE gain retained: student-with-distillation vs student-alone, relative to teacher. Retaining 50-70% of the gap is typical.
- Calibration of the student (soft targets can shift calibration).
- Slices: tail items, new users, unshown candidates via OPE or an exploration slice.
- Online A/B against the current production model; the decisive measure.

</details>

**Follow-ups:**

- The student matches teacher NE on logged impressions but the A/B is flat. Why? (Distribution mismatch: serving ranks candidates the logs rarely include; distil on candidate sets.)
- Privileged features: how do you use post-click dwell available only in training? (Teacher sees it, student does not; distil.)

**Red flags:**

- Only distils on logged impressions with no thought about candidate distribution
- Drops ground-truth labels entirely

#### Q03.17 — A model that silently stops learning
`Level: Staff` · `Type: Debugging` · `Time: ~12 min`

**Ask:** "A continually trained ranker's offline NE has been flat for six weeks while the data grows. No errors, no NaNs. Engineers think it has 'converged'. What else could it be, and what would you look at?"

**Listen for:**

- Considers dead units, saturated gates, optimiser state saturation (Adagrad accumulators), learning rate schedule ended
- Embedding staleness, admission stopped, tables full with no eviction
- Feature pipeline regressions masked by the model: features constant or default
- Evaluation pipeline bugs: frozen eval set, metric computed on wrong window
- Instrumentation-based diagnosis

<details markdown="1">
<summary>Model answer</summary>

"Converged" is a hypothesis to test, not a conclusion, especially under non-stationary data where a healthy continually-trained model should track drift and show NE fluctuating with traffic.

Candidates:

1. **Optimiser state saturation.** Adagrad accumulators grow without bound; after months, effective learning rates for frequent rows and for any dense parameters on Adagrad are near zero. The model is frozen in practice. Check the distribution of $\eta/\sqrt{G}$ per table and the update-to-weight ratio over time.
2. **Learning-rate schedule.** A decay schedule designed for a fixed-length run reached its floor.
3. **Dead or saturated units.** Fraction of ReLUs never active over a day of data; sigmoid gates (in MMoE or attention gating) saturated at 0 or 1; experts never selected. These remove capacity silently.
4. **Embedding table full.** Admission stopped because the table reached capacity and eviction is broken; new IDs map to a fallback bucket, so new items and users no longer get learned embeddings.
5. **Feature degradation.** An upstream feature became constant or defaulted (pipeline change, schema rename); the model adapts by ignoring it, and NE stays flat rather than dropping sharply. Monitor feature coverage and distribution per day.
6. **Evaluation bug.** The evaluation window or dataset is not advancing; the metric is computed against a frozen dataset; or the model being evaluated is not the one being trained.

Instrumentation to add: per-day update-to-weight ratios per layer and table; dead-unit and gate-saturation rates; expert utilisation; table fill, admission and eviction rates; feature coverage dashboards; an evaluation canary (a deliberately perturbed model that must show worse NE) to verify the eval pipeline detects changes.

</details>

**Follow-ups:**

- How do you "unfreeze" an Adagrad-trained model without retraining from scratch? (Reset or cap accumulators; warm restart with a short warmup; validate carefully.)
- How do you distinguish genuine convergence? (Capacity probes: a larger model trained on the same recent window improves; ablations still change NE.)

**Red flags:**

- Accepts convergence without checks
- Only looks at the loss curve

#### Q03.18 — Do scaling laws apply to our ranker?
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** "Leadership read about LLM scaling laws and asks whether we should 10x our ranking model's compute. How would you answer with evidence, within a month?"

**Listen for:**

- Explains the LLM power-law form and compute-optimal trade-off
- Notes recsys differences: embedding vs dense parameters, data reuse limits, non-stationarity, serving latency
- Proposes small-scale scaling experiments along separate axes (dense compute, sequence length, data, embedding size) with fitted curves
- Includes serving cost and latency in the decision; distillation as a bridge
- States uncertainty and decision thresholds

<details markdown="1">
<summary>Model answer</summary>

LLM scaling laws describe loss as a power law in parameters, data and compute with an irreducible floor; compute-optimal training balances parameters and tokens. They were measured for dense transformers trained on mostly non-repeated, stationary text, evaluated on held-out text from the same distribution.

Rankers differ: (1) most parameters are embeddings, which do not add compute and saturate; (2) data is non-stationary, and repeated epochs overfit (one-epoch phenomenon), so "more data" means more history or more surfaces; (3) the metric is NE on future traffic with label noise, so the irreducible floor may be high; (4) serving latency budgets cap inference FLOPs per candidate, unlike offline LLM evaluation.

A one-month evidence plan:

1. **Define axes**: dense FLOPs per example (interaction layers width and depth), sequence length of user history, training data volume (days of logs), embedding size.
2. **Small-to-medium runs**: for each axis, 4-6 points across 1-2 orders of magnitude, holding others fixed, each evaluated on the same future window. Fit $L = E + A x^{-\alpha}$ per axis.
3. **Joint**: a few runs scaling compute along the best axis with data to test compute-optimal allocation.
4. **Serving map**: for each point, compute serving FLOPs and latency; identify what is servable directly and what would need distillation or caching (e.g., heavy user-sequence modules computed once per request).
5. **Translate to money**: map NE improvement to online revenue using historical NE-to-online elasticity from past launches.

Answer format: "Extrapolating the fitted curve, 10x dense compute yields X% NE with an interval; historical elasticity gives Y% revenue; serving cost is Z; recommend ..." If the curve is flat beyond 2x, say so: the right investment may be data (longer histories, more surfaces) or features, not compute. If it is steep, propose a staged plan: 3x first, with distillation into the serving model and a teacher that scales further offline.

</details>

**Follow-ups:**

- The curve fits well up to 3x and you extrapolate to 30x. How confident are you? (Low; power laws break; plan checkpoints.)
- Which axis would you expect to scale best? (Recent evidence points to sequence modelling and dense interaction over embeddings; test it.)

**Red flags:**

- Yes or no based on LLM papers alone
- Ignores serving constraints

#### Q03.19 — Loss spikes in a large sequential recommender
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Your team is scaling a transformer-based generative recommender (user history as a token sequence, next-item prediction) from 100M to 2B dense parameters. At the larger size, training shows loss spikes every few thousand steps; most recover, but one in five runs diverges for good. Restarting from a checkpoint with a different data order sometimes avoids the spike. Diagnose and fix, and say what you would instrument before burning more GPU weeks.

**Listen for:**

- Distinguishes data-triggered spikes (bad or extreme batches) from optimiser/numerics instability (attention logit growth, Adam second-moment staleness).
- Knows the modern stabilisers: QK-norm, z-loss / logit soft-capping, lower $\beta_2$, smaller $\epsilon$ issues, gradient clipping, warmup, lower LR at scale.
- Instruments per-layer gradient norms, max attention logits, output logit norms, Adam update ratio.
- Has a policy for skipping or rolling back, not just a fix.

<details markdown="1">
<summary>Model answer</summary>

**Frame first.** "Spike then recover" plus "different data order avoids it" says the trigger is partly data, but the fact that it only appears at 2B says the model has lost its margin of stability. Both need fixing; removing the triggers without restoring margin just moves the spike.

**Likely mechanisms, most to least common at this scale.**

1. **Attention logit growth.** As $W_Q, W_K$ grow, pre-softmax logits $q^\top k / \sqrt{d}$ grow, attention collapses to one-hot, entropy drops to near zero and gradients become extremely spiky. Dehghani et al. (2023, ViT-22B) and Wortsman et al. (2023, small-scale proxies) showed this is a dominant instability at scale. Fix: QK-norm (LayerNorm or RMSNorm on queries and keys before the dot product).
2. **Output logit divergence.** Over a large item vocabulary, logits drift upward and the softmax normaliser explodes. Fix: z-loss $\alpha (\log Z)^2$ with $\alpha \approx 10^{-4}$, as in PaLM, or tanh soft-capping of logits.
3. **Adam's stale second moment.** A parameter that has seen tiny gradients for a long time has tiny $v$; when a rare large gradient arrives, $m / \sqrt{v}$ is huge. Embedding rows of rarely seen items and rarely used experts are classic victims. Lower $\beta_2$ (0.95 rather than 0.999) lets $v$ track faster. Also check $\epsilon$: if it is larger than typical $\sqrt{v}$ it silently changes the effective LR.
4. **Data triggers.** Bot users with 50,000-event histories, duplicated sessions, a corrupted shard with a constant item ID. These produce out-of-distribution batches whose gradient hits the fragile model.
5. **Numerics.** bf16 accumulation in reductions, a softmax not upcast; see the mixed-precision and NaN-hunting questions earlier in this chapter.

**Instrumentation before more GPU weeks.**

- Per-layer gradient norm and update-to-weight ratio $\|\Delta W\| / \|W\|$ (healthy: about $10^{-3}$).
- Max attention logit and attention entropy per layer.
- Output $\log Z$ mean and max.
- Per-batch statistics: max history length, distinct users, fraction of top item.
- Save the exact batch indices of every step so a spike can be replayed.

Then replay the spiking step from the preceding checkpoint with the same batch: if it spikes deterministically, inspect the batch; if a neighbouring batch also spikes, the model was already on the edge.

**Fix bundle, in the order I would apply it.** QK-norm and z-loss (cheap, near-universal), $\beta_2 = 0.95$, global gradient clipping at 1.0, cap history length and filter bots in the data pipeline, then retune peak LR; optimal LR usually falls as width grows unless you use a width-aware parameterisation such as muP. Validate on a 4-8x smaller proxy deliberately run at too-high LR: a fix that widens the stable LR range at small scale usually transfers.

**Operational policy.** Automatic spike handling: if loss exceeds a rolling median by k sigma, skip the batch; if it persists, roll back to the last checkpoint and skip the next N batches (the PaLM recipe). It is a safety net, not a cure.

</details>

**Follow-ups:**

- Why does QK-norm interact with rotary position embeddings, and where do you apply it relative to RoPE?
- How would you tell that a spike-and-recover left permanent damage (for example on tail items)?
- What is your cut-off for abandoning a run versus rolling back?

**Red flags:**

- Only answer is "lower the learning rate".
- Never looks at the specific batch that triggered the spike.
- Treats rollback-and-skip as a root-cause fix.

#### Q03.20 — Should we switch from AdamW to Muon or Shampoo?
`Level: Staff` · `Type: Trade-off` · `Time: ~15 min`

**Ask:** A researcher reports that replacing AdamW with Muon on the dense part of your ranking model reaches the same validation loss in 35% fewer steps on a 2-day experiment. They want to switch the production training pipeline. What do these newer optimisers actually do, what would you need to see before switching, and what are the hidden costs?

**Listen for:**

- Muon: momentum then approximate orthogonalisation of the update for 2D weight matrices (Newton-Schulz iterations); embeddings, biases, norms and often the output head stay on AdamW.
- Shampoo/SOAP: Kronecker-factored preconditioning; won the 2024 AlgoPerf external-tuning track for distributed Shampoo.
- Evaluation pitfalls: baseline not tuned as hard, steps versus wall-clock, gains that shrink with longer training or larger scale.
- Hidden costs: extra compute per step, communication under FSDP/sharding, checkpoint format, interaction with sparse embedding optimisers, team expertise.

<details markdown="1">
<summary>Model answer</summary>

**What they do.** Adam preconditions each coordinate independently with a diagonal estimate. For a weight matrix $W \in \mathbb{R}^{m \times n}$ that ignores structure: gradient updates to matrices tend to be dominated by a few singular directions.

- **Shampoo** (Gupta et al., 2018) keeps left and right statistics $L = \sum G G^\top$, $R = \sum G^\top G$ and updates with $L^{-1/4} G R^{-1/4}$, a Kronecker-factored approximation to full-matrix Adagrad. It needs periodic matrix roots, hence extra compute and memory of $m^2 + n^2$ per layer. SOAP (Vyas et al., 2024) runs Adam in Shampoo's eigenbasis and is easier to tune.
- **Muon** (Jordan et al., 2024) takes the momentum matrix $M$ and replaces it with its nearest semi-orthogonal matrix, $U V^\top$ from $M = U \Sigma V^\top$, computed cheaply by a few Newton-Schulz iterations in bf16. Every singular direction gets the same step size, so rare but important directions are not drowned out. It applies to hidden 2D matrices only; embeddings, biases, norm gains and usually the output layer stay on AdamW. Later work (Moonshot AI, 2025) reported it scales to large LLM pre-training with weight decay and per-shape LR scaling, with roughly 2x compute efficiency versus AdamW in their setting.

**What I would need to see.**

1. **A fair baseline.** The most common way to get a 35% win is an under-tuned AdamW. Sweep AdamW's LR, $\beta_2$, warmup and decay at the same budget the new optimiser got. AlgoPerf-style results exist precisely because many published speedups vanished under fair tuning.
2. **Wall-clock and cost, not steps.** Newton-Schulz adds a few matmuls per weight per step; Shampoo adds root computations. On a recsys model where the step is dominated by embedding lookups and all-to-all, a 35% step reduction may be 30% wall-clock; on a compute-bound dense model it may be 25%. Measure end-to-end.
3. **Longer horizons and bigger scale.** Run to production-length training and at least two model sizes. Speedups measured early in training often shrink near convergence.
4. **The metric that ships.** Validation loss gains must show up in offline NDCG/AUC and calibration, and ideally an online A/B. A sharper optimiser can change calibration.
5. **Seed variance.** At least three seeds per arm; recommender metrics have noise floors larger than people assume.

**Hidden costs.**

- **Sharding.** Muon and Shampoo need the full matrix to orthogonalise or precondition. Under FSDP each rank holds a shard, so you need an all-gather or a distributed implementation; this is where naive integrations lose the speedup.
- **Two optimisers.** You will run Muon on dense matrices, AdamW on the rest, and a sparse optimiser on embeddings. Three sets of hyperparameters, three checkpoint formats, more ways to misconfigure.
- **Incremental training.** Production rankers warm-start daily. Optimiser state must survive restarts and schema changes; switching optimiser mid-life needs a migration plan.
- **Expertise concentration.** If one researcher understands the optimiser, you have a bus-factor problem.

**Decision.** Run a time-boxed, pre-registered bake-off with a tuned baseline, wall-clock accounting and an online test. If the win holds at about 20% or more in wall-clock and is neutral on calibration, adopt it behind a config flag for new model families first; do not migrate long-running warm-started models until it has proven itself on a fresh one.

</details>

**Follow-ups:**

- Why would orthogonalising the update be a bad idea for an embedding table?
- How does muP interact with optimiser choice when transferring hyperparameters across width?
- What would make you reverse the decision six months later?

**Red flags:**

- Accepts the 35% at face value without asking how AdamW was tuned.
- Reports steps-to-target and not wall-clock.
- Applies the new optimiser to embeddings without thinking.

### Principal

#### Q03.21 — A three-year architecture bet for the ranking stack
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** "Our ranking stack is a DLRM-style model: big embedding tables, a feature-crossing network, multi-task heads. Some propose moving to a sequence-first 'generative' architecture over raw user action histories, with MoE for capacity. You must decide the three-year direction. How do you frame the bet, de-risk it, and organise the transition?"

**Listen for:**

- Frames as portfolio with staged milestones, not a binary switch
- Identifies what each architecture gets right: DLRM's engineered features and calibration, sequence models' scaling and reduced feature engineering
- Infrastructure implications: training throughput, serving cost (per-candidate vs per-user computation), caching, hardware
- De-risking: scaling curves, hybrid models (sequence module inside DLRM), shadow and A/B ladders, kill criteria
- Organisation: team structure, feature engineering skills shift, platform investment, communication with leadership

<details markdown="1">
<summary>Model answer</summary>

**Frame the bet.** The question is where marginal compute and engineering produce the most value over three years. DLRM-style models encode years of feature engineering (counters, crosses, real-time aggregates) and are well calibrated and cheap per candidate, but their quality improvements have slowed and embedding scaling has saturated. Sequence-first models learn directly from raw action histories, reduce dependence on hand-built features, and reportedly scale with compute in recent industrial work; they cost more training compute and require serving innovations (amortising per-user computation across candidates). The risk is not "will it work in a paper" but "will it beat a highly tuned incumbent within our latency and cost envelope, and can we migrate without stalling."

**Staged plan with milestones:**

- **Phase 1 (0-6 months): hybrid.** Add a sequence module (transformer over the last 1-2k actions, with target attention to candidates) to the existing DLRM. This captures much of the value, builds the infrastructure for long sequences (storage of action logs, efficient training kernels, serving caches), and produces scaling curves on real data. Kill criterion: if the sequence module's gains do not scale with sequence length and compute in mini scaling studies, reassess.
- **Phase 2 (6-18 months): sequence-first research track** in parallel with production. A small team builds a sequence-first model on the same data, measured against the hybrid on identical future-window evaluations and serving cost. MoE introduced only if dense scaling shows continued gains and serving memory allows; its value is capacity per FLOP, which matters most for heterogeneous traffic.
- **Phase 3 (18-36 months): migration** if the sequence-first model beats the hybrid at equal serving cost by a pre-agreed margin, surface by surface, starting where features are weakest (new surfaces, cold-start-heavy). Keep calibration layers and the multi-task interface stable so downstream consumers (auction, blending) are unaffected.

**Infrastructure implications to fund early:** action-log storage and low-latency retrieval of long histories; training throughput for long sequences (fused attention kernels, sequence packing); serving that computes user-side encoding once per request and scores candidates cheaply (or caches user states incrementally); evaluation infrastructure for fair comparisons.

**Organisation:** the hybrid phase lets feature engineers move into sequence modelling and data quality work instead of being displaced; a platform team owns sequence infrastructure; a small research pod owns the long bet with explicit milestones. Communicate to leadership as a portfolio: near-term gains from the hybrid fund the long bet.

**What would change my mind:** scaling curves flattening early; serving costs that the business cannot absorb even with distillation; calibration or controllability problems that undermine the auction.

</details>

**Follow-ups:**

- How do you keep the incumbent improving while the bet proceeds? (Allocate a fixed fraction of capacity; avoid freezing the baseline you will be compared against.)
- What is the biggest hidden cost? (Serving infrastructure for long histories and the migration of downstream consumers.)

**Red flags:**

- All-in rewrite with no staged evidence
- Dismisses the bet because the incumbent is well tuned

#### Q03.22 — Post-mortem: a silent quality regression from a training-stack upgrade
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "A framework and hardware upgrade (new accelerator generation, bf16 by default, new fused kernels) rolled out across 40 models. Offline metrics passed. Three months later, ads revenue is down 1.5% and nobody can attribute it. Run the post-mortem and redesign the process."

**Listen for:**

- Hypotheses tied to numerics and determinism: bf16 rounding on embeddings, kernel numerical differences, calibration shifts, changed default hyperparameters
- Why offline metrics missed it: aggregate metrics, missing slices, no calibration gate, no long-horizon or interaction effects
- Discriminating analyses: rollback experiments, A/A of old vs new stack, slice-level calibration, per-frequency metrics
- Process redesign: platform changes treated as model launches with A/B, canary models, numerics test suites, slice and calibration gates
- Blameless framing; ownership of cross-cutting changes

<details markdown="1">
<summary>Model answer</summary>

**Hypotheses.**

1. **Precision effects on sparse parameters**: bf16 rounding stalls tail-ID updates (see Q03.9). Ads revenue is sensitive to long-tail advertisers and new campaigns, which aggregate NE under-weights.
2. **Calibration drift**: small systematic shifts in predicted probabilities (e.g., 2-3% overprediction in some segments) change auction outcomes and pricing; ranking metrics like AUC are blind to it.
3. **Kernel numerics and non-determinism**: fused kernels with different accumulation order change results slightly; compounded across continual training, models drift to different solutions; interacting models (CTR and CVR) drift jointly.
4. **Changed defaults**: the new framework version may change defaults (epsilon, initialisation, dropout behaviour, normalisation momentum).
5. **Interaction across 40 models**: each passed individually, but auction outcomes depend on the product of pCTR, pCVR and bid models; small miscalibrations multiply.

**Discriminating analyses.**

- Run an A/B: old stack vs new stack for the key ads models, retrained from the same checkpoint and data. If revenue difference reproduces, it is the stack.
- Slice calibration (predicted over observed) by advertiser size, campaign age, ID frequency; compare old vs new stack models.
- Track the fraction of no-op embedding updates by frequency bucket.
- Diff default configs between framework versions.
- Ablate one factor at a time on a small model: precision, kernels, defaults.

**Why offline missed it.** The gate checked aggregate NE and AUC within a tolerance; it had no calibration gate, no slice gates, no check of joint auction outcomes, and no online test because the change was classed as "infrastructure, no model change".

**Process redesign.**

- **Platform changes are launches**: any change to numerics, kernels, precision, frameworks or hardware for production models requires a canary A/B on a representative set of models, with business metrics.
- **Numerics test suite**: golden models trained on fixed data with fixed seeds; tolerance bands for metrics, calibration and per-slice performance; per-op numerical comparison with fp32 references.
- **Offline gates extended**: calibration by segment, frequency-stratified NE, auction simulation (replay auctions with new predictions to estimate revenue and price changes).
- **Staged rollout**: a few models first, wait for online readouts, then expand; never 40 at once.
- **Ownership**: the platform team owns the canary and the rollback; model owners sign off on slices.

**Communication.** Report the quantified contributions where established, the remaining uncertainty, and the new guardrails. Frame as a gap in process, not individual failure; the lesson is that "infrastructure" changes alter models.

</details>

**Follow-ups:**

- Leadership asks to roll back everything. Do you? (Roll back the ads models to fp32 or stochastic rounding variants via A/B; keep throughput gains where validated.)
- How do you make training reproducible enough for these comparisons? (Deterministic kernels in validation runs, fixed data order, seeded runs, and statistical comparison across multiple seeds.)

**Red flags:**

- Focuses on finding a person to blame
- Assumes infrastructure changes are neutral if offline AUC is unchanged


#### Q03.23 — Should the ranking team own its own training stack?
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Your ranking, retrieval and user-modelling teams each maintain their own PyTorch training stack: different embedding-table implementations, optimisers, mixed-precision policies and checkpoint formats. Leadership asks whether to consolidate onto one shared deep learning platform. What do you recommend, and how do you de-risk it?

**Listen for:**

- Separating what should be shared (embedding sharding, data loading, checkpointing, numerics policy, evaluation harness) from what should stay team-owned (architectures, losses, feature logic).
- A quantified case: duplicated engineering effort, GPU utilisation gaps, incident classes caused by divergent numerics.
- A migration plan with parity gates: bitwise or statistical equivalence on reference models before any team moves.
- Recognising the organisational cost: platform teams that become bottlenecks, and the escape hatch for research.

<details markdown="1">
<summary>Model answer</summary>

Recommend consolidating the **substrate**, not the **models**. The parts of a recommender training stack that create the most incidents and the least differentiation are shared infrastructure: sharded embedding tables and their optimisers (row-wise Adagrad, fused sparse updates), the input pipeline, mixed-precision policy, checkpoint and resharding format, and the offline evaluation harness. Three teams maintaining three versions of these means three sets of numerics bugs, three times the effort to adopt new hardware, and no ability to share user or item representations across teams. Architectures, losses and features should remain owned by product teams, because that is where their differentiation lives.

Build the case with numbers. Count engineer-quarters spent per year on each duplicated component, the GPU utilisation of each stack (a 15-point gap at 1,000 GPUs is 150 GPUs of waste), and the last year's incidents by root cause. In most organisations, a meaningful share of quality incidents traces to precision, optimiser state or checkpoint handling, exactly the layer being consolidated.

De-risk in stages. First, define a numerics contract (accumulation dtype, loss scaling, which ops stay fp32, determinism mode for validation runs). Second, choose one reference model per team and require parity: identical evaluation metrics within seed-to-seed noise over at least three seeds, matching calibration per slice, and equal or better throughput. Third, migrate the lowest-risk team first and run old and new stacks in parallel for one retraining cycle. Fourth, keep an explicit escape hatch: research code may run outside the platform, but anything that ships must run on it within a defined period.

The organisational risk is that the platform becomes a bottleneck. Mitigate it with a small platform team that owns the substrate, contribution rights for product teams, a public roadmap, and service-level objectives for reviews and releases. Success criteria after a year: fewer numerics-related incidents, a higher fleet utilisation, time-to-adopt for a new GPU generation measured in weeks rather than quarters, and at least one cross-team shared representation in production.

</details>

**Follow-ups:**

- One team's model loses 0.2% normalised entropy on the new stack and nobody can find why. Do you block the migration? *Bisect by component with the numerics contract; set a time box; accept only if the online test is neutral and the root cause is understood or bounded.*
- How do you prevent the platform from freezing innovation? *Extension points for custom ops and optimisers, and an explicit research path that does not need platform approval.*

**Red flags:**

- "Just mandate one stack" with no parity criteria.
- Consolidating model architectures as well as infrastructure.

#### Q03.24 — Run-to-run variance is deciding our launches
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You discover that retraining the production ranker with identical code, data and config but a different seed moves offline NDCG by up to 0.3% and online engagement by up to 0.2%. Most launches in the last year claimed gains of 0.1-0.3%. As the principal for ranking across several teams, what do you do: technically, procedurally and organisationally?

**Listen for:**

- Recognises this as a measurement validity problem: some past launches may be noise.
- Sources of nondeterminism: init, data order, dropout, nondeterministic GPU kernels (atomics in scatter-add, embedding backward), async parameter updates, floating-point reduction order across different cluster sizes.
- Distinguishes making training deterministic (debuggability) from reducing variance of the trained model (decision quality).
- Introduces a noise-floor policy: multi-seed baselines, confidence intervals, minimum detectable effect, retro-analysis of past launches.
- Organisational: changes incentives so teams are not rewarded for noise.

<details markdown="1">
<summary>Model answer</summary>

**Name the problem.** If seed variance is comparable to claimed effects, our launch process is partly a lottery, and the cumulative "gains" may include regressions that happened to draw a lucky seed. This is not a training bug to quietly fix; it is a validity issue with a year of decisions.

**Technical: understand the variance.**

1. **Decompose.** Run 10-20 retrains varying one source at a time: init seed, data order, dropout, kernel nondeterminism (fix seeds, enable deterministic algorithms where possible). In large recsys models, data order and asynchronous embedding updates usually dominate; GPU atomics alone typically produce small differences that chaos then amplifies.
2. **Two different goals.**
   - *Bitwise reproducibility* is for debugging: being able to replay a run to find a NaN or a regression. Worth having on a debug path; often costs 10-30% throughput in production, so not the default.
   - *Low variance of the trained model* is for decisions. Achieved by larger effective batch, EMA or SWA of weights, longer warm-started training, and, if serving budget allows, ensembling two or more seeds. Prediction churn falls too, which downstream consumers will thank you for.
3. **Measure online noise separately.** Online variance between two seeds of the same model (an A/A-style model test) gives the real noise floor for launches. Offline-online correlation must be measured over many paired runs, not anecdotes.

**Procedural: a launch standard.**

- Every candidate and baseline trained with at least $k$ seeds (start with 3; choose $k$ from the variance numbers). The decision statistic is the difference of seed means with a confidence interval:

$$
\text{SE} = \sqrt{\frac{\sigma_A^2}{k_A} + \frac{\sigma_B^2}{k_B}}
$$

- Publish a minimum detectable effect for each surface. Claims below it require more seeds or a longer online test.
- For the online test, run the baseline arm on a freshly retrained model too, so both arms carry the same retraining noise.
- Retro-audit: re-run the top ten launches of the last year with multiple seeds. Expect some to disappear. Be honest about it; the goal is calibration, not blame.

**Cost.** Three seeds triples offline training compute for candidates. Offset it by doing the seed sweep only at the final gate, using smaller proxies for early exploration, and by noting that a single wrong launch costs far more in engineering time spent building on a phantom gain.

**Organisational.**

- Change what is rewarded: credit for a well-powered null result and for removing complexity, not just for positive deltas. Otherwise teams will learn to search over seeds.
- Make the noise floor a shared artefact, owned by the evaluation or platform team, recomputed each quarter because it drifts with data and model size.
- Socialise with leadership in their language: "a third of our claimed gains are statistically indistinguishable from retraining noise; here is a cheaper path to decisions we can trust."

**What I would expect a year later.** Fewer, larger launches; a smaller, more reliable cumulative gain; lower prediction churn; and a debug path where any training run can be replayed exactly. Link the methodology to [./01_probability_statistics_and_experimentation.md](./01_probability_statistics_and_experimentation.md) and the offline-online story to [./21_evaluation_metrics_and_the_online_offline_gap.md](./21_evaluation_metrics_and_the_online_offline_gap.md).

</details>

**Follow-ups:**

- A director says multi-seed training is too expensive. What is your one-slide response?
- How would you detect a team that is, consciously or not, picking the best seed?
- When is ensembling seeds in production worth its serving cost?

**Red flags:**

- Only answer is "set all seeds and enable deterministic mode".
- Does not question past launch decisions.
- No incentive or process change; treats it as a purely technical issue.

#### Q03.25 — Prediction churn as a first-class contract
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your ads CTR model is retrained daily. Each new model has equal or better aggregate AUC, but advertisers complain that their campaigns' delivery swings day to day, the auction team sees bid-landscape instability, and downstream models that consume the CTR score as a feature degrade after every refresh. Propose a multi-year strategy that treats prediction stability as a property of the deep learning stack, not an afterthought.

**Listen for:**

- Defines churn precisely: per-example prediction difference between consecutive models, weighted by traffic or spend, separate from aggregate accuracy.
- Understands why neural nets churn: nonconvexity, seed and data-order variance, cold restarts versus warm starts, embedding re-learning.
- Techniques: warm-starting, anchor or distillation loss to the previous model, EMA weights, ensembles, calibration layers, staged rollout.
- Treats the score as an API with consumers: versioning, contracts, SLOs on churn and calibration.
- Weighs the trade-off: too much stability freezes learning and slows adaptation to drift.

<details markdown="1">
<summary>Model answer</summary>

**Define it.** For consecutive models $f_{t-1}, f_t$ on a fixed evaluation set:

$$
\text{churn} = \mathbb{E}_{x \sim \text{traffic}} \left[ w(x) \left| \log \frac{f_t(x)}{f_{t-1}(x)} \right| \right]
$$

weighted by spend $w(x)$ so that large advertisers count, plus per-segment calibration drift (predicted over observed CTR by campaign). Two models with identical AUC can have a log-ratio churn of 20% on individual impressions; AUC is invariant to exactly the per-example movements that the auction prices.

**Why it happens.** Deep CTR models are nonconvex with many equivalent minima; seed, data order and which embedding rows got updated land you in different places. Cold retraining is the worst case. Even warm-started models churn because each day's data reshapes rarely seen embedding rows. In the auction, CTR multiplies the bid, so a 10% swing in pCTR is a 10% swing in eCPM and in who wins.

**Technical levers, cheapest first.**

1. **Warm-start always** from the previous production weights, including optimiser state; never cold-restart without a migration plan.
2. **EMA of weights** for the serving model: smooths daily noise at almost no cost.
3. **Anchor loss.** Add a distillation term toward the previous model:

$$
L = L_{\text{CE}}(y, f_t(x)) + \lambda \, \text{KL}\left(f_{t-1}(x) \parallel f_t(x)\right)
$$

which penalises moving where the data does not demand it. Tune $\lambda$ against freshness metrics. Anil et al. (2018, codistillation) and later Google work on reproducibility and churn in production recommenders show this reduces churn substantially at small accuracy cost.

4. **Ensembles** of two to three seeds average away seed noise and reduce churn, at serving cost; distil the ensemble back to one model when budgets bite.
5. **Calibration layer** fitted on recent data and updated more frequently than the network, so the auction sees stable, calibrated scores even when the representation shifts.
6. **Architecture choices** that are smoother: avoid hard thresholds and argmax-like gating; smooth activations have been reported to reduce irreproducibility versus ReLU in production recommenders (Shamir et al., 2020).

**Treat the score as an API.** Downstream models that consume pCTR as a feature must not silently receive a different distribution. Version the score, publish churn and calibration SLOs with each release, and give consumers a shadow period where both versions are logged so they can retrain. Retire "feature-of-a-model" dependencies where possible; they turn every refresh into a coordinated release.

**Release process.** Add churn and segment calibration to the release gate alongside AUC and log-loss. Roll out by traffic fraction with spend-weighted churn monitors, and keep the previous model hot for instant rollback.

**The trade-off.** Stability is not free. Too strong an anchor and the model cannot follow genuine drift: new campaigns, seasonality, a sale event. Make $\lambda$ time-varying or segment-aware (weaker anchor on new campaigns), and track a freshness metric such as performance on the most recent day's new IDs, so the stability SLO cannot quietly win.

**Multi-year plan.**

- Year 1: measure churn, add EMA and warm-start hygiene, put churn in the release gate.
- Year 2: anchor losses and a decoupled calibration layer; score versioning and consumer contracts.
- Year 3: make stability a platform property: shared tooling for any model team to measure churn, run anchored training and publish SLOs, and incorporate it into the architecture review for new model families.

See [./15_computational_advertising.md](./15_computational_advertising.md) for why auctions amplify pCTR noise and [./22_production_ml_systems.md](./22_production_ml_systems.md) for release mechanics.

</details>

**Follow-ups:**

- How do you set the churn SLO number, and who signs off on it?
- An anchored model misses a sudden shift during a holiday sale. What failed, and how do you design against it?
- How does churn interact with auto-bidding systems that learn from yesterday's delivery?

**Red flags:**

- Uses AUC as the only stability signal.
- Freezes the model to eliminate churn, ignoring drift.
- No notion of downstream consumers or contracts.

## Case study / design exercise

**Prompt.** A multi-task ranking model (click, like, watch-time) for a short-video feed has been scaled from 200M to 2B dense parameters plus a 1T-parameter embedding table. After the scale-up, offline AUC improved by 0.4%, but training has become unstable: roughly one run in four shows loss spikes after 2-3 days, two runs produced NaNs, and the online A/B for the largest model is neutral. You have 45 minutes to diagnose and redesign the training recipe.

**Constraints and numbers.**

- 256 GPUs with bf16 support; continuous training on about 20B examples per day.
- Embedding tables sharded row-wise and table-wise; dense part data-parallel.
- Current recipe: Adam for everything, learning rate 1e-3 with no warmup, post-norm blocks, bf16 throughout including the loss, no gradient clipping.
- Online latency budget for the ranking stage: 30 ms p99 for 500 candidates.

**Expected phases.**

1. **Triage (10 min):** separate the three symptoms: spikes, NaNs and neutral online result. They may have different causes.
2. **Stability (15 min):** normalisation placement, warmup, clipping, optimiser per parameter group, precision policy, monitoring signals.
3. **Why online is neutral (10 min):** calibration drift, serving-time compression, task interference, offline metric mismatch.
4. **Serving (5-10 min):** distillation or pruning to meet the 30 ms budget, and how to verify the student preserves the gain.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
| --- | --- | --- |
| Diagnosis | Links spikes to optimiser and normalisation, NaNs to precision | Designs ablations and instrumentation that isolate each cause cheaply |
| Training recipe | Pre-norm, warmup, clipping, fp32 loss and optimiser state, sparse-aware optimiser | Adds automatic spike detection, checkpoint rollback and a numerics contract |
| Online gap | Checks calibration and serving parity | Questions whether AUC is the right gate and proposes a better offline proxy |
| Serving | Distils to a student within budget | Defines how teacher scale and student cost trade off as a long-term roadmap |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Triage.** Spikes after days of training suggest an optimiser-state interaction with the data stream: Adam's second-moment estimate for rarely updated embedding rows becomes stale, so when a rare row receives a large gradient the effective step is huge. Post-norm without warmup amplifies this in deep dense blocks. NaNs suggest precision: bf16 has only 8 bits of mantissa, so computing the loss and softmax-like operations in bf16 loses precision, and an unguarded `log` or division in a task head can overflow. A neutral online result after an offline AUC gain points to calibration, serving parity, or a metric that rewards the wrong thing.

**Stability recipe.**

- Move to pre-norm (or add normalisation around the interaction layers) so residual paths carry an identity gradient.
- Use row-wise Adagrad (or a sparse-aware Adam variant with lazy updates) for embedding tables, and AdamW for the dense network.
- Add learning-rate warmup over the first 1-2% of steps and a decay schedule suited to continuous training (a constant learning rate after warmup with periodic re-warmup is common).
- Clip gradients globally, with the threshold set from the healthy-run norm distribution (for example the 99.9th percentile).
- Precision policy: bf16 for matrix multiplications, fp32 for losses, reductions, normalisation statistics and optimiser state; master weights in fp32.
- Instrumentation: per-layer gradient norms, update-to-weight ratios, embedding norm percentiles, the fraction of non-finite values per step, and automatic rollback to the last healthy checkpoint with a lowered learning rate when the loss jumps by more than a few standard deviations.

**Online gap.** Compare calibration per task and slice. Larger models are often over-confident on head content, which skews the weighted value model that combines click, like and watch-time. Check serving parity: features present at training time but stale or missing at serving, and quantisation applied only at serving. Check task interference: a 0.4% AUC gain on click can coexist with a watch-time regression that the value model amplifies. Replace AUC as the launch gate with per-task normalised entropy, calibration error per slice, and an offline replay of the final value score.

**Serving.** A 2B dense model cannot serve 500 candidates in 30 ms on the current fleet. Distil into a smaller student using the teacher's per-task logits on logged and slightly perturbed candidate sets, and keep the embedding tables shared. Verify that the student preserves at least most of the teacher's gain on the online metric through a three-arm test (old model, teacher served offline in shadow, student). Long term, decide how much teacher scale is worth by plotting online gain against student cost across two or three teacher sizes.

</details>

## Rapid-fire round

1. What variance does He initialisation target for a ReLU layer with fan-in $n$?
2. Why do residual connections help gradient flow?
3. Why is LayerNorm preferred over BatchNorm in Transformers?
4. What does RMSNorm drop compared with LayerNorm?
5. Why scale attention logits by $1/\sqrt{d_k}$?
6. Time and memory complexity of standard self-attention over $n$ tokens?
7. Why are embedding gradients sparse, and what does that mean for Adam?
8. Main numerical difference between fp16 and bf16?
9. What does a load-balancing loss in a mixture-of-experts layer prevent?
10. What is representation (dimensional) collapse, and how do you detect it?
11. What is double descent?
12. Why does distillation with soft targets carry more information than hard labels?
13. A loss curve is flat from step zero. What do you check first?

<details markdown="1">
<summary>Answers</summary>

1. $\mathrm{Var}(w) = 2/n$, which preserves activation variance through ReLU layers.
2. The Jacobian of $x + F(x)$ is $I + \partial F/\partial x$, so gradients have an identity path that does not shrink multiplicatively with depth.
3. LayerNorm normalises each token independently, so it does not depend on batch size, padding or sequence composition and behaves identically at training and inference.
4. Mean centring and the bias term; it rescales by the root mean square only, which is cheaper and works as well in practice.
5. With unit-variance entries, $q \cdot k$ has variance $d_k$; scaling keeps logits at unit variance so the softmax does not saturate.
6. $O(n^2 d)$ time and $O(n^2)$ memory for the attention matrix; fused kernels such as FlashAttention reduce memory to $O(n)$ without changing time complexity.
7. Each batch touches only a few rows. Adam's moment estimates for rarely seen rows go stale, and decoupled weight decay touches every row, so sparse-aware optimisers such as row-wise Adagrad or lazy Adam are used.
8. bf16 keeps fp32's 8-bit exponent (same range, less precision); fp16 has a 5-bit exponent and needs loss scaling to avoid underflow.
9. Routing collapse: a few experts receiving most tokens while others stay untrained, which also causes capacity overflows.
10. Embeddings occupy a low-dimensional subspace; detect it with the singular value spectrum or effective rank of a batch of embeddings.
11. Test error that falls, rises near the interpolation threshold, then falls again as model size or training time increases further.
12. Soft targets encode the teacher's relative similarities between classes or candidates (dark knowledge), giving a denser, lower-variance training signal.
13. Whether gradients reach the parameters at all: the optimiser is attached to the right parameters, the learning rate is not zero, labels are not constant, and no layer is detached or frozen.

</details>

## Preparation notes for candidates

Do not prepare this chapter as a list of definitions. Prepare it as a set of derivations you can perform at a whiteboard: variance through a layer, the residual Jacobian, the attention scaling argument, the memory of an embedding table, and the bytes and range of each floating-point format. Then prepare one debugging story from your own experience, a loss spike, NaN or silent regression, told as a sequence of hypotheses and the measurement that eliminated each.

The common trap is treating deep learning fundamentals as an "easy" round. Staff interviewers use it to test whether you can connect a training symptom to a mechanism and a mechanism to a measurement. Practise by training a small Transformer and a small two-tower model yourself, deliberately breaking them (remove warmup, switch to fp16 without loss scaling, remove normalisation) and recording what each failure looks like.

## Further reading

- Glorot and Bengio, 2010, *Understanding the difficulty of training deep feedforward neural networks* — the variance-propagation argument behind modern initialisation.
- He et al., 2015, *Delving Deep into Rectifiers* — initialisation for ReLU networks.
- He et al., 2016, *Deep Residual Learning for Image Recognition* — residual connections and why depth became trainable.
- Ioffe and Szegedy, 2015, *Batch Normalization* — and the later debates on why it works.
- Ba, Kiros and Hinton, 2016, *Layer Normalization* — the normalisation used in Transformers.
- Zhang and Sennrich, 2019, *Root Mean Square Layer Normalization* — RMSNorm.
- Vaswani et al., 2017, *Attention Is All You Need* — the Transformer.
- Xiong et al., 2020, *On Layer Normalization in the Transformer Architecture* — pre-norm versus post-norm and warmup.
- Micikevicius et al., 2018, *Mixed Precision Training* — loss scaling and fp32 master weights.
- Shazeer et al., 2017, *Outrageously Large Neural Networks* — sparsely gated mixture of experts.
- Nakkiran et al., 2020, *Deep Double Descent* — generalisation beyond the classical bias-variance picture.
- Hinton, Vinyals and Dean, 2015, *Distilling the Knowledge in a Neural Network* — soft-target distillation.
- Kaplan et al., 2020, *Scaling Laws for Neural Language Models*, and Hoffmann et al., 2022, *Training Compute-Optimal Large Language Models* — the scaling-law baseline.
- Jing et al., 2022, *Understanding Dimensional Collapse in Contrastive Self-supervised Learning* — collapse diagnosis for embedding models.
