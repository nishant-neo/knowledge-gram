**Paper:** Zhai, Liao, Liu, Wang, Li, Cao, Gao, Gong, Gu, He, Lu, Shi (Meta AI, MRS). *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations.* arXiv:2402.17152v3 (6 May 2024), ICML 2024 (PMLR 235). Code: [https://github.com/facebookresearch/generative-recommenders](https://github.com/facebookresearch/generative-recommenders)

> [!abstract] TL;DR
> The paper reframes industrial recommendation (ranking and retrieval) as **sequential transduction** inside a generative framework, which it calls **Generative Recommenders (GRs)**. It introduces **HSTU** (Hierarchical Sequential Transduction Unit), an attention-based encoder that replaces softmax with pointwise aggregated attention, plus two efficiency methods: **Stochastic Length (SL)** and **M-FALCON** for inference.
>
> - On public sets (ML-1M, ML-20M, Amazon Books), HSTU beats SASRec by up to **65.8% NDCG@10** (paper figure; see the rounding note in Section 9).
> - Encoder speed is **5.3x to 15.2x** faster than FlashAttention-2 Transformers at length 8192 (training), and up to **5.6x** faster at inference.
> - In production, a GR model with **285x more FLOPs** than the DLRM baseline gives **+12.4%** E-Task and **+4.4%** C-Task online, at **1.5x to 3x** higher QPS.
> - Offline quality follows a log-linear trend in training compute over about three orders of magnitude, and the largest model has about **1.5 trillion** parameters.

## Start Here: Key Concepts From First Principles

This section is for readers new to recommender systems or to the vocabulary in the paper. Read it first, then return to the detailed sections. Nothing here is from the paper's numbers; it explains the ideas the paper assumes you know.

### S.1 What a recommender system does

A recommender picks, for one user at one moment, a few items out of a huge catalog (videos, ads, products, posts). It runs in stages, like a funnel:

1. **Retrieval (candidate generation):** narrow billions of items to a few thousand plausible ones. This must be cheap.
2. **Ranking:** score each of those few thousand candidates with a more expensive model, and show the top ones.

The paper is about both stages. The ranking model is the expensive one, and the retrieval model is the one that picks candidates.

**Why "scoring" matters:** the model outputs a number (a probability, for example that the user will click or finish a video). Items are sorted by that number.

### S.2 Features, IDs, and embeddings

- **Feature:** any piece of information the model receives. Examples: user age, the video's topic, how many videos the user watched today.
- **Categorical (sparse) feature:** a value from a list, such as a video ID, creator ID, or language. These IDs can number in the billions.
- **Numerical (dense) feature:** a number, such as a click-through rate (CTR) of 0.13 or a count of 42.
- **Embedding:** a learned vector (a list of numbers, here about 128 to 1024 long) that represents a categorical value. Each ID gets its own row in a large table. Similar items end up with similar vectors.
- **Embedding table:** the big lookup table of all those vectors. With billions of IDs, these tables account for most of a model's parameters. This matters later, when the paper says "1.5 trillion parameters."

### S.3 What a DLRM is

A **Deep Learning Recommendation Model (DLRM)** is the standard industrial architecture:

1. Look up embeddings for categorical features and combine numerical features.
2. Pass them through **feature interaction** layers that model how features combine (for example, "young user" times "cooking video").
3. Pass the result through prediction heads, one per task (for example, a click head and a finish-watching head).

DLRMs depend heavily on **hand-built features** that engineers design over years. The paper argues that these models stop improving when you add more compute.

### S.4 What a "sequence" and a "token" are here

In language models, a **token** is a word piece and a **sequence** is a sentence. In this paper, a **token** is one user action or one content item, and the **sequence** is the user's history in time order:

$$
\Phi_0, a_0, \Phi_1, a_1, \dots, \Phi_{n-1}, a_{n-1}
$$

- $\Phi_i$: a piece of content the system showed the user (a video, an ad, a product).
- $a_i$: what the user did with it (skip, like, watch to the end, share).

So the model reads "the user saw video A and skipped it, then saw video B and watched it fully, ..." as one long ordered input.

### S.5 Attention in plain words

**Attention** lets each position in a sequence look at other positions and decide how much to use each one. The standard recipe (Transformers) is:

1. Each token makes three vectors: a **query** (what I am looking for), a **key** (what I offer), and a **value** (the content I pass on).
2. Score each pair: query dot key. A high score means "relevant."
3. Turn scores into weights with **softmax**, which makes the weights positive and sum to 1.
4. Output = weighted sum of the values.

**The catch with softmax:** because the weights must sum to 1, the output does not know how many relevant items there were. Ten very similar past events and one such event give the same total weight. This matters for recommendations, where the **count** of past engagements with a topic is a strong signal of interest. HSTU's main design change addresses this (Section S.8).

### S.6 "Transduction" and "sequential transduction"

**Transduction** means mapping an input sequence to an output sequence, where each output is aligned with an input position. Compare three task types:


| Task type        | Input      | Output                              | Example                                                   |
| ---------------- | ---------- | ----------------------------------- | --------------------------------------------------------- |
| Classification   | one item   | one label                           | "Is this email spam?"                                     |
| Generation       | a prompt   | free-form text                      | an LLM writes an answer                                   |
| **Transduction** | a sequence | a sequence, one output per position | "For each action in the history, predict the next action" |


**Sequential transduction** means the input and output both follow time order. The paper's key move is to phrase recommendation as a transduction task. Every position in the user's history produces an output (for example, "what will the user do next?"), so one forward pass trains on all positions at once.

**Causal:** each position may only use information from earlier positions. This matches real life: you cannot use tomorrow's clicks to predict today's. Causal masking enforces this in attention.

**Target-aware:** the model is told which candidate it is scoring, *before* it builds the user representation. The paper's ranking formulation puts the candidate next to the history, so the candidate can interact with all past engagements early. Older sequential recommenders build the user's representation first and only compare it with the candidate at the very end.

**Autoregressive:** the model predicts each next token from all the earlier ones. The paper's **generative** framing trains the model this way, as in GPT-style language models.

Putting these together, the paper's Table 1 defines two tasks:

- **Ranking:** given the interleaved history, predict the action at each step (for example, the click), so the target can interact with every past engagement.
- **Retrieval:** given the history, predict the next content the user is likely to engage with.

### S.7 Discriminative vs. generative

- **Discriminative** models estimate $p(\text{label} \mid \text{input})$: "given this history and this candidate, how likely is a click?" Most older sequential recommenders are discriminative.
- **Generative** models estimate the probability of the whole sequence, $p(\Phi_0, a_0, \dots)$. They can sample new sequences, not just score given ones. The paper uses the generative view for training, then uses the model for ranking and retrieval.

### S.8 What HSTU is, piece by piece

**HSTU** = **H**ierarchical **S**equential **T**ransduction **U**nit.

- **Sequential:** it reads an ordered sequence.
- **Transduction:** it maps that sequence to an output for each position.
- **Unit:** one reusable block. You stack many of them, the way you stack Transformer layers.
- **Hierarchical:** stacked layers that build richer representations at each level.

Inside each block there are three steps (Section 3.1 gives the equations):

1. **Pointwise projection.** One linear layer followed by SiLU produces four vectors (Q, K, V, U) per position. Think of it as making the ingredients. "Pointwise" means each position is handled separately at this step.
2. **Spatial aggregation.** Each position builds a weighted sum of earlier values, where the weights come from the query-key scores plus a **relative attention bias**. The key difference from Transformers: **no softmax**. The weights are not normalized, so a position with many relevant past events gets a larger total.
3. **Pointwise transformation.** The aggregated result is normalized (LayerNorm), then multiplied elementwise by the gate U, then passed through one more linear layer. The gate works like a per-feature volume knob: it lets each feature in the output be switched up or down depending on the input. This plays the role of the feed-forward network in a Transformer, but with fewer parameters and less activation memory.

**Relative attention bias **$r_{ab}^{p,t}$**:** a learned number that depends on how far apart two events are, in position and in time. An event from one hour ago gets a different bias than one from one month ago. This is how the model knows about recency without a fixed position embedding.

**SiLU:** a smooth activation function, roughly $x \cdot \sigma(x)$. Nonlinearities like this let the layer learn non-linear patterns.

**LayerNorm:** rescales each position's vector to have a stable mean and variance. It keeps training from blowing up.

### S.9 Why the paper says softmax hurts here

The paper gives two reasons (Section 3.1):

1. **Intensity matters.** A user with many relevant past events is more likely to engage. Softmax hides this count, but the pointwise version keeps it.
2. **Non-stationary vocabularies.** New content appears every minute. Softmax spreads its weight over the whole sequence, which makes it less stable when the vocabulary keeps changing.

In the synthetic test (Table 2), this change alone gave up to 44.7% more hit rate than the softmax version of the same architecture.

### S.10 Stochastic Length: a simple intuition

Attention cost grows with the square of sequence length. Real histories are long and very uneven: most users have short histories, a few have very long ones.

**Stochastic Length** is a training trick. For a long history, the model sometimes trains on a random (or weighted) subsequence of about $N^{\alpha/2}$ items instead of the full history. Think of it like dropout, but on the sequence length instead of on neurons. Two things follow:

- Training becomes much cheaper, because attention cost falls to roughly $N^{\alpha}$ with $\alpha$ between 1 and 2.
- The paper finds the model still predicts well, because user behavior repeats over time, so a sample still contains the signal.

Because this is a **training** trick, the full history is still used at serving time (the paper's Eq. 4 defines the training rule).

### S.11 Ragged tensors and the GPU kernel

Batches of user histories have different lengths. Padding them all to the longest one wastes compute. A **ragged** (or jagged) tensor stores each sequence at its real length. The authors wrote a GPU kernel that works directly on ragged data. This is why the paper reports 2-5x throughput from the kernel alone.

The general idea is similar to **FlashAttention**: move the work to fast GPU memory in tiles, instead of writing huge intermediate matrices to slow memory. You do not need to know the details to follow the paper.

### S.12 M-FALCON: scoring many candidates cheaply

In ranking, one user's history is shared across many candidates (thousands or tens of thousands). Scoring each candidate with a full pass over the history would repeat the same work.

M-FALCON's idea:

1. Put a microbatch of candidates into the same forward pass.
2. Use attention masks so each candidate sees the history but not the other candidates. Then each candidate's result matches what it would get alone.
3. Cache the history's computation (the **KV cache**) and reuse it across candidates or requests.

The result: adding candidates costs much less than repeating the whole model for each one.

### S.13 Scaling laws in plain words

A **scaling law** says that model quality improves in a predictable way as you spend more compute. In language models, loss often falls as a power of compute.

- **Compute **$C$** is the total training work, here in PetaFLOP/s-days (one unit of compute used for a day).**
- A **log-linear** fit, $L = a + b \ln C$, means each 10x increase in compute adds a fixed amount to the metric. This is different from a power law, which says the metric itself follows $C^{-k}$. The difference is explained in Section 9, item 4.
- **Extrapolation** is the risk: fitted curves look good inside the tested range, but may not hold outside it.

### S.14 Metrics you will see


| Metric                      | What it measures                                                            | Direction         |
| --------------------------- | --------------------------------------------------------------------------- | ----------------- |
| **HR@K (hit rate)**         | Fraction of test cases where the true item is in the top K                  | higher is better  |
| **NDCG@K**                  | Like HR, but rewards placing the true item near the top                     | higher is better  |
| **NE (normalized entropy)** | Log loss normalized by the entropy of the base click rate                   | lower is better   |
| **Perplexity**              | $\exp(\text{average negative log-likelihood})$; used for the retrieval task | lower is better   |
| **QPS**                     | Queries per second the system handles                                       | higher is better  |
| **FLOPs**                   | Floating-point operations, a rough measure of model cost                    | context-dependent |
| **A/B test**                | Live comparison of two systems on real traffic                              | reports % change  |
| **Topline**                 | The company's main business metric, such as revenue or engagement           | higher is better  |


**Why 0.001 NE matters:** the paper says a 0.001 NE improvement is significant because, at billions of users, it usually shows up as about 0.5% in topline metrics [Paper, Sec. 4.1.2].

### S.15 Terms about the training setup

- **Streaming training:** each example is used once, as it arrives, like reading a live feed. Contrast with **multi-pass** training, where the same data is used for many epochs.
- **Full-shuffle, multi-epoch:** the academic setup. Data is shuffled and reused across many passes. The paper says this is not practical in production.
- **Sampled softmax:** when the item catalog is huge, the loss uses a random subset of negative items instead of all of them.
- **Hard negatives:** items the model should rank low but finds difficult to separate from positives.
- **Rowwise optimizer:** keeps one optimizer statistic per row of an embedding table, not per number, which saves a lot of memory.
- **Activation memory:** the memory needed to store intermediate results during training. Less of it means deeper models fit on the same GPU.

### S.16 A reading path for this paper

1. Read the abstract, then Section 2 (how features become a sequence, and Table 1).
2. Read Section 3.1 (HSTU equations), using S.8 above as a guide.
3. Read Section 4.1.1 (public benchmarks). These are the easiest results to check.
4. Skip the efficiency details (Sections 3.2 to 3.6) on the first pass, unless you work on GPU kernels.
5. Read Section 4.3 (production results) and Section 4.3.1 (scaling laws), and keep the caveats in Section 9 in mind.

## 0. Legend

- **[Paper]**: stated in the paper (section, equation, table, or figure)
- **[Std]**: standard background, added for context
- **[My calc]**: arithmetic from the paper's numbers
- **[My reading]**: my interpretation, not a claim the paper makes

## 1. Motivation

### 1.1 What the paper is responding to [Paper, Sec. 1]

Industrial recommenders are mostly **Deep Learning Recommendation Models (DLRMs)**. They combine:

- **Heterogeneous features**: high-cardinality IDs (billions), numeric counters and ratios, and categorical features.
- **Hand-engineered features**: tens of thousands of them.
- **Multi-task heads** and mixture-of-experts layers.

The paper's observation is that **most DLRMs scale poorly with compute** [Paper, citing Zhao et al., 2023]. The authors name three obstacles:

1. **Features lack explicit structure.** Heterogeneous features do not form a sequence, so sequence models do not directly apply.
2. **Vocabularies are huge and non-stationary.** A billion-scale vocabulary that keeps changing, versus about 100K static tokens in language.
3. **Compute is the bottleneck.** Users generate very long action histories (sequences up to about 10^5), and recommenders must process "a few orders of magnitude more tokens per day" than LLMs process in 1-2 months [Paper, Sec. 1].

### 1.2 The core idea [Paper, Sec. 1]

Treat **user actions as a new modality** in generative modeling. Two claims follow:

- (a) Ranking and retrieval can be cast as generative modeling, given a suitable feature space.
- (b) This lets you systematically exploit redundancy in features, training, and inference.

### 1.3 Contributions [Paper, Sec. 1]

1. **Generative Recommenders (GRs):** a formulation that unifies heterogeneous features into one time series, and reformulates ranking and retrieval as sequential transduction.
2. **HSTU:** a new encoder for high-cardinality, non-stationary streaming data.
3. **Efficiency algorithms:** Stochastic Length (training), activation memory reduction, and M-FALCON (inference).
4. **Empirical validation:** synthetic data, public datasets, and multi-surface deployment on a platform with billions of daily active users.
5. **Scaling law evidence:** quality follows a compute power-law trend, which the authors frame as a possible "ChatGPT moment" for recommendation.

## 2. Recommendation as Sequential Transduction

### 2.1 Unifying heterogeneous features [Paper, Sec. 2.1, Fig. 2]

**Categorical ("sparse") features** (e.g., items liked, creators followed, languages, communities, cities):

1. Choose the **longest time series** as the **main time series**. In practice this is the merged history of items the user engaged with.
2. **Compress slow-moving series** by keeping only the earliest entry in each consecutive segment, then merge them into the main series. Demographics and followed creators change slowly, so this adds little length.

**Numerical ("dense") features** (e.g., decayed counters, CTRs by topic, ratios):

- These change with almost every (user, item) interaction, so they cannot be fully sequentialized.
- The authors' argument: the categories they aggregate over (topics, locations) are already in the sequence. A **target-aware** attention over a long enough sequence can therefore recover the numeric features. So they are dropped.

**Result:** the feature space collapses into one ordered sequence of tokens. The paper states that the approach approximates the full DLRM feature space as sequence length tends to infinity [Paper, Sec. 1].

### 2.2 Ranking and retrieval as transduction tasks [Paper, Sec. 2.2, Table 1]

Input: a chronological list of tokens $x_0,\dots,x_{n-1}$ with timestamps. Output: $y_i \in \mathcal{X} \cup \{\varnothing\}$, where $\varnothing$ means "undefined at this position."


| Task          | Inputs                                                     | Outputs                                                                                                                  |
| ------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| **Ranking**   | $\Phi_0, a_0, \Phi_1, a_1, \dots, \Phi_{n_c-1}, a_{n_c-1}$ | $a_0, \varnothing, a_1, \varnothing, \dots, a_{n_c-1}, \varnothing$                                                      |
| **Retrieval** | $(\Phi_0,a_0), (\Phi_1,a_1), \dots$                        | $\Phi'_1, \Phi'_2, \dots, \Phi'_{n_c-1}, \varnothing$, where $\Phi'_i = \Phi_i$ if $a_i$ is positive, else $\varnothing$ |


- **Retrieval** learns $p(\Phi_{i+1}\mid u_i)$ over the content vocabulary, with $u_i$ the user representation at token $i$. The authors note two differences from standard autoregression: the supervision is not necessarily the next item (users may react negatively), and some positions have no target.
- **Ranking** is **target-aware**. Items and actions are interleaved, so the target item interacts with all $n_c$ engagements in one pass. The authors write this as $p(a_{i+1}\mid \Phi_0,a_0,\dots,\Phi_{i+1})$. This is the key difference from standard autoregressive ranking, where interaction with the target happens late.

### 2.3 Generative training [Paper, Sec. 2.3]

Industrial systems train in **streaming** mode: each example is seen once as it arrives. Standard impression-level training costs about

$$
\sum_i n_i \bigl(n_i^2 d + n_i d_{ff} d\bigr) \;\Rightarrow\; O(N^3 d + N^2 d^2) \quad (N = \max_i n_i)
$$

**Generative training** emits one training example per user sequence, not one per impression, so each user is sampled at rate $s_u(n_i)$. Setting $s_u(n_i) = 1/n_i$ (for example, emitting an example at the end of each session) gives

$$
\sum_i \frac{1}{n_i}\, n_i \bigl(n_i^2 d + n_i d^2\bigr) = \sum_i \bigl(n_i^2 d + n_i d^2\bigr) \;\Rightarrow\; O(N^2 d + N d^2)
$$

so the cost drops by a factor of about $N$ [Paper, Sec. 2.3]. [My calc: the two expressions differ by one factor of $n_i$ inside the sum, which is the source of the $O(N)$ saving.]

The paper also says GRs produce "1-2 orders of magnitude" fewer training examples than DLRMs [Paper, App. A notation table].

## 3. HSTU: The Encoder

### 3.1 Architecture [Paper, Sec. 3, Eq. 1-3]

Each HSTU layer has three sub-layers, with residual connections:

**Pointwise projection** (Eq. 1):

$$
U(X),\ V(X),\ Q(X),\ K(X) = \mathrm{Split}\bigl(\phi_1(f_1(X))\bigr)
$$

**Spatial aggregation** (Eq. 2): pointwise aggregated attention, with no softmax:

$$
A(X)V(X) = \phi_2\!\bigl(Q(X)K(X)^\top + r_{ab}^{p,t}\bigr)\,V(X)
$$

**Pointwise transformation** (Eq. 3):

$$
Y(X) = f_2\bigl(\mathrm{Norm}(A(X)V(X)) \odot U(X)\bigr)
$$

Symbols and choices:

- $f_1, f_2$: a **single linear layer** each (with bias), chosen to reduce compute and fuse batched projections [Paper, Sec. 3].
- $\phi_1, \phi_2$: **SiLU**.
- $\mathrm{Norm}$: **LayerNorm**, placed after pointwise pooling to stabilize training.
- $r_{ab}^{p,t}$: relative attention bias that encodes both **position** and **time** (for example, a bucketization of $t_j - t_i$). Shared across heads within a layer.
- No feedforward block. The gate $U(X)$ replaces it.

**Activation sizes** [Paper, Sec. 3.3]: HSTU uses $14d$ activation values per layer in bfloat16, versus $33d$ for a Transformer (with $d_{ff} = 4d$ and $h d_v \ge d$). [My calc: $33 / 14 \approx 2.4$, consistent with the paper's "over 2x deeper".]

### 3.2 Why this design [Paper, Sec. 3, Sec. 3.1]

The paper maps HSTU onto the three DLRM stages:

- **Feature extraction** (pooled embeddings, target-aware pooling) becomes attention with $r_{ab}$.
- **Feature interaction** (the most important DLRM stage, usually FMs, DCN, or DHEN) becomes the elementwise product $\mathrm{Norm}(AV) \odot U$. This is a learned, sparse-friendly interaction.
- **Representation transformation** (MoE-style routing) becomes elementwise gating, which the authors say can act as a soft MoE gate up to a normalization factor.

The paper also notes that $\mathrm{Norm}(AV)\odot U$ looks like a SwiGLU variant [Paper, citing Shazeer, 2020].

### 3.3 Pointwise aggregated attention vs. softmax [Paper, Sec. 3.1, Table 2, App. C]

Softmax normalizes over the whole sequence, which hides the **count** of related prior events. The paper argues that this count is a strong signal of preference intensity (for example, time spent, or the ordering of items for AUC). Softmax is also less robust to non-stationary vocabularies in streaming settings.

**Synthetic experiment** [Paper, App. C]: a Dirichlet-process generator with 20,000 item IDs in 100 categories, 1M records of length 128 (90/10 train/test). The initial 40% of IDs are available at the start, and the rest unlock gradually.


| Architecture              | HR@10     | HR@50     |
| ------------------------- | --------- | --------- |
| Transformers              | .0442     | .2025     |
| HSTU (−$r_{ab}$, softmax) | .0617     | .2496     |
| HSTU (−$r_{ab}$)          | **.0893** | **.3170** |


- [My calc] HSTU (pointwise) vs HSTU (softmax) at HR@10: $(0.0893 - 0.0617)/0.0617 = 44.7\%$, matching the paper's "as large as 44.7%."
- [My calc] HSTU vs Transformers at HR@10: $0.0893 / 0.0442 \approx 2.0$, so "more than 100% relative" is correct.

### 3.4 Sparsity and Stochastic Length [Paper, Sec. 3.2, Eq. 4, Table 3, App. F]

**Ragged attention kernel.** Real user histories have very skewed lengths. The authors wrote a GPU kernel that fuses back-to-back GEMMs over **ragged** (variable-length) sequences, turning attention into grouped GEMMs of varying size. This alone gives **2-5x** throughput [Paper, Sec. 3.2, 4.2].

**Stochastic Length (SL).** SL artificially sparsifies training sequences. Let $N_c = \max_j n_{c,j}$ and $\alpha \in (1,2]$. Each user's sequence is handled as follows:

$$
x_{\text{used}} =
\begin{cases}
(x_i)_{i=0}^{n_{c,j}} & \text{if } n_{c,j} \le N_c^{\alpha/2} \\
(x_{i_k})_{k=0}^{N_c^{\alpha/2}} & \text{if } n_{c,j} > N_c^{\alpha/2}, \text{ w.p. } 1 - N_c^{\alpha}/n_{c,j}^2 \\
(x_i)_{i=0}^{n_{c,j}} & \text{if } n_{c,j} > N_c^{\alpha/2}, \text{ w.p. } N_c^{\alpha}/n_{c,j}^2
\end{cases}
$$

where $(x_{i_k})$ is a subsequence of length $L = N_c^{\alpha/2}$. This reduces attention cost to $O(N_c^\alpha d)$ [Paper, Sec. 3.2]. The idea is that user behavior is temporally repetitive, so a subsequence keeps most of the signal.

**Subsequence selection** [Paper, App. F.1, Table 13]. The authors define $f_i = t_n - t_i$ (time since interaction). They compare three rules:


| Selection                     | Main NE (E-Task) | Consumption NE (C-Task) |
| ----------------------------- | ---------------- | ----------------------- |
| Greedy (smallest $f_i$)       | 0.495            | 0.792                   |
| **Feature-weighted** (chosen) | **0.494**        | **0.789**               |
| Random                        | 0.495            | 0.791                   |


**Sparsity results** [Paper, Table 3, App. F.2 Tables 14-15]. Sparsity is one minus the ratio of average sequence length to the maximum length. $s_2$ is one minus the sparsity of the attention matrix.

Table 3 (30-day history, selected rows):


| $\alpha$    | 1,024 | 2,048 | 4,096 | 8,192 |
| ----------- | ----- | ----- | ----- | ----- |
| 1.6         | 71.5% | 76.1% | 80.5% | 84.4% |
| 1.7         | 56.1% | 63.6% | 69.8% | 75.6% |
| 1.8         | 40.2% | 45.3% | 54.1% | 66.4% |
| 2.0 (no SL) | 3.1%  | 6.6%  | 29.1% | 64.1% |


Table 14 (60-day history, $\alpha=1.6$, $s_2$ column): 89.4%, 92.3%, 94.7%, 97.3% for the four lengths.

**Quality impact** [Paper, Sec. 4.2, Fig. 4]. At $\alpha=1.6$ and length 4096, most sequences shrink to about 776 tokens. Even at 64% to 84% sparsity, NE does not degrade by more than 0.002.

### 3.5 Memory [Paper, Sec. 3.3]

- **Layer memory.** HSTU reduces linear layers outside attention from six to two, and fuses $\phi_1(f_1(\cdot))$, LayerNorm, optional dropout, and the output MLP into single operators.
- **Embedding memory.** [Paper] With a 10B-vocabulary, 512-dim embedding table and Adam in fp32, the optimizer state alone needs about **60 TB**. [My calc: $10^{10} \times 512 \times 12$ bytes $\approx 61$ TB, matching.] The fix is **rowwise AdamW** with optimizer states on **DRAM**, which cuts HBM usage per float from **12 bytes to 2 bytes**.

### 3.6 Inference: M-FALCON [Paper, Sec. 3.4, Fig. 6, App. H]

Ranking must score up to tens of thousands of candidates per request.

- **M-FALCON** (Microbatched Fast Attention Leveraging Cacheable OperatioNs) handles $b_m$ candidates in one forward pass. It modifies the attention masks and $r_{ab}$ so that every candidate's attention is computed exactly as if the candidates were identical. Cross-attention cost falls from $O(b_m n^2 d)$ to $O((n+b_m)^2 d) = O(n^2 d)$ when $b_m$ is small relative to $n$.
- Candidates are split into $\lceil m / b_m \rceil$ microbatches. This allows **encoder-level KV caching** across requests, which reduces tail latency.
- **Result:** a model with **285x more FLOPs** than the DLRM baseline runs at **1.50x** (1,024 candidates) to **2.99x** (16,384 candidates) higher QPS.

## 4. Experiments

### 4.1 Public datasets (multi-pass, full shuffle) [Paper, Sec. 4.1.1, Table 4, App. D, Table 12]

Setup: SASRec is the baseline, using the best recipe from Zhai et al. (2023a). HSTU uses the same layer count and head count as SASRec. HSTU-large uses 4x layers and 2x heads. Metrics are HR@K and NDCG@K over the full item corpus.


| Dataset | Method        | HR@10          | NDCG@10        | NDCG@200       |
| ------- | ------------- | -------------- | -------------- | -------------- |
| ML-1M   | SASRec (2023) | .2853          | .1603          | .2498          |
|         | HSTU          | .3097 (+8.6%)  | .1720 (+7.3%)  | .2606 (+4.3%)  |
|         | HSTU-large    | .3294 (+15.5%) | .1893 (+18.1%) | .2771 (+10.9%) |
| ML-20M  | SASRec (2023) | .2906          | .1621          | .2521          |
|         | HSTU          | .3252 (+11.9%) | .1878 (+15.9%) | .2774 (+10.0%) |
|         | HSTU-large    | .3567 (+22.8%) | .2106 (+30.0%) | .2971 (+17.9%) |
| Books   | SASRec (2023) | .0292          | .0156          | .0350          |
|         | HSTU          | .0404 (+38.4%) | .0219 (+40.6%) | .0450 (+28.6%) |
|         | HSTU-large    | .0469 (+60.6%) | .0257 (+65.8%) | .0508 (+45.1%) |


Additional baselines (Table 12, numbers reused from Klenitskiy & Vasilev, 2023, under sampled softmax with 128 negatives for ML and 512 for Books):


| Dataset | Method   | NDCG@10 vs SASRec |
| ------- | -------- | ----------------- |
| ML-1M   | BERT4Rec | −4.1%             |
| ML-1M   | GRU4Rec  | +2.8%             |
| ML-20M  | BERT4Rec | +5.1%             |
| ML-20M  | GRU4Rec  | +6.7%             |


Key takeaways [Paper]:

- HSTU beats SASRec with the **same** configuration, and scaling it up helps further.
- The authors note this setting is **not** industrial: full shuffle and multi-epoch training are impractical in streaming production.

### 4.2 Industrial streaming, small-scale ablations [Paper, Sec. 4.1.2, Table 5]

Setup: 100B examples (the DLRM-equivalent volume), 64 to 256 H100s per job. Ablation encoders are small: ranking uses $l=3$, $n=2048$, $d=512$; retrieval uses $l=6$, $n=512$, $d=256$. Hyperparameters are grid-searched within those limits. The paper treats **NE differences of 0.001 as significant**, which it says usually corresponds to about **0.5%** topline improvement.


| Architecture              | Retrieval log pplx. | Ranking E-Task NE | Ranking C-Task NE |
| ------------------------- | ------------------- | ----------------- | ----------------- |
| Transformers              | 4.069               | NaN               | NaN               |
| HSTU (−$r_{ab}$, softmax) | 4.024               | .5067             | .7931             |
| HSTU (−$r_{ab}$)          | 4.021               | .4980             | .7860             |
| Transformer++             | 4.015               | .4945             | .7822             |
| HSTU (original rab)       | 4.029               | .4941             | .7817             |
| **HSTU**                  | **3.978**           | **.4937**         | **.7805**         |


Observations [Paper]:

- Standard Transformers suffered **loss explosions** in ranking even with lower learning rates and pre-norm.
- Softmax-based HSTU and Transformers needed learning rates about **10x lower**, for stability.
- HSTU beats Transformer++ (RoPE, SwiGLU) at **1.5x to 2x** faster wall-clock and with **50% less HBM**.

### 4.3 Encoder efficiency [Paper, Sec. 4.2, Fig. 4-5]

- **Setup:** $d=512$, $h=8$, $d_{qk}=64$, bfloat16, NVIDIA H100, sequence lengths 1,024 to 8,192, with SL applied during training. Baseline: FlashAttention-2 Transformers.
- **Result:** HSTU is up to **15.2x** faster in training and up to **5.6x** faster in inference.
- Transformers at length 8192 show about 121 ms latency in Figure 5c (read from the chart; not stated in the text).

### 4.4 GRs vs. DLRMs in production [Paper, Sec. 4.3, Table 6, Table 7]

**Retrieval (offline HR@K and online A/B):**


| Method                    | HR@100    | HR@500    | Online E-Task | Online C-Task |
| ------------------------- | --------- | --------- | ------------- | ------------- |
| DLRM (baseline)           | 29.0%     | 55.5%     | +0%           | +0%           |
| DLRM (GR's features only) | 28.3%     | 54.3%     | –             | –             |
| GR (content-based only)   | 11.6%     | 18.8%     | –             | –             |
| GR (interactions only)    | 35.6%     | 61.7%     | –             | –             |
| **GR (new source)**       | **36.9%** | **62.4%** | **+6.2%**     | **+5.0%**     |
| GR (replace source)       | –         | –         | +5.1%         | +1.9%         |


**Ranking (offline NE, lower is better; online % change):**


| Method                                 | Offline NE E-Task | Offline NE C-Task | Online E-Task | Online C-Task |
| -------------------------------------- | ----------------- | ----------------- | ------------- | ------------- |
| DLRM (production)                      | .4982             | .7842             | +0%           | +0%           |
| DLRM (DIN + DCN, published techniques) | .5053             | .7899             | –             | –             |
| DLRM (GR's features only)              | .5053             | .7925             | –             | –             |
| GR (interactions only)                 | .4851             | .7903             | –             | –             |
| **GR**                                 | **.4845**         | **.7645**         | **+12.4%**    | **+4.4%**     |


What the paper says:

- Feeding GR's raw features to DLRMs degrades them a lot, which the authors read as GRs capturing those features through the architecture.
- Interaction-only GRs (the usual sequential-recommender setup) do worse than full GRs. The paper's text reads the gap as 2.6% NE in C-Task.
- Content-only models (including LM-style content features) are far behind, which the authors read as evidence that high-cardinality user actions matter.

### 4.5 Scaling laws [Paper, Sec. 4.3.1, Fig. 6-7]

Scaling-up method:

- **DLRM baselines:** scaled with Transformers, DHEN, and a residual DCN variant in ranking. Hidden sizes, embedding dims, and layer counts in retrieval.
- **GRs:** scaled through HSTU residual layers, sequence length, embedding dim, and number of heads. Also the number of retrieval negatives.

Fitted trends from Figure 7 (compute $C$ in PetaFLOPs/day; log-linear form $L = a + b \ln C$):


| Metric           | Fit                               | Direction        |
| ---------------- | --------------------------------- | ---------------- |
| Retrieval HR@100 | $L = .15 + .0195 \ln C$           | higher is better |
| Retrieval HR@500 | $L = .395 + .0212 \ln C$          | higher is better |
| Ranking NE       | $L = .549 - 5.3\text{E-}03 \ln C$ | lower is better  |


- [My calc] Per 10x compute: HR@100 rises by $0.0195 \times \ln 10 \approx 0.045$ (about **4.5 points**); NE falls by $0.0053 \times \ln 10 \approx 0.012$.
- DLRMs **plateau** in quality, while GRs keep improving across roughly three orders of magnitude (1,000 to 100,000 PetaFLOPs/day).
- The largest GR tested is 8,192 sequence length, 1,024 embedding dim, and 24 HSTU layers. Its normalized compute (over 365 days, streaming) is close to GPT-3 and LLaMA-2 training compute [Paper, Fig. 1].
- GRs reach **1.5 trillion** parameters, while DLRMs saturate around **200 billion**.
- The authors say sequence length matters more in GRs than in language models, and that it should be scaled alongside the other parameters.

## 5. Related Work [Paper, Sec. 5, App. B]

- **Sequential recommenders** (GRU4Rec, SASRec, BERT4Rec, S3Rec) use one homogeneous item sequence and are mostly **target-independent**: the user representation is built without knowing the candidate. They are **discriminative**: they model $p(\Phi_i \mid \Phi_0, a_0, \dots)$.
- **Industrial DLRM sequence modules** (DIN, BST, TWIN, TransAct) are **target-aware** but use short sequences: 20 (BST), 100 (TransAct), 1,000 (DIN), versus up to 8,192 here.
- **Efficient attention** (factorized, low-rank, linear attention, state spaces) and **hardware-aware attention** (FlashAttention and relatives) are the background for HSTU's kernel.
- **LLMs for recommendation** (TALLRec, zero-shot rankers, text-based sequential recommendation) are mostly low-data work. The authors note LLMs had not beaten collaborative filtering on MovieLens at large scale [citing Hou et al., 2024].
- **Stochasticity in depth** (Huang et al., 2016) inspired SL as stochasticity in the length dimension.

Table 10 of the paper (App. B.2) categorizes the approaches by input, output, architecture, and training. GRs are the only entry that is **target-aware** and **causal autoregressive** with self-attention, and that trains in a **single pass**.

## 6. Generative Modeling Beyond Ranking [Paper, App. B.2, Table 11, Fig. 8]

The authors define the joint distribution over interleaved content and actions:

$$
p(\Phi_0, a_0, \Phi_1, a_1, \dots, \Phi_{n_c-1}, a_{n_c-1})
$$

Two training tasks follow from it:

- **Next action token** prediction: this is the ranking setting in Table 1.
- **Next content token** prediction: similar to retrieval, but on the interleaved sequence.

The authors say this enables sampling **sequences** of items via beam search, which could replace listwise methods such as DPPs and RL. **They leave this for future work.** The paper does not test it.

## 7. Appendices (Summary)

- **A. Notation** (Tables 8-9): symbols for features ($E, F, G, H$), time series, attention shape ($Q, K \in \mathbb{R}^{h\times N\times d_{qk}}$, $U \in \mathbb{R}^{h\times N\times d_v}$), and HSTU hyperparameters.
- **B. Background**: sequential recommenders in academia vs. industry, and the three limits of prior work (ignoring non-interaction features; target-independent user representations; discriminative formulation).
- **C. Synthetic data**: the Dirichlet-process experiment used for the softmax-vs-pointwise comparison (Table 2).
- **D. Public datasets**: adds GRU4Rec and BERT4Rec (Table 12).
- **E. DLRM baselines**: ranking uses about 1,000 dense and 50 sparse features, plus MoE, DCN variants, DIN-style target-aware attention, and residual connections. Retrieval is a two-tower model with mixed in-batch and out-of-batch sampling. The paper says the "DLRM (DIN+DCN)" setup is a public-technique proxy that is 0.71% (E-Task) and 0.57% (C-Task) worse in NE than production.
- **F. Stochastic Length**: subsequence selection (F.1), sparsity definitions and tables (F.2), and comparison with length-extrapolation methods (F.3). In F.3 the authors compare SL with NTK-aware RoPE and NTK-by-parts (on an HSTU-RoPE variant), and with relative-bias clamping (on HSTU). The paper says SL "significantly outperforms" these methods.
- **G, H**: grouped-GEMM kernel details and M-FALCON details. These sections were **not in the source text I received**, so I have not summarized them.
- **Impact statement**: privacy (reducing reliance on heterogeneous features), reduced clickbait and misinformation through long-term outcome attribution, and lower carbon cost through scaling-law planning.

## 8. Formula Cheat Sheet

$$
U, V, Q, K = \mathrm{Split}\bigl(\phi_1(f_1(X))\bigr)
$$

$$
A(X)V(X) = \phi_2\bigl(Q K^\top + r_{ab}^{p,t}\bigr) V, \qquad \phi_2 = \mathrm{SiLU}\ \text{(no softmax)}
$$

$$
Y(X) = f_2\bigl(\mathrm{Norm}(A(X)V(X)) \odot U(X)\bigr)
$$

$$
\text{Ranking: } p(a_{i+1}\mid \Phi_0,a_0,\dots,\Phi_{i+1}) \qquad \text{Retrieval: } p(\Phi_{i+1}\mid u_i)
$$

$$
\text{Generative training cost: } O(N^2 d + N d^2) \quad\text{vs.}\quad \text{impression-level } O(N^3 d + N^2 d^2)
$$

$$
\text{SL attention cost} = O(N_c^{\alpha} d), \qquad \alpha\in(1,2]
$$

$$
\text{Scaling fits: } L_{\text{HR@100}} = .15 + .0195\ln C,\quad L_{\text{HR@500}} = .395 + .0212\ln C,\quad L_{\text{NE}} = .549 - .0053\ln C
$$

$$
\text{Cross-attention with M-FALCON: } O(b_m n^2 d) \to O\bigl((n+b_m)^2 d\bigr)
$$

## 9. Inconsistencies and Caveats in the Paper

1. **"Up to 65.8%" is not reproducible from the rounded table.** The table gives HSTU-large NDCG@10 = .0257 and SASRec = .0156. Their ratio is about **+64.7%**. With the rounding range of the displayed values, the maximum possible is about **+65.6%**. The unrounded numbers may differ. [My calc]
2. **"2.6%" NE gap is probably an absolute difference.** For the C-Task, $0.7903 - 0.7645 = 0.0258$. Relative to 0.7903 that is about **3.3%**. The paper uses absolute NE differences multiplied by 100 throughout (for example, the DLRM baseline gap of "0.71%" is $0.5053 - 0.4982 = 0.0071$). [My calc]
3. **Two thresholds for "significant."** The paper calls a 0.001 NE change significant (about 0.5% topline). It then accepts SL with NE degradation up to **0.002** as negligible. By the paper's own standard, 0.002 is about twice the significant threshold. [Paper, Sec. 4.1.2, 4.2]
4. **"Power law" vs. the fitted form.** The fits in Figure 7 are linear in $\ln C$. That is a log-linear (semi-log) relationship. A power law in compute would be linear in $\ln(\text{loss})$ against $\ln C$. The data span about three orders of magnitude, so the difference matters for extrapolation. [My reading]
5. **The 1.5 trillion parameter count is mostly embeddings.** A 24-layer HSTU at $d = 1024$ has roughly $5d^2 \approx 5$M parameters per layer, so about **0.1 to 0.2B** non-embedding parameters in total. The trillion-scale count is dominated by sparse embedding tables. The title's "trillion-parameter sequential transducers" therefore refers mainly to embedding capacity. [My calc, rough]
6. **SASRec is not the best baseline on NDCG in every case.** Table 12 shows GRU4Rec beating SASRec on NDCG@10 for both ML datasets. The text says SASRec "remains one of the most competitive approaches," which is true but incomplete. [Paper, Table 12]
7. **Cross-paper baseline numbers.** The BERT4Rec and GRU4Rec results come from another paper with a sampled-softmax setup. They are not rerun here.
8. **Deployed configuration not stated.** The paper gives the largest tested configuration (8192 length, 1024 dim, 24 layers) but not the configuration of the production model, which matters for judging the 285x FLOPs and 12.4% numbers.
9. **Single runs, no confidence intervals.** The paper reports point estimates. NE differences of 0.001 are called significant without error bars or seeds.
10. **Comparisons use different features.** GRs use fewer, raw features. DLRMs use far more handcrafted features. The paper shows DLRMs degrade when given GR's features, but the production comparison still mixes feature sets, model sizes, and tuning effort (the DLRM settings reflect "hundreds of people over multiple years," per the paper). This makes the comparison hard to attribute to one cause. [My reading]
11. **Reproducibility.** Industrial data, the production DLRM, and the deployed configuration are not public. The public-dataset results (ML-1M, ML-20M, Books) are the reproducible part. The paper links a repository.
12. **Privacy framing.** The impact statement says fewer heterogeneous features make the system more privacy-friendly. Long per-user action sequences are still personal data, so this claim needs a separate privacy analysis. [My reading]

## 10. Practical Takeaways

- **Model the user as a sequence of interleaved content and actions**, and put the target inside the attention. This is target-aware ranking.
- **Test softmax vs. pointwise attention** for your data if the count or intensity of past events matters. The paper's synthetic and ablation results both favor pointwise.
- **Sparsify long histories with a weighted subsequence rule** (recency-weighted), and check NE on a held-out set at each sparsity level.
- **Emit training examples per session**, not per impression, to get the $O(N)$ training saving.
- **Use rowwise optimizers with CPU/DRAM-resident state** for very large embedding tables.
- **Plan inference around candidate counts.** Microbatching with a shared KV cache is what makes the large model affordable at tens of thousands of candidates.

## 11. Glossary

- **DLRM**: deep learning recommendation model. The industrial baseline, with many hand-built features.
- **GR (Generative Recommender)**: this paper's formulation, which treats ranking and retrieval as sequence-to-sequence transduction.
- **HSTU**: Hierarchical Sequential Transduction Unit. The encoder introduced here.
- **Pointwise aggregated attention**: attention with a pointwise nonlinearity (SiLU) in place of softmax.
- **Target-aware attention**: attention in which the candidate item is part of the input, so interaction happens early.
- **Stochastic Length (SL)**: training-time subsampling of long sequences, with probability depending on length.
- **M-FALCON**: microbatched candidate scoring with shared cached computation.
- **NE (Normalized Entropy)**: log loss normalized by the entropy of the base rate. Lower is better.
- **HR@K**: hit rate, the fraction of test items that appear in the top K.
- **NDCG@K**: normalized discounted cumulative gain at K, which rewards placing hits near the top.
- **E-Task / C-Task**: the main engagement event and the main consumption event in multi-task ranking.
- **Sampled softmax**: a training loss that uses a random subset of negatives per example.
- **Grouped GEMM**: a batch of matrix multiplications with different shapes, computed in one kernel launch.
- **Dirichlet process**: a "rich-get-richer" sampling process, used here to generate synthetic streaming data.

## 12. Source

- Zhai, J., Liao, L., Liu, X., Wang, Y., Li, R., Cao, X., Gao, L., Gong, Z., Gu, F., He, M., Lu, Y., & Shi, Y. *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations.* arXiv:2402.17152v3, ICML 2024 (PMLR 235).
- Code: [https://github.com/facebookresearch/generative-recommenders](https://github.com/facebookresearch/generative-recommenders)
- Key references: Vaswani et al. (2017, Transformers); Dao et al. (2022, FlashAttention); Dao (2023, FlashAttention-2); Kang & McAuley (2018, SASRec); Sun et al. (2019, BERT4Rec); Hidasi et al. (2016, GRU4Rec); Mudigere et al. (2022, DLRM co-design); Zhou et al. (2018, DIN); Wang et al. (2021, DCN V2); Zhang et al. (2022, DHEN); Peng et al. (2024, YaRN/NTK-by-parts); Press et al. (2022, ALiBi); Kaplan et al. (2020, scaling laws).

