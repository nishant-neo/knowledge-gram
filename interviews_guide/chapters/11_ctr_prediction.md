---
title: "11 - CTR Prediction"
tags: [interviews, ctr, ranking, recommendation, ads, feature-interactions, calibration, embeddings]
---

# 11. CTR prediction

[Contents](../README.md) | [Previous: Learning to rank](./10_learning_to_rank.md) | [Next: CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)

> *A click model is a contract with the auction: the ranking can be wrong by a little, the probability cannot.*

## Why this matters at Staff and Principal level

CTR prediction looks like the most solved problem in applied ML: binary labels, cross-entropy, a few billion rows a day. That surface simplicity is exactly why it is such a good discriminator. Every candidate can name DeepFM and DIN. Very few can explain why a 0.1% normalized-entropy gain is worth a quarter of engineering, why the model that won offline lost online, why a 10x larger embedding table bought nothing, or why the probability coming out of the model must be correct in absolute terms when it feeds an auction, a multi-objective blend, or a budget pacer.

At Staff level the questions stop being about architectures and start being about the system the architecture lives in: the data pipeline that produces labels with delays and position bias, the training loop that runs continuously against a moving distribution, the embedding tables that are terabytes and dominate cost, the calibration layer that the auction depends on, and the serving path that must score a thousand candidates in tens of milliseconds. A Staff candidate knows where the last three percent of NE came from in a real system, and it was rarely the interaction layer.

At Principal level the questions become about bets. Should the org move from CPU parameter servers to GPU-resident embedding sharding? Is the next unit of quality in dense compute (scaling-law style architectures), in longer user sequences, or in fresher training? How do you build an evaluation and launch process that stops a miscalibrated model from overspending a billion dollars of advertiser budget? Where candidates plateau is the inability to connect a modelling choice to its economic consequence, and to reason about which levers have diminishing returns in a specific system.

The interviewer should use this chapter to probe three layers in order: mechanism (can you derive it), system (can you run it), economics (can you prioritise it). Candidates who are strong at the first and silent on the third are Senior, regardless of years.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism depth | Explains FM, DCN, DIN correctly; implements one | Derives FM trick, cross-layer polynomial degree, recalibration formula; knows failure modes of each | Knows which mechanisms matter at which scale and can predict where returns diminish |
| Metrics | Uses AUC and log-loss | Uses NE, GAUC, calibration by slice; explains offline-online gaps | Designs the metric stack and launch gates that tie model metrics to revenue and advertiser outcomes |
| Data and training | Trains on a static dataset | Owns continual training, staleness, feature freshness, delayed labels, downsampling | Sets freshness, retention and data-platform strategy across teams |
| Scale | Fits model on a few GPUs | Designs embedding compression, sharding and sparse optimizers within a budget | Decides hardware and platform direction (CPU PS vs GPU sharding), multi-year cost curves |
| Production judgement | Ships a model behind an A/B test | Anticipates calibration drift, feedback loops, position bias, guardrails | Builds organisation-wide safety nets and post-mortem culture around ranking models |

## Primer: what you must own

This primer covers click-through-rate (CTR) prediction: estimating the probability that a user clicks an item or ad, accurately enough that the number itself can be trusted by an auction or a feed blender. It moves from the loss and the metrics, through the classic sparse models (logistic regression, hashing, factorization machines), to deep interaction layers, user-behaviour attention, and the infrastructure that makes billion-row embedding tables trainable and fresh. It closes with the production concerns that separate a paper model from a launched one: calibration, downsampling correction, position bias, freshness and scaling. Each section starts with the idea in one sentence, builds intuition with a small numeric example, and only then introduces the formulas.

### 1. The problem and the loss

**The idea in one sentence.** CTR prediction outputs a *probability* of a click, and we train it with log-loss because log-loss is minimised only when the predicted probability equals the true one.

**Building intuition.** Every time an ad or item is shown, that is an **impression**. Each impression comes with features $x$: who the user is, what the item is, the context (time, device, surface), and **cross features** that combine two of these (for example "user country paired with ad language"). The label $y$ is 1 if the user clicked and 0 if not. The model must output $p(y=1 \mid x)$, the probability of a click given those features.

The model first produces a raw score called a **logit**, $z = f_\theta(x)$, where $f_\theta$ is the network with parameters $\theta$. The sigmoid function squashes the logit into a probability:

$$
\hat p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Here $\hat p$ is the predicted click probability and $e$ is Euler's number. A logit of 0 gives 0.5; a logit of $-3.89$ gives about 0.02.

Training uses **log-loss** (binary cross-entropy), averaged over $N$ impressions:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \big[ y_i \log \hat p_i + (1-y_i)\log(1-\hat p_i) \big].
$$

Here $y_i \in \{0, 1\}$ is the click label of impression $i$ and $\hat p_i$ is the model's prediction for it. Only one of the two terms is active per row: for a click, the loss is $-\log \hat p_i$; for a non-click, it is $-\log(1-\hat p_i)$.

A worked example. Suppose the model predicts $\hat p = 0.02$.

- If the user clicks, the loss is $-\ln 0.02 = 3.91$.
- If the user does not click, the loss is $-\ln 0.98 = 0.020$.

Clicks are rare, so most rows contribute tiny losses, and the occasional click the model did not expect contributes a large one.

**Why log-loss and not a ranking loss.** Log-loss is a **strictly proper scoring rule**: its expected value is minimised *exactly* at the true conditional probability, and nowhere else. If the true click rate for some $x$ is 3%, predicting 3% gives the lowest expected loss; predicting 2% or 4% does strictly worse. This is the deep reason the industry uses it.

The reason the magnitude matters is that downstream systems use the number directly. Ads auctions rank by **expected cost per mille** (eCPM, expected revenue per thousand impressions):

$$
\text{eCPM} = \text{bid} \times \hat p_{\text{ctr}} \times 1000
$$

Here "bid" is what the advertiser pays per click and $\hat p_{\text{ctr}}$ is the predicted CTR. For conversion goals, the formula also multiplies in a predicted conversion rate (pCVR). Take ad A with a bid of USD 2 and pCTR 0.015: eCPM is $2 \times 0.015 \times 1000 = 30$. Ad B bids USD 3 with pCTR 0.008: eCPM is 24. Ad A wins. If the model over-predicted B's CTR by a factor of 1.5 (0.012 instead of 0.008), B's eCPM would be 36 and it would wrongly win, and the advertiser would be charged based on a wrong number. Multi-objective feeds have the same need: they combine calibrated probabilities from several heads (click, like, share), and that blend only makes sense if each head's number means what it says.

A ranking loss would give you correct order within a request and garbage magnitudes across requests.

The diagram below shows how the predicted probability flows into the decisions that consume it.

```mermaid
flowchart LR
    A[Impression features] --> B[CTR model]
    B --> C[Logit]
    C --> D[Sigmoid gives pCTR]
    D --> E[Ads auction: bid times pCTR]
    D --> F[Feed blender: weighted sum of heads]
    E --> G[Winner and price]
    F --> H[Final ranking]
```

**Why it matters in practice.** Because the probability is spent as money in an auction, a CTR model is judged on two separate axes: does it rank well, and is its number correct? The next section introduces the metrics for each.

### 2. Normalized entropy and calibration metrics

**The idea in one sentence.** Normalized entropy (NE) divides log-loss by the log-loss of a model that always predicts the average CTR, so a single number tells you how much better than "just guess the base rate" you are.

**Building intuition.** Raw log-loss depends heavily on the base CTR. A surface with 10% CTR naturally has a much higher log-loss than one with 1% CTR, even for an equally good model. So if Monday's log-loss is 0.08 and Tuesday's is 0.09, you cannot tell whether the model got worse or the traffic changed. The fix is to compare against the dumbest sensible baseline: always predict the average CTR $\bar p$.

**Normalized entropy**, popularised by the Facebook ads paper (He et al., 2014), divides the model's log-loss by the entropy of the background CTR $\bar p$:

$$
\text{NE} = \frac{-\frac{1}{N}\sum_i \big[y_i\log\hat p_i + (1-y_i)\log(1-\hat p_i)\big]}{-\big[\bar p\log\bar p + (1-\bar p)\log(1-\bar p)\big]}.
$$

The numerator is the log-loss from Section 1. The denominator is the log-loss you would get by predicting $\bar p$ for every impression, where $\bar p$ is the empirical CTR of the evaluation data.

A worked example. The base CTR is $\bar p = 0.02$. The denominator is

$$
-\big[0.02 \ln 0.02 + 0.98 \ln 0.98\big] = 0.02 \times 3.912 + 0.98 \times 0.0202 = 0.0782 + 0.0198 = 0.0980.
$$

If the model's log-loss on the same data is 0.0784, then $\text{NE} = 0.0784 / 0.0980 = 0.80$. The model removes about 20% of the uncertainty that the base rate leaves.

**How to read NE.**

- NE $=1$ means "no better than predicting the base rate". Lower is better.
- It makes numbers comparable across days and surfaces whose base CTR differs, which raw log-loss does not.
- Typical mature ads models sit at NE 0.75 to 0.85.
- A 0.1% *relative* NE improvement (for example 0.8000 to 0.7992) is often launch-worthy in large ads systems, because it translates into revenue at the auction.

**Calibration is measured separately.** NE mixes ranking quality and calibration into one number. To check calibration on its own, teams use:

- The ratio $\sum_i \hat p_i / \sum_i y_i$, overall and per slice. If the model predicts 1,150 clicks in total for a slice and 1,000 actually happen, the ratio is 1.15: the model over-predicts by 15% there. A perfectly calibrated model has ratio 1.
- **Expected calibration error** (ECE) on bucketed predictions: group predictions into buckets (for example 0 to 1%, 1 to 2%, and so on), compare the average prediction with the observed CTR in each bucket, and average the gaps weighted by bucket size.

**A common confusion.** A good NE does not guarantee good calibration on every slice. A model can be calibrated on average while being 30% off for one advertiser or one placement. Section 12 covers how to fix that.

### 3. AUC and GAUC: measuring ranking quality

**The idea in one sentence.** AUC asks "how often is a random click scored above a random non-click", and GAUC asks the same question only *within* each user, which is the comparison the product actually makes.

**Building intuition.** **AUC** (area under the ROC curve) measures ranking quality across all pairs of positives and negatives in the evaluation set: it is the fraction of (click, non-click) pairs where the click got the higher score. It is invariant to any monotone transform of the scores, so doubling every score or squaring it leaves AUC unchanged. That has two consequences:

- AUC is blind to calibration. A model that predicts 10x the true CTR everywhere can have perfect AUC.
- Global AUC rewards ranking user A's items against user B's items, which the system never does. A feed only ever ranks candidates *for one user in one request*.

A worked example shows the trap. User A is a heavy clicker; user B rarely clicks.

| User | Item scores and labels | Per-user AUC |
| --- | --- | --- |
| A | 0.30 click, 0.25 click, 0.20 no click | 1.0 (both clicks above the non-click) |
| B | 0.05 no click, 0.03 no click, 0.02 click | 0.0 (the click is ranked last) |

Global AUC pools everything: clicks {0.30, 0.25, 0.02}, non-clicks {0.20, 0.05, 0.03}. Of the 9 pairs, the two A clicks beat all 3 non-clicks (6 pairs) and B's click beats none, so global AUC is $6/9 = 0.67$. But within B's feed, ranking is completely wrong. The model scored well globally mostly because it learned that user A clicks more than user B.

**GAUC** (group AUC, introduced in Taobao's display-ads work by Zhu et al., 2017, and used in DIN) averages per-user (or per-request) AUC, weighted by impressions or clicks, and drops groups with only one class (a user with no clicks has no pairs to compare):

$$
\text{GAUC} = \frac{\sum_u w_u \,\text{AUC}_u}{\sum_u w_u}.
$$

Here $u$ indexes users (or requests), $\text{AUC}_u$ is the AUC computed only on that user's impressions, and $w_u$ is that user's weight, typically their impression or click count. In the example, both users have 3 impressions, so GAUC $= (3 \times 1.0 + 3 \times 0.0)/6 = 0.5$: the model is no better than random at the job it is actually used for, half the time.

**Why it matters in practice.** GAUC tracks online ranking quality far better than global AUC when user features dominate the score, because global AUC can improve simply by learning that heavy clickers click.

| Metric | Measures | Sensitive to calibration | Main pitfall |
| --- | --- | --- | --- |
| Log-loss | Probability quality | Yes | Not comparable across base rates |
| NE | Log-loss relative to base rate | Yes | Mixes ranking and calibration |
| Calibration ratio, ECE | Whether magnitudes are right | Yes, only that | Says nothing about ranking |
| AUC | Global pairwise ranking | No | Rewards cross-user ranking |
| GAUC | Within-user ranking | No | Ignores single-class groups |

### 4. Logistic regression and FTRL-Proximal

**The idea in one sentence.** Before deep learning, CTR models were huge sparse logistic regressions, and the trick that made them work was giving every feature its own learning rate.

**Building intuition.** Represent each impression as a very long vector of mostly zeros: one coordinate for every possible user ID, ad ID, country, hour, and so on (**one-hot** encoding), plus coordinates for hand-crafted **crosses** such as "country=FR and ad_language=fr". Logistic regression (LR) learns one weight per coordinate and adds up the weights of the coordinates that are switched on. The vector may have billions of coordinates, but each impression switches on only a few hundred.

The pre-deep-learning workhorse (and still a strong baseline) is exactly this: sparse logistic regression on one-hot features and hand-crafted crosses, trained with **FTRL-Proximal** (Follow The Regularized Leader; McMahan et al., 2013). FTRL gives two things:

- **L1-induced sparsity.** An L1 penalty pushes many weights to exactly zero, so the model stores only the useful ones. That matters when there are billions of candidate features.
- **Per-coordinate learning rates**, of the AdaGrad form:

$$
\eta_{t,i} = \frac{\alpha}{\beta + \sqrt{\sum_{s\le t} g_{s,i}^2}}.
$$

Here $\eta_{t,i}$ is the learning rate for coordinate $i$ at step $t$, $g_{s,i}$ is the gradient of coordinate $i$ at an earlier step $s$, and $\alpha$ and $\beta$ are tuning constants. The more (and larger) gradients a coordinate has received, the smaller its step becomes.

A worked example with $\alpha = 0.1$ and $\beta = 1$:

- A head feature, such as "country=US", has accumulated $\sum g^2 = 10{,}000$. Its rate is $0.1 / (1 + 100) \approx 0.001$.
- A tail feature, such as a new advertiser's ID, has seen one gradient with $g^2 = 1$. Its rate is $0.1 / (1 + 1) = 0.05$, fifty times larger.

**Why it matters in practice.** Per-coordinate rates matter because feature frequencies span eight orders of magnitude. A global rate either fries the head (too large: the frequent features bounce around) or starves the tail (too small: rare features barely move from zero).

### 5. The hashing trick and feature crosses

**The idea in one sentence.** Instead of keeping a dictionary from feature strings to indices, hash each string into a fixed number of buckets, and accept that some features will share a bucket.

**Building intuition.** A dictionary of every user ID, ad ID and cross ever seen needs a service to maintain it, grows without bound, and has no slot for an ID that appears for the first time during serving. **The hashing trick** (Weinberger et al., 2009) maps a feature string $s$ to bucket $h(s) \bmod m$, where $h$ is a hash function and $m$ is the number of buckets. It gives:

- a fixed memory footprint,
- no dictionary service,
- graceful handling of unseen IDs (they simply hash somewhere).

The cost is **collisions**: two unrelated features landing in the same bucket and sharing a weight.

**How often collisions happen.** With $n$ distinct active features and $m$ buckets, a given feature shares its bucket with no other feature with probability

$$
\left(1-\frac{1}{m}\right)^{n-1}\approx e^{-n/m}.
$$

Each of the other $n-1$ features independently misses our bucket with probability $1 - 1/m$; the approximation holds when $m$ is large.

- At $m=n$, $e^{-1} = 0.37$, so 63% of features collide with something.
- At $m = 10n$, $e^{-0.1} = 0.905$, so about 9.5% still collide.

**Why 63% is usually not a disaster.** This sounds catastrophic and usually is not, because traffic is heavy-tailed. The head features that carry most of the loss usually collide with tail features whose gradients are small, so the shared weight is dominated by the head feature and stays roughly right for it.

**Where it does hurt.** The damage is concentrated where you can least afford it in some products: new items and new advertisers, which live in the tail and get polluted by unrelated head IDs. A brand-new ad that shares a bucket with a popular one inherits that ad's weight and is mispriced on day one. That is why ads systems that care about cold-start often move to collisionless tables with frequency-based admission (Monolith; Liu et al., 2022), covered in Section 10.

**Feature crosses.** LR adds weights independently, so it cannot express "this pair together behaves differently". **Feature crosses** encode such interactions explicitly: `user_country x ad_language`, `query_token x ad_category`. A French user seeing a French-language ad is very different from a French user seeing a Japanese-language ad, and only a cross can capture that in LR.

Explicit crosses are **memorisation**: they work brilliantly for frequent pairs and not at all for unseen ones. A pair that never appeared in training has a weight of zero. Everything that follows is a story about getting **generalisation** to unseen pairs without losing memorisation of frequent ones.

The diagram below shows that story as an evolution of model families.

```mermaid
flowchart LR
    A[Sparse LR with hand-crafted crosses] -->|memorises frequent pairs| B[Factorization machines]
    B -->|shared factors generalise to unseen pairs| C[Field-aware FM]
    B --> D[Deep models with embeddings]
    D --> E[Wide and Deep, DeepFM]
    D --> F[DCN-v2, AutoInt, DLRM]
    F --> G[Scalable stacks: DHEN, Wukong]
```

### 6. Factorization machines and the O(kn) trick

**The idea in one sentence.** A factorization machine gives every feature a short vector and scores each pair of features by the dot product of their vectors, so a pair never seen together still gets a sensible weight.

**Building intuition.** Think of each feature as having a small "personality profile" of $k$ numbers. "country=FR" might score high on a "Francophone" dimension; "ad_language=fr" would too. Their dot product is large, so the pair gets a large interaction weight, even if that exact pair was rare in training, because each feature learned its profile from all the *other* features it appeared with.

A degree-2 **factorization machine** (FM; Rendle, 2010) models

$$
\hat y(x) = w_0 + \sum_{i=1}^{n} w_i x_i + \sum_{i=1}^{n}\sum_{j=i+1}^{n} \langle v_i, v_j\rangle x_i x_j,
$$

with $v_i\in\mathbb{R}^k$. Here $w_0$ is a global bias, $w_i$ is the linear weight of feature $i$ (exactly as in LR), $x_i$ is the value of feature $i$ (usually 0 or 1), $v_i$ is the $k$-dimensional factor vector of feature $i$, and $\langle v_i, v_j\rangle$ is their dot product. The pairwise weight is *factorised* into two vectors instead of being a free parameter, so a pair never seen together still gets a sensible weight if each feature was seen with others. The output $\hat y$ is a logit; apply the sigmoid for a probability.

**The cost problem.** Naively the pairwise term costs $O(kn^2)$: every pair, times a $k$-dimensional dot product. The trick rewrites it:

$$
\sum_{i<j}\langle v_i,v_j\rangle x_ix_j
= \frac{1}{2}\left[\sum_{i}\sum_{j}\langle v_i,v_j\rangle x_ix_j - \sum_i \langle v_i,v_i\rangle x_i^2\right]
= \frac{1}{2}\sum_{f=1}^{k}\left[\Big(\sum_{i} v_{i,f}x_i\Big)^2 - \sum_i v_{i,f}^2x_i^2\right].
$$

Step by step:

1. **First equality.** The full double sum over all $i$ and $j$ counts each unordered pair twice (once as $(i,j)$, once as $(j,i)$) and also includes the diagonal $i=j$. Subtract the diagonal and halve, and you get the sum over $i<j$.
2. **Second equality.** Write the dot product as a sum over the $k$ factors, $\langle v_i, v_j\rangle = \sum_f v_{i,f} v_{j,f}$, and swap the order of summation. For each factor $f$, the double sum $\sum_i\sum_j v_{i,f}x_i\,v_{j,f}x_j$ is simply $\big(\sum_i v_{i,f}x_i\big)^2$.

Here $v_{i,f}$ is the $f$-th coordinate of $v_i$.

A worked example with $k=1$ and three active features ($x=1$) whose factors are $v = 1, 2, 3$:

- Direct: $1\cdot 2 + 1\cdot 3 + 2\cdot 3 = 11$.
- Trick: $(1+2+3)^2 = 36$, minus squares $1 + 4 + 9 = 14$, gives $22$, halved is $11$.

Same answer, but the trick only made one pass over the features.

**The resulting cost.** Each of the $k$ factors needs one pass over the non-zero features, so the cost is $O(k\,\bar n)$ with $\bar n$ the number of non-zeros, usually 50 to 500 in practice. With $\bar n = 200$ and $k = 16$, the naive form needs $19{,}900$ pairs times 16, about 318,000 multiply-adds; the trick needs about $2 \times 200 \times 16 = 6{,}400$, roughly 50 times fewer.

**Field-aware FM.** Features belong to **fields** (user ID, ad ID, country, hour). Plain FM uses one vector per feature for all partners. **FFM** (Juan et al., 2016) gives every feature one vector per *field* it interacts with, and scores a pair as $\langle v_{i,f_j}, v_{j,f_i}\rangle$. Here $f_j$ is the field of feature $j$, so $v_{i,f_j}$ is feature $i$'s vector specialised for talking to field $f_j$. The intuition: how a user ID interacts with an ad category may need a different profile from how it interacts with the hour of day.

| Model | Parameters for pairwise term | Inference cost |
| --- | --- | --- |
| FM | $n \cdot k$ | $O(k\,\bar n)$ via the trick |
| FFM | $n \cdot F \cdot k$ | $O(\bar n^2 k)$, no linear-time trick |

Here $F$ is the number of fields. With $n = 10^6$ features, $F = 40$ fields and $k = 8$, FFM needs $3.2 \times 10^8$ factor parameters. FFM won several Kaggle CTR competitions, but because of these costs it largely gave way in production to deep models that learn field-specific interactions through projections.

### 7. The deep interaction zoo, in one picture

**The idea in one sentence.** Almost every production deep CTR model is the same pipeline (embeddings, an interaction layer, an MLP, calibration), and most research papers just change the interaction layer.

**Building intuition.** Deep CTR models replace the FM factor vectors with learned **embeddings**: each sparse ID is looked up in a table and becomes a dense vector. Dense numeric features (counts, ratios) go through a small "bottom" MLP. Then something must combine them so that the model can learn which features matter *together*. That combining step is the **interaction layer**. The diagram below is the shared skeleton.

```mermaid
flowchart LR
  A[Sparse IDs] --> B[Embedding lookup]
  C[Dense features] --> D[Bottom MLP]
  B --> E[Interaction layer]
  D --> E
  E --> F[Top MLP]
  F --> G[Logit]
  G --> H[Calibration]
  H --> I[pCTR]
```

Almost every production CTR model is this diagram. The research literature mostly varies the box labelled interaction layer:

- **Wide & Deep** (Cheng et al., 2016): a linear model on hand-crafted crosses (wide, memorisation) trained jointly with an MLP on embeddings (deep, generalisation). The wide part is often trained with FTRL, the deep part with AdaGrad.
- **DeepFM** (Guo et al., 2017): replaces the hand-crafted wide part with an FM sharing the same embeddings as the deep part. No feature engineering for crosses; FM captures all second-order interactions.
- **DCN** (Deep & Cross Network; Wang et al., 2017): explicit cross layers $x_{l+1} = x_0 x_l^\top w_l + b_l + x_l$. Here $x_0$ is the input vector (all embeddings concatenated), $x_l$ is the output of layer $l$, and $w_l$, $b_l$ are a learned vector and bias. Each layer raises the polynomial degree by one, but $x_0x_l^\top w_l$ is a rank-one interaction: it equals $x_0$ scaled by the single number $x_l^\top w_l$, so capacity is low.
- **DCN-v2** (Wang et al., 2021): $x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$ with a full matrix $W_l \in \mathbb{R}^{d\times d}$, optionally low-rank $W_l = U_lV_l^\top$ or a mixture of low-rank experts. Here $\odot$ is element-wise multiplication and $d$ is the input width. With $L$ cross layers the output contains all feature-crossing monomials of degree up to $L+1$ in the elements of $x_0$, each with learnable (but parameter-shared) coefficients. In my experience it is the best default interaction layer for tabular recsys at moderate cost.
- **xDeepFM** (Lian et al., 2018): the CIN (Compressed Interaction Network) layer does vector-wise (field-level) explicit crosses; strong but expensive.
- **AutoInt** (Song et al., 2019): multi-head self-attention over the field embeddings with residuals, so each field attends to the fields it interacts with. Interpretable attention maps; cost $O(F^2 d)$ per layer for $F$ fields of dimension $d$.
- **DLRM** (Naumov et al., 2019): pairwise dot products between all embedding vectors and the bottom-MLP output, concatenated into the top MLP. Simple, fast, a hardware co-design reference.
- **DHEN, Wukong** (Zhang et al., 2022; Zhang et al., 2024): stack heterogeneous interaction modules (FM-like blocks, linear compression, self-attention) into deep hierarchies designed to scale with compute.

**Why DCN is weak and DCN-v2 is not, in numbers.** Take $x_0 = (1, 2)$, $x_l = (1, 2)$ and $w_l = (0.5, 0.5)$. Then $x_l^\top w_l = 1.5$ and the DCN cross term is $1.5 \times (1, 2) = (1.5, 3)$: always a rescaled copy of $x_0$. In DCN-v2, $W_l x_l$ is a full vector, so each coordinate of $x_0$ can be multiplied by a *different* learned combination of the features.

**The honest summary**, which strong candidates volunteer: on a well-tuned system, the gap among DeepFM, DCN-v2, AutoInt and friends is usually a few tenths of a percent of NE. Features, sequence modelling, freshness and data volume move the needle by much more. Interaction layers become interesting again only when you deliberately scale dense compute, which is the Wukong-style story (Section 16).

### 8. Target attention over user behaviour: DIN and DIEN

**The idea in one sentence.** Instead of averaging everything a user has clicked, weight each past click by how relevant it is to the candidate being scored.

**Building intuition.** A user's history contains running shoes, a phone case, a novel and two more pairs of running shoes. When we score a candidate running shoe, the shoe clicks are highly informative and the novel is noise. When we score a candidate novel, the opposite holds. Pooling a user's last $L$ clicked items into one average vector discards which of them is relevant to the current candidate: every candidate sees the same blurred summary.

**DIN** (Deep Interest Network; Zhou et al., 2018) computes a candidate-conditioned weighted sum:

$$
u(a) = \sum_{j=1}^{L} g(e_j, e_a)\, e_j,
$$

Here $a$ is the candidate (target) ad, $e_a$ is its embedding, $e_j$ is the embedding of the $j$-th behaviour in the user's history, $L$ is the history length, and $g$ is a small MLP over $[e_j, e_a, e_j - e_a, e_j\odot e_a]$ (the paper uses concatenation plus an outer-product-style interaction) that outputs a relevance weight. The result $u(a)$ is a user representation that changes with the candidate. This is called **target attention**, because the candidate is the query that attends over the history.

**Why no softmax.** Crucially DIN does **not** softmax-normalise the weights. Softmax would force them to sum to 1, turning the result into a weighted *average*. Without it, the magnitude of the sum carries the intensity of the interest: a user with 30 relevant shoe clicks should look different from a user with one.

A worked example. Suppose every relevant shoe click gets weight $g = 0.8$ and all shoe embeddings are roughly the same vector $e$. User 1 has 30 shoe clicks: $u \approx 30 \times 0.8\, e = 24\, e$. User 2 has one: $u \approx 0.8\, e$. With softmax, both would collapse to roughly $e$ and the model could no longer tell an enthusiast from a one-time browser.

**Two training tricks from DIN.**

- **Dice activation**: a data-adaptive version of PReLU whose switching point follows the input distribution.
- **Mini-batch-aware regularisation**: regularise only embeddings that appear in the batch, scaled by frequency. This matters because L2 on a billion-row table every step is both slow and wrong (rows that were not used get shrunk anyway). Section 11 returns to this.

**DIEN** (Deep Interest Evolution Network; Zhou et al., 2019) models how interest changes over time. It has two layers:

1. An **interest extractor GRU** (a recurrent network) over the behaviour sequence. It is trained with an auxiliary loss that uses the next behaviour as positive and a sampled item as negative to supervise each hidden state, so each step learns a meaningful interest.
2. An **interest-evolving layer, AUGRU** (attention-update GRU), whose update gate is scaled by the attention score to the target. Behaviours irrelevant to the candidate barely update the state.

DIEN models drift, but the GRU is sequential and hard to serve at long lengths; most teams that tried it in production moved to Transformer-style target attention.

The diagram below contrasts average pooling with DIN's target attention.

```mermaid
flowchart TD
    subgraph Pooling
        P1[Past clicks] --> P2[Average]
        P2 --> P3[Same user vector for every candidate]
    end
    subgraph DIN
        D1[Past clicks] --> D3[Relevance MLP per click]
        D2[Candidate item] --> D3
        D3 --> D4[Weighted sum, no softmax]
        D4 --> D5[Candidate-specific user vector]
    end
```

### 9. Long sequences: SIM, ETA, TWIN

**The idea in one sentence.** Attention over a lifetime of behaviour is too expensive, so first cheaply retrieve the few hundred relevant behaviours, then run full attention only on those.

**Building intuition.** Target attention costs $O(L\cdot d)$ per candidate, and $O(C\cdot L\cdot d)$ per request with $C$ candidates, where $d$ is the embedding dimension. Plug in realistic numbers: $L=10^4$ behaviours, $C=10^3$ candidates, $d=128$. That is $10^4 \times 10^3 \times 128 \approx 1.3\times10^9$ multiply-adds per request for a single attention head, before projections. That is too expensive at hundreds of thousands of queries per second (QPS).

It is like a librarian answering a question: rather than rereading every book in the library, they first pull the handful of books from the right shelf, then read those carefully. The solution family is two-stage, as the diagram shows.

```mermaid
flowchart LR
    A[Lifelong history: tens of thousands of events] --> B[GSU: cheap search]
    C[Candidate item] --> B
    B --> D[Top K behaviours, about 100 to 200]
    D --> E[ESU: full target attention]
    C --> E
    E --> F[Interest vector]
    F --> G[CTR model]
```

- **SIM** (Search-based Interest Model; Pi et al., 2020): a **General Search Unit** (GSU) selects the top-$K$ relevant behaviours from a lifelong sequence of tens of thousands. It uses either *hard search* (keep behaviours in the same category as the candidate, served from a user-category index) or *soft search* (inner product of separately trained embeddings, then maximum inner product search, MIPS). An **Exact Search Unit** (ESU) runs full target attention on the $K\approx 100$ to $200$ retrieved behaviours. The cost drops from $L = 10^4$ to $K \approx 200$ per candidate, a 50x reduction in the attention stage.
- **ETA** (Chen et al., 2021): makes the GSU end-to-end by using **SimHash** (locality-sensitive hashing) signatures of the *same* embeddings the main model learns. Retrieval is Hamming distance (counting differing bits), which is cheap and keeps the GSU consistent with the ESU. **SDIM** (Cao et al., 2022) goes further and replaces retrieval with hash-bucket sampling and aggregation.
- **TWIN** (Chang et al., 2023, Kuaishou): fixes the GSU and ESU inconsistency by using the same target-attention relevance metric in both stages. It makes GSU attention affordable by splitting behaviour features into two kinds: item-inherent features, whose key projections can be precomputed and cached per item, and user-item cross features (for example watch time), compressed to a scalar bias. **TWIN-V2** (Si et al., 2024) extends it to lifelong sequences with hierarchical clustering.

| Method | GSU relevance | Consistent with ESU |
| --- | --- | --- |
| SIM hard | Same category | No |
| SIM soft | Separately trained embeddings, MIPS | No |
| ETA | SimHash of the main model's embeddings | Approximately |
| SDIM | Hash-bucket sampling, no explicit retrieval | Approximately |
| TWIN | Same target attention as ESU | Yes |

**The thing nobody tells you.** Most of the win of these systems comes from the GSU *recall* of relevant old behaviours, so the infrastructure question (where is the user's 50k-event history stored, how fast can I fetch and filter it) dominates the modelling question.

### 10. Embedding tables at scale

**The idea in one sentence.** In industrial CTR models almost all the parameters live in embedding tables, so the main engineering problem is fitting, compressing and sharing those tables without hurting the rows that matter.

**Building intuition.** In industrial CTR models, more than 99% of parameters are embeddings. Do the arithmetic: a table with $10^9$ rows of dimension 128 in fp32 (4 bytes per number) is $10^9 \times 128 \times 4 = 512$ GB. Ten such tables is 5 TB, plus optimiser state (Adam would add two more copies). The MLPs on top, by comparison, are often a few hundred megabytes. The techniques below trade memory, accuracy and compute in different ways.

- **Hashing with collisions**: fix $m$ and accept collisions (Section 5). Multiple hash functions whose embeddings are summed (or **hash embeddings** with learned importance weights) reduce the chance two IDs share *all* buckets. With two independent hashes into $m$ buckets, two IDs share both buckets with probability about $1/m^2$ instead of $1/m$.
- **Frequency-based admission and eviction**: only allocate a row after an ID is seen $\ge c$ times, and evict rows not seen for $T$ days. A spam ID seen once never costs memory; a dead campaign frees its row. A collisionless dynamic hash table (Monolith) makes this natural.
- **Mixed-dimension embeddings** (Ginart et al., 2021): assign dimension by popularity, for example $d_i \propto f_i^{\alpha}$ blockwise, projecting to a common dimension with a per-block matrix. Here $f_i$ is the frequency of block $i$ and $\alpha$ a tuning exponent. Tail IDs do not have the data to fill 128 dimensions anyway. For instance, the top 1% of IDs might get 128 dimensions while the long tail gets 16, then a learned $16 \times 128$ projection maps the tail back to the common width.
- **Quotient-remainder (QR) trick** (Shi et al., 2020): for index $i$, use

$$
e_i = E^{(q)}\big[\lfloor i/m\rfloor\big] \odot E^{(r)}\big[i \bmod m\big]
$$

(or sum, or concatenation). Here $E^{(q)}$ and $E^{(r)}$ are two small tables indexed by the quotient and remainder of $i$ divided by $m$. The pair (quotient, remainder) is unique for every $i$, so no two IDs share a representation, while memory is $O((|S|/m + m)\,d)$, minimised at $m=\sqrt{|S|}$, where $|S|$ is the number of IDs. For $|S|=10^9$, that is two tables of about $3.2\times10^4$ rows instead of $10^9$. A small example with $m = 10$: ID 47 uses quotient row 4 and remainder row 7; ID 74 uses quotient row 7 and remainder row 4, a different pair. The representation is unique but highly constrained; accuracy loss on head IDs is real, so it is used on tail-heavy features.

- **TT-Rec** (Yin et al., 2021): factor the $|S|\times d$ table as a **tensor train** with $|S|=\prod_k n_k$, $d=\prod_k d_k$ and cores $G_k\in\mathbb{R}^{r_{k-1}\times n_k\times d_k\times r_k}$. Here the row count and dimension are each split into a product of small factors, and each core $G_k$ is a small 4-way tensor whose ranks $r_k$ control the size. Compression of one to two orders of magnitude has been reported with small accuracy loss, at the cost of extra compute per lookup (an issue on CPU, often fine on GPU with a cache for hot rows).
- **Quantisation for serving**: fp16 or int8 row-wise quantisation of embeddings at serving is nearly free in quality and halves or quarters memory (the 512 GB table becomes 256 GB or 128 GB). Training in fp16 or bf16 embeddings needs care with stochastic rounding for the tail, because tiny updates to rare rows would otherwise round to zero.
- **Unified embeddings** (Coleman et al., 2023): one shared hashed table for many features, each feature using its own hash; trades per-feature capacity for global capacity sharing.

| Technique | Collisions | Memory saving | Main cost |
| --- | --- | --- | --- |
| Hashing | Yes | Set by $m$ | Tail pollution |
| Multiple hashes, hash embeddings | Rarely total | Set by $m$ | Extra lookups |
| Admission and eviction | No | Drops rare and stale IDs | Dynamic table infrastructure |
| Mixed dimension | No | Large on the tail | Projection matrices, tuning |
| QR trick | No, unique pairs | Down to about $2\sqrt{\lvert S\rvert}$ rows | Constrained head IDs |
| TT-Rec | No | 10x to 100x | Compute per lookup |
| Quantisation | No | 2x to 4x | Rounding care in training |
| Unified embeddings | Yes, shared | Global sharing | Per-feature capacity |

### 11. Sparse optimizers

**The idea in one sentence.** Each batch touches only a tiny fraction of embedding rows, which changes what optimiser state you can afford and how updates and regularisation should behave.

**Building intuition.** A batch of 64,000 impressions might touch a few million of a billion user-ID rows: well under 1%. Dense optimisers assume every parameter gets a gradient every step. That assumption breaks in three ways for embeddings.

- **Optimiser state is per parameter.** Adam doubles or triples embedding memory (it keeps two moment estimates per number). For the 512 GB table of Section 10, that is another 1 TB. **Row-wise AdaGrad** keeps one scalar per row, adding about $1/d$ overhead: for $10^9$ rows, 4 GB instead of 1 TB. It is the de facto standard in DLRM-style training (FBGEMM, TorchRec).
- **"Lazy" updates: only touched rows are updated.** With Adam, the moments of an untouched row are not decayed, so when a rare ID reappears after a long absence its moment estimates are stale; behaviour differs from dense Adam. With weight decay, decaying all rows every step is $O(\text{table})$ per step and also semantically wrong, because a row unused for a month would shrink towards zero for no reason. Apply decay only to touched rows (DIN's mini-batch-aware regulariser, Section 8).
- **Different learning rates for sparse and dense parameters are normal.** Embeddings typically want much larger rates, because each row receives gradients rarely.

FTRL-Proximal remains the right tool when you want exact zeros (sparse LR, wide parts), as in Section 4.

| Optimiser | Extra state per embedding row | Typical use |
| --- | --- | --- |
| Adam | $2d$ numbers | Dense MLPs; costly on embeddings |
| Row-wise AdaGrad | 1 number | Default for large embedding tables |
| FTRL-Proximal | Per-coordinate accumulators | Sparse LR, wide parts, exact zeros |

### 12. Calibration

**The idea in one sentence.** Calibration is a small, frequently refitted map that turns the model's scores into probabilities whose averages match observed click rates, overall and on the slices the business cares about.

**Building intuition.** A weather forecaster is calibrated if, on all the days they say "30% rain", it rains on about 30% of them. A CTR model is calibrated if, among impressions predicted at 2%, about 2% get clicked. A model trained with log-loss on the serving distribution is approximately calibrated on average (that is the proper-scoring-rule property from Section 1). It becomes miscalibrated through:

- downsampling (Section 13),
- distribution shift (traffic today differs from training data),
- label delay (some clicks or conversions arrive after training),
- position bias (Section 14),
- regularisation (which pulls predictions towards the middle),
- ensembling (averaging models shifts probabilities),
- per-slice heterogeneity (right on average, wrong per surface).

**Methods.**

- **Platt scaling**: $q = \sigma(a z + b)$ fitted on a held-out recent window. Here $z$ is the model's logit, $a$ and $b$ are two learned numbers, and $q$ is the calibrated probability. Two parameters, robust, fixes global over- or under-confidence. Example: the model outputs $z = 2$, which is $\sigma(2) = 0.88$; with fitted $a = 0.8$ and $b = -0.5$, $q = \sigma(1.1) = 0.75$, correcting an over-confident model.
- **Isotonic regression**: a monotone non-parametric map, fitted with pool-adjacent-violators (it merges neighbouring buckets until the observed rate never decreases as the score increases). More flexible, prone to step artefacts and overfitting on sparse buckets; it preserves ranking ties (and can create new ties where it flattens).
- **Histogram binning / spline calibration**: in between, in flexibility and robustness.
- **Field-aware calibration** (Pan et al., 2020, Neural Calibration): calibration that is a function of both the score and a few context fields (surface, country, ad type), because a model can be calibrated globally and 30% off on a slice the auction cares about. It is a small calibrator network on (logit, field embeddings) trained on fresh data.

| Method | Parameters | Strength | Weakness |
| --- | --- | --- | --- |
| Platt scaling | 2 | Robust, global fix | Cannot fix shape or slice errors |
| Isotonic regression | Non-parametric | Fixes any monotone distortion | Steps, overfits sparse buckets |
| Histogram or spline | Few to moderate | Middle ground | Bin or knot choices |
| Field-aware calibration | Small network | Fixes per-slice errors | Needs fresh data per slice |

**Production truth.** You monitor calibration per slice continuously (ratio of predicted to observed clicks by advertiser, surface, placement, hour), with alerts, and the calibration layer is retrained far more often than the main model. The loop is shown below.

```mermaid
flowchart LR
    A[Main model logits] --> B[Calibration layer]
    B --> C[Served pCTR]
    C --> D[Logged predictions and clicks]
    D --> E[Per-slice calibration ratio monitor]
    E -->|drift alert| F[Refit calibrator on recent window]
    F --> B
```

### 13. Negative downsampling and recalibration

**The idea in one sentence.** Throwing away most negatives makes training cheaper but inflates predicted CTR, and a simple closed-form correction (a constant shift in logit space) undoes the inflation.

**Building intuition.** With CTR around 1%, 99% of rows are negatives, and most of them teach the model the same thing. Keeping each negative with probability $w$ (say $w = 0.1$) cuts data by about 10x with little loss in NE. But the model now sees clicks about ten times more often than reality, so its predictions shift upward.

**Derivation.** In the sampled data, positives keep weight 1 and negatives weight $w$, so the sampled odds are

$$
\frac{p'}{1-p'} = \frac{p}{w\,(1-p)}.
$$

Here $p$ is the true click probability for some $x$ and $p'$ is the click probability in the downsampled data, which is what the model learns. Solving for the true $p$ given the model's prediction $p'$ on sampled data:

$$
\frac{p}{1-p} = w\,\frac{p'}{1-p'} \quad\Longrightarrow\quad p = \frac{w p'}{w p' + 1 - p'} = \frac{p'}{p' + (1-p')/w}.
$$

The middle step multiplies out the odds and solves the linear equation for $p$; the last form divides numerator and denominator by $w$.

This is the formula $q = p/(p + (1-p)/w)$ in He et al. (2014), with $p$ the downsampled-space prediction (the paper's $p$ is our $p'$, and its $q$ is our true $p$).

A worked example with true $p = 0.01$ and $w = 0.1$:

1. Sampled odds: $0.01 / (0.1 \times 0.99) = 0.1010$, so $p' = 0.1010 / 1.1010 = 0.0917$. The model trained on sampled data predicts about 9.2%, not 1%.
2. Correction: $p = 0.0917 / (0.0917 + 0.9083/0.1) = 0.0917 / 9.175 = 0.0100$. The true 1% is recovered.

**In logit space it is a constant shift.** Taking logs of the odds equation gives $z_{\text{true}} = z' + \log w$, where $z'$ is the logit learned on sampled data. In the example, $z' = \ln(0.1010) = -2.293$, and $-2.293 + \ln 0.1 = -2.293 - 2.303 = -4.595 = \ln(0.01/0.99)$. Because it is a constant, you can also fold it into the bias of the final layer.

**Alternative: importance weights.** Keep sampled negatives with importance weight $1/w$ in the loss and no correction is needed, at the cost of higher gradient variance (each kept negative counts ten times).

**A common confusion.** The correction assumes sampling independent of $x$. If you downsample differently per slice (for example $w = 0.05$ on one surface and $w = 0.2$ on another), the shift differs per slice, and a single global correction leaves each slice miscalibrated.

```mermaid
flowchart LR
    A[Full log: 1 percent clicks] --> B[Keep all positives, negatives with prob w]
    B --> C[Train model]
    C --> D[Logit on sampled scale]
    D -->|add log w| E[Logit on true scale]
    E --> F[Calibrated pCTR]
```

### 14. Position and presentation bias

**The idea in one sentence.** Items shown higher get more clicks just because they are seen more, so the model must learn the position effect separately and then remove it at serving time.

**Building intuition.** Clicks depend on position. Suppose a user sees slot 1 with probability 0.9 and slot 5 with probability 0.3, and the same ad has a 10% chance of being clicked *if seen*. Logged CTR is $0.9 \times 0.1 = 0.09$ in slot 1 and $0.3 \times 0.1 = 0.03$ in slot 5: the same ad looks three times better at the top. Training naively on logged data teaches the model that top positions are good items, and it ends up copying whatever ranker produced the logs.

**Standard approaches.**

- **Position as a feature during training, fixed at serving**: train with position as an input; at inference set position to a constant (for example 1, or a default bucket) for all candidates. Works if position enters as a mostly separable effect, so fixing it shifts every candidate by roughly the same amount.
- **Shallow tower** (as in the YouTube multitask ranker, Zhao et al., 2019): a small network on position and device adds a bias logit in training, and it is dropped at serving. Apply dropout on the position features so the main tower does not rely on them.
- **PAL** (Position-bias Aware Learning; Guo et al., 2019): factorise

$$
p(\text{click}\mid x, \text{pos}) = p(\text{seen}\mid\text{pos})\cdot p(\text{click}\mid x,\text{seen}),
$$

train both factors jointly against observed clicks, and serve only the second factor. Here $p(\text{seen}\mid\text{pos})$ depends only on the position and $p(\text{click}\mid x,\text{seen})$ is the position-free relevance. In the example above, PAL would learn 0.9 and 0.3 for the first factor and 0.1 for the second, and serve 0.1 for the ad in any slot.

The diagram below shows the shallow-tower pattern: what runs in training versus serving.

```mermaid
flowchart LR
    A[Item, user, context features] --> B[Main tower]
    C[Position and device] --> D[Shallow tower with dropout]
    B --> E[Main logit]
    D --> F[Bias logit]
    E --> G[Sum: training only]
    F --> G
    G --> H[Log-loss on observed clicks]
    E --> I[Serving uses main logit only]
```

**A common confusion.** Never let position leak through proxies: rank-dependent features computed after ranking, or "was shown in top slot" counters. If they leak, the model will learn the ranker it replaced, and removing the explicit position feature will not help.

### 15. Freshness and continual training

**The idea in one sentence.** CTR models go stale within days, so production systems keep training on the live stream and push updated parameters to serving every few minutes.

**Building intuition.** CTR models decay. New items, new ads, trends, holidays, and the model's own effect on traffic make yesterday's model stale. An ad launched this morning has no embedding in a model trained last week; a holiday shifts what everyone clicks.

**The industry pattern.**

1. Train a base model on weeks to months of data.
2. Continue training incrementally on the stream (hourly or minute-level).
3. Push sparse parameters (embedding rows) to serving every few minutes, and dense parameters (MLP weights) less often, because the dense weights change slowly and are shared by every prediction, so a bad push is riskier.

```mermaid
flowchart LR
    A[Weeks to months of logs] --> B[Base model]
    C[Live impression and click stream] --> D[Incremental training]
    B --> D
    D -->|every few minutes| E[Sparse embedding rows to serving]
    D -->|less often| F[Dense weights to serving]
    E --> G[Serving model]
    F --> G
    G -->|new impressions| C
```

**Measure staleness empirically.** Evaluate a model frozen at day $t$ on days $t+1,\dots,t+7$. The slope (often a fraction of a percent to a couple of percent of NE per day on ads, varying wildly) tells you what freshness is worth. For example, if NE degrades by 0.5% relative per day, a model one week old is about 3.5% worse, far more than the few tenths of a percent separating interaction layers (Section 7). That number justifies, or does not justify, the cost of a streaming pipeline.

**Feature freshness is a separate axis.** Real-time counters (last-hour CTR of this ad) often beat model freshness. They must be logged at serving time to avoid **train-serve skew**: if training recomputes the counter later from the warehouse, it sees slightly different values than serving did, and the model learns a relationship that does not hold online.

### 16. Scaling laws and hardware

**The idea in one sentence.** Recommendation models now show language-model-like scaling when the architecture spends compute on dense interactions or sequences, and training them requires mixing data parallelism for the MLPs with model parallelism for the embedding tables.

**Building intuition.** For years recsys models did not scale like language models: more embedding rows saturated, and deeper MLPs did not help. Adding a billion more rows mostly gave tail IDs their own row, which they lacked the data to use. Two developments changed the conversation.

- **Architectures designed to scale dense compute**, such as DHEN and Wukong. Wukong reports quality improving with a power law across about two orders of magnitude of model compute.
- **Sequential "generative recommender" formulations** (HSTU, Zhai et al., 2024), which treat a user's history as a sequence to model, reporting power-law scaling with training compute across roughly three orders of magnitude.

A power law means each 10x of compute buys a similar *relative* improvement. Three orders of magnitude is 1,000x compute.

**The candid view.** Scaling laws in recsys are real but conditional on architecture, data freshness and serving cost. The binding constraint is usually **inference FLOPs per candidate times candidates per request**. A model that costs 10x more per candidate, scoring 1,000 candidates per request at hundreds of thousands of QPS, may simply not fit in the serving budget, however good its offline curve.

**DLRM-style training at scale** uses **hybrid parallelism**:

- Dense MLPs are **data-parallel**: every GPU holds a full copy, processes its own slice of the batch, and gradients are averaged with an all-reduce.
- Embedding tables are **model-parallel**: they are too big to copy, so each is sharded across GPUs.
- The two are connected by **all-to-all** communication: each GPU sends the IDs in its batch to the GPUs that own those rows, receives back pooled embeddings in the forward pass, and sends their gradients back in the backward pass.

The diagram below traces one training step.

```mermaid
flowchart LR
  A[Batch shards on each GPU] --> B[Send IDs to owning GPU]
  B --> C[Local embedding lookup and pooling]
  C --> D[All-to-all return pooled vectors]
  D --> E[Data parallel dense layers]
  E --> F[Backward through dense layers]
  F --> G[All-to-all embedding grads]
  G --> H[Sparse optimizer update on owner]
  E --> I[All-reduce dense grads]
```

**Sharding schemes.**

| Scheme | How the table is split | When to use |
| --- | --- | --- |
| Table-wise | Whole table on one device | Many medium tables |
| Row-wise | Rows split across devices | Huge tables |
| Column-wise | Embedding dimension split | Wide tables; balances load |
| Table-row-wise | Row-wise within a host, table-wise across hosts | Keep traffic on fast intra-node links |
| Data-parallel replication | Full copy on every device | Tiny tables |

A **planner** uses a cost model (memory, lookup FLOPs, communication) to balance shards so that no GPU becomes the straggler. Hot rows can be cached in HBM (the GPU's high-bandwidth memory) with cold rows in host memory or SSD, which works well because lookups are heavily skewed towards popular IDs.

### Key takeaways

- CTR models must output calibrated probabilities, not just orderings, because auctions compute eCPM as bid times pCTR times 1000. Log-loss, a strictly proper scoring rule, is the right training loss for that reason.
- Report NE (log-loss over base-rate entropy) for comparability, calibration ratios per slice for magnitudes, and GAUC rather than global AUC for within-user ranking.
- The model lineage from sparse LR with FTRL and hashing, through FM (with its $O(k\bar n)$ trick) and FFM, to deep interaction layers is a search for generalisation to unseen pairs without losing memorisation of frequent ones.
- Among well-tuned interaction layers (DeepFM, DCN-v2, AutoInt) gaps are tenths of a percent of NE; features, user-behaviour modelling (DIN, SIM, TWIN), freshness and data volume matter more.
- Embeddings are over 99% of parameters: use admission and eviction, mixed dimensions, QR or TT compression, quantisation, and row-wise AdaGrad with lazy, touched-row-only updates and regularisation.
- Negative downsampling at rate $w$ is corrected exactly by adding $\log w$ to the logit, provided sampling does not depend on $x$; calibration layers are monitored per slice and refitted far more often than the main model.
- Remove position bias with a position feature fixed at serving, a shallow tower, or PAL, and never let position leak through proxies.
- Staleness is measurable and often costs more than architecture choices; recsys scaling is real but bounded by inference FLOPs per candidate times candidates per request, and training relies on hybrid data and model parallelism with all-to-all communication.

## Question bank

Questions escalate from mechanism to system to strategy; interviewers should pick two or three per level and spend most of the time on follow-ups.

### Foundations

#### Q11.1 — Why log-loss, NE and calibration rather than AUC
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Your team reports offline AUC for every CTR model. Explain why that is insufficient for an ads ranker, what you would report instead, and why.

**Listen for:**

- Log-loss is a strictly proper scoring rule; AUC is invariant to monotone transforms and ignores calibration.
- The auction and value models consume absolute probabilities, not ranks.
- NE normalises by base-rate entropy so numbers are comparable across days and surfaces.
- Global AUC mixes cross-user comparisons; GAUC or per-request metrics track serving.
- Calibration must be measured per slice, not just overall.

<details markdown="1">
<summary>Model answer</summary>

An ads ranker computes $\text{eCPM} = \text{bid}\times\hat p$ (or $\text{bid}\times \hat p_{\text{ctr}}\times \hat p_{\text{cvr}}$) and sorts across advertisers who bid differently. If $\hat p$ is uniformly doubled, AUC is unchanged but the auction now overcharges or misallocates: a low-bid, high-pCTR ad and a high-bid, low-pCTR ad swap places depending on the *ratio* of their pCTRs, and a second-price or VCG-like pricing rule uses the magnitudes directly. Feed systems that combine $\hat p_{\text{click}}$, $\hat p_{\text{like}}$, $\hat p_{\text{hide}}$ with weights have the same issue: a miscalibrated head silently changes the effective weights.

AUC is also computed over all positive-negative pairs in the eval set, most of which cross users. A model can improve global AUC simply by learning that some users click more, without improving the within-request ranking that the product actually performs. GAUC, which averages per-user or per-request AUC, fixes that.

What I report: (1) NE, i.e. log-loss divided by the entropy of the base CTR, because it measures both discrimination and calibration and is comparable across days; (2) calibration ratio $\sum\hat p/\sum y$ overall and by key slices (surface, ad type, advertiser size, new vs old items, country); (3) GAUC or per-request NDCG for ranking quality; (4) all on a strictly later time window than training, with confidence intervals from day-level bootstraps. A model that improves AUC but worsens NE usually has a calibration problem and should not ship to an auction without a calibration fix.

</details>

**Follow-ups:**

- Can a model have better NE and worse AUC? (Yes: better calibration with slightly worse ranking; decide by which the consumer needs.)
- What is a meaningful NE delta at your scale? (Depends on revenue sensitivity; many ads teams treat 0.05 to 0.1% relative as significant with day-level variance estimates.)
- How do you get confidence intervals on NE? (Bootstrap over days or users, not rows, because rows are correlated.)

**Red flags:**

- "AUC is the standard metric, it is fine."
- Believes calibration can be ignored because "sorting is all that matters" in an auction.

#### Q11.2 — Derive the factorization machine linear-time trick
`Level: Foundations` · `Type: Math | Coding` · `Time: ~15 min`

**Ask:** Write the second-order factorization machine model, explain why it generalises to unseen feature pairs, derive an $O(kn)$ formula for the pairwise term, and implement it in PyTorch for a batch of field embeddings.

**Listen for:**

- Factorised pairwise weight $\langle v_i,v_j\rangle$ shares statistical strength across pairs.
- Correct derivation: half of (square of sum minus sum of squares), per factor.
- Complexity in non-zeros, not total vocabulary.
- Clean vectorised implementation with correct shapes.

<details markdown="1">
<summary>Model answer</summary>

$$
\hat y(x) = w_0 + \sum_i w_ix_i + \sum_{i<j}\langle v_i,v_j\rangle x_ix_j.
$$

A pair $(i,j)$ never co-observed in training still has weight $\langle v_i,v_j\rangle$, where $v_i$ was learned from $i$'s interactions with other features and $v_j$ likewise. That is matrix-factorisation-style generalisation applied to every pair of fields.

Derivation. The full symmetric double sum counts each unordered pair twice plus the diagonal:

$$
\sum_{i}\sum_{j}\langle v_i,v_j\rangle x_ix_j = 2\sum_{i<j}\langle v_i,v_j\rangle x_ix_j + \sum_i\|v_i\|^2x_i^2.
$$

Therefore

$$
\sum_{i<j}\langle v_i,v_j\rangle x_ix_j = \frac12\sum_{f=1}^{k}\left[\Big(\sum_i v_{i,f}x_i\Big)^2 - \sum_i v_{i,f}^2x_i^2\right].
$$

Each factor $f$ needs a sum and a sum of squares over the non-zero $x_i$, so the cost is $O(k\bar n)$. Gradients are equally cheap: $\partial/\partial v_{i,f} = x_i\sum_j v_{j,f}x_j - v_{i,f}x_i^2$.

```python
import torch
import torch.nn as nn

class FMInteraction(nn.Module):
    """Second-order FM term for field embeddings already scaled by feature values.
    emb: [B, F, k] -> [B, 1]"""
    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        square_of_sum = emb.sum(dim=1).pow(2)          # [B, k]
        sum_of_square = emb.pow(2).sum(dim=1)          # [B, k]
        return 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)

class FM(nn.Module):
    def __init__(self, num_features: int, k: int):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(num_features, 1)
        self.v = nn.Embedding(num_features, k)
        nn.init.normal_(self.v.weight, std=0.01)
        nn.init.zeros_(self.w.weight)
        self.inter = FMInteraction()

    def forward(self, idx: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
        # idx, val: [B, F] one active feature per field (multi-hot handled by pooling upstream)
        linear = (self.w(idx).squeeze(-1) * val).sum(1, keepdim=True)
        emb = self.v(idx) * val.unsqueeze(-1)
        return self.w0 + linear + self.inter(emb)       # logit
```

Numerically, square-of-sum minus sum-of-squares can lose precision in fp16 when the terms are large and nearly equal; compute it in fp32.

</details>

**Follow-ups:**

- How does FFM change the parameter count and the cost? ($nFk$ parameters, no linear trick, $O(\bar n^2k)$.)
- How does DeepFM reuse these embeddings? (Same $v_i$ feed FM and the MLP; no separate wide features.)
- Can you get higher-order FM terms efficiently? (Yes, via ANOVA-kernel dynamic programming, but deep layers usually replace them.)

**Red flags:**

- Cannot get the factor of one half or the diagonal subtraction.
- Claims complexity is linear in vocabulary size.

#### Q11.3 — The hashing trick and collisions
`Level: Foundations` · `Type: Concept | Math` · `Time: ~10 min`

**Ask:** You hash 2 billion distinct ad and user IDs into a table of 200 million rows. Estimate the collision rate, explain who is hurt by collisions, and describe three ways to reduce the damage.

**Listen for:**

- Per-ID probability of sharing a bucket $\approx 1 - e^{-n/m}$, here essentially all IDs collide.
- Heavy-tailed traffic means head IDs dominate their buckets; tail and new IDs suffer.
- Mitigations: larger table, frequency admission plus eviction, multiple hashes, collisionless dynamic tables, QR or compositional embeddings, separate tables for important features.
- Measurement: NE by ID frequency bucket and by item age.

<details markdown="1">
<summary>Model answer</summary>

With $n=2\times10^9$ IDs and $m=2\times10^8$ buckets, the expected occupancy per bucket is $n/m=10$. The probability a given ID is alone is $(1-1/m)^{n-1}\approx e^{-10}\approx 4.5\times10^{-5}$, so essentially every ID shares its bucket with about nine others on average.

Who gets hurt depends on the frequency distribution. Most of those 2 billion IDs appear once or twice a month; the head of a few million IDs carries most impressions. A head ID dominates the gradient of its bucket, so its embedding is close to what it would be without collisions, and the tail IDs in that bucket inherit the head's embedding: effectively a random, confident prior. That hurts exactly the new ads and new users whose first impressions decide whether they ever get traffic, which also creates an advertiser-fairness and marketplace-health issue.

Mitigations:

1. **Admission and eviction**: only allocate rows for IDs seen at least $c$ times (others fall into a shared "rare" bucket or a hashed backup table), evict on TTL. Most of the 2 billion never qualify, and the 200M rows go to IDs that can use them. Requires a dynamic hash table (key to row map), as in Monolith.
2. **Multiple hashing**: $e = \sum_{h=1}^{H} E_h[h(\text{id})]$ with independent hashes; two IDs collide fully only if they collide in all $H$ tables, so the chance that two IDs are identical falls from $1/m$ to $1/m^H$ while memory stays the same if each table is $m/H$.
3. **Compositional embeddings** (QR trick) for long-tail features: unique representation per ID at $O(\sqrt{n})$ memory.
4. **Back-off features**: pair the ID with content and hierarchy features (advertiser, campaign, category, text embedding) so a polluted ID embedding is not the only signal. This is the most effective fix for cold-start in practice.

I would validate with NE sliced by ID frequency decile and by item age, comparing a model with $4\times$ the rows: if only the head improves, collisions are not your problem.

</details>

**Follow-ups:**

- Does the sign of collisions matter for LR with signed hashing? (Weinberger's signed hash makes collision noise zero-mean in inner products.)
- Why might increasing table size not improve NE? (The tail lacks data to learn its own vector anyway; capacity is not the bottleneck.)
- How do you handle the table across continual training as IDs churn? (Eviction policy, re-initialisation of recycled rows, optimizer state reset.)

**Red flags:**

- Thinks collisions are negligible because "hashes are uniform".
- No mention of cold-start or tail impact.

#### Q11.4 — Negative downsampling and recalibration
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** We keep 5% of negatives and all positives. Derive the formula that maps the model's prediction back to the true CTR. Then tell me when that formula is wrong.

**Listen for:**

- Odds derivation: sampled odds equal true odds divided by $w$.
- $q = p/(p + (1-p)/w)$, equivalently a logit shift of $\log w$.
- Alternative: importance weights $1/w$ on negatives.
- Breaks when sampling rate depends on features, when combined with other weighting, when evaluation uses sampled data, and with stratified sampling by slice.

<details markdown="1">
<summary>Model answer</summary>

Let $p = P(y=1\mid x)$ in the full data. Keep positives with probability 1 and negatives with probability $w$ independently of $x$. In the sampled data,

$$
p' = \frac{p}{p + w(1-p)} \quad\Longleftrightarrow\quad \frac{p'}{1-p'} = \frac{p}{w(1-p)}.
$$

A well-trained model on sampled data estimates $p'$. Inverting,

$$
q = \frac{w p'}{w p' + 1 - p'} = \frac{p'}{p' + (1-p')/w},
$$

which is the He et al. (2014) formula. In logit space, $\text{logit}(q) = \text{logit}(p') + \log w$, here $\log 0.05\approx -3.0$. So you can also subtract $3.0$ from the bias at serving time.

Numbers: true CTR 1%, $w = 0.05$: $p' = 0.01/(0.01+0.05\cdot0.99)\approx 0.168$. Mapping back: $0.168/(0.168 + 0.832/0.05) = 0.168/(0.168+16.64)\approx 0.0100$. Good.

When it is wrong:

1. **Sampling depends on $x$**, e.g. different rates per surface or "hard negative" sampling. Then the correction is $\log w(x)$ per slice, and if $w$ depends on model scores it is not a constant at all.
2. **Combined with other reweighting** such as importance weights for delayed labels or position debiasing; the factors compose and are easy to double-apply.
3. **Model misspecification and regularisation**: the correction is exact only for the Bayes-optimal model. A heavily regularised model on downsampled data has a different bias than one on full data; always verify calibration on unsampled holdout and let the calibration layer absorb residual error.
4. **Evaluation on sampled data**: NE on sampled data is not comparable to NE on full data. Evaluate on unsampled data or weight negatives by $1/w$.
5. **Too aggressive $w$** loses information about hard negatives; there is a variance cost. In practice 1% to 10% of negatives is usually safe for NE; go lower only with experiments.

</details>

**Follow-ups:**

- Should you downsample uniformly or preferentially drop "easy" negatives? (Easy-negative dropping saves more but breaks the constant correction; need importance weights.)
- What happens to the gradient variance with importance weighting instead? (Rare negatives get weight $20$; variance increases; usually prefer the logit shift.)
- Where do you apply the correction: in the model, in the calibration layer, or at the consumer? (Once, in one owned place, with a test.)

**Red flags:**

- Multiplies the prediction by $w$.
- Evaluates downsampled model on downsampled holdout and compares NE to a full-data model.

#### Q11.5 — Reading NE numbers on the back of an envelope
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Your surface has a 1% click-through rate. Compute the log-loss of the "predict the base rate" model, explain what a model with NE 0.80 means in raw log-loss, and estimate how many evaluation impressions you need before a 0.1% relative NE improvement is real rather than noise.

**Listen for:**

- Base-rate entropy computed correctly, in nats, around 0.056.
- NE as model log-loss divided by base-rate entropy, so NE 0.80 is about 0.045 nats.
- Recognition that per-example loss is dominated by the rare positives, so variance is large.
- Paired evaluation on the same impressions as the fix for sample size.
- Awareness that NE moves when the base rate moves, so cross-period comparisons are suspect.

<details markdown="1">
<summary>Model answer</summary>

**Base-rate log-loss.** A model that predicts the constant $p = 0.01$ has expected log-loss equal to the binary entropy:

$$
H(p) = -p \ln p - (1-p)\ln(1-p) = 0.01 \times 4.605 + 0.99 \times 0.01005 \approx 0.0560 \text{ nats}.
$$

Notice the split: positives contribute 0.046, negatives 0.010. Four fifths of the loss lives in 1% of the rows.

**NE 0.80.** Normalized entropy is model log-loss over $H(p)$, so NE 0.80 means log-loss $\approx 0.80 \times 0.0560 = 0.0448$ nats. Put differently, the model removes 20% of the uncertainty that the base rate leaves. Mature production CTR models sit somewhere between 0.75 and 0.90 depending on how much intent the surface carries; search ads are lower (query is strong evidence), feed ads higher.

**What 0.1% relative means.** A 0.1% relative NE gain is $0.0448 \times 0.001 \approx 4.5 \times 10^{-5}$ nats. That is the size of a typical "good feature" launch in a mature system, and it is tiny.

**Noise floor, unpaired.** Per-example loss is roughly $-\ln \hat p$ for positives (around 4 to 5 nats) and $-\ln(1-\hat p)$ for negatives (around 0.01). Its variance is about $p (\ln p)^2 \approx 0.01 \times 21 \approx 0.21$, standard deviation about 0.46. To get a standard error of $2 \times 10^{-5}$ (so a two-sigma band roughly matches the effect), you need

$$
n \approx \left(\frac{0.46}{2 \times 10^{-5}}\right)^2 \approx 5 \times 10^{8}
$$

impressions per arm if the two models were scored on different traffic. That is why naive comparisons on a "one day eval set" produce launches that evaporate.

**Paired evaluation.** Score both models on the same impressions and compute the per-example difference $d_i = \ell_A(i) - \ell_B(i)$. Two decent models agree on most examples, so $\mathrm{sd}(d)$ is often 10 to 50 times smaller than $\mathrm{sd}(\ell)$, and the required $n$ drops by 100 to 2,500x, into the low millions. Always report the paired confidence interval, and bootstrap by user or by request rather than by impression because impressions in a session are correlated.

**The base-rate trap.** NE normalises by the entropy of the evaluation window. If CTR drifts from 1.0% to 1.2% (seasonality, a UI change), $H(p)$ moves by about 15%, and NE moves even if the model is unchanged. Compare models on the same window, never the same model across windows, and track calibration (predicted over observed) alongside NE because NE punishes miscalibration and discrimination together.

</details>

**Follow-ups:**

- How does the noise floor change at a 0.1% CTR, as on display ads?
- Why bootstrap by user rather than by impression?
- If NE improves 0.2% but AUC is flat, what most likely happened?

**Red flags:**

- Computing entropy in bits and nats interchangeably in one calculation.
- Believing a 0.05% NE change on ten million unpaired rows is a result.
- Comparing NE across weeks as evidence of model improvement.

#### Q11.6 — What exactly is a click label?
`Level: Foundations` · `Type: Concept | Design` · `Time: ~10 min`

**Ask:** Before any modelling, define the training example and the label for a feed CTR model. What counts as an impression, what counts as a click, how long do you wait for the click, and which mistakes in this definition silently corrupt the model?

**Listen for:**

- Impression defined by viewability (pixels on screen for a minimum time), not by "returned by the server".
- A click attribution window, and the trade-off between label completeness and freshness.
- Deduplication of repeated impressions and repeated clicks.
- Exclusion or down-weighting of invalid traffic (bots, accidental clicks, fraud).
- Features logged at serving time, joined by request id, to avoid leakage.

<details markdown="1">
<summary>Model answer</summary>

The label definition is the loss function you actually optimise; architecture choices come second. I would pin down five things.

**1. The impression.** "The server returned the item" is not an impression. Items below the fold, in prefetched pages never scrolled to, or on screen for 50 ms were never seen. Training on them as negatives teaches the model that low positions are unclickable, which is position bias baked into labels. Use a viewability rule, for example at least 50% of pixels on screen for at least one second, logged by the client. Expect 20 to 40% of server-side "impressions" to disappear under this rule on a feed.

**2. The click.** Decide whether the positive is any tap, a tap that leads to a landing page load, or a tap with dwell above a threshold. Accidental taps (dwell under two seconds, immediate back) are a real fraction on mobile, and a model trained on them learns to reward clickbait thumbnails. Many teams keep the raw click as the CTR label and handle quality in a separate head; that is fine as long as it is deliberate.

**3. The attribution window.** Most clicks arrive within seconds, but a tail arrives minutes later (user returns to the app). If you finalise labels after 5 minutes you capture perhaps 97 to 99% of clicks; after 30 minutes, nearly all. Shorter windows mean fresher training data but systematic under-labelling, which biases predicted CTR down. The fix is either to wait, or to train immediately and emit a correction (positive-only update or importance weighting) when a late click lands. For CTR the window is short enough that waiting a few minutes is usually the right call; for conversions it is not (see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)).

**4. Deduplication and invalid traffic.** The same item shown three times in a session is three impressions; one click should not become three positives. Decide on a key (user, item, session) and a rule. Filter bot traffic and known invalid clicks before training, otherwise the model learns which placements attract fraud. In ads this matters doubly because invalid clicks are refunded.

**5. Feature-label join.** Features must be the values the model saw at serving time, logged with a request id and joined to the label later. Recomputing features from a warehouse after the fact leaks the future (a counter that already includes this click) and is the single most common cause of "great offline, flat online".

The thing nobody tells you is that a label change is a model launch. Changing the viewability rule shifts the base rate and the calibration of every downstream consumer (auction, pacing, dashboards). Version the label definition, run it as an experiment, and communicate it like an API change.

</details>

**Follow-ups:**

- A client release changes viewability logging on iOS only. What do you see in the model and how do you detect it?
- How would you handle a click that arrives after the training example was already consumed by a streaming trainer?
- When should accidental clicks be negatives rather than dropped?

**Red flags:**

- Treating every server-returned item as an impression.
- Recomputing features offline at training time without point-in-time correctness.
- Never mentioning the attribution window.

### Depth

#### Q11.7 — DCN-v2 cross layers versus DeepFM and AutoInt
`Level: Senior` · `Type: Math | Concept` · `Time: ~15 min`

**Ask:** Write the DCN-v2 cross layer. What polynomial does a stack of $L$ layers represent? Compare its inductive bias and cost to DCN-v1, DeepFM and AutoInt, and tell me which you would ship as a default and why.

**Listen for:**

- $x_{l+1} = x_0\odot(W_lx_l+b_l)+x_l$; degree grows by one per layer; residual keeps lower orders.
- DCN-v1 is rank-one: $x_0x_l^\top w$ is a scalar times $x_0$.
- Bit-wise (element) versus vector-wise (field) interactions.
- Cost: $O(d^2)$ per layer full, $O(dr)$ low-rank; AutoInt $O(F^2d)$.
- Opinion grounded in empirical reality: small differences, choose by cost and stability.

<details markdown="1">
<summary>Model answer</summary>

With $x_0\in\mathbb{R}^d$ the concatenation of all field embeddings and dense features:

$$
x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l .
$$

By induction, if $x_l$ contains all monomials in the coordinates of $x_0$ of degree $1$ through $l+1$, then $W_lx_l$ is a linear combination of those, multiplying element-wise by $x_0$ raises each by one degree (up to $l+2$), and the residual $x_l$ keeps the lower degrees. So $L$ layers represent a polynomial of degree up to $L+1$ with coefficients tied through the $W_l$. Typical stacks are 2 to 4 layers, i.e. up to 3rd to 5th order interactions, followed by or in parallel with an MLP.

DCN-v1, $x_{l+1}=x_0x_l^\top w_l + b_l + x_l$, has $x_0(x_l^\top w_l)$, which is $x_0$ scaled by a scalar: each layer only adds one learned direction of interaction. DCN-v2's full matrix allows arbitrary pairwise combinations at each layer. The low-rank version $W=UV^\top$ with $r\approx d/4$ keeps most of the quality at a fraction of FLOPs, and the mixture of low-rank experts adds gating.

DeepFM's FM part models only second-order, vector-wise interactions $\langle v_i,v_j\rangle$ (each field pair has one scalar interaction), with the MLP expected to find the rest implicitly. AutoInt uses self-attention across fields: vector-wise, content-dependent interaction weights, cost $O(F^2d)$ per layer, which hurts with hundreds of fields. DCN-v2 is bit-wise: it mixes individual coordinates across fields, so it can represent more but needs more data.

Default: DCN-v2 low-rank, stacked or parallel with an MLP, because it is cheap (a few matmuls, GPU-friendly), stable to train, and in the published comparisons and in my experience it is at or near the top. I would expect the difference versus a tuned DeepFM to be in the 0.1 to 0.5% NE range, so I would not spend a quarter on interaction-layer research before sequence features, freshness and calibration are solid. Also: MLPs alone are notoriously poor at learning multiplicative interactions (dot products) from concatenated inputs, which is the real argument for explicit crosses.

</details>

**Follow-ups:**

- Stacked versus parallel cross and deep: when does each win? (Data-dependent; paper reports both winning on different datasets.)
- How would you check that the cross layer is doing useful work? (Ablate; inspect $W$ block norms between fields as an interaction importance map.)
- What changes if you scale $d$ from 1k to 10k? ($O(d^2)$ dominates; need low-rank or field-wise compression first, Wukong-style.)

**Red flags:**

- Claims DCN-v1 and v2 are equivalent.
- Picks architecture by citation count rather than cost and evidence.

#### Q11.8 — DIN target attention and DIEN
`Level: Senior` · `Type: Concept | Coding` · `Time: ~15 min`

**Ask:** Explain target attention in DIN, why the weights are not softmax-normalised, and what DIEN adds. Sketch the attention unit in code.

**Listen for:**

- Candidate-conditioned pooling of behaviour sequence; average pooling loses relevance.
- No softmax preserves interest intensity; softmax makes 1 relevant item look like 30.
- Input features of the activation unit include the product or difference of embeddings.
- DIEN: GRU interest extractor with auxiliary next-behaviour loss; AUGRU with attention-scaled update gate.
- Serving cost scales with candidates times sequence length.

<details markdown="1">
<summary>Model answer</summary>

A user's last $L$ behaviours $e_1,\dots,e_L$ contain several interests. For candidate ad $a$, only some are relevant. DIN computes $u(a) = \sum_j g(e_j,e_a)e_j$, where $g$ is a small MLP over the pair. Without normalisation, a user with 30 relevant behaviours gets a large-norm $u(a)$ and a user with one gets a small one; the downstream MLP can use that intensity. Softmax forces weights to sum to one and erases it. (Many production variants do use softmax plus a separate count feature; either way, you need to keep intensity somewhere.)

```python
import torch
import torch.nn as nn

class TargetAttention(nn.Module):
    def __init__(self, d: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * d, hidden), nn.PReLU(), nn.Linear(hidden, 1))

    def forward(self, hist, target, mask):
        # hist: [B, L, d], target: [B, d], mask: [B, L] bool, True = real event
        t = target.unsqueeze(1).expand_as(hist)
        feats = torch.cat([hist, t, hist - t, hist * t], dim=-1)
        w = self.mlp(feats).squeeze(-1)              # [B, L], unnormalised
        w = w.masked_fill(~mask, 0.0)
        return torch.bmm(w.unsqueeze(1), hist).squeeze(1)   # [B, d]
```

DIEN adds two ideas. (1) Interest extractor: a GRU over the sequence, with an auxiliary loss making each hidden state $h_t$ predict the actual next behaviour $e_{t+1}$ against a sampled negative. Without it, the hidden states are only supervised by the final click and learn poor sequential representations. (2) Interest evolving layer: AUGRU, where the update gate is multiplied by the attention score to the target, so irrelevant steps barely update the state, modelling the evolution of the interest relevant to $a$.

Serving: DIN costs $O(C\cdot L\cdot d)$ per request; with $C=500$, $L=200$ it is fine. DIEN's sequential GRU per candidate is much more expensive and hard to parallelise; most teams moved to multi-head target attention with time-decay or time-bucket embeddings, which captures most of DIEN's gain.

</details>

**Follow-ups:**

- How do you encode time since behaviour? (Bucketed log time-delta embeddings added to $e_j$, or relative bias in attention.)
- How do you share the user-side computation across candidates? (Precompute keys and values per request; only the query differs per candidate.)
- What happens at $L=10^4$? (Leads to SIM, ETA, TWIN; see next question.)

**Red flags:**

- Treats DIN as self-attention over the sequence with no candidate conditioning.
- No awareness of per-candidate serving cost.

#### Q11.9 — Lifelong behaviour sequences: SIM, ETA, TWIN
`Level: Senior` · `Type: Design` · `Time: ~20 min`

**Ask:** Users have up to 50,000 historical behaviours. You rank 1,000 candidates per request at 200k QPS. Design the user-sequence part of the CTR model and justify the two-stage choice and its failure modes.

**Listen for:**

- Cost estimate showing full target attention is infeasible.
- GSU then ESU; hard search versus soft search versus hashing.
- Inconsistency between GSU relevance and ESU attention; TWIN-style fix with cached item-side projections.
- Storage and retrieval latency of histories; offline/online consistency.
- How to evaluate: recall of GSU relative to full attention, NE by history length.

<details markdown="1">
<summary>Model answer</summary>

Cost of full target attention: $C\cdot L\cdot d = 10^3\cdot5\times10^4\cdot128\approx 6.4\times10^9$ MACs per request per head for scores alone, times $2\times10^5$ QPS gives about $10^{15}$ MAC/s, plus fetching 50k events per request. Not viable.

Design:

1. **Storage**: lifelong behaviour per user in a KV store, partitioned by user, with a per-user secondary index by category (for hard search) and item-ID list. Each event is roughly item ID, category, action type, timestamp, a few counters: ~16 to 32 bytes, so 50k events is ~1 MB per heavy user. Fetch once per request, not per candidate.
2. **Short-term sequence**: last 100 to 500 events with full multi-head target attention (the DIN-style path), always on.
3. **GSU over the lifelong sequence**: per candidate, select top $K=100$ to $200$ events.
   - Hard search (SIM): events with the same category as the candidate. Trivial cost, no learning, surprisingly strong, but misses cross-category interests.
   - Soft search: inner product between candidate and event embeddings. To keep it consistent with the main model, use ETA-style SimHash signatures of the main model's own embeddings (Hamming top-K), or TWIN-style: same attention relevance in GSU and ESU, made affordable by precomputing item-side key projections per item (cached, refreshed as the model updates) and compressing user-item cross features (watch time, recency) into a scalar bias term.
4. **ESU**: multi-head target attention over the $K$ retrieved events with time-delta embeddings, output concatenated with the short-term interest vector.

Failure modes: GSU-ESU inconsistency (GSU retrieves events the ESU would down-weight, and misses ones it would like), stale cached projections after model updates, latency tail for very heavy users (cap and subsample), training-serving skew if training reconstructs histories differently from the online store (must snapshot or log the exact history used at serving, or rebuild point-in-time with strict timestamps). Evaluate with NE sliced by history length (gains should concentrate in heavy users), GSU recall against a brute-force offline attention on a sample, and latency p99 by user history size.

</details>

**Follow-ups:**

- Would you train the GSU embeddings jointly? (ETA and TWIN do, which keeps consistency; SIM's soft search was trained separately.)
- How do you handle the history for a logged-out or new user? (Fall back to session sequence and context; the model must be trained with empty-history examples.)
- How do you reconstruct histories for training without leakage? (Strict event-time cutoff at impression time; log the history version.)

**Red flags:**

- Proposes full self-attention over 50k events per candidate.
- Ignores where the history is stored and how it is fetched.

#### Q11.10 — Calibration: Platt, isotonic, field-aware
`Level: Senior` · `Type: Concept | Debugging` · `Time: ~15 min`

**Ask:** After a launch, the ads CTR model is globally calibrated (predicted over observed clicks equals 1.00) but small advertisers report overspend and the marketplace team sees pCTR 25% too high on a new placement. Explain how this happens and how you would fix it.

**Listen for:**

- Global calibration does not imply slice calibration; Simpson-like aggregation.
- New placement means distribution shift and little training data; position effects.
- Platt and isotonic as global fixes; field-aware calibrators conditioned on slice features.
- Retrain calibrator frequently on fresh data; monitor per-slice ratios with alerts.
- Root cause analysis before patching: feature skew, position leakage, downsampling correction.

<details markdown="1">
<summary>Model answer</summary>

Calibration ratio is an average. If the model is 25% high on a new placement with 3% of traffic and slightly low elsewhere, the global ratio can be 1.00. Small advertisers concentrate on cheaper placements and fewer creatives; if those slices are over-predicted, their bids clear more often at higher prices, which looks like overspend with poor ROI.

Why a new placement is over-predicted: the model has few examples from it, so the placement feature embedding is near its initialisation and the model extrapolates from similar surfaces with higher CTR; position or layout effects differ (smaller creative, lower viewability); and if training data for it is downsampled differently, the recalibration constant is wrong for that slice.

Fixes, in order:

1. Verify the pipeline: correct downsampling correction for that slice, no train-serve skew in placement features (log features at serving and diff).
2. A **field-aware calibrator**: $q = \sigma(a(c)\,z + b(c) + g(z,c))$ where $c$ is a small set of context fields (placement, ad format, country) and $g$ is a small monotone-in-$z$ network or piecewise-linear spline per field. Neural calibration (Pan et al., 2020) is one instance. Train it on the last few days of unsampled data, retrain hourly or daily. Keep it monotone in $z$ to preserve within-slice ranking.
3. Isotonic per slice only for large slices; for small slices use hierarchical shrinkage toward the parent slice to avoid step-function overfitting.
4. Monitoring: calibration ratio per slice with enough volume, alert on bands such as $[0.9, 1.1]$, plus an advertiser-level cohort dashboard.

Long term: the main model should learn placement effects (shallow tower or position-aware design), and new placements should launch with a warm-up period where data is collected with exploration and a conservative calibration prior.

</details>

**Follow-ups:**

- Why not just isotonic globally? (Fixes global shape, not slice bias; can create ties.)
- How much data does a per-slice Platt calibrator need? (Two parameters; a few thousand clicks gives tight estimates; use shrinkage below that.)
- What do you do with calibration under auto-bidding where the bidder also adapts? (Calibration errors are partly absorbed by bid controllers, but with lag; fix at source.)

**Red flags:**

- "Global calibration is 1.0 so the model is calibrated."
- Proposes retraining the main model as the only fix.

#### Q11.11 — Offline gain, no online gain
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A new CTR model improves offline AUC by 0.8% and NE by 0.6% on next-day data, but the A/B test shows flat CTR and slightly lower revenue. Walk me through your investigation.

**Listen for:**

- Check leakage: features computed after the impression, label-correlated counters, history including the target event.
- Global AUC versus GAUC; gains concentrated in user-level signals.
- Calibration shift in the auction; revenue depends on magnitudes.
- Train-serve skew; feature availability and latency at serving; fallback defaults.
- Feedback loop and evaluation on logged data from the old model; ramp size, novelty and power.

<details markdown="1">
<summary>Model answer</summary>

I go from cheapest to most expensive explanation.

1. **Leakage.** Did any new feature use information not available at serving time: counters that include the current click, sequence features not cut at impression timestamp, joins that use processing time rather than event time? A large offline jump from a feature addition is suspicious by default. Re-run offline with features reconstructed exactly as logged at serving.
2. **Metric mismatch.** Recompute with GAUC and per-request NDCG. If the gain is mostly cross-user (global AUC up, GAUC flat), the model got better at predicting who clicks, not what they click. That does not change ranking within a request.
3. **Train-serve skew.** Compare feature distributions from serving logs vs training rows for the new features; check null rates and timeouts at serving (a feature service with a 5% timeout rate turning into default values).
4. **Calibration in the auction.** Compare calibration ratio by slice in treatment. If the new model shifted mass between advertisers or placements, revenue changes even when CTR does not; also, reserve prices and pacing interact with pCTR.
5. **Selection bias in the eval set.** Offline data was logged by the old model; the new model may rank items that were rarely shown, where offline labels do not exist. Gains measured only on what the old model chose can overstate or misdirect.
6. **Experiment issues.** Power (is flat within the minimum detectable effect?), ramp size too small to change auction dynamics, budget-constrained advertisers redistributing spend between arms (marketplace interference), and novelty.

Typical outcome in my experience: either a leakage feature or a cross-user effect explains most cases. I would also institutionalise the lesson: a launch checklist with a leakage audit, GAUC in addition to AUC, and per-slice calibration.

</details>

**Follow-ups:**

- How would you detect budget-driven interference between arms? (Budget-split experiments or advertiser-level randomisation.)
- When is a counterfactual or interleaving evaluation better than AUC? (When ranking changes are large; see the evaluation chapter.)

**Red flags:**

- Immediately blames "the A/B test is noisy" without checks.
- Never mentions leakage or skew.

#### Q11.12 — Position as a feature
`Level: Senior` · `Type: Concept | Design` · `Time: ~10 min`

**Ask:** Explain three ways to handle position bias in a CTR model trained on logged impressions, what value you feed at serving time, and how each can go wrong.

**Listen for:**

- Position as feature with constant at serving; shallow tower; PAL factorisation.
- Interaction between position and content features breaks the "constant at serving" assumption.
- Dropout on position features; avoid leakage through proxies.
- Need for some randomisation data to identify position effects.

<details markdown="1">
<summary>Model answer</summary>

1. **Position as an input feature, fixed at serving.** Train with the actual position; at serving, set position to a fixed value (often the top slot or a learned "unknown") for all candidates, since the position is not yet known and we want the position-free relevance. If position interacts with content in the network (e.g. images benefit more from top slots), the ranking under a fixed position is the ranking at that position, which is not necessarily the right ranking for slot 5. Usually acceptable.
2. **Shallow tower.** A small separate network on position, device, layout features outputs a bias logit added to the main logit during training; at serving it is dropped or set to a constant. The additive-in-logit form forces separability, which is the point. Apply feature dropout (e.g. 10%) so the main tower does not learn to depend on position-correlated signals.
3. **PAL.** $p(\text{click}\mid x,\text{pos}) = p(\text{seen}\mid\text{pos})\times p(\text{click}\mid x,\text{seen})$, two outputs multiplied, trained end-to-end on clicks; serve the relevance factor. Multiplicative in probability rather than additive in logit; the examination hypothesis.

How it goes wrong: the effect of position is not identified if position is perfectly correlated with model score in the logs (the top slot always has the best item). You need some randomisation (small exploration traffic, or swapping intervention harvesting from natural variation across rankers) to separate them. Proxies leak position: features like "was in top 3 yesterday" or impression-time viewability. And for ads, the auction needs pCTR *at the slot where the ad will be shown*, so after ranking you may apply a position-specific multiplier, which must be calibrated per slot.

</details>

**Follow-ups:**

- How do you estimate position propensities? (Randomised swaps or intervention harvesting; EM-based click models.)
- Does this change for grid layouts? (Two-dimensional position and viewability; use device and layout features in the bias tower.)

**Red flags:**

- Leaves position as a normal feature and feeds the logged position at serving.
- Thinks debiasing needs no randomised or quasi-randomised data.

#### Q11.13 — Code a sliced NE and calibration evaluator
`Level: Senior` · `Type: Coding` · `Time: ~20 min`

**Ask:** Write a streaming evaluator that consumes `(slice_key, predicted_p, label)` tuples and, for each slice, reports log-loss, NE, calibration ratio (sum of predictions over sum of labels) and a reliability table of ten predicted-probability buckets. It must work in one pass over billions of rows and be mergeable across shards.

**Listen for:**

- Sufficient statistics only: counts, sums of labels, sums of predictions, sums of loss.
- Clipping predictions before taking logs.
- NE computed from the slice's own base rate.
- Mergeable state (addition), so map-reduce works.
- Log-spaced buckets for a 1% CTR problem, not linear deciles over [0, 1].

<details markdown="1">
<summary>Model answer</summary>

The key insight is that every metric asked for is a function of additive sufficient statistics, so the state per slice is a handful of floats and the merge is element-wise addition.

```python
import math
from collections import defaultdict

EPS = 1e-7
# log-spaced bucket edges: most mass of a 1% CTR model lives in [1e-4, 1e-1]
EDGES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]

def bucket(p):
    for i, e in enumerate(EDGES):
        if p <= e:
            return i
    return len(EDGES) - 1

class SliceStats:
    __slots__ = ("n", "pos", "psum", "loss", "b_n", "b_pos", "b_psum")
    def __init__(self):
        self.n = 0; self.pos = 0.0; self.psum = 0.0; self.loss = 0.0
        k = len(EDGES)
        self.b_n = [0] * k; self.b_pos = [0.0] * k; self.b_psum = [0.0] * k

    def add(self, p, y, w=1.0):
        p = min(max(p, EPS), 1 - EPS)
        self.n += w; self.pos += w * y; self.psum += w * p
        self.loss += -w * (y * math.log(p) + (1 - y) * math.log(1 - p))
        b = bucket(p)
        self.b_n[b] += w; self.b_pos[b] += w * y; self.b_psum[b] += w * p

    def merge(self, o):
        self.n += o.n; self.pos += o.pos; self.psum += o.psum; self.loss += o.loss
        for i in range(len(EDGES)):
            self.b_n[i] += o.b_n[i]; self.b_pos[i] += o.b_pos[i]; self.b_psum[i] += o.b_psum[i]
        return self

    def report(self):
        ctr = self.pos / self.n
        logloss = self.loss / self.n
        if 0 < ctr < 1:
            h = -(ctr * math.log(ctr) + (1 - ctr) * math.log(1 - ctr))
            ne = logloss / h
        else:
            ne = float("nan")          # undefined on all-negative slices
        calib = self.psum / self.pos if self.pos else float("inf")
        table = [(EDGES[i], self.b_n[i], self.b_psum[i] / self.b_n[i],
                  self.b_pos[i] / self.b_n[i])
                 for i in range(len(EDGES)) if self.b_n[i] > 0]
        return dict(n=self.n, ctr=ctr, logloss=logloss, ne=ne,
                    calibration=calib, reliability=table)

def evaluate(stream):
    stats = defaultdict(SliceStats)
    for key, p, y in stream:
        stats[key].add(p, y)
        stats["__all__"].add(p, y)
    return {k: v.report() for k, v in stats.items()}
```

**Design points to say out loud.**

- **Weights.** The `w` argument matters because evaluation data is often negatively downsampled; pass $w = 1/r$ for kept negatives so metrics reflect the true distribution.
- **Per-slice NE.** NE uses the slice's own CTR. A slice with a lower base rate has lower entropy, so comparing NE across slices measures how much each slice's uncertainty the model removes, not absolute difficulty.
- **Calibration ratio.** Report predicted over observed; 1.0 is ideal. On slices with few positives, add a confidence interval: the observed count is roughly Poisson, so the ratio has relative standard error about $1/\sqrt{\text{pos}}$. A slice with 100 clicks has a 10% noise band, so do not alarm on 1.08.
- **Floating point.** Summing $10^{10}$ small losses in float32 loses precision; use float64 or Kahan summation per shard, then merge.
- **Sharded execution.** Map: build `SliceStats` per shard. Reduce: `merge`. This runs as a Spark aggregator or a streaming job with tumbling windows.
- **Slice explosion.** Cap the number of slices (top-k advertisers plus "other") or memory grows with key cardinality.

</details>

**Follow-ups:**

- Add AUC. Why is it not mergeable from these statistics, and what approximate structure would you use?
- How would you emit an alert only when miscalibration is statistically significant?
- How do the metrics change if evaluation data was downsampled and you forget the weights?

**Red flags:**

- Storing all predictions to compute metrics at the end.
- No clipping, so a single prediction of exactly 0 produces infinite loss.
- Linear buckets over [0, 1] for a 1% CTR model, leaving nine buckets empty.

#### Q11.14 — Doubling embedding dimension did nothing: embedding collapse
`Level: Senior` · `Type: Debugging | Concept` · `Time: ~15 min`

**Ask:** Your team doubled embedding dimension from 64 to 128 across all sparse features of a DCN-style CTR model. Memory doubled, NE did not move. Diagnose what is happening, tell me how you would measure it, and propose fixes.

**Listen for:**

- The hypothesis that the learned embeddings occupy a low-rank subspace, so extra dimensions are unused.
- A concrete measurement: singular value spectrum of each field's embedding table.
- Understanding that feature interaction with low-cardinality fields can drag high-cardinality fields into low rank.
- Multi-embedding or per-field dimension choices as remedies.
- Ruling out mundane causes first (optimizer, learning rate, regularisation, insufficient data per ID).

<details markdown="1">
<summary>Model answer</summary>

**Mundane checks first.** Before invoking theory, rule out: the wider tables were initialised with a scale tuned for 64 dims (so effective learning rate differs); L2 regularisation on embeddings that now dominates; most IDs being so rare that no dimension count helps (if 90% of rows see fewer than ten examples, capacity is not the bottleneck, data is). Also check that the interaction layers were widened accordingly, otherwise a projection bottleneck throws the extra dimensions away.

**The real culprit in many systems: embedding collapse.** Research from 2023 onwards on scaling recommendation models showed that embeddings in interaction-based models often span a subspace much smaller than their nominal dimension. The mechanism: explicit interaction (dot products, cross layers) couples fields. A low-cardinality field, say device type with 10 values, can only ever span 10 dimensions. When a high-cardinality field like item ID interacts with it, the gradients that the item embeddings receive are constrained by the low-rank partner, and the item table is pushed into a similar low-rank subspace. More dimensions add parameters but not information.

**How to measure.** For each field, take its embedding matrix $E \in \mathbb{R}^{V \times d}$ (sample frequent rows to keep it cheap), compute singular values $\sigma_1 \ge \dots \ge \sigma_d$, and report an effective rank such as

$$
\text{abundance}(E) = \frac{\sum_i \sigma_i}{\sigma_1}
$$

or the number of singular values needed to reach 90% of $\sum_i \sigma_i^2$. If the 128-dim item table has effective rank around 20 and the 64-dim one had around 18, you have collapse. Plot the normalised spectra side by side; a collapsed table shows a sharp knee and a long flat tail near zero.

**Fixes, in order of cost.**

1. **Per-field dimensions.** Give low-cardinality fields small dims and stop pretending they need 128. This also saves memory. It does not by itself fix coupling.
2. **Multi-embedding.** Instead of one 128-dim embedding per ID, learn $K$ independent embedding sets (say four of 32 dims), each feeding its own interaction module, and combine the outputs. Each set can collapse onto a different subspace, so the union spans more dimensions. Reported gains are consistent with scaling: unlike single-embedding, quality keeps improving as total size grows.
3. **Regularise for spread.** Decorrelation or spectral penalties on embeddings help modestly but are fiddly to tune.
4. **Re-ask the question.** If spectra are healthy and NE is still flat, embedding width simply is not your bottleneck. Spend the memory on longer behaviour sequences or more training data, where scaling evidence is stronger.

The lesson for the interview: "we scaled X and it did not help" is a symptom, not a conclusion. Staff-level candidates measure where the capacity is actually going.

</details>

**Follow-ups:**

- Why does a pure DNN on concatenated embeddings collapse less, yet usually perform worse?
- How would you pick per-field dimensions automatically?
- What does the spectrum of a hashed table with many collisions look like?

**Red flags:**

- Concluding "embeddings are saturated, bigger is pointless" without measuring rank.
- Not separating capacity limits from data sparsity for rare IDs.
- Proposing to double again.

### Staff

#### Q11.15 — Embedding tables under a memory budget
`Level: Staff` · `Type: Design | Math` · `Time: ~20 min`

**Ask:** Your CTR model has 40 sparse features, total 6 billion IDs, dimension 128, fp32, trained with Adam. Training cluster has 64 GPUs with 80 GB each. Estimate memory, then design a plan that fits and keeps quality.

**Listen for:**

- Correct arithmetic including optimizer state.
- Per-feature strategy based on frequency distribution, not one global knob.
- Row-wise AdaGrad instead of Adam for embeddings; mixed precision.
- Admission and eviction, mixed dimension, QR or TT for tail, hashing for very-long-tail.
- Validation by frequency slice; serving footprint separately.

<details markdown="1">
<summary>Model answer</summary>

Raw: $6\times10^9\times128\times4\text{ B} = 3.07$ TB. Adam keeps two more fp32 tensors of the same size: total about 9.2 TB. Cluster HBM: $64\times80 = 5.1$ TB, of which maybe 60% is usable for tables after activations and dense model. Does not fit, by about 3x.

Plan:

1. **Profile frequencies per feature.** Typically a handful of features (user ID, item ID, ad ID, query or URL hashes) hold over 90% of rows and most rows are seen fewer than 5 times in the training window.
2. **Optimizer**: row-wise AdaGrad for embeddings, one fp32 scalar per row: optimizer state drops from 6.1 TB to 24 GB. Now 3.1 TB.
3. **Admission**: allocate rows only for IDs with at least $c$ occurrences (say $c=5$ over the window) and evict after 30 days unseen; unadmitted IDs map to a hashed shared table of a few million rows. Often removes 50 to 80% of rows with no measurable NE loss on head and a small gain on tail (less noise). Say 6B to 2B rows: about 1 TB.
4. **Mixed dimension**: head IDs keep 128, mid 64, tail 32, projected to 128. Another ~30 to 40% reduction.
5. **Precision**: fp16 or bf16 weights with fp32 optimizer accumulators or stochastic rounding; halves table memory. We are now in the 300 to 400 GB range, comfortable on 64 GPUs, with room to cache.
6. For pathological features (raw URLs, query strings), QR or hashing with multiple hash functions; TT-Rec if GPU compute is cheap relative to memory.

Validation: NE overall and by ID-frequency decile and by item age; a sanity run with a 2x larger table to confirm we are not capacity-bound on the head. Serving: int8 row-wise quantisation brings the serving table under 200 GB, shardable across a few hosts or replicated if latency matters.

The opinionated point: most teams spend memory on IDs that do not have enough data to learn a vector. Admission policy is the highest-return knob.

</details>

**Follow-ups:**

- How do you shard this table across GPUs? (Planner-based mix of table-wise, row-wise and column-wise; balance by lookups not just bytes.)
- What happens to recycled rows after eviction? (Reinitialise weight and optimizer state, or the new ID inherits a stale vector.)
- Would you consider moving cold rows to host memory? (Yes, UVM or software cache, if lookup locality is high.)

**Red flags:**

- Forgets optimizer state.
- Reaches for TT-Rec or QR first without profiling frequencies.

#### Q11.16 — Continual training, staleness and freshness
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Design the training and deployment loop for an ads CTR model that must react to new ads within an hour. Address label delay, staleness measurement, safety, and train-serve consistency.

**Listen for:**

- Base model plus incremental training on a stream; sparse updates pushed more often than dense.
- Label join window for clicks; trade-off with completeness.
- Staleness curve measured by frozen-model evaluation over days.
- Feature logging at serving to avoid skew; point-in-time correctness.
- Validation gates, rollback, and protection against bad data spikes.

<details markdown="1">
<summary>Model answer</summary>

Loop:

1. **Impression logging with features**: at serving, log the exact feature values (or feature IDs and versions) used for each impression. This is the single most important design decision for train-serve consistency; reconstructing features later always drifts.
2. **Label join**: clicks join to impressions within a window, e.g. 15 to 30 minutes for clicks (most clicks occur within a minute of impression). Emit the example when the window closes. Late clicks are rare and can be dropped or emitted as corrections.
3. **Trainer**: a long-running job warm-started from yesterday's checkpoint, consuming the stream in mini-batches; sparse parameters synced to serving parameter servers every few minutes (only changed rows), dense parameters every 30 to 60 minutes after validation. New ad IDs get rows on first sight (or after admission threshold) and benefit from content and advertiser features until their ID embedding learns.
4. **Periodic full retrain**: weekly or on architecture change, from a longer window, to remove path-dependence of continual training and to test reproducibility.

Staleness measurement: freeze a model at time $t$; evaluate on hours or days $t+1\ldots t+7$ against a continually updated model; plot NE gap vs age. That curve, multiplied by revenue sensitivity to NE, tells you what freshness is worth and justifies the infra cost.

Safety: each candidate update is evaluated on a recent holdout stream (NE, calibration by slice, prediction distribution); push is blocked on regression beyond thresholds. Guard against data incidents: a logging bug that drops clicks for an hour will teach the model that everything is bad; detect via label-rate anomaly detection and pause training. Keep the last $N$ good checkpoints for instant rollback. Calibration layer retrained more often than the model.

The thing nobody tells you: continual training makes the model's behaviour path-dependent, so offline experiments must replay the same stream with the same warm start, or comparisons are meaningless.

</details>

**Follow-ups:**

- How do you A/B test a continually trained model? (Both arms continually trained from the same stream; beware arms feeding each other's data.)
- What about the feedback loop: the model trains on data it selected? (Exploration traffic, propensity logging, monitoring of diversity.)
- How does freshness interact with negative downsampling and delayed conversions? (Covered in the CVR chapter.)

**Red flags:**

- Daily batch retrain proposed for one-hour freshness.
- No mention of feature logging or data-incident protection.

#### Q11.17 — Sparse optimizers and their pitfalls
`Level: Staff` · `Type: Concept` · `Time: ~10 min`

**Ask:** Why do large recsys models use different optimizers for embeddings and dense layers? What goes wrong if you use dense Adam with weight decay on a billion-row table?

**Listen for:**

- Memory: Adam's two moments per parameter; row-wise AdaGrad.
- Lazy updates: untouched rows; stale moments when rare IDs reappear.
- Weight decay on all rows each step is $O(\text{table})$ and over-regularises rare IDs.
- Per-coordinate learning rates for heavy-tailed frequencies; FTRL for sparsity.
- Different learning rates and warmup for sparse and dense.

<details markdown="1">
<summary>Model answer</summary>

Embeddings are huge and sparsely touched; dense layers are small and touched every step. Dense Adam on a billion-row table has three problems. Memory: two extra fp32 tensors per parameter triple the footprint. Compute: a true dense update touches all rows every step, impossible at this scale, so implementations do sparse (lazy) Adam, updating only touched rows; then an ID seen once every 10,000 steps has moment estimates frozen from its last update, the bias correction uses the global step not the row's step, and effective step sizes become erratic. Weight decay: decoupled decay applied to all rows each step is again $O(\text{table})$, and applied only on touch it means frequent IDs are decayed far more than rare ones. Either way it is not what you intended.

Row-wise AdaGrad keeps one accumulator per row (sum of squared gradient norms divided by $d$), giving per-row adaptive learning rates: rare IDs keep large steps, frequent IDs anneal. It costs $1/d$ of the table and is robust. For regularisation, use frequency-aware L2 applied only to rows in the batch (DIN's mini-batch-aware regulariser scales penalty by inverse frequency), or none at all and rely on admission thresholds. For sparse linear models where exact zeros matter, FTRL-Proximal.

Dense layers can use Adam or LAMB with normal decay. Sparse and dense typically need different learning rates (embeddings often 10 to 100x larger) and the embedding learning rate warmup matters for stability in large-batch training.

</details>

**Follow-ups:**

- What breaks when you scale batch size 8x for throughput? (Rare IDs get fewer updates per example seen; need learning-rate retuning; possible quality loss.)
- How do you checkpoint optimizer state for incremental training? (Row-wise state is small; save with the table and reset for recycled rows.)

**Red flags:**

- Believes optimizer choice for embeddings is a minor detail.

#### Q11.18 — Calibration drift after deploy
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Three days after deploying a continually trained CTR model, predicted-over-observed clicks drifts from 1.00 to 1.12 globally and keeps rising slowly. Nothing else changed. Give me your hypotheses and how you would tell them apart quickly.

**Listen for:**

- Label pipeline problems: join window, dropped click logs, bot filtering changes.
- Feedback loop: model's own selection shifting traffic to over-predicted items.
- Downsampling or weighting changes; calibrator stale.
- Feature drift, e.g. a counter feature broken or a default value used.
- Diagnostics by slice and by time-since-item-creation; replay.

<details markdown="1">
<summary>Model answer</summary>

Hypotheses and discriminating checks:

1. **Labels are being lost.** Click logging or join changed (latency increased, join window now cuts late clicks, spam filtering more aggressive). Check: observed CTR trend on a control model or on raw logs independent of the trainer. If control is also "over-predicting", it is labels.
2. **Selection feedback loop.** The new model over-predicts a set of items, ranks them higher, they get more impressions, and continual training is too slow to correct, so the mix shifts toward over-predicted items. Signature: drift concentrated in items whose impression share grew most since launch; calibration within fixed item cohorts is stable. Mitigate with faster calibration retraining, exploration, and slice-calibration alerts.
3. **Calibrator not updating** while the base model's logit distribution shifts (e.g. the trainer's downsampling rate or weighting changed). Check calibrator training timestamps and the logit distribution.
4. **Broken feature.** A real-time feature service partially failing and serving defaults that correlate with higher predictions. Check null and default rates per feature over time in serving logs; compute calibration by feature-present versus feature-missing.
5. **Real-world shift** (holiday, competitor, outage in a big client). Usually not monotone over three days and shows in control too.

Fastest triage: (a) calibration of the old model shadow-scoring the same traffic: if it is also drifting, it is labels or world; (b) calibration by slice: concentrated or uniform; (c) serving feature health. Meanwhile, apply a temporary global recalibration as a mitigation, since the auction is overcharging, while root-causing.

</details>

**Follow-ups:**

- How would you design monitoring to catch this on day one? (Per-slice calibration with control-model comparison and alert thresholds.)
- What if the drift only appears in the treatment arm of an A/B? (Points to the model or its feedback loop, not labels.)

**Red flags:**

- Retrain from scratch as the first step.
- No use of a control or shadow model to separate label issues from model issues.

#### Q11.19 — Serving budget: 1,000 candidates in 30 ms
`Level: Staff` · `Type: Design | Math` · `Time: ~20 min`

**Ask:** Product wants the ranking model to score 1,000 candidates per request at 50,000 QPS with a 30 ms p99 budget for the ranking stage. The proposed model has a DCN-v2 cross network, a 3-layer MLP, and DIN-style target attention over a 1,000-event user history. Estimate compute and memory traffic, say whether CPU or GPU serving is viable, and redesign the model to fit if needed.

**Listen for:**

- FLOPs per candidate broken down by component, then per request, then fleet-wide.
- Recognition that per-candidate target attention over long histories dominates.
- Splitting user-side computation (once per request) from candidate-side computation (per candidate).
- Embedding fetch bytes per request as a separate budget from FLOPs.
- Tail latency reasoning: batching, padding, and fan-out, not only averages.

<details markdown="1">
<summary>Model answer</summary>

**Assumptions.** About 200 sparse features at 64 dims plus dense features, concatenated input of roughly 2,000 dims. Count multiply-accumulates (MACs); FLOPs are twice that.

**Per-candidate compute.**

- Three full-rank cross layers at $2000 \times 2000$: about 12M MACs.
- MLP 2000 → 1024 → 512 → 1: about $2.0\text{M} + 0.5\text{M} \approx 2.6$M MACs.
- DIN activation unit: a small MLP (say 256 → 64 → 1 on concatenated behaviour, target, and product features) applied to each of 1,000 behaviours: about $1000 \times 16\text{k} = 16$M MACs.

Total around 31M MACs, call it 60 MFLOPs per candidate. Per request: $1000 \times 60\text{M} = 60$ GFLOPs. Fleet: $50{,}000 \times 60\text{G} = 3$ PFLOP/s.

**Viability.** A well-tuned CPU server sustains perhaps 1 to 2 TFLOP/s on these shapes, so CPU serving needs on the order of 2,000 servers just for math, before overhead. A modern inference GPU sustaining a realistic 100 to 200 TFLOP/s on batched, mixed-precision recsys kernels needs on the order of 15 to 30 GPUs plus headroom for peaks and redundancy, so perhaps 50 to 60. GPU is clearly the right substrate, but the design is still wasteful.

**Memory traffic.** Naively fetching all 200 embeddings for every candidate is $1000 \times 200 \times 64 \times 2$ bytes $\approx 25$ MB per request, or 1.3 TB/s fleet-wide over the network. That is the real killer. But roughly half the features are user or context features that are identical across candidates: fetch them once. Item features for hot items can be cached in serving-host memory with high hit rates because item popularity is heavy-tailed. Realistic traffic drops by 5 to 10x.

**Redesign.**

1. **User-candidate split.** Encode the user history once per request with a transformer or pooling into, say, a small set of interest vectors. Replace per-candidate DIN over 1,000 events with target attention over 1,000 cached keys using a dot product (1000 × 64 = 64k MACs per candidate), or retrieve the top 100 relevant events first, in the spirit of SIM and TWIN. Attention cost drops by 100x or more.
2. **Low-rank cross layers.** DCN-v2's mixture of low-rank experts with rank 256 cuts each cross layer from 4M to about 1M MACs.
3. **Cascade.** Score all 1,000 with a cheap model, send the top 200 to the heavy one. A 5x cut with typically negligible loss if the first stage recall is measured.

After the redesign, per-candidate cost is around 5 to 8 MFLOPs, an order of magnitude lower.

**Tail latency.** At p99, what hurts is fan-out to embedding shards (the slowest of N calls), variable candidate counts causing padding, and GPU queueing. Mitigations: hedged requests to replicas, fixed-size batch buckets, a hard deadline with fallback to the cheap model's scores, and co-locating hot embeddings with the model.

</details>

**Follow-ups:**

- Which of these redesigns changes model quality most, and how would you measure the loss?
- How does the answer change if the user history must reflect events from the last 10 seconds?
- What does a 2x traffic spike do to p99, and what is your degradation plan?

**Red flags:**

- Only counting MLP FLOPs and ignoring attention over history.
- Ignoring embedding fetch bandwidth.
- Proposing CPU autoscaling without a number.

#### Q11.20 — Pruning 3,000 features without losing NE
`Level: Staff` · `Type: Design | Trade-off` · `Time: ~20 min`

**Ask:** Your CTR model has accumulated 3,000 features over five years. Serving cost, training data size and on-call pain are all growing, and nobody knows which features matter. Design a programme to cut the feature set substantially, explain how you would measure importance reliably, and how you stop the problem coming back.

**Listen for:**

- Skepticism of single-shot importance scores (gradient saliency, permutation on correlated features).
- Group ablation with retraining as the ground truth, and cheaper proxies to shortlist candidates.
- Cost attribution per feature: storage, fetch latency, pipeline dependencies, incident history.
- Correlated and redundant features handled as groups.
- Governance: feature owners, an admission bar, expiry.

<details markdown="1">
<summary>Model answer</summary>

**Frame it as an economics problem.** Every feature has a value (NE contribution, online metric contribution) and a cost (bytes in logs, embedding memory, serving fetch latency, upstream pipeline dependencies, past incidents). The goal is the Pareto frontier, not the minimum feature count.

**Step 1: cost inventory.** For each feature, record owner, upstream source, logged bytes per example, embedding rows, p99 fetch latency, and number of incidents in the last year it caused. In most mature systems a few hundred features account for most of the cost and a different few hundred for most of the value. Usually 30 to 50% of features have no living owner.

**Step 2: cheap importance proxies to shortlist.** Options, all imperfect:

- **Permutation importance** on a held-out set: shuffle a feature, measure NE loss. Fast, but underestimates importance for features with correlated substitutes (shuffle one, the model leans on the twin).
- **Learned gates.** Add a scalar gate per feature or feature group with an L1 or hard-concrete (L0) penalty, train once, read off which gates go to zero. Good at finding redundancy because the penalty makes the model pick one of the twins.
- **Embedding norm and usage statistics.** Features with tiny embedding norms or near-constant values are dead weight.

Use these to rank, never to decide.

**Step 3: group ablation with retraining.** Cluster features by source and correlation (for example all "advertiser 7-day counters"). Remove a group, retrain from scratch or from a warm start for a fixed budget, and measure paired NE (see the noise-floor reasoning: you need a paired comparison to see 0.02% effects). Run many groups in parallel; this is a compute investment of perhaps a few hundred training runs, cheap compared to running 3,000 features forever. Then confirm the final cut set in one combined online A/B test, because offline interactions between removals are not additive.

**Step 4: decide with a threshold.** Remove any group whose NE contribution per unit cost falls below a set bar, for example less than 0.01% NE per 1 ms of p99 or per 1 TB per month of logs. Expect to remove 30 to 60% of features for under 0.05% NE, and to gain more than that back by spending the saved budget on longer sequences or wider models.

**Step 5: governance so it does not recur.**

- Every feature has an owner and a review date; unowned features are removed at the next pruning cycle.
- New features clear an admission bar measured the same way.
- Quarterly automated gate-based scans flag candidates.
- Upstream deprecations must notify feature consumers through the feature store's lineage graph.

The thing nobody tells you: the largest win is often reliability, not cost. Each removed upstream dependency is one fewer way for a broken pipeline to silently corrupt your model at 3 a.m.

</details>

**Follow-ups:**

- Removing a feature hurts one advertiser segment by 2% while the aggregate is flat. What do you do?
- How do you handle features that another team's model consumes as your model's output?
- Why might a feature with zero offline importance still matter online?

**Red flags:**

- Ranking by gradient saliency and deleting the bottom half in one launch.
- Ignoring correlation between features.
- No mechanism to prevent re-accumulation.

### Principal

#### Q11.21 — Where is the next unit of quality: scaling laws in recsys
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** You have a mature DLRM-style CTR stack. Leadership asks whether to invest the next two years in scaling dense compute (Wukong or HSTU style), in longer user sequences, in fresher training, or in better features and data. How do you decide and what is your plan?

**Listen for:**

- Treats it as an empirical question with cheap experiments to estimate return curves.
- Inference cost per candidate times candidates is the binding constraint; ROI per FLOP.
- Understands what recsys scaling laws claim and where they are conditional.
- Portfolio thinking, staged bets, kill criteria; hardware and platform dependencies.
- Organisational aspect: who builds what, how to measure progress.

<details markdown="1">
<summary>Model answer</summary>

I would refuse to answer from intuition and instead build the return curves in one quarter:

1. **Freshness curve**: frozen-model evaluation across days gives NE loss per hour of staleness. If going from hourly to 10-minute updates is worth more than 0.3% NE, freshness is a cheap win because it is infra rather than research.
2. **Sequence-length curve**: train the same model with $L = 100, 1\text{k}, 10\text{k}$ (via retrieval-based long sequences) and measure NE by user activity decile. Expect diminishing returns, concentrated in heavy users.
3. **Compute-scaling curve**: train 3 to 4 sizes of a scalable architecture (e.g. Wukong-style stacked interaction blocks, or a sequential transducer) at fixed data and plot NE vs training FLOPs and vs inference FLOPs per candidate. The published work reports power-law improvements over one to three orders of magnitude of compute, but those results depend on architecture choices, data volume and how the baseline was tuned. Fit my own exponent.
4. **Feature and data curve**: last year's feature launches give an empirical rate of NE per engineer-quarter.

Then convert all four to revenue per unit cost. The binding constraint is usually serving: a ranker scoring 1,000 candidates at 200k QPS spends $2\times10^8$ candidate evaluations per second; doubling per-candidate FLOPs doubles a fleet that may already cost tens of millions a year. Architectures that move compute from per-candidate to per-request (user-side encoders computed once, candidate-side precomputed, cheap interaction) change that calculus, which is why sequential user models with cheap target interaction are attractive.

My likely plan for a typical mature stack: (a) freshness and feature-logging fixes first, because they are low-risk; (b) a scaled-up architecture bet with a dedicated team and a hardware plan, explicitly gated: if the measured exponent does not justify inference cost at the next model size by month 6, stop; (c) long sequences via a retrieval-based design as part of (b), since user-sequence models are where recent scaling evidence is strongest; (d) keep a small features team because it is reliable. Report progress as a compute-normalised NE curve, not anecdotes.

</details>

**Follow-ups:**

- How do you avoid confounding the scaling curve with hyperparameter tuning? (Tune each size or use transfer rules; compare compute-optimal frontiers.)
- What if the bigger model needs GPUs at serving and the fleet is CPU? (Hardware migration plan; see next question.)
- How do you sell a two-year bet with uncertain payoff? (Staged milestones, each with a shippable intermediate.)

**Red flags:**

- Answers with a favourite architecture.
- No cost model; ignores inference.

#### Q11.22 — Migrating training and serving to GPU-sharded embeddings
`Level: Principal` · `Type: Strategy | Design` · `Time: ~25 min`

**Ask:** Your org trains CTR models on a CPU parameter-server cluster with asynchronous SGD. You propose moving to synchronous GPU training with model-parallel embeddings. Make the technical case, describe the architecture, the risks, and how you would run the migration.

**Listen for:**

- Hybrid parallelism: model-parallel embeddings with all-to-all, data-parallel dense with all-reduce.
- Sharding strategies and planner; memory hierarchy (HBM, host, SSD); caching hot rows.
- Async to sync changes optimisation dynamics; need retuning; reproducibility gains.
- Migration: parity first, then exploit; dual running; cost model; team skills.
- Serving implications, continual training compatibility.

<details markdown="1">
<summary>Model answer</summary>

Case: CPU PS training is bounded by dense compute (cannot scale interaction layers or sequence models), stale gradients from async updates limit batch size and hurt reproducibility, and the cost per training example is higher once models are compute-heavy. GPU training enables the architectures that scale (attention over sequences, deep interaction stacks), synchronous large-batch training with reproducible results, and faster iteration.

Architecture: each GPU owns a shard of the embedding tables. Forward: input IDs are bucketed by owning GPU, an all-to-all sends IDs, owners look up and pool, a second all-to-all returns pooled embeddings to the data-parallel ranks. Dense layers are replicated and synced with all-reduce. Backward mirrors this with an all-to-all of embedding gradients, and owners apply a fused sparse optimizer (row-wise AdaGrad). A sharding planner assigns tables table-wise, row-wise, column-wise or table-row-wise using a cost model of memory, lookup bandwidth and communication; tiny tables are replicated. Tables larger than aggregate HBM use a cache: hot rows in HBM, the rest in host memory over UVM or a software cache, with prefetching driven by the input pipeline.

Risks: (1) quality regression from async-to-sync and batch-size change: learning rates, warmup, and regularisation need retuning; expect weeks of parity work. (2) All-to-all becomes the bottleneck at scale, especially across nodes; topology-aware sharding and pipelining of communication with compute are required. (3) Continual training and incremental push to serving must be rebuilt. (4) Embedding tables exceeding HBM means cache miss storms on distribution shifts. (5) Team skills and on-call burden.

Migration: phase 0, build a cost model and a parity target (NE within noise of the CPU model at equal data). Phase 1, run both pipelines on the same data, ship the GPU model at parity to de-risk infra. Phase 2, exploit: larger dense models, longer sequences, with each step justified by measured gains. Phase 3, decommission PS. Keep serving decoupled: the serving side may stay CPU for embeddings plus GPU for dense, with the training checkpoint converted. Success metrics: cost per trained example, time-to-train, NE frontier, and engineer iteration speed.

</details>

**Follow-ups:**

- What would make you not migrate? (Model family that is embedding-bound with little dense compute, and no plan to change it.)
- How do you handle a 20 TB table? (Row-wise across nodes plus host-memory tiers, admission policies, compression.)
- How do you prevent the platform team from becoming a bottleneck for modelling teams? (Self-serve planner, standard modules, clear SLAs.)

**Red flags:**

- Talks only about GPUs being faster, not about communication and optimisation dynamics.
- No parity phase.

#### Q11.23 — Post-mortem: the model that overspent advertiser budgets
`Level: Principal` · `Type: Strategy | Debugging` · `Time: ~20 min`

**Ask:** A CTR model launch passed all offline checks and a 1% A/B. At 100% ramp, over 48 hours, some advertisers' spend went up 30% with flat conversions and a large customer escalated. Run the post-mortem: what probably happened, and what organisational and technical changes do you make so it cannot happen again?

**Listen for:**

- Small-ramp experiments do not capture marketplace equilibrium effects (auction prices, budget pacing, competitor response).
- Slice miscalibration hidden by global calibration.
- Guardrail metrics at advertiser level; ramp design; automatic rollback.
- Blameless post-mortem structure; ownership of calibration and launch criteria.
- Changes to launch process: staged ramps, budget-split tests, advertiser-level holdouts.

<details markdown="1">
<summary>Model answer</summary>

Likely mechanics: the new model over-predicted pCTR for a subset of ads (slice miscalibration: a new feature that inflated scores for certain formats or verticals). At 1%, the treatment arm competes in auctions mostly against control-arm-scored ads and budgets are shared across arms, so equilibrium effects are muted; spend shifts were within noise. At 100%, all bids are scaled by the inflated pCTR, auctions clear at higher prices, auto-bidders and pacing algorithms respond with lag, and advertisers in the affected slice win more expensive impressions without more value. Global calibration probably looked fine.

Post-mortem structure: timeline, detection gap (48 hours is too long: why did no alert fire?), root cause (technical), contributing factors (process), and action items with owners.

Technical actions:

- Per-slice calibration monitors (advertiser, vertical, format, placement) with alerting and an automated calibration fallback.
- Advertiser-level guardrails in launch criteria: distribution of spend change and ROI change per advertiser cohort, not just totals.
- Budget-split or advertiser-randomised experiments for models that change pricing, to measure marketplace effects.
- Staged ramp (1%, 10%, 50%, 100%) with hold periods long enough for pacing equilibrium, automatic rollback on guardrail breach.

Organisational actions:

- A clear owner for "probability correctness" across models (calibration is a platform, not a per-team afterthought).
- Launch review that includes marketplace and advertiser-success stakeholders for pricing-affecting changes.
- A documented definition of done for ranking launches, including leakage audit and slice calibration.
- Customer communication protocol and credit policy for incidents.

The meta-lesson I would say out loud: in two-sided marketplaces, an A/B test on one side measures a partial-equilibrium effect. Principal engineers own designing the measurement so that it matches the decision.

</details>

**Follow-ups:**

- How do you quantify advertiser harm for credits? (Counterfactual spend under the old model's pCTR, replayed auctions.)
- How do you stop teams gaming the new launch gates? (Gates set and owned centrally; metrics computed by a neutral pipeline.)

**Red flags:**

- Blames individuals.
- Proposes only "more offline testing".

## Case study / design exercise

**Prompt.** Redesign the CTR model for a social feed ads ranker.

**Constraints and numbers.**

- 800M daily users, 12B ad impressions per day, average CTR 0.9%.
- Per request: 1,500 candidates from retrieval, final ranking must complete in 40 ms p99 including feature fetch.
- Current model: DeepFM-style, 30 sparse features, CPU serving, daily retrain, average-pooled last-50 clicks.
- Business goals: +2% revenue at neutral or better advertiser ROI within 3 quarters; new ads should reach stable delivery within 2 hours.
- Infra: up to 256 training GPUs; serving can add GPUs for dense compute but embeddings must fit in host memory of a fixed fleet.

**Expected phases (30 to 45 minutes).**

1. Clarify the objective and metrics: NE, slice calibration, GAUC, revenue and advertiser ROI guardrails.
2. Diagnose the current system's likely biggest gaps: freshness (daily), user modelling (average pooling), calibration.
3. Propose the architecture: two-stage ranking (light pre-ranker on 1,500 candidates, heavy ranker on top 200), DCN-v2 interaction, target attention over short history plus retrieval-based long history, position shallow tower, field-aware calibrator.
4. Training: continual training with feature logging, downsampling with correction, label join windows.
5. Scale and cost: embedding budget plan, GPU training sharding, serving latency budget per stage.
6. Rollout: staged ramps, marketplace-aware experiments, monitoring.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Problem framing | Correct metrics including calibration and slices | Ties metrics to auction economics and advertiser outcomes, defines guardrails |
| Modelling | Sensible architecture with justification for each component | Prioritises by expected return per cost; identifies which component carries most of the gain |
| Data and training | Continual training, feature logging, downsampling correction | Designs for label incidents, path dependence, reproducibility |
| Systems | Latency budget split across stages, embedding memory estimate | Hardware roadmap, per-request versus per-candidate compute shifting |
| Launch | A/B with guardrails | Marketplace-aware experiment design, staged ramp, rollback automation |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Metrics.** Primary offline: NE on next-day unsampled data; GAUC per request; calibration ratio by placement, format, vertical, advertiser size, and ad age. Online: revenue, CTR, advertiser ROI (conversions per spend) distribution, cost per conversion for top advertisers, user-side guardrails (ad hide rate, session time).

**Biggest gaps.** Daily retrain means new ads rely on non-ID features for up to 24 hours; freshness curve will likely show 1 to 2% NE loss at day-old ages. Average pooling of 50 clicks loses target relevance. These two likely carry most of the 2%.

**Architecture.**

- Stage A, pre-ranker: two-tower or lightweight DCN on 1,500 candidates, 8 ms budget, user tower computed once per request.
- Stage B, ranker on top 200: embeddings (row-wise AdaGrad, admission threshold, mixed dimension), DCN-v2 low-rank 3 layers parallel with a 3-layer MLP; short-term target attention over last 200 events with time-delta embeddings; long-term via SIM hard search over category plus ETA-style hashing on a lifelong store, $K=100$; position and device shallow tower dropped at serving; field-aware calibrator on (logit, placement, format, country). 20 ms budget on GPU for dense; embeddings on host CPU memory with int8 quantisation.
- Feature fetch: 10 ms budget, parallel, with timeouts and logged defaults.

**Cost check.** Stage B: 200 candidates, per-candidate dense ~20 MFLOPs plus attention $200\times(200+100)\times128\approx 7.7$ MMACs: on the order of 5 GFLOPs per request. At, say, 300k peak QPS that is about $1.5\times10^{15}$ FLOP/s: a few hundred modern GPUs at realistic utilisation. Acceptable if revenue math holds; otherwise shrink the candidate set or move compute per request.

**Training.** Feature logging at serving; click join window 30 minutes; negatives downsampled to 10% with logit correction $\log 0.1$; continual training from a weekly base with sparse pushes every 5 minutes and dense every hour after validation gates; calibrator retrained hourly. GPU training with table-row-wise sharding across 64 to 128 GPUs.

**Launch.** Shadow scoring for calibration by slice; 1% to 5% to 25% to 50% ramps with 48-hour holds; budget-split test for the final decision; automatic rollback on advertiser ROI or slice calibration guardrails.

**Expected outcome.** Freshness +0.5 to 1% NE, target attention plus long sequence +0.5 to 1.5%, interaction and calibration improvements a few tenths. Revenue translation depends on auction elasticity and should be measured, not promised.

</details>

## Rapid-fire round

<details markdown="1">
<summary>Answers</summary>

1. **What does NE of 1.0 mean?** The model is no better than predicting the background CTR for every impression.
2. **Logit correction for keeping 2% of negatives?** Add $\log 0.02\approx -3.9$ to the logit.
3. **FM pairwise term complexity?** $O(k\bar n)$ with $\bar n$ non-zeros.
4. **Why does DIN avoid softmax?** To preserve the intensity of the user's interest in the target.
5. **What is GAUC?** Impression- or click-weighted average of per-user or per-request AUC.
6. **Polynomial degree of 3 DCN-v2 cross layers?** Up to 4.
7. **Row-wise AdaGrad memory overhead?** One scalar per row, about $1/d$ of the table.
8. **QR trick memory for $10^8$ IDs?** About $2\times10^4$ rows total at $m=10^4$, versus $10^8$.
9. **Why is isotonic regression risky on small slices?** Step-function overfitting and ties.
10. **What does the shallow tower do at serving?** Dropped or fixed, so only position-free relevance is served.
11. **Why is global AUC misleading?** It rewards cross-user discrimination that within-request ranking never uses.
12. **Main cost of long-sequence target attention?** Proportional to candidates times sequence length times dimension.
13. **Model parallel versus data parallel in DLRM?** Embeddings model-parallel with all-to-all; MLPs data-parallel with all-reduce.
14. **One thing to log at serving to avoid skew?** The exact feature values used for scoring.

</details>

## Preparation notes for candidates

- Be able to derive on a whiteboard: the FM trick, the downsampling correction, the DCN-v2 degree argument, NE, and the cost of target attention. These come up constantly and are where precise candidates separate.
- Learn the economics: how pCTR enters eCPM and pricing, why calibration matters, what a 0.1% NE gain is worth. Read the Facebook and Google ads papers end to end; they are still the best short descriptions of production reality.
- Practice the debugging narratives: offline-online gaps, calibration drift, leakage. Interviewers at Staff level care more about these than about architecture names.
- Build something: a small DeepFM or DCN-v2 on a public CTR dataset (Criteo, Avazu), then add downsampling with correction, a calibrator and GAUC. You will learn more than from reading ten papers.
- Common traps: claiming big gains from interaction layers, ignoring optimizer state in memory estimates, evaluating downsampled models on downsampled data, feeding logged positions at serving.
- Related chapters: [Learning to rank](./10_learning_to_rank.md), [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md), [Computational advertising](./15_computational_advertising.md), [Evaluation and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

## Further reading

- McMahan et al., 2013, *Ad Click Prediction: a View from the Trenches* — FTRL-Proximal, per-coordinate rates, and a catalogue of production lessons.
- He et al., 2014, *Practical Lessons from Predicting Clicks on Ads at Facebook* — normalized entropy, data freshness, downsampling recalibration.
- Weinberger et al., 2009, *Feature Hashing for Large Scale Multitask Learning* — the hashing trick and its collision analysis.
- Rendle, 2010, *Factorization Machines* — the model and the linear-time trick.
- Juan et al., 2016, *Field-aware Factorization Machines for CTR Prediction* — FFM.
- Cheng et al., 2016, *Wide & Deep Learning for Recommender Systems* — memorisation plus generalisation.
- Guo et al., 2017, *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction* — shared embeddings for FM and MLP.
- Wang et al., 2017, *Deep & Cross Network for Ad Click Predictions* and Wang et al., 2021, *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems* — explicit crosses; v2 is the practical default.
- Song et al., 2019, *AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks* — attention over fields.
- Zhou et al., 2018, *Deep Interest Network for Click-Through Rate Prediction* and Zhou et al., 2019, *Deep Interest Evolution Network for Click-Through Rate Prediction* — target attention and interest evolution.
- Pi et al., 2020, *Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction* (SIM); Chen et al., 2021, *End-to-End User Behavior Retrieval in Click-Through Rate Prediction Model* (ETA); Chang et al., 2023, *TWIN: TWo-stage Interest Network for Lifelong User Behavior Modeling in CTR Prediction at Kuaishou* — the long-sequence line.
- Naumov et al., 2019, *Deep Learning Recommendation Model for Personalization and Recommendation Systems* — DLRM and hybrid parallelism.
- Shi et al., 2020, *Compositional Embeddings Using Complementary Partitions for Memory-Efficient Recommendation Systems*; Ginart et al., 2021, *Mixed Dimension Embeddings with Application to Memory-Efficient Recommendation Systems*; Yin et al., 2021, *TT-Rec: Tensor Train Compression for Deep Learning Recommendation Model Embeddings* — embedding compression.
- Liu et al., 2022, *Monolith: Real Time Recommendation System With Collisionless Embedding Table* — collisionless tables, real-time training.
- Pan et al., 2020, *Field-aware Calibration: A Simple and Empirically Strong Method for Reliable Probabilistic Predictions* — slice-aware calibration.
- Guo et al., 2019, *PAL: A Position-bias Aware Learning Framework for CTR Prediction in Live Recommender Systems* — position factorisation.
- Zhang et al., 2024, *Wukong: Towards a Scaling Law for Large-Scale Recommendation* and Zhai et al., 2024, *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* — scaling in recsys.
