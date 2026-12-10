---
title: "14 - Recommender Systems End to End"
tags: [interviews, recommender-systems, collaborative-filtering, candidate-generation, re-ranking, bandits, reinforcement-learning, cold-start, marketplace]
---

# 14. Recommender systems end to end

[Contents](../README.md) | [Previous: User modeling](./13_user_modeling_and_embeddings.md) | [Next: Computational advertising](./15_computational_advertising.md)

> *A recommender is a policy that writes its own training data; everything else is a footnote to that sentence.*

## Why this matters at Staff and Principal level

Almost every candidate who reaches a Staff loop can draw the funnel: candidate generation, ranking, re-ranking, serve. That diagram is table stakes. What separates levels is whether the candidate understands that each box is a *biased sampler of the box after it*, that the logged data is produced by yesterday's policy, and that the objective the team optimizes is a negotiated proxy for something nobody can measure directly (long-term satisfaction, creator health, marketplace liquidity). Recommendation is the area of applied ML where the closed loop is tightest and where offline metrics lie most fluently.

Senior engineers plateau in a predictable place: they can tune a ranker, add a feature, and run an A/B test, but they treat the system as a supervised learning problem with a fixed data distribution. They are surprised when a model that wins offline by 2% NDCG loses online, when a diversity tweak raises a 7-day metric while depressing the 1-day metric, or when a "harmless" exploration budget turns into a creator-ecosystem decision. Staff engineers reason about the loop: exposure bias, selection bias in labels, the counterfactual nature of evaluation, and the interaction between stages. Principal engineers reason about the *portfolio*: which objectives the company should encode, how multiple surfaces share models and data, what research bets (RL for long-term value, generative recommenders) are worth a multi-year investment, and how to keep integrity constraints from being negotiated away one experiment at a time.

This chapter is deliberately broad because the job is broad. You must be able to derive implicit ALS on a whiteboard, explain why the top-K off-policy correction exists, size a real-time feature pipeline, and then switch registers and argue with a VP about why "time spent" is a dangerous north star. Interviewers should use this chapter to probe that range; candidates should use it to find the parts of the loop they have never personally closed.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism depth | Knows MF, two-tower, MMR; can implement one | Derives ALS updates, logQ correction, LinUCB bounds, IPS estimators; knows when each breaks | Connects mechanisms to system-level failure modes and chooses which to invest in |
| Feedback-loop reasoning | Mentions "popularity bias" | Diagnoses exposure bias, designs propensity logging and exploration traffic, quantifies variance | Designs the org's data contract so counterfactual learning is possible at all; owns exploration as a product decision |
| Objective design | Optimizes the given metric | Builds multi-objective value models, identifies proxy failures, ties short-term to long-term via surrogates | Sets the north star with leadership, encodes creator and integrity objectives as constraints, defends them |
| Scope | One model or stage | Full funnel for one surface; cross-stage consistency | Multiple surfaces, shared platform, multi-year roadmap, build-vs-buy |
| Production judgement | Ships with guidance | Anticipates latency, freshness, and cold-start failure modes; designs guardrails | Runs post-mortems that change org practices; knows which incidents are structural |

## Primer: what you must own

This primer walks through a production recommender system from end to end: the multi-stage funnel, the classic and neural models that generate and rank candidates, the re-ranking layer that shapes the final slate, and the surrounding machinery of exploration, cold start, bias correction, long-term optimisation, real-time features, evaluation, marketplace health and integrity. It follows the order in which a request flows through the system, then moves to the cross-cutting concerns that decide whether the system stays healthy over months. Each section opens with the core idea in one sentence, builds intuition with a small worked example, and only then introduces formulas, with every symbol defined where it appears.

### 1. The funnel and why each stage exists

**The idea in one sentence.** A recommender is a funnel of progressively more expensive models, because you cannot afford to score billions of items with your best model in a fraction of a second, and because each stage optimises a different goal.

**Building intuition.** Think of hiring for a job with 10,000 applicants. A recruiter skims CVs for keywords (cheap, high recall), a phone screen narrows the pool to a few dozen (moderate cost), on-site interviews pick the best handful (expensive, precise), and finally a hiring committee checks that the team as a whole is balanced (a property of the group, not of any one person). A recommender does the same thing with items.

The diagram below shows the full request path, including the logging loop that feeds the next generation of models.

```mermaid
flowchart LR
  A[Corpus 100M-10B items] --> B[Candidate generation many sources]
  B --> C[Merge and dedupe 1k-10k]
  C --> D[Lightweight pre-rank]
  D --> E[Heavy ranker multi-task 100s]
  E --> F[Re-rank diversity calibration policy]
  F --> G[Slate served]
  G --> H[Logging impressions actions propensities]
  H --> B
  H --> E
```

**A worked example of the compute budget.** A typical request has a budget of 50-200 ms end to end, and the heavy ranker can cost a few GFLOPs per candidate. Suppose it costs 1 GFLOP per candidate and the corpus has 1 billion items. Scoring everything would take $10^9 \times 10^9 = 10^{18}$ FLOPs, which is about 10,000 seconds on an accelerator doing $10^{14}$ FLOPs per second. Scoring 300 candidates takes $3 \times 10^{11}$ FLOPs, about 3 ms on the same hardware. The funnel is what turns an impossible request into a cheap one: cheap models shrink 1 billion items to a few thousand, a light pre-ranker shrinks those to a few hundred, and only those reach the heavy ranker.

**Each stage optimises something different.**

| Stage | What it optimises | Typical size out |
| --- | --- | --- |
| Candidate generation | Recall of what the ranker would like | 1k-10k after merge |
| Pre-rank | Cheap approximation of the ranker | a few hundred |
| Ranking | Pointwise or listwise expected value per item | 100s scored |
| Re-ranking | Slate-level properties: diversity, calibration, business rules, integrity | the final slate |

Re-ranking exists as its own stage because its goals are *not decomposable per item*. Whether a slate is diverse depends on all the items together, so no per-item score can capture it.

**A common confusion: where quality is actually lost.** The thing nobody tells you is that the most common source of lost quality is not any single model but **stage misalignment**. Imagine a retrieval model trained on clicks feeding a ranker trained on watch time. Retrieval systematically surfaces clickbait (high click rate, short watch), the ranker correctly demotes it, and the slots in the candidate budget that clickbait occupied are wasted. Every stage looks fine in isolation; the system as a whole underperforms.

```mermaid
flowchart LR
    A[Retrieval trained on clicks] --> B[Surfaces clickbait candidates]
    B --> C[Ranker trained on watch time]
    C --> D[Demotes clickbait]
    D --> E[Candidate budget wasted]
    E --> F[Fewer good items reach the slate]
```

**Why it matters in practice.** When a system underperforms, check alignment between stages before tuning any single model: are the stages trained on compatible objectives, and does retrieval recall what the ranker actually wants?

### 2. Collaborative filtering: item-item neighbours

**The idea in one sentence.** Item-item collaborative filtering recommends items that are similar to what you already engaged with, where "similar" means "engaged with by the same people".

**Building intuition.** If many people who watched film X also watched film Y, then X and Y are neighbours, even if they share no genre or actor. To score a candidate $j$ for a user, look at the items the user already rated, and take an average of their ratings weighted by how similar each one is to $j$.

**A small worked example.** A user rated item $i_1$ with 5 stars and item $i_2$ with 3 stars. The candidate $j$ has similarity $s_{1j} = 0.8$ to $i_1$ and $s_{2j} = 0.2$ to $i_2$. The predicted score is

$$
\hat r_{uj} = \frac{0.8 \times 5 + 0.2 \times 3}{0.8 + 0.2} = \frac{4.6}{1.0} = 4.6
$$

The candidate inherits mostly from $i_1$ because it is much more similar to it.

**The formula.** Similarity between items $i,j$ comes from co-interaction, for example cosine similarity over their user vectors (the columns of the user-item matrix), or adjusted cosine, which first subtracts each user's mean rating so that generous and harsh raters are comparable. The score for user $u$ and candidate $j$ is

$$
\hat r_{uj} = \frac{\sum_{i \in N(u)} s_{ij} \, r_{ui}}{\sum_{i \in N(u)} |s_{ij}|}
$$

Here $N(u)$ is the set of items user $u$ has interacted with (often restricted to those that are neighbours of $j$), $s_{ij}$ is the similarity between item $i$ and candidate $j$, and $r_{ui}$ is the user's rating or engagement with $i$. The denominator normalises by total similarity so the result stays on the rating scale.

**Why it has survived two decades.**

- **Explainable:** "because you watched X" is a natural explanation.
- **Cheap to serve:** neighbour lists are precomputed offline, so serving is a lookup.
- **Stable:** item-item relations change slower than user tastes, so lists stay valid for a long time.
- **Degrades gracefully:** if one neighbour list is poor, the others still contribute.

**Its weakness: popularity domination.** Raw co-occurrence counts are dominated by head items. A blockbuster co-occurs with almost everything simply because almost everyone watched it. Production systems therefore normalise: cosine, Jaccard (overlap divided by union), or a pointwise mutual information style score

$$
\mathrm{PMI}(i,j) = \log \frac{P(i,j)}{P(i)P(j)}
$$

Here $P(i)$ and $P(j)$ are the fractions of users who engaged with each item, and $P(i,j)$ is the fraction who engaged with both. PMI asks "do these co-occur more than chance would predict?" For example, if $P(i) = P(j) = 0.1$ and $P(i,j) = 0.05$, chance predicts $0.01$, so $\mathrm{PMI} = \log 5 \approx 1.61$: a strong association. PMI is noisy for rare items (one shared user can produce a huge ratio), so it is combined with **shrinkage on low counts**, which pulls scores built from few observations toward zero.

### 3. Matrix factorisation for explicit ratings

**The idea in one sentence.** Matrix factorisation explains each rating as a global average, plus a user bias, plus an item bias, plus the dot product of a short user vector and a short item vector, all learned from the observed ratings.

**Building intuition.** Picture the user-item rating matrix: millions of rows, millions of columns, almost all empty. Matrix factorisation assumes the matrix is roughly low rank: a handful of hidden "taste dimensions" (say, how much a film is action versus romance) explain most of it. Each user gets a vector $p_u$ of tastes; each item gets a vector $q_i$ of traits; their dot product says how well they match.

But much of a rating has nothing to do with matching. Some users rate everything high; some films are rated well by everyone. Biases capture this.

**A small worked example.** Suppose the global mean is $\mu = 3.5$, this user rates half a star above average ($b_u = +0.5$), this film is rated slightly below average ($b_i = -0.3$), and the taste match is $p_u^\top q_i = 0.4$. The prediction is $3.5 + 0.5 - 0.3 + 0.4 = 4.1$ stars. Notice that the biases moved the prediction by 0.2 net, and the personalised part by 0.4; on real data the bias part is often a large fraction of what can be explained.

**The objective.** Minimise over observed entries

$$
\min_{P,Q} \sum_{(u,i)\in \Omega} (r_{ui} - \mu - b_u - b_i - p_u^\top q_i)^2 + \lambda(\|p_u\|^2 + \|q_i\|^2 + b_u^2 + b_i^2)
$$

Here $\Omega$ is the set of observed (user, item) pairs, $r_{ui}$ is the observed rating, $\mu$ is the global mean rating, $b_u$ and $b_i$ are the user and item biases, $p_u$ and $q_i$ are the user and item latent vectors (the rows of matrices $P$ and $Q$), and $\lambda$ is the regularisation strength that keeps parameters small to avoid overfitting sparse users and items.

**Why it matters in practice.** The biases matter more than people expect; on Netflix-prize-style data, biases alone recover a large fraction of the gain over the global mean. Always fit a bias-only baseline first. If a complex model barely beats it, the personalised part is not earning its cost.

### 4. Implicit feedback: weighted ALS and BPR

**The idea in one sentence.** With implicit feedback (clicks, plays, purchases) you never see explicit dislikes, so implicit ALS treats every user-item pair as a weak preference signal with a confidence that grows with engagement, and solves it efficiently by alternating closed-form least-squares steps.

**Building intuition.** If a user played a song 30 times, they probably like it. If they never played it, they might dislike it, or they might simply never have seen it. Implicit ALS (Hu, Koren, Volinsky, 2008) handles this by saying: "every unobserved pair is a probable 0, but with low confidence; every observed pair is a 1, with confidence that grows with the count."

**The model.** With implicit feedback there are no negative labels, only counts $r_{ui} \ge 0$. Define the preference and the confidence:

$$
p_{ui} = \mathbb{1}[r_{ui} > 0], \qquad c_{ui} = 1 + \alpha r_{ui}
$$

Here $p_{ui}$ is 1 if the user engaged with the item at all and 0 otherwise, $c_{ui}$ is how much we trust that label, and $\alpha$ controls how fast confidence grows with the count. A log variant, $c_{ui} = 1 + \alpha \log(1 + r_{ui}/\epsilon)$ with a scale constant $\epsilon$, stops heavy counts from dominating. For example, with $\alpha = 40$, a user who played a song 3 times gets $c = 1 + 40 \times 3 = 121$, while an unplayed song gets $c = 1$: the observed 1 counts 121 times as much as the inferred 0.

The loss runs over **all** user-item pairs, not just observed ones:

$$
L = \sum_{u,i} c_{ui} (p_{ui} - x_u^\top y_i)^2 + \lambda \Big(\sum_u \|x_u\|^2 + \sum_i \|y_i\|^2\Big)
$$

Here $x_u$ is the user vector, $y_i$ is the item vector, both of dimension $f$, and $\lambda$ is the regularisation strength.

**Alternating least squares, step by step.** The loss is not convex in $x$ and $y$ jointly, but if you fix all item vectors $Y$, the problem for each user is an ordinary weighted least squares with a closed-form solution. Writing $C^u = \mathrm{diag}(c_{u\cdot})$ for the diagonal matrix of the user's confidences and $p(u)$ for the user's preference vector over all items:

$$
x_u = (Y^\top C^u Y + \lambda I)^{-1} Y^\top C^u p(u)
$$

Then fix the users and solve for each item the same way, and repeat. Each half-step can only lower the loss.

```mermaid
flowchart LR
    A[Initialise user and item vectors] --> B[Precompute Y transpose Y once]
    B --> C[Solve each user in parallel]
    C --> D[Precompute X transpose X once]
    D --> E[Solve each item in parallel]
    E -->|repeat sweeps| B
```

**The trick that makes it scale.** Naively, $Y^\top C^u Y$ touches every item for every user, which is hopeless when there are millions of items. But split it:

$$
Y^\top C^u Y = Y^\top Y + Y^\top (C^u - I) Y
$$

$Y^\top Y$ is the same for every user, so it is computed once per sweep at cost $O(n f^2)$, where $n$ is the number of items. $C^u - I$ is nonzero only on the $n_u$ items the user touched, because unobserved pairs have $c_{ui} = 1$. So each user costs $O(f^2 n_u + f^3)$: building the sparse correction plus inverting an $f \times f$ matrix. Total per sweep is $O(f^2 \mathcal{N} + f^3 (m+n))$, with $\mathcal{N}$ the number of nonzeros and $m$ the number of users.

To make that concrete: with $f = 64$ and a user who touched $n_u = 50$ items, the per-user cost is about $64^2 \times 50 \approx 205{,}000$ plus $64^3 \approx 262{,}000$ operations. The naive version with $n = 1{,}000{,}000$ items would cost about $64^2 \times 10^6 \approx 4 \times 10^9$ per user.

**Why it matters in practice.** The cost is linear in data and embarrassingly parallel over users, then over items. This is why implicit ALS is still a strong baseline and why every candidate should be able to derive it.

**BPR: learning to rank pairs instead.** BPR (Rendle et al., 2009) instead optimises pairwise ranking. For each user, take an observed item $i$ and a sampled unobserved item $j$, and push the score of $i$ above $j$:

$$
\max \sum \log \sigma(\hat x_{ui} - \hat x_{uj})
$$

Here $\hat x_{ui}$ is the model's score for user $u$ and item $i$, and $\sigma$ is the sigmoid. If the score gap is 2, $\sigma(2) \approx 0.88$ and the pair contributes $\log 0.88 \approx -0.13$; if the gap is $-2$, it contributes $\log 0.12 \approx -2.13$, a much larger penalty. BPR is the conceptual ancestor of in-batch negative sampling in two-tower models.

| Method | Signal | Loss type | Strength |
| --- | --- | --- | --- |
| Item-item CF | Co-interaction | None, similarity lookup | Explainable, cheap, stable |
| Explicit MF | Ratings | Squared error on observed pairs | Biases plus latent tastes |
| Implicit ALS | Counts | Weighted squared error on all pairs | Closed-form, linear, parallel |
| BPR | Observed vs sampled | Pairwise log-sigmoid | Directly optimises ranking |

### 5. Neural candidate generation: YouTube DNN and two-tower with logQ correction

**The idea in one sentence.** Modern candidate generation learns a user vector and item vectors so that "which item comes next?" becomes a nearest neighbour lookup, and it must correct for the fact that cheap negative sampling over-penalises popular items.

**Building intuition.** Imagine you must guess which of 10 million videos a user will watch next. Treat each video as a class in a giant classification problem. The model turns the user's history and context into one vector $u$; each video has its own vector $v_i$; the video whose vector points most in the direction of $u$ is the best guess. At serving time you never compute all 10 million scores; you ask an approximate nearest neighbour (ANN) index for the top few hundred.

**YouTube DNN (Covington, Adams, Sargin, 2016).** This paper frames candidate generation as extreme multiclass classification: predict the next watched video among millions,

$$
P(w_t = i \mid U, C) = \frac{e^{v_i^\top u}}{\sum_j e^{v_j^\top u}}
$$

Here $w_t$ is the video watched at time $t$, $U$ is the user, $C$ is the context, $u$ is the user embedding produced by the network, and $v_i$ is the embedding of video $i$. The sum over all videos is too expensive, so it is trained with **sampled softmax** (the denominator uses a random sample of videos), and served by nearest neighbour search on $u$.

```mermaid
flowchart LR
    A[Watch history and search tokens] --> B[Averaged embeddings]
    C[Demographics and context] --> D[Deep MLP]
    B --> D
    D --> E[User vector]
    E -->|training| F[Sampled softmax over videos]
    E -->|serving| G[Nearest neighbour index]
    G --> H[Hundreds of candidates]
```

Three lessons are still quoted in interviews:

1. **Predict the *next* watch rather than a held-out random watch,** to avoid leaking the future. If you hold out a random watch from the middle of a history, the model sees later watches as input and learns patterns that do not exist at serving time.
2. **Add "example age" as a feature during training and set it to zero at serving.** Users prefer fresh content, but training data spans a window, say 30 days. An example logged 30 days before the end of the window gets age 30. The model learns how popularity depends on age, and at serving, setting age to zero asks "what would be watched right now?". This models freshness preference without the model learning the training window's time skew.
3. **Cap training examples per user** so heavy users do not dominate the loss. A user with 10,000 watches would otherwise count 1,000 times more than one with 10.

**Two-tower with logQ correction (Yi et al., 2019, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*).** A two-tower model computes a user (query) vector with one tower and an item vector with another, and trains with **in-batch negatives**: the other items in the same training batch serve as negatives for each example. This is cheap, but it means items are sampled as negatives proportionally to their frequency $Q(j)$. A popular item appears in many batches and is pushed down as a negative far more often than a rare one, so popular items are over-penalised. The fix corrects the logits before the softmax:

$$
s^c(u, j) = s(u, j) - \log Q(j)
$$

Here $s(u,j)$ is the raw score (the dot product of the two towers), $Q(j)$ is the probability that item $j$ appears in a batch, and $s^c$ is the corrected score used inside the training softmax.

**A worked example.** Suppose a popular item has $Q = 0.01$ and a rare item has $Q = 0.0001$; the popular item shows up as a negative 100 times more often. The correction adds $-\log 0.01 \approx 4.61$ to the popular item's logit and $-\log 0.0001 \approx 9.21$ to the rare one's. The rare item is boosted more during training because it is being sampled less, which exactly compensates for the unequal sampling. At serving, you use the uncorrected $s(u,j)$.

**A common confusion.** Without the correction, the model learns to under-score popular items relative to the true full-softmax solution. That is sometimes desirable as a de-popularisation effect, but it should be a deliberate choice, not an accident of the sampler.

**Estimating $Q(j)$ on a stream.** You cannot count frequencies over a fixed dataset when training is streaming. Yi et al. estimate $Q(j)$ by tracking the average gap between occurrences of each item, hashed into an array: an item seen every 1,000 steps on average has $Q(j) \approx 1/1000$. See [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md) for the full contrastive treatment.

### 6. Graph sources and multi-source merging

**The idea in one sentence.** Production retrieval is a portfolio of different candidate sources, including graph random walks, and each source earns its quota by measured contribution to what the system finally serves.

**Building intuition: random walks on a graph.** Pinterest has pins (images) saved to boards (collections). That forms a bipartite graph: pins on one side, boards on the other, an edge when a pin is saved to a board. Start at a pin the user just saved, hop to a random board containing it, hop to a random pin on that board, and repeat, occasionally jumping back to the start ("restart"). Pins you visit often are closely related to where you started, even if they are several hops away.

**Pixie (Eksombatchai et al., 2018, *Pixie: A System for Recommending 3+ Billion Items to 200+ Million Users in Real-Time*).** Pixie runs biased random walks with restart on the pin-board bipartite graph, starting from the user's recent pins (the query pins), and counts visits. It boosts candidates visited from multiple query pins, so an item reached from three of the user's recent pins beats one reached many times from just one. It early-stops when enough nodes reach a visit threshold, which bounds latency.

For example, a user's three recent pins are a sourdough loaf, a cast-iron pan and a rustic kitchen. A walk from each one visits a Dutch oven often. Because the Dutch oven is reached from all three query pins, it is boosted above an item visited just as often but only from the sourdough pin.

**Why graph sources are attractive.**

- They capture multi-hop structure cheaply.
- They are trivially fresh: the graph is updated in memory, so a pin saved a minute ago is already walkable.
- They are naturally personalised by the query set: different recent pins give different walks.

PinSage later learned embeddings from the same graph with GCNs (graph convolutional networks), trading the freshness of raw walks for dense vectors usable in ANN retrieval.

**Multi-source merging.** Production retrieval is a portfolio. The diagram below shows a typical set of sources feeding one merge step.

```mermaid
flowchart LR
    A[Two-tower ANN] --> M[Merge with quotas and dedupe]
    B[Item-to-item from recent engagements] --> M
    C[Graph walks] --> M
    D[Followed creators] --> M
    E[Trending] --> M
    F[Fresh-content pool] --> M
    G[Exploration pool] --> M
    M --> R[Pre-rank and ranker]
```

Each source gets a quota. For example, out of 2,000 candidates, two-tower ANN might get 800, item-to-item 500, graph walks 300, followed creators 200, trending 100, fresh content 50 and exploration 50. Quotas are themselves tuned by measuring each source's *contribution to final served slates* (how many of its items survive ranking) and its *marginal online value* via source-ablation experiments (turn the source off for a test group and see what metrics drop).

**How to evaluate a source: ranker as oracle.** A Staff candidate should say: measure recall@K of each source against what the ranker would have picked from a large random pool (ranker-as-oracle), not just against clicks. Concretely, take a pool of 100,000 random items, score them all offline with the heavy ranker, and call its top 100 the "ideal" set. If a source's 500 candidates contain 40 of those 100, its recall@500 against the oracle is 0.40. This measures exactly what retrieval is for: supplying items the ranker would like. Measuring against clicks instead is biased toward whatever the current system already showed.

### 7. Ranking and the value model

**The idea in one sentence.** The ranker predicts the probability of several user actions for each candidate, and a hand-set **value model** combines those predictions into one score that encodes what the company values.

**Building intuition.** Ranking itself is covered in depth in [CTR prediction](./11_ctr_prediction.md) and [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md). The recsys-specific point is that there is no single label. The ranker predicts several events (click, watch time, like, share, hide, report), and something has to decide how much a like is worth compared to ten seconds of watch time, or how bad a hide is. That decision is the value model.

**The formula.**

$$
V(u, i) = \sum_k w_k \, f_k\big(\hat p_k(u,i)\big)
$$

Here $V(u,i)$ is the final ranking score of item $i$ for user $u$, $k$ indexes the predicted events, $\hat p_k(u,i)$ is the model's prediction for event $k$ (a probability, or an expected value such as watch seconds), $w_k$ is the weight placed on that event, and $f_k$ is a transform applied to the prediction.

**A worked example.** For one candidate the ranker predicts click probability 0.1, expected watch time 30 seconds, like probability 0.02 and hide probability 0.01. With weights $w_{\text{click}} = 1$, $w_{\text{watch}} = 0.05$ per second, $w_{\text{like}} = 10$ and $w_{\text{hide}} = -50$, and $f_k$ the identity:

$$
V = 1 \times 0.1 + 0.05 \times 30 + 10 \times 0.02 - 50 \times 0.01 = 0.1 + 1.5 + 0.2 - 0.5 = 1.3
$$

Raising $w_{\text{hide}}$ to $-100$ drops the score to $0.8$, so borderline items that people often hide fall in the ranking.

**Weights are policy, not learned parameters.** The $w_k$ encode what the company values, so they are chosen, not fit by gradient descent. Tuning them is a multi-objective problem, usually handled in one of two ways:

- **Online Bayesian optimisation over A/B arms:** each arm is a weight vector; a surrogate model of the metrics guides which weights to try next.
- **Constrained optimisation:** for example, "maximise watch time subject to hides not increasing".

The $f_k$ are often powers, $\hat p^{\alpha}$, to control the trade-off curvature. With $\alpha = 0.5$, a click probability of 0.1 becomes $\sqrt{0.1} \approx 0.32$ and 0.4 becomes $\approx 0.63$: quadrupling the probability only doubles its contribution, which stops one dominant event from overwhelming the others.

```mermaid
flowchart LR
    A[Multi-task ranker] --> B[Click prediction]
    A --> C[Watch time prediction]
    A --> D[Like and share prediction]
    A --> E[Hide and report prediction]
    B --> F[Value model with policy weights]
    C --> F
    D --> F
    E --> F
    F --> G[Single ranking score]
    H[Online tuning by A/B arms] -->|sets weights| F
```

**Why it matters in practice.** When metrics move unexpectedly after a launch, ask first whether the value-model weights changed. Small weight changes shift the whole ranking and are easy to overlook because no model was retrained.

### 8. Re-ranking for diversity: MMR and DPP

**The idea in one sentence.** Diversity re-rankers build the slate one item at a time, trading each item's relevance against how redundant it is with what has already been chosen.

**Building intuition.** If the ranker's top 10 are ten near-identical videos of the same cat, each one is individually relevant but the slate is poor: after the first, each extra cat video adds little. Re-ranking fixes this by scoring an item *given what is already on the slate*.

**MMR (Carbonell and Goldstein, 1998).** Maximal Marginal Relevance is greedy: pick the next item

$$
i^* = \arg\max_{i \notin S} \Big[\lambda\, \mathrm{rel}(i) - (1-\lambda) \max_{j \in S} \mathrm{sim}(i,j)\Big]
$$

Here $S$ is the set of already-selected items, $\mathrm{rel}(i)$ is the ranker's relevance score for candidate $i$, $\mathrm{sim}(i,j)$ is the similarity between $i$ and an already-selected item $j$, and $\lambda \in [0,1]$ sets the balance: $\lambda = 1$ is pure relevance, $\lambda = 0$ is pure novelty.

**A worked example.** With $\lambda = 0.7$, item A is already selected. Candidate B has relevance 0.9 but similarity 0.95 to A; candidate C has relevance 0.7 and similarity 0.1 to A.

- B: $0.7 \times 0.9 - 0.3 \times 0.95 = 0.63 - 0.285 = 0.345$
- C: $0.7 \times 0.7 - 0.3 \times 0.1 = 0.49 - 0.03 = 0.46$

C is picked even though B is more relevant. MMR is simple and interpretable, but it only penalises the *closest* already-selected item: the $\max$ ignores how many other selected items are also similar.

**DPP: diversity as volume.** A determinantal point process (DPP) is a probability model over subsets that naturally prefers sets of high-quality, mutually different items. It uses a kernel

$$
L = \mathrm{diag}(q)\, S\, \mathrm{diag}(q)
$$

Here $q_i$ is the quality (relevance) of item $i$, and $S$ is a positive semidefinite (PSD) similarity matrix, for example $S_{ij}$ is the cosine similarity of the item feature vectors. The DPP assigns a subset $Y$ the probability $P(Y) \propto \det(L_Y)$, where $L_Y$ is the submatrix of $L$ restricted to the rows and columns in $Y$.

**Deriving the quality-diversity split.** Because $L_Y = \mathrm{diag}(q_Y)\, S_Y\, \mathrm{diag}(q_Y)$ and the determinant of a product is the product of determinants,

$$
\det(L_Y) = \prod_{i \in Y} q_i^2 \cdot \det(S_Y)
$$

So the log-probability splits cleanly into a quality term, $\sum_{i \in Y} 2 \log q_i$, and a diversity term, $\log \det(S_Y)$. Geometrically, $\det(S_Y)$ is the squared volume spanned by the item feature vectors: near-duplicates point the same way and collapse the volume.

**A worked example.** Take two items with qualities 0.9 and 0.8, and unit feature vectors with similarity $s$. Then $S_Y$ has 1 on the diagonal and $s$ off it, so $\det(S_Y) = 1 - s^2$, and the quality factor is $0.81 \times 0.64 = 0.518$.

| Similarity $s$ | $\det(S_Y)$ | $\det(L_Y)$ |
| --- | --- | --- |
| 0.1 | 0.99 | 0.513 |
| 0.5 | 0.75 | 0.389 |
| 0.95 | 0.0975 | 0.051 |

Two near-duplicates score ten times lower than two distinct items of the same quality.

**Making it fast.** Exact DPP MAP inference is hard, but greedy MAP with incremental Cholesky updates is $O(K^2 N)$ for selecting $K$ from $N$ (Chen, Zhang, Zhou, 2018, *Fast Greedy MAP Inference for DPP*). Selecting 10 from 500 costs on the order of $10^2 \times 500 = 50{,}000$ operations, trivial at serving time.

**In production.** YouTube published a DPP-based diversification deployment (Wilhelm et al., 2018, *Practical Diversified Recommendations on YouTube with Determinantal Point Processes*), with a tunable trade-off via $q_i \to q_i^{\theta}$-style exponents: a larger $\theta$ weights quality more relative to diversity.

| Method | Penalises | Cost | Tuning knob |
| --- | --- | --- | --- |
| MMR | Similarity to the single closest selected item | $O(KN)$ similarity lookups | $\lambda$ |
| DPP | *Joint* redundancy across the whole set | $O(K^2 N)$ greedy | quality exponent $\theta$ |

The key difference: DPPs penalise *joint* redundancy across the set, not just nearest pairs.

### 9. Re-ranking for calibration and slate optimisation

**The idea in one sentence.** A calibrated list reflects the proportions of a user's interests, and slate optimisation treats the whole list, not each item, as the unit of value.

**Building intuition.** If a user's history is 70% drama, 30% comedy, the recommended list should reflect roughly that, not 100% drama because drama items individually score higher. Each drama item wins its own comparison against each comedy item by a little, so a ranking that sorts by score fills every slot with drama. Nobody decided to ignore comedy; the sort did it.

**Calibration (Steck, 2018, *Calibrated Recommendations*).** Define two genre distributions:

- $p(g \mid u)$: the share of genre $g$ in the user's history.
- $q(g \mid u)$: the share of genre $g$ in the recommended list.

We want $q$ to look like $p$, measured by KL divergence. KL becomes infinite when $q$ is 0 for a genre the user likes, so Steck mixes in a little of $p$: $\tilde q = (1-\beta) q + \beta p$ with a small $\beta$. The goal is to minimise $\mathrm{KL}(p \,\|\, \tilde q)$, traded against relevance via the greedy objective

$$
I^* = \arg\max_{I, |I|=N} (1-\lambda) \sum_{i \in I} s(u,i) - \lambda\, \mathrm{KL}(p \,\|\, \tilde q(I))
$$

Here $I$ is a candidate list of $N$ items, $s(u,i)$ is the ranker's score for item $i$, $\tilde q(I)$ is the smoothed genre distribution of that list, and $\lambda$ trades relevance against calibration.

**A worked example.** Take $p = (0.7, 0.3)$ for (drama, comedy) and $\beta = 0.01$.

- An all-drama list has $q = (1, 0)$, so $\tilde q = (0.997, 0.003)$. Then $\mathrm{KL} = 0.7 \ln(0.7/0.997) + 0.3 \ln(0.3/0.003) = -0.248 + 1.382 \approx 1.13$.
- A list with 7 dramas and 3 comedies has $q = p$, so $\tilde q = p$ and $\mathrm{KL} = 0$.

Even with a moderate $\lambda$, a penalty of 1.13 is usually enough to swap in a few comedies whose scores are only slightly lower.

Steck notes the objective is submodular-like enough that greedy works well: add one item at a time, each time picking the item that most increases the objective.

**The insight.** Accuracy-optimal ranking *amplifies* the user's majority interest. This is a mechanical cause of filter bubbles independent of any feedback loop; it happens on the very first request, before the user's behaviour has changed at all.

**Slate optimisation.** The value of a slate is not the sum of item values, because of three effects:

- **Position effects:** the same item gets more attention at the top.
- **Substitution:** two similar items compete; showing both adds less than the sum.
- **Complementarity:** some items are worth more together, such as a phone and its case.

SlateQ (Ie et al., 2019) decomposes slate Q-values (the long-term value of showing a slate) into item-level Q-values under a user choice model assumption: the user picks at most one item from the slate, with probabilities given by a choice model. That makes RL over slates tractable, because you no longer have to evaluate every possible combination.

In practice most systems use greedy re-ranking with a learned listwise or contextual re-ranker (for example a transformer over the top 50, which sees all candidates at once and can learn substitution effects) and treat full combinatorial slate optimisation as research.

```mermaid
flowchart LR
    A[Ranker top 50 to 500] --> B[Integrity filters]
    B --> C[Diversity: MMR or DPP]
    C --> D[Calibration to user interest mix]
    D --> E[Business rules and quotas]
    E --> F[Optional listwise re-ranker]
    F --> G[Final slate]
```

The diagram above shows one common ordering of re-ranking steps; real systems differ in order and often fold several steps into a single greedy objective.

### 10. Exploration

**The idea in one sentence.** The logging policy determines what the next model can learn, so a recommender must deliberately show some items it is unsure about, or those items will never be labelled and their estimates will never improve.

**Building intuition.** A restaurant guide that only ever recommends the current top 10 will never discover that a new place down the street is better: nobody is sent there, so nobody reviews it. With no exploration, items never shown are never labelled and their estimates never improve. Exploration is the deliberate cost of learning.

**Epsilon-greedy.** With probability $\epsilon$ show a random (or random-from-pool) item; otherwise show the best item. It is simple and wasteful, because random items are usually poor. But propensities (the probability that the logging policy showed each item) are trivially known, which makes it valuable for unbiased evaluation data. With $\epsilon = 0.02$ and a pool of 1,000 items, each pool item has a known exploration propensity of $0.02 / 1000 = 2 \times 10^{-5}$ per request.

**Thompson sampling.** Sample parameters from the posterior, then act greedily on the sample. For Bernoulli rewards (click or no click) with Beta priors, sample $\theta_i \sim \mathrm{Beta}(\alpha_i, \beta_i)$ for every item and show the item with the largest sample. Here $\alpha_i$ counts successes plus a prior and $\beta_i$ counts failures plus a prior.

A worked example, starting from a $\mathrm{Beta}(1,1)$ prior: item A has 10 clicks in 100 impressions, so its posterior is $\mathrm{Beta}(11, 91)$ with mean $11/102 \approx 0.108$, tightly concentrated. Item B has 1 click in 10 impressions, so its posterior is $\mathrm{Beta}(2, 10)$ with mean $2/12 \approx 0.167$, but very spread out. On some requests B's sample lands below A's and A is shown; on others it lands well above. Each item is shown roughly in proportion to the probability that it is the best, which is why Thompson sampling is called **probability matching**. It has good empirical regret (little reward lost to exploration). With neural models, approximate the posterior with ensembles, MC dropout, or a Bayesian last layer.

**LinUCB (Li et al., 2010, *A Contextual-Bandit Approach to Personalized News Article Recommendation*).** LinUCB keeps a ridge regression per arm (per item). For arm $a$, with $D_a$ the matrix of context vectors seen so far and $b_a$ the vector of context vectors weighted by observed rewards:

$$
A_a = D_a^\top D_a + I, \qquad \hat\theta_a = A_a^{-1} b_a
$$

Then choose

$$
a_t = \arg\max_a \; x_{t,a}^\top \hat\theta_a + \alpha \sqrt{x_{t,a}^\top A_a^{-1} x_{t,a}}
$$

Here $x_{t,a}$ is the context feature vector for arm $a$ at time $t$, $\hat\theta_a$ is the arm's estimated weight vector, the first term is the predicted reward, and $\alpha$ scales the exploration bonus. The bonus is the standard deviation of the prediction in the direction of $x$; it shrinks as that direction accumulates data.

To see the shrinkage, take a one-dimensional context with $x = 1$. With no data, $A = 1$ and the bonus is $\alpha \sqrt{1} = \alpha$. After 99 observations, $A = 100$ and the bonus is $\alpha \sqrt{1/100} = 0.1\alpha$. Under-explored arms carry a big bonus; well-explored ones do not.

**Neural bandits.** NeuralUCB and NeuralTS use gradient features $g(x;\theta)$ (the gradient of the network output with respect to its parameters) as the "context" in a linear-UCB-like bonus. In practice, last-layer Bayesian linear regression on the penultimate embedding is the robust industrial choice: keep the deep network as a feature extractor and put LinUCB or Thompson sampling on top.

| Method | How it explores | Propensities | Best for |
| --- | --- | --- | --- |
| Epsilon-greedy | Uniform random slot | Trivially known | Unbiased evaluation data |
| Thompson sampling | Sample from posterior | Must be computed or estimated | Good regret, simple with Beta priors |
| LinUCB | Optimism bonus from uncertainty | Deterministic policy | Contextual, linear features |
| Neural bandits | Bonus or sampling on learned features | Must be estimated | Large-scale neural rankers |

**Production pattern.** A small exploration slot (1-5% of impressions, or one position in a slate) with logged propensities, a fresh-item boost with a decaying uncertainty bonus, and strict guardrails: exploration still passes integrity filters.

```mermaid
flowchart LR
    A[Exploration slot] --> B[Item shown with logged propensity]
    B --> C[User feedback labelled]
    C --> D[Better estimate for that item]
    D --> E[Next model ranks it correctly]
    E --> F[Less uncertainty, smaller bonus]
    F --> A
```

### 11. Cold start

**The idea in one sentence.** New items and new users have no interaction history, so the system must borrow signal from content, context, priors and fast adaptation until real engagement data arrives.

**Building intuition.** Collaborative filtering and ID embeddings learn from co-interaction. A video uploaded one minute ago has no co-interactions, and its ID embedding is random noise. A user who just signed up has no history. Both are exactly the moments that matter most: a creator's first video decides whether they keep uploading, and a user's first sessions decide whether they come back.

**A worked example: a creator prior.** A new video has no clicks yet. Its creator's past videos averaged a 4% click-through rate, against a platform average of 2%. Starting the new video's estimate at 4% instead of 2%, with low confidence (say, the equivalent of 50 impressions), means it gets a fair initial ranking. After 1,000 real impressions with 30 clicks, its estimate blends to $(0.04 \times 50 + 30)/(50 + 1000) = 32/1050 \approx 3.0\%$, dominated by its own data.

**New items.**

- **Content embeddings:** text, image and audio encoders produce vectors from the item itself, mapped into the CF space via a learned mapping, or fed to a two-tower model whose item tower takes content features (so the ID embedding is optional).
- **A dedicated fresh-content candidate source**, so new items are retrieved at all.
- **An exploration boost with a budget**, so new items get enough impressions to be estimated.
- **Creator priors:** the creator's historical performance, as in the example above.
- **ID-embedding warm-up via meta-learning:** initialise new IDs from content rather than at random, for example with "Meta-Embedding" style generators that learn to produce a good starting ID embedding from content features.

**New users.**

- **Onboarding signals**, such as topic selection on sign-up.
- **Context:** geo, device, referral source, time of day.
- **Population priors by cohort:** what similar new users (same country, same device, same referral) engaged with.
- **Fast session-level adaptation:** session encoders that need no user ID, so the first few clicks immediately reshape recommendations.
- **Aggressive bandit exploration in the first sessions,** because early sessions determine retention.

The diagram below shows how a new item moves from cold to warm.

```mermaid
flowchart LR
    A[New item uploaded] --> B[Content encoders produce embedding]
    B --> C[Fresh-content source and exploration boost]
    C --> D[First impressions and feedback]
    D --> E[ID embedding warms up]
    E --> F[Joins main retrieval and ranking]
```

### 12. Popularity bias, feedback loops and filter bubbles

**The idea in one sentence.** Exposure is a confounder: the system only learns about items it shows, it shows popular items more, so popular items look better and get shown even more.

**Building intuition.** Whether a user clicks an item depends on two things: whether they were shown it, and whether they like it once shown:

$$
P(\text{click}) = P(\text{exposed}) \cdot P(\text{click} \mid \text{exposed})
$$

The logged data only shows the second factor for exposed items; for unexposed items there is no data at all.

**A worked example.** Two items are equally appealing: $P(\text{click} \mid \text{exposed}) = 0.1$ for both. Item A is exposed to 50% of users, item B to 5%. Across all users, A collects 0.05 clicks per user and B collects 0.005. A naive model trained on raw clicks concludes A is ten times better. Inverse propensity weighting fixes this: weight each of A's examples by $1/0.5 = 2$ and each of B's by $1/0.05 = 20$, and both recover the same underlying rate. In practice weights are clipped (for example at 10) to control variance, accepting a little bias.

**The rich-get-richer loop.** Popular items are exposed more, get more labels, get better estimates, rank higher, and are exposed even more.

```mermaid
flowchart LR
    A[Item is popular] --> B[Exposed more]
    B --> C[More labels]
    C --> D[More confident, higher estimate]
    D --> E[Ranked higher]
    E --> A
```

**Mitigations.**

- **Inverse propensity weighting** of training examples, $w = 1/\pi(\text{exposure})$, clipped. Here $\pi(\text{exposure})$ is the probability the item was exposed.
- **Position-bias modelling:** a shallow tower takes position as input at training so that the main model does not have to explain "top items get clicked more"; it is dropped at serving.
- **logQ correction** in retrieval (Section 5).
- **Exploration traffic** (Section 10).
- **Calibration and diversity at re-rank** (Sections 8 and 9).

**A common confusion: two kinds of filter bubble.** Filter bubbles arise from two distinct mechanisms that candidates often conflate:

| Mechanism | What happens | Fix |
| --- | --- | --- |
| (a) Static amplification, shown by Steck | Accuracy-optimal lists over-represent the majority interest, even on the first request | Calibration |
| (b) Dynamic loop | The user's history becomes more homogeneous because of what was shown, which narrows the next list | Exploration and long-term objectives |

The fixes differ: calibration addresses (a); exploration and long-term objectives address (b). Naming both mechanisms, and matching each to its fix, is a strong interview signal.

### 13. Long-term value and reinforcement learning

**The idea in one sentence.** Clicks and immediate watch time are myopic proxies, so mature systems optimise for long-term outcomes, with approaches that range from predicting a surrogate metric to full off-policy reinforcement learning.

**Building intuition.** A clickbait thumbnail wins today's click and costs next week's visit. A feed that maximises each session's engagement can slowly burn out its users. The goal is the user's long-run value, but that outcome arrives weeks later, long after the decision that caused it.

Approaches, in increasing ambition:

1. **Surrogate metrics:** predict long-term outcomes (such as 30-day retention) from short-term signals, validated across many historical experiments, then optimise the surrogate. For example, if across 200 past A/B tests a weighted mix of "returned within 3 days" and "sessions with a like" predicted the 30-day retention change well, you can use that mix as a fast-reading target.
2. **Value-model terms for delayed outcomes:** for example, predict "user returns tomorrow" as an extra ranker head and give it a weight in the value model (Section 7).
3. **RL with off-policy learning,** described next.

```mermaid
flowchart TD
    A[Short-term proxy only] --> B[Surrogate metric for long-term outcome]
    B --> C[Delayed-outcome head in value model]
    C --> D[Off-policy RL with propensity correction]
```

**Top-K off-policy REINFORCE.** Chen et al. (2019), *Top-K Off-Policy Correction for a REINFORCE Recommender System*, was deployed at YouTube. The policy $\pi_\theta(a \mid s)$ is a softmax over a huge action space (items) given a state $s$ produced by an RNN over the user's history. Data comes from a behaviour policy $\beta$ (the mix of production systems that actually chose what to show). The off-policy REINFORCE gradient is

$$
\nabla_\theta J \approx \sum_{(s_t,a_t)} \frac{\pi_\theta(a_t \mid s_t)}{\beta(a_t \mid s_t)} \, R_t \, \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

Here $\theta$ are the policy's parameters, $J$ is the expected return, $s_t$ and $a_t$ are the state and action (item shown) at step $t$, $R_t$ is the return from step $t$ onwards, and the ratio $\pi_\theta / \beta$ is the importance weight that reweights logged data as if the new policy had collected it. It uses a per-step importance weight rather than the full trajectory product: lower variance, but biased.

For example, if the logging system showed an item with probability $\beta = 0.01$ and the new policy would show it with probability $\pi = 0.02$, that example's weight is 2: the new policy would choose it twice as often, so its reward counts double.

**Three practical innovations.**

1. **Estimate $\beta$.** The behaviour policy is a mixture of uncontrolled systems, so its probabilities are not logged. A separate softmax head estimates $\beta$, sharing the state representation but with a stop-gradient into the state, so that fitting $\beta$ does not distort the representation the policy uses.
2. **Top-K correction.** The system shows $K$ items, sampled without replacement but approximately treated as $K$ independent draws, so the probability an item appears in the slate is

$$
\alpha(a \mid s) = 1 - (1 - \pi(a \mid s))^K
$$

Differentiating with respect to $\pi$ gives an extra multiplier on the gradient:

$$
\lambda_K(s_t, a_t) = K\,(1 - \pi_\theta(a_t \mid s_t))^{K-1}
$$

This is near $K$ when $\pi$ is small (push hard to get the item into the top $K$) and near 0 when $\pi$ is already large (it is already in the slate, stop pushing). With $K = 16$: if $\pi = 0.001$, then $\lambda_K = 16 \times 0.999^{15} \approx 15.8$; if $\pi = 0.5$, then $\lambda_K = 16 \times 0.5^{15} \approx 0.0005$.

3. **Variance reduction** by weight capping and normalised importance sampling, because a few huge importance weights can otherwise dominate the gradient.

Rewards were discounted future engagement over the trajectory.

**Why it matters in interviews.** The bigger lesson is that RL in recsys is mostly *off-policy policy-gradient with careful propensity handling*, not Atari-style online exploration. You learn from logs produced by other systems, and the hard parts are estimating those systems' propensities and controlling variance.

### 14. Session-based and sequential recommendation

**The idea in one sentence.** Sequential recommenders treat a user's history as an ordered sequence, like a sentence of items, and predict the next item with the same architectures used for language.

**Building intuition.** Order carries information that a bag of items loses. A user who just watched episode 3 of a series most likely wants episode 4, not episode 1. A shopper who just bought a camera wants a memory card, not another camera. Sequence models read the history left to right and predict what comes next, exactly as a language model predicts the next word.

**A small example.** A session reads: running shoes, running socks, ... A model that treats this as a set might recommend more shoes. A sequential model has learned that "shoes then socks" is often followed by a fitness watch or shorts, and ranks those higher.

**The main models.**

- **GRU4Rec (Hidasi et al., 2016)** applied RNNs to sessions, with **session-parallel mini-batches** (each row of the batch follows a different session, and when one session ends the next one takes its place) and ranking losses.
- **SASRec (Kang and McAuley, 2018)** uses causal self-attention over the item sequence: each position can attend only to earlier items, and predicts the next one.
- **BERT4Rec (Sun et al., 2019)** uses bidirectional masked item prediction: hide some items in the sequence and predict them from both sides.

**A common confusion.** BERT4Rec was reported to beat SASRec, but later work showed well-tuned SASRec with full softmax or many negatives is often as good. The comparison is debated and sensitive to negative sampling: with few sampled negatives, SASRec is handicapped, which inflated the reported gap.

| Model | Architecture | Training objective |
| --- | --- | --- |
| GRU4Rec | RNN | Next item with ranking losses, session-parallel batches |
| SASRec | Causal self-attention | Next item |
| BERT4Rec | Bidirectional self-attention | Masked item prediction |

**Industrial versions.** They add side information (action type, dwell time, timestamps) to each event and scale to thousands of events per user; see [User modeling and embeddings](./13_user_modeling_and_embeddings.md).

### 15. Real-time signals

**The idea in one sentence.** Updating user and item features within minutes instead of once a day is often the largest single quality gain a system ever sees, but it brings new risks of skew, feedback loops and outages.

**Building intuition.** With daily features, a user who spent the last 20 minutes watching cooking videos and then hid three gaming videos still sees yesterday's profile: mostly gaming. With minute-level features, the very next request knows about the cooking binge and the hides. The largest step-change many systems ever see is going from daily to minute-level freshness of user state.

**Architecture.** Events flow through a stream (Kafka-like) to a stream processor that computes counters and recent-item lists and writes them to a low-latency feature store. The ranker reads features such as:

- "last N engaged items",
- "category counts in last 30 minutes",
- "negative feedback in this session".

Item-side real-time features, such as CTR in the last hour and velocity (how fast engagement is growing), matter for trending content.

```mermaid
flowchart LR
    A[User actions] --> B[Event stream]
    B --> C[Stream processor: counters and recent lists]
    C --> D[Low-latency feature store]
    D --> E[Ranker at serving]
    E --> F[Log features as served]
    F --> G[Training data]
```

**Hazards.**

- **Training-serving skew.** If training uses batch-recomputed features, they differ from what the stream actually delivered at serving time (late events, different windows, bugs). The fix: log features at serving time and train on the logs.
- **Feedback-loop amplification of velocity features.** An item gaining velocity gets ranked higher, which increases its velocity further, and so on.
- **Incident blast radius when the stream lags.** If the stream falls an hour behind, "last 30 minutes" features silently go stale or empty, and the ranker misbehaves. Always have a staleness-aware fallback, for example switching to batch features when the stream's lag exceeds a threshold.

### 16. Multi-surface and multi-scenario models

**The idea in one sentence.** When one company runs several recommendation surfaces with shared users and items, the best models share what is common across surfaces while keeping a small, explicit set of surface-specific parameters.

**Building intuition.** A company has a home feed, related items, search and notifications. Each surface has a different distribution (a notification click is not a feed click), but the users and items are the same. Three options:

| Option | What happens | Problem |
| --- | --- | --- |
| Separate models | Each surface trains alone | No transfer; small surfaces starve |
| One shared model with a scenario feature | All data in one model | Negative transfer, dominated by the largest scenario |
| Structured sharing | Shared core plus per-surface parameters | More engineering, but usually best |

**STAR (Sheng et al., 2021, *One Model to Serve All: Star Topology Adaptive Recommender for Multi-Domain CTR Prediction*).** STAR is a structured-sharing design with three parts:

- **Star-topology FC layers.** Each fully connected layer has shared weights $W$ and domain-specific weights $W_p$, combined elementwise as $W \odot W_p$, with the shared and domain-specific biases added. Here $p$ indexes the domain and $\odot$ is elementwise multiplication. For example, if a shared weight is 0.5 and domain A's matching weight is 1.2, domain A uses $0.6$; if domain B's is 0.8, domain B uses $0.4$. The shared weight carries common knowledge; the domain weight rescales it.
- **Partitioned normalisation.** Batch normalisation keeps domain-specific statistics and affine parameters, because feature distributions differ by domain and mixing them would normalise every domain wrongly.
- **An auxiliary network** takes the domain indicator (and related features) to add a domain-specific logit to the output.

```mermaid
flowchart TD
    A[Shared embeddings] --> B[Partitioned normalisation per domain]
    B --> C[Star FC: shared weights times domain weights]
    C --> D[Main logit]
    E[Domain indicator] --> F[Auxiliary network]
    F --> G[Domain logit]
    D --> H[Sum then sigmoid]
    G --> H
```

MMoE/PLE-style gating (see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)) is the other common pattern: shared experts, with a per-scenario gate choosing how to mix them.

### 17. Counterfactual evaluation

**The idea in one sentence.** Counterfactual (off-policy) evaluation estimates how a new policy would have performed by reweighting logs collected under the old policy, which lets you filter ideas before spending A/B traffic on them.

**Building intuition.** The logs record what the old policy $\beta$ showed and what happened. A new policy $\pi$ would have shown different things. For the events where $\pi$ would likely have made the same choice, the log tells us the outcome; we upweight the actions $\pi$ likes more than $\beta$ did, and downweight the rest. The estimators below differ in how they trade bias against variance.

**IPS (inverse propensity scoring).**

$$
\hat V_{\mathrm{IPS}} = \frac{1}{n} \sum_i \frac{\pi(a_i \mid x_i)}{\beta(a_i \mid x_i)} r_i
$$

Here $n$ is the number of logged events, $x_i$ is the context, $a_i$ is the logged action, $r_i$ is the observed reward, and $w_i = \pi(a_i \mid x_i) / \beta(a_i \mid x_i)$ is the importance weight. It is unbiased if $\beta > 0$ wherever $\pi > 0$ and the propensities are correct; variance explodes with large weights.

**SNIPS (self-normalised IPS).** Divide by $\sum_i w_i$ instead of $n$. It is slightly biased but has much lower variance.

**A worked example.** Four logged events with logging propensities $\beta = (0.5, 0.5, 0.25, 0.5)$. A deterministic new policy would pick the logged action in events 1 and 3 only, so $\pi = (1, 0, 1, 0)$ and the weights are $w = (2, 0, 4, 0)$. Rewards (clicks) are $r = (1, 1, 1, 0)$.

- IPS: $(2 \times 1 + 4 \times 1)/4 = 1.5$. A click-through rate of 1.5 is impossible: one rare, heavily weighted event has blown up the estimate.
- SNIPS: $(2 + 4)/(2 + 4) = 1.0$, which at least stays in the valid range.

**Doubly robust (DR).**

$$
\hat V_{\mathrm{DR}} = \frac{1}{n}\sum_i \Big[\hat r(x_i, \pi) + w_i \big(r_i - \hat r(x_i, a_i)\big)\Big]
$$

Here $\hat r(x, a)$ is a learned reward model, and $\hat r(x_i, \pi)$ is its predicted reward for whatever $\pi$ would do in context $x_i$. The first term is the model's direct estimate; the second corrects the model's error on the logged action, weighted by importance. DR is unbiased if either the propensities or the reward model is correct, and its variance is lower than IPS when the reward model is decent, because the weighted term is only a residual.

**Replay (Li et al., 2011).** With uniformly random logging, keep only events where the new policy agrees with the logged action, and average their rewards. With 10 equally likely actions, about 10% of the logs survive, so you need a lot of random traffic.

```mermaid
flowchart TD
    A[Logged data with propensities] --> B[Reward model available]
    B -->|no| C[IPS or SNIPS]
    B -->|yes| D[Doubly robust]
    A --> E[Logging was uniform random]
    E -->|yes| F[Replay]
    C --> G[Shortlist for A/B test]
    D --> G
    F --> G
```

| Estimator | Bias | Variance | Needs |
| --- | --- | --- | --- |
| IPS | Unbiased with correct propensities and support | High | Propensities |
| SNIPS | Slightly biased | Much lower | Propensities |
| Doubly robust | Unbiased if either component is correct | Lower than IPS | Propensities and reward model |
| Replay | Unbiased | Depends on match rate | Uniform random logging |

**Slates.** For slates, the action space is combinatorial: with 1,000 candidates and 10 slots, almost every slate is unique, so per-slate propensities are tiny and weights explode. Pseudo-inverse estimators (Swaminathan et al., 2017) avoid this by assuming additive slate rewards (the slate's reward is a sum of per-slot contributions).

**Why it matters in practice.** The practical truth: counterfactual evaluation is a filter for candidates to A/B test, not a replacement. See [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

### 18. Marketplace and creator-side objectives

**The idea in one sentence.** On a two-sided platform the recommender also decides which creators get an audience, so it must keep supply healthy even when that costs some short-term consumer engagement.

**Building intuition.** If the feed sends almost all exposure to established creators, new creators get no views, stop uploading, and in a year the catalogue is stale. Consumers would not notice this in any single session, so a consumer-only objective will never protect against it. Two-sided platforms must keep supply healthy.

**Signals of supply health.**

- Fraction of creators receiving at least $N$ impressions.
- **Gini coefficient of exposure:** 0 means every creator gets the same exposure; values near 1 mean a few creators get almost all of it.
- New-creator survival (do new creators keep posting?).
- Creator retention.

**A worked Gini example.** Four creators share exposure as $(0.7, 0.1, 0.1, 0.1)$. The Gini coefficient is the average absolute difference between all pairs divided by twice the mean:

$$
G = \frac{\sum_i \sum_j |x_i - x_j|}{2 n^2 \bar x}
$$

Here $x_i$ is creator $i$'s exposure share, $n$ is the number of creators and $\bar x$ is the mean share. The top creator differs by 0.6 from each of the other three, and those 3 pairs count twice in the double sum, giving $3.6$. The denominator is $2 \times 16 \times 0.25 = 8$, so $G = 0.45$. An equal split $(0.25, 0.25, 0.25, 0.25)$ gives $G = 0$.

These signals trade off with short-term consumer engagement.

**Common mechanisms.**

- **Exposure floors** for new creators: guarantee each new creator a minimum number of impressions.
- **Boost terms in the value model with decaying weights:** a new creator's items get a bonus that fades as they accumulate data.
- **Constrained optimisation:** maximise consumer value subject to exposure distribution constraints, solved via dual variables that act as per-group boosts. If the constraint "new creators get at least 10% of exposure" is binding, its dual variable is a number, say 0.3, added to the score of every new-creator item; the optimiser raises it until the constraint is met.

**A common confusion: creator-side experiments.** Creator-side experiments suffer interference. An A/B test treating 50% of users cannot show what happens to creators when 100% of traffic changes: each creator still receives half their traffic from control, so their behaviour barely changes. You need creator-side randomisation (randomise which creators get the treatment) or two-sided designs that randomise both sides.

```mermaid
flowchart LR
    A[Policy shifts exposure] --> B[Creator impressions change]
    B --> C[Creator motivation and uploads]
    C --> D[Catalogue freshness and supply]
    D --> E[Long-term consumer value]
    E --> A
```

### 19. Trust, safety and integrity constraints

**The idea in one sentence.** Integrity is a constraint layer that every candidate must pass, not a feature weight that engagement can outbid.

**Building intuition.** If integrity were just one more term in the value model, a sufficiently engaging piece of borderline content could always buy its way to the top. Treating integrity as a constraint means some content is never shown regardless of its predicted engagement, and other content is capped no matter how well it scores.

**The pattern has three layers.**

- **Hard filters:** policy-violating content is removed at retrieval and again before serving.
- **Soft demotions:** borderline content has its score multiplied by a penalty from a classifier. For example, an item with value 2.0 and a borderline penalty of 0.3 ranks as if its value were 0.6.
- **Distribution limits:** no more than $k$ borderline items per session, enforced at re-rank.

```mermaid
flowchart LR
    A[All candidate sources including exploration and fresh pools] --> B[Hard filter: remove violating content]
    B --> C[Ranker and value model]
    C --> D[Soft demotion: borderline penalty]
    D --> E[Distribution limit per session]
    E --> F[Final hard filter before serving]
    F --> G[Slate]
```

**Why every source matters.** Crucially, integrity classifiers must be applied on *every* source, including exploration and fresh-content pools, because those are where violating content first appears: new uploads have not yet been reported, and exploration deliberately shows items the system knows little about.

**Why guardrails matter.** Value-model tuning experiments must report integrity metrics as guardrails. Otherwise optimisation will slowly trade integrity for engagement, since borderline content often engages more. Each individual weight change looks like a small engagement win; only the integrity guardrail shows the accumulated cost.

### Key takeaways

- The funnel exists because of a per-request compute budget and because each stage optimises something different; the most common quality loss is **stage misalignment**, so measure retrieval against what the ranker wants (ranker-as-oracle recall), not just clicks.
- Classic methods remain strong baselines: item-item CF is explainable and cheap, biases carry much of matrix factorisation's gain, and implicit ALS scales linearly thanks to $Y^\top C^u Y = Y^\top Y + Y^\top (C^u - I) Y$.
- Neural retrieval is extreme classification served by ANN; in-batch negatives need **logQ correction** unless de-popularisation is a deliberate choice.
- Ranking predicts many events; the **value model** weights are policy, tuned by online experiments or constrained optimisation.
- Re-ranking handles slate-level goals: MMR penalises the nearest neighbour, DPPs penalise joint redundancy, and **calibration** fixes the static amplification of a user's majority interest.
- Exploration, propensity logging and inverse propensity weighting break the rich-get-richer loop; calibration fixes static filter bubbles, exploration and long-term objectives fix the dynamic loop.
- Long-term optimisation in recsys is mostly **off-policy policy gradient** with estimated behaviour propensities and top-K correction, and counterfactual estimators (IPS, SNIPS, DR, replay) shortlist ideas for A/B tests rather than replace them.
- Real-time features, multi-surface sharing (STAR, MMoE/PLE), creator-side health and integrity constraints are where production systems win or fail; each needs its own guardrails and, for creators, its own experiment design.

## Question bank

Seventeen questions, ordered from mechanism to strategy. Interviewers should pick two or three per level and escalate with the follow-ups rather than covering many superficially.

### Foundations

#### Q14.1 — Derive implicit ALS
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** You have implicit feedback counts only, no explicit ratings. Write down the implicit ALS objective, derive the user update, and explain why it scales to billions of interactions despite summing over all user-item pairs.

**Listen for:**

- Separation of preference (binary) from confidence (count-derived)
- Correct weighted least-squares closed form
- The $Y^\top Y$ precomputation trick and per-user cost $O(f^2 n_u + f^3)$
- Awareness that unobserved pairs are treated as weak negatives, not missing

<details markdown="1">
<summary>Model answer</summary>

Set $p_{ui} = \mathbb{1}[r_{ui}>0]$ and $c_{ui} = 1 + \alpha r_{ui}$. The objective sums over **all** pairs, because with implicit data the absence of interaction carries weak negative information (the user probably saw or could have found the item and did not engage):

$$
L = \sum_{u,i} c_{ui}(p_{ui} - x_u^\top y_i)^2 + \lambda\Big(\sum_u \|x_u\|^2 + \sum_i \|y_i\|^2\Big)
$$

Fixing $Y$ ($n \times f$), the terms involving $x_u$ are $\sum_i c_{ui}(p_{ui} - x_u^\top y_i)^2 + \lambda\|x_u\|^2$. Gradient to zero:

$$
-2\sum_i c_{ui}(p_{ui} - x_u^\top y_i) y_i + 2\lambda x_u = 0 \;\Rightarrow\; (Y^\top C^u Y + \lambda I)\, x_u = Y^\top C^u p(u)
$$

Naively $Y^\top C^u Y$ costs $O(n f^2)$ per user, i.e. $O(m n f^2)$ per sweep, impossible. But $C^u = I + (C^u - I)$ where $C^u - I$ has only $n_u$ nonzeros. So $Y^\top C^u Y = Y^\top Y + \sum_{i: r_{ui}>0} (c_{ui}-1) y_i y_i^\top$, costing $O(n_u f^2)$ after a one-off $O(n f^2)$ for $Y^\top Y$. Similarly $Y^\top C^u p(u) = \sum_{i: r_{ui}>0} c_{ui} y_i$ because $p_{ui}=0$ elsewhere. Solve the $f\times f$ system in $O(f^3)$. Per sweep: $O(f^2 \mathcal{N} + f^3(m+n))$, linear in nonzeros. Users are independent given $Y$, so it parallelizes trivially; then swap roles.

Practical notes: $\alpha$ around 10-40 for counts, or log scaling for heavy-tailed counts; $f$ of 64-256; conjugate gradient instead of exact solve for large $f$. At recommendation time, the model also yields explanations: $\hat p_{ui} = \sum_j s^u_{ij} c_{uj}$ with a user-specific item similarity derived from $W^u = (Y^\top C^u Y + \lambda I)^{-1}$.

</details>

**Follow-ups:**

- How would you choose $\alpha$ and validate it? (Offline recall@K on time-split holdout; sensitivity is real.)
- Compare to BPR with sampled negatives. (BPR optimizes AUC-like pairwise order and needs sampling; ALS uses all negatives with uniform low weight.)
- How does this relate to two-tower with in-batch negatives? (Same bilinear model; different negative weighting and loss.)

**Red flags:**

- Summing only over observed entries (degenerate solution: everything predicted as 1)
- Cannot explain why the per-user cost is not $O(n)$

#### Q14.2 — Why item-item still ships
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Item-item collaborative filtering is over twenty years old. Why is it still a candidate source in most modern recommenders, and how would you build a good one?

**Listen for:**

- Stability, explainability, cheap serving, freshness via recent-item queries
- Normalization against popularity (cosine, PMI, shrinkage)
- Session/time windows for co-occurrence
- Measuring its marginal contribution in the candidate portfolio

<details markdown="1">
<summary>Model answer</summary>

Why it ships: (1) **responsiveness** — the query is the user's *latest* items, so it reacts to the current session instantly without retraining any user representation; (2) **stability** — item relations drift slowly, so the neighbor table can be recomputed daily while still being fresh in effect; (3) **cheap serving** — a key-value lookup of top-$k$ neighbors per seed item, merged across seeds; (4) **explainability and debuggability**; (5) it captures complementary and sequential relations (accessories after a phone) that a symmetric two-tower embedding blurs.

Building a good one: compute co-occurrence within a session or a time window (e.g. engaged within 1 hour), weighted by engagement strength and decayed by time gap; normalize to remove popularity, e.g. $s_{ij} = \frac{C_{ij}}{\sqrt{C_i C_j}}$ (cosine) or PMI with a shrinkage term $\frac{C_{ij}}{C_{ij} + \kappa}$ to discount pairs with few co-occurrences; optionally make it asymmetric ($P(j \mid i)$ with a popularity penalty $C_j^{\gamma}$, $\gamma \in [0.3, 0.7]$). Remove heavy users and bots, which create spurious co-occurrence. Serve by taking the user's last $N$ engaged items, fetching top-$k$ neighbors each, and aggregating with weights by recency and engagement type. Evaluate by the source's share of final served impressions and by a source-ablation experiment.

</details>

**Follow-ups:**

- How do you scale co-occurrence counting for 100M items? (Sampling heavy sessions, MapReduce with per-user caps, approximate top-k.)
- When would a learned item embedding replace it? (When you need long-tail generalization; usually you keep both.)

**Red flags:**

- Raw counts without normalization
- Claiming deep models have made it obsolete without evidence

#### Q14.3 — Sampled softmax and logQ correction
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Your two-tower candidate generator uses in-batch negatives. Explain what bias this introduces, derive the correction, and tell me whether you would always apply it.

**Listen for:**

- In-batch negatives are sampled proportional to item frequency in training data
- Sampled-softmax correction $s - \log Q(j)$
- Estimating $Q$ in streaming fashion
- The nuance that uncorrected models act as popularity-debiased, which can be desirable

<details markdown="1">
<summary>Model answer</summary>

Full softmax: $P(i \mid u) = \frac{e^{s(u,i)}}{\sum_j e^{s(u,j)}}$. With in-batch negatives, the negatives for each positive are the other positives in the batch, which appear with probability proportional to their frequency $Q(j)$ in the training stream. Sampled softmax theory says the sampled estimator is consistent for the full softmax only if each sampled logit is corrected by subtracting $\log Q(j)$: we are using importance sampling for the partition function, $\sum_j e^{s_j} \approx \frac{1}{B}\sum_{j \in \text{batch}} \frac{e^{s_j}}{Q(j)}$, i.e. logits $s_j - \log Q(j)$. Without correction, popular items appear as negatives far more often than they would under uniform weighting in the full softmax, so the model learns to push them down: the learned score approximates $s(u,i) - \log Q(i)$ plus constant, a PMI-like score.

Estimating $Q$: Yi et al. (2019) hash item IDs into arrays tracking the last step each item was seen and a moving average of the gap $\delta$; $\hat Q = 1/\delta$. Works under distribution drift.

Should you always apply it? Apply it if you want retrieval to approximate the full-softmax solution (better recall of what users actually engage with). Not applying it, or applying partially ($s - \gamma \log Q$, $\gamma \in [0,1]$), is a legitimate knob for de-popularizing retrieval and improving tail coverage. The decision should be made by measuring downstream (ranker-selected) recall and online metrics, not by theory alone. Mixed negative sampling (in-batch plus uniformly sampled corpus negatives, Yang et al., 2020) further helps tail items that never appear in batches.

</details>

**Follow-ups:**

- What happens to items never seen in training batches? (Never seen as negatives; scores can be spuriously high — need uniform negatives.)
- How does temperature interact with logQ? (Temperature scales $s$; apply correction to the scaled logit consistently.)

**Red flags:**

- Adding $\log Q$ instead of subtracting
- Not realizing in-batch sampling is non-uniform

#### Q14.4 — Exploration basics
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Why does a recommender need explicit exploration, and when would you prefer epsilon-greedy over Thompson sampling despite Thompson's better regret?

**Listen for:**

- Logging policy determines learnable data; unexplored items stay unknown
- Epsilon-greedy gives clean, known propensities useful for unbiased evaluation and training
- Thompson needs a posterior; approximate posteriors in deep models are miscalibrated
- Cost framing: exploration is a budget with a measurable short-term price

<details markdown="1">
<summary>Model answer</summary>

A greedy recommender only gathers labels on items it already ranks highly; estimates for everything else never improve, so the system converges to a self-confirming equilibrium (a classic bandit failure). Exploration buys information.

Epsilon-greedy: with probability $\epsilon$ serve from a random or stratified pool. Regret is linear in $\epsilon T$, but the propensities are exactly known and independent of the model, which makes the exploration traffic a gold-standard dataset for: unbiased offline evaluation (replay, IPS with bounded weights), debiasing training (position/popularity bias estimation), and auditing. Thompson sampling probability-matches to the posterior and wastes little traffic on clearly bad arms, but (1) its propensities are implicit and must be estimated by Monte Carlo if needed for off-policy use, (2) with deep models the posterior is approximated (ensembles, dropout, last-layer Bayesian) and is often overconfident, so exploration collapses, (3) it is harder to reason about as a budget.

A common production design uses both: a small uniform-random slice (e.g. 0.5-1% of impressions, or one slot in a feed) for data quality, plus uncertainty-driven exploration (Thompson or UCB bonus on fresh items) inside the main policy for efficiency. Exploration is still subject to integrity filters, and its cost is measured continuously with a holdout.

</details>

**Follow-ups:**

- How do you set $\epsilon$? (Value of information versus measured engagement cost; often decided per surface with product.)
- How do you explore in a slate without ruining the experience? (Restrict to lower positions, restrict pool to quality-filtered candidates.)

**Red flags:**

- "Exploration is unnecessary because we have a lot of data"
- No mention of propensity logging

#### Q14.5 — Back-of-envelope sizing for a recommendation funnel
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** A home feed serves 50k peak QPS over a 200M-item corpus, with a 150 ms p99 server budget. Size each funnel stage — retrieval, pre-ranking, ranking, re-ranking — in candidates, latency and compute. Where does the money go?

**Listen for:**

- Uses fan-out × per-candidate cost per stage instead of quoting architecture names.
- Sees that retrieval cost scales with corpus size (sublinearly, via ANN), while ranking cost scales with candidates × model FLOPs.
- Leaves latency headroom for feature fetch and network, not just model inference.
- Names the ranking stage as the main compute cost and the feature store as the main latency risk.

<details markdown="1">
<summary>Model answer</summary>

**Candidate counts.** A typical shape is 200M → ~5–10k (retrieval, union of several sources) → ~500–1,000 (lightweight pre-ranker) → ~50–100 (heavy ranker) → ~20–30 shown (re-ranker). Each stage cuts the set by 10–100× and can spend 10–100× more per candidate than the stage before.

**Latency budget (p99 150 ms).** A reasonable split:

- Request parsing, user features, session context: ~15 ms.
- Retrieval (several ANN sources run in parallel, plus merge and dedup): ~25 ms.
- Candidate feature fetch (batched key-value lookups for ~1k items): ~20–30 ms. This is often the biggest tail risk.
- Pre-ranking (two-tower dot product or small MLP over 1k items): ~10 ms.
- Ranking (big multi-task model over ~100 items): ~30–40 ms.
- Re-ranking, policy filters, logging: ~10 ms.
- Network and slack: ~20 ms.

**Compute.** Suppose the ranker costs 50 MFLOPs per candidate (a DLRM-style MLP with feature-interaction layers). Then:

$$
5\times10^4\ \text{QPS} \times 100\ \text{cand} \times 5\times10^7\ \text{FLOPs} = 2.5\times10^{14}\ \text{FLOP/s}
$$

That is 250 TFLOP/s sustained. At 30–40% utilisation on accelerators with ~300 dense TFLOP/s each, it needs only a handful of devices in theory. In practice ranking is memory-bandwidth and embedding-lookup bound, so plan for tens to hundreds of devices, or CPU fleets. A 10 MFLOP pre-ranker on 1k items costs about 5×10^14 FLOP/s, i.e. the same order as the ranker. That is why pre-rankers are kept tiny, or use a two-tower dot product (about 2d FLOPs per item).

**Retrieval memory.** 200M items × 128 dims × 1 byte (int8 or PQ) ≈ 25.6 GB per replica, which fits in host RAM. With fp32 it would be 100 GB, which forces sharding. HNSW graph overhead adds roughly 32 neighbours × 4 bytes = 128 bytes per item, another ~25 GB. Product quantisation (PQ) or IVF-PQ reduces both.

**Embedding tables.** Over a billion user and item IDs × 64 dims × 4 bytes is more than 256 GB. These tables, not the MLP weights, decide ranker serving topology: sharded parameter servers, or cached hot rows.

**Where the money goes.** Ranking and pre-ranking inference plus the feature store usually make up 60–80% of serving cost. Retrieval is cheap per query but memory-heavy. Logging and training pipelines are a large fixed cost that people often leave out.

**Levers if over budget:**

- Shrink the ranker's candidate count, using the pre-ranker's recall@100 to show nothing is lost.
- Cache user-side computation across candidates (the user tower runs once per request).
- Distil the ranker into the pre-ranker.
- Quantise embeddings.
- Run early-exit or cascade ranking.

</details>

**Follow-ups:**

- How would you check whether 100 candidates into the ranker is too few? (Measure how often the ranker's eventual top-10 would include items the pre-ranker cut, using a periodic shadow run on 1k candidates.)
- What changes if p99 must drop to 80 ms?

**Red flags:**

- No numbers, or numbers that are off by more than 100×.
- Ignores feature fetch and embedding-table memory.
- Assumes retrieval is the dominant compute cost.

#### Q14.6 — Offline evaluation splits and the leakage you did not see
`Level: Foundations` · `Type: Coding` · `Time: ~10 min`

**Ask:** Write a function that computes Recall@K and NDCG@K for a recommender from an interaction log. Then explain why the common "random 80/20 split" or "leave-last-one-out per user" setup can produce numbers that do not match production, and what split you would use instead.

**Listen for:**

- Correct NDCG with a log-2 discount and an ideal-DCG normaliser that is capped at min(K, number of relevant items).
- Excludes items the user already saw in training from the ranked list, or deliberately chooses not to and says so.
- Names temporal leakage: leave-last-out with per-user cut-offs lets the model train on interactions that happen after another user's test point, including future popularity.
- Proposes a global time split (train before T, test after T), optionally with rolling windows.
- Knows that sampled metrics (rank against 100 random negatives) are inconsistent with full-corpus ranking.

<details markdown="1">
<summary>Model answer</summary>

```python
import numpy as np

def recall_ndcg_at_k(scores, train_items, test_items, k=10):
    """scores: [n_users, n_items] model scores.
    train_items / test_items: list of sets of item ids per user."""
    recalls, ndcgs = [], []
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    for u in range(scores.shape[0]):
        rel = test_items[u]
        if not rel:
            continue
        s = scores[u].copy()
        if train_items[u]:
            s[list(train_items[u])] = -np.inf  # do not re-recommend seen items
        top = np.argpartition(-s, k)[:k]
        top = top[np.argsort(-s[top])]
        hits = np.array([i in rel for i in top], dtype=float)
        recalls.append(hits.sum() / min(len(rel), k))
        idcg = discounts[: min(len(rel), k)].sum()
        ndcgs.append((hits * discounts).sum() / idcg)
    return float(np.mean(recalls)), float(np.mean(ndcgs))
```

Notes on the code:

- Recall is divided by min(|rel|, K), so a perfect ranker can score 1.0. Some papers divide by |rel|. Say which convention you use.
- Masking training items matches a "discover new items" surface. On re-consumption surfaces such as music or grocery, re-recommending is correct, so you should not mask.

**Why random or leave-last-out splits mislead:**

1. **Temporal leakage.** With leave-last-out, user A's test click might be on 3 March, while user B's training data runs until 30 June. The model learns that an item went viral in April and "predicts" A's March click from it. Popularity-heavy models gain the most from this. Published comparisons have shown that model rankings can flip when you move to a global time split (Ji et al., 2023, "A Critical Study on Data Leakage in Recommender System Offline Evaluation").
2. **Random splits** leak in the same way and also break sequences. A sequential model sees the "future" items in its context.
3. **Sampled metrics.** Ranking the positive against 100 random negatives does not preserve the order of methods under full ranking (Krichene and Rendle, 2020, "On Sampled Metrics for Item Recommendation"). Random negatives are mostly easy, so popularity-biased models look good.
4. **Exposure bias.** The log only contains items the old policy chose to show. Offline metrics therefore reward imitating the old policy. This is a counterfactual problem, not a split problem. See [counterfactual evaluation](./30_causal_inference_beyond_ab_tests.md).

**What I would use:**

- A global cut-off T. Train on everything before T. Evaluate on interactions in [T, T + 1 day or 1 week], for users and items as they existed at T.
- Report cold-start users and items as a separate slice.
- Use rolling-origin evaluation over several values of T to get variance estimates.
- Rank against the full corpus, or against the real retrieval candidate set when the model is a ranker.

</details>

**Follow-ups:**

- Your NDCG rose 4% offline but the A/B test is flat. List three causes in order of likelihood. (Leakage or popularity, exposure bias, metric not aligned with the online objective. See [the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).)
- How do you evaluate a ranker that only ever sees about 500 retrieved candidates?

**Red flags:**

- An NDCG normaliser that does not use the ideal ordering.
- Treats a random split as fine "because it is standard in papers".

### Depth

#### Q14.7 — MMR versus DPP
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Compare MMR and DPP-based diversification. Show mathematically what each penalizes, and tell me which you would ship for a 20-item feed slate and why.

**Listen for:**

- MMR penalizes max pairwise similarity to selected set; DPP penalizes volume collapse of the whole set
- $\det(L_Y) = \prod q_i^2 \det(S_Y)$ decomposition
- Greedy MAP cost and incremental Cholesky
- Practical: embedding quality for similarity matters more than the algorithm

<details markdown="1">
<summary>Model answer</summary>

MMR greedily adds $\arg\max_i \lambda\,\mathrm{rel}(i) - (1-\lambda)\max_{j\in S}\mathrm{sim}(i,j)$. It only looks at the nearest selected neighbor, so a candidate moderately similar to *many* selected items is not penalized more than one similar to one item. It is $O(KN)$ similarity evaluations, trivial to tune, easy to explain.

DPP with $L = \mathrm{diag}(q) S \mathrm{diag}(q)$: $\log\det L_Y = 2\sum_{i\in Y}\log q_i + \log\det S_Y$. With $S_{ij} = \phi_i^\top \phi_j$ for unit vectors, $\det S_Y$ is the squared volume of the parallelepiped spanned by $\{\phi_i\}$; adding an item contributes the squared norm of its component orthogonal to the span of selected items (the Schur complement $S_{ii} - S_{i,Y} S_Y^{-1} S_{Y,i}$). So DPP penalizes redundancy against the *span* of the selection: an item that is a mix of two selected topics is penalized even if not close to either. Greedy MAP with incremental Cholesky costs $O(K^2 N)$; for $K=20$, $N=500$, that is around 200k operations, negligible.

Trade-off knob: replace $q_i$ by $q_i^{\theta}$ or equivalently weight $\log\det S_Y$ by $1/\theta$-like factor; tune online. For a 20-item feed I would start with a DPP (or sliding-window DPP over the last $w$ positions, since users see a window, not the full slate) because joint redundancy matters in feeds, but I would insist that the real lever is the similarity embedding: if $\phi$ captures topic and creator and format, both methods work; if $\phi$ is a CTR-trained embedding that clusters by popularity, neither diversifies meaningfully. I would also check that diversity is measured by the same notion users perceive (creator, topic), validated by a long-term holdout since diversity wins usually show on 7-28 day retention, not day-1 clicks.

</details>

**Follow-ups:**

- Why a sliding window? (Users perceive local redundancy; global DPP over 100 items over-constrains.)
- How would you learn the kernel? (Maximum likelihood DPP learning on observed engaged sets, or tune parametric kernel by online experiments.)

**Red flags:**

- Thinking DPP sampling (not MAP) is used at serving
- No position-window reasoning

#### Q14.8 — Calibrated recommendations
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** A user watches 70% documentaries and 30% comedies, yet their feed is 95% documentaries. Nothing is "broken". Explain why this happens even without a feedback loop, and how you would fix it.

**Listen for:**

- Accuracy-optimal top-K overrepresents majority interest (static amplification)
- Steck's KL calibration objective with smoothing
- Greedy re-ranking and the $\lambda$ trade-off
- Measuring miscalibration and its long-term consequence

<details markdown="1">
<summary>Model answer</summary>

If each documentary has slightly higher predicted engagement than each comedy because the user's majority interest is documentaries, a ranking by score picks almost only documentaries. This is a property of top-K selection over a mixture: the list maximizes expected per-item engagement, not proportional representation. Over time, the feedback loop then makes history more homogeneous, but the first-order cause is static.

Fix (Steck, 2018): let $p(g\mid u)$ be the genre distribution of the user's history (weighted by recency and engagement), $q(g \mid u)$ the distribution in the list (weighted by position if desired). Use $C_{KL} = \sum_g p(g\mid u) \log \frac{p(g\mid u)}{\tilde q(g\mid u)}$ with $\tilde q = (1-\beta) q + \beta p$, $\beta \approx 0.01$, to avoid division by zero. Re-rank greedily maximizing $(1-\lambda)\sum s(u,i) - \lambda C_{KL}$. With $\lambda$ small you lose little accuracy while recovering the minority interest.

In production: compute $p$ over the dimensions that matter (topic, format, creator tier), handle items with multiple genres by fractional membership, and measure both miscalibration KL and long-horizon engagement. Expect a small short-term cost and a retention gain if the minority interest was real; if it was incidental (e.g. kid's account sharing), calibration can hurt — which is why account-sharing detection and session context interplay with calibration.

</details>

**Follow-ups:**

- Should the target $p$ be the history, or a desired distribution? (Policy choice; history entrenches past exposure bias.)
- How does this interact with DPP diversity? (Calibration targets proportions; diversity targets redundancy; they can be combined in one greedy objective.)

**Red flags:**

- Blaming only the feedback loop
- Proposing random injection without targeted proportions

#### Q14.9 — LinUCB from first principles
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Derive the LinUCB selection rule. Where does the confidence bonus come from, and what would you change to make it work with a deep ranker?

**Listen for:**

- Ridge regression posterior/variance $x^\top A^{-1} x$
- Optimism under uncertainty
- Shared versus disjoint models
- Neural adaptations: last-layer, ensembles, and their calibration limits

<details markdown="1">
<summary>Model answer</summary>

Assume $\mathbb{E}[r \mid x, a] = x^\top \theta_a$. Ridge estimate after observations $D_a$ (rows are contexts) and rewards $c_a$: $A_a = D_a^\top D_a + \lambda I$, $\hat\theta_a = A_a^{-1} D_a^\top c_a$. With Gaussian noise $\sigma^2$ and prior $\theta_a \sim \mathcal{N}(0, \sigma^2/\lambda\, I)$, the posterior is $\mathcal{N}(\hat\theta_a, \sigma^2 A_a^{-1})$, so the predicted mean reward for context $x$ has variance $\sigma^2 x^\top A_a^{-1} x$. Concentration (self-normalized bounds) gives, with high probability, $|x^\top(\hat\theta_a - \theta_a)| \le \alpha \sqrt{x^\top A_a^{-1} x}$. Optimism: choose the arm with the highest upper bound,

$$
a_t = \arg\max_a\; x^\top\hat\theta_a + \alpha\sqrt{x^\top A_a^{-1} x}
$$

Update $A_a \mathrel{+}= x x^\top$, $b_a \mathrel{+}= r x$ (Sherman-Morrison for $O(d^2)$ inverse updates). The bonus is large in directions of context space where the arm has little data; it shrinks like $1/\sqrt{n}$ along well-explored directions. Li et al. (2010) also proposed a hybrid model with shared features across arms, essential when arms (articles) churn.

For a deep ranker: treat the penultimate embedding $\phi(x,a)$ as the context and keep a single shared Bayesian linear head with $A = \sum \phi\phi^\top + \lambda I$; bonus $\alpha\sqrt{\phi^\top A^{-1}\phi}$. Since $\phi$ changes when the network retrains, reset or recompute $A$ per model version. Alternatives: bootstrap ensembles (variance across heads), NeuralUCB with gradient features (expensive). Caveats: these uncertainties are not calibrated in an absolute sense; $\alpha$ must be tuned online; and with millions of items you only apply the bonus at the re-rank stage or to a fresh-item pool, not across the corpus.

</details>

**Follow-ups:**

- Why does LinUCB with disjoint arms fail for news? (Arms are short-lived; no data sharing.)
- How would you log propensities for a deterministic UCB policy? (You cannot directly; add randomization or log scores to reconstruct.)

**Red flags:**

- Bonus as a constant or decaying-by-time heuristic with no data dependence
- Ignoring that deterministic policies break off-policy evaluation

#### Q14.10 — Top-K off-policy correction
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Walk me through how you would train a REINFORCE recommender policy from logged data produced by other systems that show K items at a time. Derive the top-K correction.

**Listen for:**

- Off-policy importance weight $\pi/\beta$, per-step rather than trajectory product
- Estimating $\beta$ with a separate head and stop-gradient
- Derivation of $\lambda_K = K(1-\pi)^{K-1}$
- Variance control: capping, normalization

<details markdown="1">
<summary>Model answer</summary>

Policy $\pi_\theta(a\mid s) = \mathrm{softmax}(s^\top v_a / T)$ where $s$ is the user state from a sequence model. On-policy REINFORCE: $\nabla J = \mathbb{E}_\pi[R\, \nabla\log\pi(a\mid s)]$. Logs come from behavior $\beta$, so reweight: $\mathbb{E}_\beta[\frac{\pi(a\mid s)}{\beta(a\mid s)} R\, \nabla\log\pi]$. The exact trajectory-level weight is a product of per-step ratios, whose variance explodes; Chen et al. (2019) use the per-step ratio (a first-order approximation, biased but practical), then cap weights at $c$ and/or self-normalize.

$\beta$ is unknown — production is a mixture of many systems. Learn $\hat\beta_{\theta'}(a\mid s)$ as a second softmax head on the same state, trained by maximum likelihood on logged actions, with gradients blocked from flowing into the shared state so the state is shaped by the policy objective only.

Top-K: the system serves $K$ items; the user's reward is attributed to the item they engaged with. Approximate the slate as $K$ independent draws from $\pi$, so the probability $a$ appears is $\alpha_\theta(a\mid s) = 1 - (1-\pi_\theta(a\mid s))^K$. The objective becomes $\mathbb{E}_{\alpha}[R]$ and

$$
\nabla_\theta \alpha_\theta(a\mid s) = K(1-\pi_\theta)^{K-1}\nabla_\theta\pi_\theta = K(1-\pi_\theta)^{K-1}\pi_\theta\nabla_\theta\log\pi_\theta
$$

Combined with the off-policy correction the per-example gradient is

$$
\frac{\pi_\theta(a\mid s)}{\beta(a\mid s)}\; K(1-\pi_\theta(a\mid s))^{K-1}\; R\; \nabla_\theta\log\pi_\theta(a\mid s)
$$

Interpretation: when $\pi$ is tiny, the multiplier is about $K$, so rewarded items get pushed harder (they must enter the top K to matter); when $\pi \to 1$ the multiplier $\to 0$, so the model stops spending probability mass on an item already guaranteed a slot, freeing mass for others. This is why top-K corrected policies diversify better than plain REINFORCE.

Rewards: discounted sum of future engagement within the trajectory (e.g. watch time). Serving: sample or take top-K from $\pi$ as one candidate source feeding the ranker — in the paper's deployment it was a candidate generator, not the final ranker.

</details>

**Follow-ups:**

- What breaks if $\hat\beta$ is badly miscalibrated on rare items? (Huge weights; capping trades bias for variance; monitor effective sample size.)
- How is this different from a supervised softmax on next engagement? (Supervised imitates $\beta$ weighted by reward; the correction undoes $\beta$'s exposure bias.)
- Why might the online gain show up in long-term metrics but not day-1? (Reward horizon and exposure of less-explored items.)

**Red flags:**

- Using a trajectory-product weight without addressing variance
- Not knowing $\beta$ must be estimated

#### Q14.11 — Counterfactual evaluation in practice
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Product wants offline evidence that a new feed policy beats production before launching an A/B test. What estimators would you use, what assumptions do they need, and when would you refuse to trust them?

**Listen for:**

- IPS/SNIPS/DR formulas and assumptions (overlap, correct propensities, no unobserved confounding)
- Effective sample size as a diagnostic
- Slate action space problems and additive assumptions
- Positioning: a filter, not a launch criterion

<details markdown="1">
<summary>Model answer</summary>

IPS: $\hat V = \frac1n\sum w_i r_i$, $w_i = \pi(a_i\mid x_i)/\beta(a_i\mid x_i)$. Unbiased under (1) **overlap**: $\beta(a\mid x)>0$ whenever $\pi(a\mid x)>0$, (2) **correct logged propensities**, (3) rewards depend only on context and action (no interference across users or sessions). Variance scales with $\mathbb{E}[w^2]$. SNIPS normalizes by $\sum w_i$, trading tiny bias for big variance reduction and invariance to reward shifts. Doubly robust: $\frac1n\sum[\hat r(x_i,\pi) + w_i(r_i - \hat r(x_i,a_i))]$, consistent if either the reward model or propensities are right, and lower variance when $\hat r$ is good. Switch/clipped variants cap weights.

Diagnostics: effective sample size $\frac{(\sum w)^2}{\sum w^2}$; if ESS is under ~1% of $n$, the estimate is noise. Check $\frac1n\sum w_i \approx 1$ (a necessary condition for correct propensities). Bootstrap confidence intervals.

Refuse to trust when: production is deterministic (no overlap); the new policy moves slates far from production (ESS collapses); the action is a whole slate (combinatorial — need item-position decomposition such as pseudo-inverse estimators with additive-reward assumption, or position-based click models); the metric is long-horizon (rewards depend on future states shaped by the policy, so single-step OPE is biased); or there is two-sided interference (creator effects).

Practical recipe: maintain a uniformly randomized exploration slice to have clean propensities; use DR with a learned reward model for ranking candidate policies; validate the estimator by checking its rank-correlation with past A/B outcomes; then A/B test the top few. Report offline estimates with intervals, never as point launches.

</details>

**Follow-ups:**

- Why is the check $\frac1n\sum w_i\approx1$ useful? (Its expectation under $\beta$ is exactly 1 if propensities are right.)
- How would you evaluate a re-ranker that only permutes the top 20? (Position-based model with estimated examination probabilities; interleaving online.)

**Red flags:**

- Using ranker scores as propensities without calibration
- Treating OPE as a substitute for A/B tests

#### Q14.12 — Cold-starting a new item type
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your platform launches a new content format (say, short audio clips) with zero interaction history. Design how these items get recommended in the first two weeks.

**Listen for:**

- Content-based representations aligned to the CF space
- Dedicated candidate source and exploration budget with decaying boosts
- Calibration of the ranker on a new distribution
- Measuring success separately and protecting both the format and users

<details markdown="1">
<summary>Model answer</summary>

Phase 0 (before launch): build content encoders (audio embeddings, transcripts via speech-to-text, text encoder for title, creator features). Train a mapping from content features to the existing item-embedding space using items that have both (e.g. videos with audio tracks) so new items can be placed near similar warm items; or ensure the two-tower item tower accepts content features with ID embedding as an optional residual. Seed creator priors: creators of the new format often already exist on the platform.

Phase 1 (launch): a dedicated candidate source (content-ANN from user's recent engagements plus a fresh-format pool) with a guaranteed quota; the ranker has a format feature but no data, so its predictions for the new format are uncalibrated — add a per-format calibration layer refit hourly from the exploration traffic, and an uncertainty bonus (Thompson on a per-item Beta posterior initialized from a content-based prior: $\alpha_0 = m\,\hat p_{\text{content}}$, $\beta_0 = m(1-\hat p_{\text{content}})$ with pseudo-count $m$). Restrict exposure to users with affinity signals (audio engagement, podcast listening) before broad rollout.

Phase 2 (warm-up): as interactions accrue, ID embeddings learn; decay the boost as a function of impressions; retrain with format-balanced sampling; check the format's metrics separately (completion, skip, follow) because aggregate metrics will be dominated by incumbent formats. Guardrails: integrity classifiers for audio (new modality — likely weaker), impression floor per new creator, and a user-side holdout to measure the cost to engagement.

Success: format reaches calibrated predictions (reliability curves within a few percent), the source's quota can be reduced without losing format engagement, and creator retention in the format is healthy.

</details>

**Follow-ups:**

- How do you avoid the new format being judged by metrics designed for video? (Format-specific value-model terms; equivalence mapping of engagement.)
- What if the format genuinely underperforms? (Decide based on long-term holdouts and strategic value; make the subsidy explicit.)

**Red flags:**

- "Just add a format feature and retrain"
- No calibration or exploration plan

#### Q14.13 — Semantic IDs instead of random item IDs
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your ranker and retrieval models use a hashed embedding per item ID. A colleague suggests replacing it with Semantic IDs: short codes learned from content embeddings with residual quantisation. Explain how Semantic IDs are built, what they buy you in a recommender (not only in generative retrieval), and what can go wrong.

**Listen for:**

- RQ-VAE or residual k-means turns a content embedding into a coarse-to-fine tuple of codes, for example 3–4 levels of 256 codes each.
- Benefits: cold start through shared prefixes, much smaller embedding tables, fewer hash collisions, and a vocabulary that can be decoded autoregressively.
- Costs: lost memorisation of item-specific behaviour, sensitivity to codebook collapse, and the need to version the code space when the content encoder changes.
- Uses prefix n-gram or sum-of-level embeddings in the ranker, possibly together with a residual per-item ID embedding.

<details markdown="1">
<summary>Model answer</summary>

**Construction.** Take a content embedding $x$ for each item, from text, image or a multimodal encoder, possibly fine-tuned on co-engagement. Residual quantisation then picks a code at each level from that level's codebook $C_l$:

$$
c_1 = \arg\min_k \lVert x - e^{(1)}_k \rVert,\quad r_1 = x - e^{(1)}_{c_1},\quad c_2 = \arg\min_k \lVert r_1 - e^{(2)}_k \rVert,\ \dots
$$

The codebooks are trained either as an RQ-VAE (reconstruction loss plus commitment loss) or with residual k-means. With 3 levels of 256 codes there are $256^3 \approx 1.7\times10^7$ possible tuples. A 4th "dedup" level separates items that collide. This is the TIGER recipe (Rajput et al., 2023, "Recommender Systems with Generative Retrieval"). Industrial reports from 2024–2025 use the same IDs inside discriminative rankers as well. Mechanics are covered in [generative retrieval](./09_generative_retrieval.md).

**Using them in a ranker.** Replace the single item-ID embedding $E[\text{id}]$ with:

$$
v_{\text{item}} = \sum_{l} E_l[c_l] + \sum_{l} E'_{l}[(c_1,\dots,c_l)]
$$

The first sum is per-level unigram embeddings. The second is prefix n-gram embeddings, hashed into a fixed table. Prefix embeddings let items in the same semantic cluster share statistical strength. Singh et al. (2024, "Better Generalization with Semantic IDs") report that prefix-n-gram Semantic IDs match random-ID quality on head items and beat it on tail and cold items.

**What it buys:**

- **Cold start.** A new item gets a code from its content on day 0, and its prefix embeddings are already trained on similar items. A random ID starts as noise.
- **Table size.** Instead of hundreds of millions of rows that churn, you get a bounded table of about 10^6–10^7 hashed prefix rows that stays stable as the catalogue grows.
- **Fewer destructive collisions.** Hashing random IDs mixes unrelated items. Semantic prefixes mix similar ones, which is much less harmful.
- **Generative decoding.** The same vocabulary lets a sequence model emit items token by token, and beam search with a trie keeps outputs valid.

**What goes wrong:**

1. **Lost memorisation.** Two near-duplicate items with very different engagement, such as the original and a re-upload, share most of their code. A head item's idiosyncratic CTR gets blurred. Common fix: keep a small per-item residual ID embedding for head items only (frequency-gated).
2. **Codebook collapse.** A few codes absorb most items, and level-1 utilisation falls below about 30%. Monitor code usage entropy. Re-initialise dead codes from current residuals, and use k-means initialisation.
3. **Encoder drift.** Retraining the content encoder reshuffles every code, so all downstream embeddings become invalid at once. Freeze the code space for each model generation, and migrate with a dual-write period.
4. **Content–behaviour mismatch.** Purely content-based codes group items that look alike but are consumed differently. Fine-tune the encoder with a collaborative signal before quantising.

**Verdict.** This is worth it where the catalogue churns fast or has a long tail (short video, marketplaces, news). The gain is small for a stable, head-heavy catalogue. Ship it as an added feature first, then consider replacing IDs.

</details>

**Follow-ups:**

- How do you assign a code to an item uploaded 30 seconds ago, and what serving path does that need?
- Semantic IDs improved tail recall but hurt head-item calibration. What do you change?

**Red flags:**

- Thinks a Semantic ID is just a k-means cluster ID, with no hierarchy and no residuals.
- Ignores versioning when the encoder changes.

#### Q14.14 — Offline AUC up, online flat: hunting training–serving skew
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A new ranker adds a "user clicks on this creator in the last 1 hour" feature. Offline AUC goes up by +0.8 points, which is large. The A/B test shows no change in engagement. Calibration in the treatment arm has drifted: predicted CTR is 25% above observed. Walk me through the investigation.

**Listen for:**

- Suspects the new feature first, and specifically how the training value was computed compared with the serving value.
- Point-in-time correctness: features computed in a backfill include the label click itself, or clicks after the impression.
- Compares logged serving features with the offline features for the same impression IDs.
- Checks freshness and latency: the serving path reads a value that is minutes stale, or defaults to 0 on timeout.
- Fix: log features at serve time and train on the logged values (log-and-wait).

<details markdown="1">
<summary>Model answer</summary>

A large offline gain from one real-time count feature, no online gain, and over-prediction online together form the classic pattern of **label leakage through the feature**, combined with **serve-time staleness or defaults**.

**Step 1: join on impression ID.** Take about 1M treatment impressions where the serving system logged the feature vector. Recompute the same feature through the offline training pipeline. Compare the two distributions:

- If the offline value is systematically higher, especially with excess mass at ≥1 for positives, the backfill counts the labelled click itself. The window [t − 1h, t] was evaluated at event-processing time rather than at impression time, or the window end is inclusive and the click arrives within milliseconds.
- If serving shows a spike at exactly 0, lookups are timing out or missing and a default is used. The model never saw that default in training.

**Step 2: quantify the leak.** Train the model with only the new feature, offline. If the feature alone gets AUC around 0.75 on a task where the full model was at 0.78, it is almost certainly carrying label information. Compare AUC conditional on feature = 0 against feature > 0. A leaky feature looks like a near-oracle in the > 0 bucket.

**Step 3: freshness.** Streaming counters, for example from Flink into a key-value store, often lag by 30 s to 5 min at p99. The impressions that matter most, mid-session after a click on the same creator, are exactly the ones where serving sees the stale value. Training saw the fresh value. Plot the serve-minus-offline difference against seconds since the user's last click.

**Why calibration drifts upward.** In training the model learned "feature high → very likely click", partly from leaked labels. At serving, the feature is high in honest cases too (the user really clicked this creator 20 minutes ago). The model assigns those cases leakage-level confidence, but the true rate is lower. A 25% over-prediction is consistent with this.

**Fixes, best first:**

1. **Log-and-wait.** Train on feature values logged at serve time and joined to labels afterwards. Skew becomes impossible by construction. The cost: a new feature needs weeks of logging before you can train on it.
2. If you must backfill, use **point-in-time joins**: a strict window end at impression time minus the expected serving lag. Simulate the serving lag explicitly.
3. Make serving defaults explicit (a missing-value indicator), and include them in training at the observed rate.
4. Add a standing **skew monitor**: per-feature PSI or KL divergence between logged and recomputed values on a daily sample. Alert at a threshold.

**Generalise the lesson.** Any feature whose offline lift is far larger than its plausible causal value is guilty until proven innocent. A ranker that adds one count feature rarely gains more than 0.2 to 0.3 AUC points honestly. See [production ML systems](./22_production_ml_systems.md) for feature-store patterns.

</details>

**Follow-ups:**

- Log-and-wait means a 3-week delay for every feature. How do you shorten it without leakage? (Shadow-log candidate features before the model uses them. Run streaming backfill with replayed event time and a watermark.)
- Can skew go in the opposite direction, with online better than offline? When?

**Red flags:**

- Blames A/B test noise or novelty without checking the feature.
- Proposes recalibrating with Platt scaling and shipping.

### Staff

#### Q14.15 — Debugging a popularity collapse
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Over three months, the share of impressions going to the top 1% of items rose from 30% to 55%. Engagement is flat, creator complaints are up. Nobody shipped anything "about popularity". How do you investigate and what do you change?

**Listen for:**

- Treat as a feedback-loop problem; reconstruct the launch timeline anyway
- Decompose by stage: retrieval source mix, ranker scores, re-ranker
- Identify mechanisms: removed logQ, velocity features, label changes, exploration cuts
- Fixes with measurement: exposure-aware training, exploration, constraints, long-term holdouts

<details markdown="1">
<summary>Model answer</summary>

First, quantify and localize. Compute the concentration (top-1% share, Gini of exposure) at each stage: retrieved candidates per source, ranker top-50, final served. If retrieved candidates are already concentrated, the issue is upstream; if the ranker concentrates a diverse candidate set, it is the ranker or value model; if re-ranking stopped diversifying, check its config. Plot the curve against the launch log of every stage (models, features, value-model weights, infra changes). Popularity creep is usually the sum of many small launches each individually "neutral" on engagement.

Likely mechanisms: (1) a two-tower retrain that changed the negative sampling or dropped logQ correction; (2) a new real-time velocity feature ("CTR last hour") that creates a positive loop — popular gets exposure, exposure gets clicks, clicks raise the feature; (3) cuts to exploration traffic to recover engagement, which starved new items; (4) a label change (e.g. from completion to watch time) favoring long, established content; (5) retraining frequency increase that tightens the loop; (6) a candidate-quota change. Each has a test: ablate in a holdout and see whether concentration reverses.

Why is engagement flat? Because concentration trades personalization for safe bets; the loss shows up in long-horizon metrics, new-creator survival, and catalog coverage, not day-1 engagement. Pull long-term holdout data (a cohort that has been on an old model for months) if available.

Fixes: exposure-aware training (IPS-weighted or position/popularity debiasing tower), restore exploration with logged propensities, velocity features normalized by exposure (CTR rather than clicks, with Bayesian smoothing), a re-rank constraint or boost for under-exposed but high-predicted-quality items, and an explicit exposure-distribution guardrail in every launch review. Organizationally: make concentration a reported metric in the launch template so that the next drift is caught early.

</details>

**Follow-ups:**

- How do you prove a velocity feature causes the loop? (Compare with a variant using exposure-normalized feature; simulate the loop offline.)
- Product says "users like popular things". Your response? (Show long-term holdout and creator-side metrics; frame as marketplace health.)

**Red flags:**

- Jumping straight to "add diversity re-ranking" without localizing
- No awareness that day-1 metrics will not show the cost

#### Q14.16 — One model for many surfaces
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** You have five surfaces — home feed, related items, notifications, search-suggested items, and a new shopping tab — each with its own ranker. Leadership wants one model. Design it and tell me what can go wrong.

**Listen for:**

- Benefits (shared data for small surfaces, maintenance) versus negative transfer
- Architectures: scenario feature, MMoE/PLE, STAR shared-times-specific weights, partitioned normalization
- Label and objective differences per surface; calibration per surface
- Rollout, ownership, and blast-radius concerns

<details markdown="1">
<summary>Model answer</summary>

Why unify: small surfaces (shopping tab, notifications) have sparse data; sharing user and item representations gives them transfer; one feature pipeline cuts skew and maintenance. Why not naively: the largest surface dominates gradients; label semantics differ (a notification "open" is not a feed "click"); feature availability differs (search has a query; notifications have no in-session context); latency budgets differ.

Architecture: shared embedding tables and a shared user-sequence encoder; then scenario-aware layers. Options: (a) STAR-style FC layers, $W_{\text{eff}}^{(p)} = W \odot W_p$, $b^{(p)} = b + b_p$, initialized with $W_p = 1$ so each domain starts at the shared solution, plus **partitioned normalization** (per-domain BN statistics and affine parameters, because input statistics differ by surface) and an auxiliary small network on domain indicator features whose logit is added; (b) multi-gate mixture of experts with scenario-specific gates and towers (PLE adds scenario-specific experts to reduce negative transfer); (c) scenario-specific heads on a shared trunk (the minimal version). I would start with (c) plus per-scenario calibration and partitioned normalization, then move to STAR/PLE if negative transfer appears.

Training: sample-balance scenarios (or loss-weight by inverse frequency with a temperature), per-scenario labels, and per-scenario evaluation. Calibrate per scenario post hoc (isotonic or Platt per surface), since each surface's value model consumes probabilities.

What goes wrong: (1) negative transfer to the large surface — must show home feed is neutral or better; (2) coupling: one bad feature or a data outage now breaks five surfaces — needs per-scenario guardrails and the ability to fall back; (3) organizational: five teams now co-own one model; launches need a shared release train and per-surface sign-off; (4) iteration speed falls for small teams. I would insist on a governance model (model owners, per-surface eval gates) as part of the design.

</details>

**Follow-ups:**

- How would you detect negative transfer? (Compare per-scenario metrics against single-scenario baselines; gradient-conflict diagnostics.)
- A surface needs a feature others do not have. (Scenario-specific input towers; masking with learned defaults.)

**Red flags:**

- Single model with a scenario one-hot and nothing else
- Ignoring the org/ownership dimension

#### Q14.17 — Value model and creator-side objectives
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Your feed ranks by a weighted sum of predicted click, watch time, like, share and hide. A new goal arrives: "grow new creators". How do you encode it, tune the weights, and measure success without fooling yourself?

**Listen for:**

- Value model weights are policy; tuning via online multi-objective search or constrained optimization
- Creator goals as constraints with dual variables, not ad hoc boosts
- Two-sided experiment design for creator outcomes (interference)
- Guarding against Goodhart on creator metrics

<details markdown="1">
<summary>Model answer</summary>

Define the target precisely: e.g. "creators in their first 30 days who get at least 1,000 impressions and some positive engagement; and 90-day retention of new creators". Encode as a constraint: maximize consumer value $\sum_i V(u,i)$ subject to new-creator exposure share $\ge \tau$. Lagrangian relaxation gives a per-item boost $\mu\cdot\mathbb{1}[\text{new creator}]$ in score units, with $\mu$ adapted by a controller (dual ascent) to hit $\tau$ at the population level. This beats a hand-set boost because it auto-adjusts as supply changes. Better still, make the boost quality-aware: boost $\mu \cdot \hat p_{\text{positive}}$ so you subsidize promising new creators, not all of them.

Tuning value weights overall: treat $w$ as hyperparameters with online Bayesian optimization over several A/B arms, with an explicit scalarization or with constraints (no regression on hides, integrity metrics). Keep the weights' semantics stable across ranker retrains by calibrating each head.

Measurement: user-randomized A/B tests mismeasure creator outcomes, because treatment and control share creators — a boost in 10% of traffic yields only a fraction of the creator effect at 100%, and creators' responses (posting more) spill into control. Use creator-side randomization (randomize which new creators are eligible for the boost) for creator outcomes, and user-side randomization for consumer cost; or a two-sided/cluster design. Measure long-term: new-creator retention at 30/90 days, subsequent upload rates, and eventually consumer engagement with those creators unboosted.

Goodhart risks: creators gaming "new" status (account recycling), low-quality content farmed for boosts, and a hidden consumer cost. Mitigate with integrity checks and decay boosts after creators prove themselves.

</details>

**Follow-ups:**

- How do you pick $\tau$? (Leadership decision informed by marginal cost curves; present the Pareto frontier.)
- What if boosting new creators cannibalizes mid-tier creators? (Measure exposure redistribution by tier; constrain the whole distribution, not one group.)

**Red flags:**

- Constant manual boost with no feedback control
- User-side A/B only for creator outcomes

#### Q14.18 — Real-time session adaptation
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Users report that the feed "doesn't notice" when they binge a new topic within a session. Your models refresh user embeddings daily. Design the path to in-session adaptation within 5 seconds of an action.

**Listen for:**

- Streaming features and recent-sequence inputs rather than retraining
- Train on logged serving-time features to avoid skew
- Retrieval side: item-to-item from recent items, query-time user tower
- Failure modes: stream lag, overreaction, negative feedback handling

<details markdown="1">
<summary>Model answer</summary>

The model does not need to retrain to adapt; it needs fresh inputs. Architecture:

```mermaid
flowchart LR
  A[Client events] --> B[Event stream]
  B --> C[Stream processor]
  C --> D[Online feature store recent items counters]
  D --> E[Retrieval user tower and item-to-item]
  D --> F[Ranker sequence features]
  F --> G[Serving logs with features]
  G --> H[Training]
```

1. **Events** (impression, engagement, dwell, skip, hide) go to a stream with p99 ingestion under 1-2 s; a stream processor maintains per-user ring buffers of last N engaged item IDs with action types and timestamps, plus decayed topic counters; writes to a low-latency store.
2. **Retrieval:** compute the user-tower embedding at request time from the fresh sequence (a light transformer or pooled recent-item embeddings), not from a daily batch; add item-to-item candidates seeded by the last few engagements; a short-term interest source boosted when the session diverges from the long-term profile.
3. **Ranking:** add target-attention features between the candidate and the recent sequence (DIN-style) and session counters ("topic X engagements this session").
4. **Training:** log the exact features served at request time and train on those logs, so training sees the same staleness distribution as serving.

Failure modes and guards: if the stream lags, features silently fall back to stale values — expose a staleness feature so the model learns to rely less on stale inputs, and alert on lag. Over-reaction: one accidental click on a topic can flood the feed; use dwell-weighted signals and cap the short-term weight. Negative feedback ("not interested") must propagate faster than positive. Budget: the user tower at request time adds a few ms; the feature store read must fit p99 under ~10 ms.

Measurement: session-level metrics (session length, within-session topic follow-through) and a dedicated "reactivity" offline eval replaying sessions.

</details>

**Follow-ups:**

- How do you prevent the feed from becoming a single topic after a binge? (Calibrate between long- and short-term interest; diversity constraints.)
- What is your rollback if the stream processor corrupts counters? (Versioned features, kill switch to batch features.)

**Red flags:**

- "Retrain the model every few minutes" as the main answer
- No training-serving consistency plan

#### Q14.19 — Should we replace the DLRM ranker with a generative sequential recommender?
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Leadership has read the 2024 "generative recommender" results, where sequential transducers over raw user action histories beat feature-engineered DLRMs and showed scaling-law behaviour. You own a DLRM ranker with 800 hand-built features. Lay out how you would decide whether to migrate, what experiment would de-risk it, and how serving cost changes.

**Listen for:**

- Understands the change: from aggregated count features plus a pointwise MLP, to a long raw event sequence modelled by a transformer-like encoder, with candidates scored by target-aware attention.
- Serving cost: sequence length L, with attention cost roughly quadratic in L. Notes KV or prefix caching of the user history across candidates and across requests.
- Proposes an incremental path: a sequence-model embedding as a feature in DLRM, then a hybrid, then a possible replacement. Does not propose a big-bang rewrite.
- Plans a compute-matched comparison and a scaling curve, not a single point.
- Mentions what DLRM features carry that sequences may not: counters from other surfaces, content features, creator stats.

<details markdown="1">
<summary>Model answer</summary>

**What actually changes.** Zhai et al. (2024, "Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations") recast ranking and retrieval as sequential transduction over a user's interleaved (item, action) history. They used the HSTU architecture (pointwise aggregated attention, no softmax normalisation, relative time bias), and reported quality that keeps improving with compute over several orders of magnitude. A tuned DLRM plateaus much earlier. Most of the gain comes from replacing lossy hand-built aggregates ("clicks on category X in 7 days") with the raw history, which the model aggregates itself.

**Decision framework:**

1. **Is the data shaped like the published wins?** You need long, dense histories (hundreds to thousands of events per active user) and a high-velocity catalogue. If the median user has 15 events, the sequence model has little to work with, and DLRM with good counters is close to optimal.
2. **What do the 800 features carry that is not in the action sequence?** Cross-surface counters, item quality scores, creator stats, integrity signals. These must either become sequence tokens or side inputs. Otherwise you regress on exactly the signals the integrity team depends on.
3. **Compute economics.** Target-aware attention over L history items for C candidates costs about $O(L^2 d)$ to encode the history once (cacheable) plus $O(C\,L\,d)$ for cross-attention. With L = 4,000, d = 512 and C = 500, encoding the history costs about $8\times10^{9}$ multiply-adds per layer, and cross-attention adds about $10^{9}$ more. With 8 layers that is about $1.5\times10^{11}$ FLOPs per request, compared with about $2.5\times10^{10}$ for a DLRM at 50 MFLOPs per candidate over 500 candidates. So the sequence model costs roughly 5–10× more, and the cost grows quadratically with L. You need: (a) caching of the encoded history, updated incrementally as events arrive; (b) the M-FALCON-style trick of batching many candidates against one shared history encoding; (c) sequence truncation or sampling (recent N plus a stochastic sample of older events).

**De-risking plan:**

- **Phase 0 (4–6 weeks).** Train the sequence model offline on the same labels. Plot quality against training FLOPs at 3–4 sizes, and compare against DLRM variants at matched compute. If the curves are not still rising at your largest affordable size, stop.
- **Phase 1.** Feed the sequence model's user embedding (or its per-candidate score) into the existing DLRM as a feature. This captures perhaps half of the gain at a fraction of the serving cost. Run it as an A/B test.
- **Phase 2.** Run a hybrid in which the sequence model ranks and a small set of DLRM features enter as side tokens. Prune hand-built features by ablation.
- **Phase 3.** Full replacement only if Phase 2 beats Phase 1 by more than the extra serving cost is worth. Express this in a shared currency, such as engagement per 1k accelerator-hours.

**Organisational cost.** Feature engineers become sequence and data engineers. Feature-store pipelines shrink, but event-log quality becomes critical: dedup, bot filtering, and consistent action taxonomies. Freshness moves from batch counters to streaming histories, which is a bigger infrastructure change than the model itself. See [user modeling](./13_user_modeling_and_embeddings.md) and [training infrastructure](./35_recsys_training_infrastructure.md).

**Honest caveat.** Published scaling results come from a handful of very large platforms. Replications at mid-size companies show real but smaller gains, and the result is debated. Make the decision based on your own scaling curve.

</details>

**Follow-ups:**

- The sequence model wins offline but costs 6× more to serve. How do you make the economic case, or shrink the cost? (Distil it, cache aggressively, apply it only on the top-100 after a cheap pre-ranker.)
- How do you handle a user whose history is mostly from a different surface?

**Red flags:**

- Recommends a big-bang rewrite on the strength of the paper.
- Cannot estimate the serving-cost change.

#### Q14.20 — Engagement drops 3% right after a retrieval model refresh
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Every week you retrain the two-tower retrieval model and rebuild the ANN index. This Tuesday, engagement fell about 3% within an hour of the push. Offline recall of the new model was +1%. There was no code change to the serving path. You are the incident lead. Walk me through the first hour, the root cause candidates, and the systemic fixes.

**Listen for:**

- Mitigation first: roll back to the previous model and index pair before diagnosing.
- Suspects version skew between the query tower and the item index: the new user tower queries the old index, or the reverse, during or after the rollout.
- Checks ANN health separately from model quality: recall of the new index against brute force, and embedding norm distribution.
- Looks at candidate-source mix and the ranker's input distribution, because the downstream ranker was trained on the old retrieval distribution.
- Proposes atomic versioned deployment, canary by retrieval-recall probes, and rank-stage robustness.

<details markdown="1">
<summary>Model answer</summary>

**First 15 minutes: mitigate.** Roll back both artefacts together, the user-tower model and the item index, to last week's pair. If engagement recovers, the cause is in the refresh, not in traffic or seasonality. Freeze further pushes.

**Root-cause candidates, by prior probability:**

1. **Tower–index version skew.** Two-tower embeddings from separate training runs live in different, arbitrarily rotated spaces. A dot product between new-run user vectors and old-run item vectors is close to noise. This happens when:
   - the index rebuild for a shard failed and served stale data;
   - user embeddings are cached for 24 h in a feature store, so old user vectors meet the new index;
   - model servers rolled faster than index shards.

   Signature: the cosine similarity of top-retrieved items collapses, and engagement on that retrieval source drops sharply while other sources look fine. Check by tagging each request with (tower version, index version) and slicing engagement by the pair.
2. **ANN degradation.** The new embeddings have a different norm or angle distribution. For example, a temperature change made them more anisotropic. IVF centroids trained on the old distribution, or HNSW parameters tuned for it, now give much lower recall. Measure recall@100 of the ANN against exact search on 10k sampled queries. A drop from 0.95 to 0.7 explains a lot even with a better model.
3. **Downstream distribution shift.** Retrieval now returns a different mix: more tail items, or items in a new region of the catalogue. The ranker was trained on logs from the old retrieval and is poorly calibrated on this mix. Signature: retrieval-only offline metrics improve, but ranked-list metrics and the ranker's calibration on the new candidates worsen.
4. **Training-data problem.** A logging bug last week (for example, a dropped event type) produced a model that looks fine on the equally broken offline evaluation set. Check whether the evaluation data came from the same broken pipeline.
5. **Filter interaction.** New candidates fail integrity or availability filters at a higher rate, so fewer candidates survive and the list is backfilled with weak fallback items. Check the per-stage candidate-count funnel.

**Diagnosis in the first hour.** Dashboard of the per-source funnel: candidates retrieved, candidates surviving filters, share of the final slate, and engagement per source. Then version-pair slicing. Then the ANN recall probe.

**Systemic fixes:**

- **Atomic versioning.** Tower and index share a model version ID. The serving layer refuses to query an index with a mismatched version and falls back to the previous pair. Caches are keyed by version.
- **Pre-push canary.** Automated probes on held-out queries: ANN recall against brute force, overlap of top-K with the previous model (an alarm if Jaccard overlap is below roughly 0.2 without explanation), and the norm and anisotropy distribution.
- **Shadow then 1% ramp** with an auto-rollback guardrail on engagement per retrieval source, not just overall engagement.
- **Ranker robustness.** Include some exploration and other-source candidates in the ranker's training data, so it can cope with retrieval mix shifts. Or retrain the ranker on shadow-logged candidates from the new retrieval model before the push.
- Optionally use **backward-compatible embeddings**: train the new item tower with a compatibility loss against the old space, so mixed versions degrade gracefully.

See [ANN indexing](./07_ann_search_and_vector_indexing.md) and [production ML systems](./22_production_ml_systems.md).

</details>

**Follow-ups:**

- Rollback fixed it. A week later the same model pushed atomically still loses 0.8%. Now what? (Candidate 3, the ranker–retrieval co-adaptation. Run an interleaving test with ranker retraining.)
- How would you design compatible embeddings so that the index can be rebuilt lazily?

**Red flags:**

- Starts debugging before rolling back.
- Assumes embeddings from two training runs are comparable.

### Principal

#### Q14.21 — Betting on long-term value optimization
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your CEO wants the recommender to optimize "long-term user satisfaction" instead of engagement. You have two years and a team of 30. What do you build, in what order, and what would make you stop?

**Listen for:**

- Operationalizing the goal: surveys, retention, return visits; surrogate validation across historical experiments
- Infrastructure first: long-term holdouts, propensity logging, exploration
- Staged bets from surrogate value terms to off-policy RL
- Explicit kill criteria and how to communicate uncertainty

<details markdown="1">
<summary>Model answer</summary>

Year 0-0.5: **define and measure.** "Long-term satisfaction" must become a measurable outcome: blend of 28-day retention, return-visit frequency, and survey-based satisfaction (in-product micro-surveys, sampled with known propensities, debiased for response). Build the measurement backbone: (a) long-running holdouts (a small fraction of users frozen on a fixed policy for 6+ months) to detect slow effects; (b) a library of every past A/B test with short- and long-term outcomes. Train surrogate models predicting long-term outcomes from short-term signals; validate by how well the surrogate predicts long-term treatment effects *across experiments* (the right unit of validation), not across users.

Year 0.5-1: **cheap wins via the value model.** Add heads predicting surrogate outcomes (survey "worth your time", return tomorrow) and reweight the value model; use the experiment library to pick weights that correlate with long-term effects. Fix known myopic incentives (clickbait demotion, regret signals like quick-back). Ship exploration and propensity logging across all candidate sources, because every later step requires them.

Year 1-2: **policy learning.** Off-policy RL as a candidate source (REINFORCE with top-K correction and learned behavior policy), reward = discounted multi-day engagement or surrogate. Evaluate with long-term holdouts. In parallel, research on user-state simulators for offline policy iteration, with skepticism about sim-to-real gaps.

Team shape: measurement/causal inference (6), value model and ranker (10), RL/candidate generation (8), infra for logging/streaming (6).

Kill or pivot criteria: if surrogates do not predict long-term effects across experiments (rank correlation below an agreed bar), stop optimizing them and invest in direct long-term experiments instead; if RL candidate sources fail to beat supervised baselines in two consecutive long holdouts, park them. Communicate that long-term wins are smaller per launch, slower to read, and must be judged against holdouts; set expectations that day-1 metrics may dip.

The thing nobody tells you: the hardest part is political, not technical — every short-term metric owner will feel the pain first. Get leadership to adopt the long-term metric in the launch criteria before the first model ships.

</details>

**Follow-ups:**

- How do you protect long-term holdouts from contamination by shared infrastructure changes? (Hold out at the policy level, accept infra changes; document.)
- Survey responses are biased toward engaged users. (Response-propensity modeling; incentives; stratified sampling.)

**Red flags:**

- Jumping directly to "deploy deep RL"
- No validation of surrogates against experiments

#### Q14.22 — Integrity as a constraint, not a weight
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** An internal audit finds that over two years, a series of individually small ranking launches increased the share of borderline content in feeds by 40%, each passing its launch review. As the principal for recommendations, what structural changes do you make?

**Listen for:**

- Diagnose the process failure: metrics that reward engagement, no cumulative guardrails
- Constraints with budgets enforced in serving and in launch criteria
- Measurement independence: integrity metrics owned outside the ranking team
- Classifier quality, coverage of all sources, appeals and false positives

<details markdown="1">
<summary>Model answer</summary>

Root cause is structural: borderline content engages more on average, so any engagement-optimizing launch has a small positive gradient toward it; per-launch guardrails with noise-level thresholds (e.g. "no statistically significant increase") let a ratchet of small increases through. This is a cumulative-drift failure, analogous to popularity creep.

Changes:

1. **Encode integrity as a serving-time constraint:** a prevalence budget (e.g. borderline impressions at most $x\%$ per user-day and globally) enforced in re-ranking via dual variables. Launches can no longer buy engagement with borderline exposure because the constraint binds regardless of model.
2. **Cumulative guardrails in launch review:** track the metric against a fixed long-term baseline (long holdout), not only per-launch deltas; require explicit sign-off when the cumulative budget is consumed.
3. **Measurement independence:** prevalence measured by human-labeled samples of served impressions (stratified, with known sampling propensities), owned by the integrity org, not by the ranking team's classifier scores (which the ranker can implicitly learn to evade).
4. **Coverage:** apply integrity filters to every candidate source including exploration and fresh pools; audit by source.
5. **Objective hygiene:** add value-model terms for negative signals (hides, reports, regret surveys) so the optimizer's gradient no longer points toward borderline content.
6. **Classifier lifecycle:** precision/recall monitoring per language and format, appeals for false positives (creator trust), retraining cadence tied to adversarial drift.

Communicate the expected engagement cost transparently and get leadership to set the budget — this is a values decision. Then publish the metric internally so the drift is visible every quarter.

</details>

**Follow-ups:**

- How do you handle languages where the classifier is weak? (Lower-confidence demotions, human review sampling, conservative budgets.)
- How do you prevent the ranker from learning proxies for borderline content? (Constraint at serving makes proxies irrelevant; audit feature attributions.)

**Red flags:**

- "Add a negative weight to the borderline score" as the whole answer
- Integrity measured by the same team's model scores

#### Q14.23 — Platformizing recommendation across the company
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** The company has seven recommendation stacks built by different teams over eight years. You are asked to produce a three-year plan for a shared recommendation platform. What do you unify, what do you leave alone, and how do you avoid building a platform nobody adopts?

**Listen for:**

- Layering: data/logging contracts, feature and embedding infra, retrieval serving, training pipelines versus surface-specific modeling
- Adoption strategy: start with a lighthouse customer, measurable wins, migration cost reduction
- Build vs buy for ANN, feature stores, orchestration
- Explicit non-goals and governance

<details markdown="1">
<summary>Model answer</summary>

Principle: unify what is **expensive and undifferentiated**, leave **modeling choices** to surfaces. Ranked by leverage:

1. **Logging and data contract (year 1):** one impression/event schema with request IDs, served features, positions, propensities, model versions. This unlocks counterfactual learning, cross-surface training data, and consistent metrics. Highest leverage, least glamorous.
2. **Feature and embedding infrastructure:** shared online/offline feature store with point-in-time correctness; shared user and item embeddings published as versioned products (see [User modeling and embeddings](./13_user_modeling_and_embeddings.md)) consumed by every surface.
3. **Retrieval serving:** one ANN service (often buy or adopt open source for the index library, build the serving layer), one candidate-source framework with quotas and source attribution.
4. **Training and evaluation pipelines:** standard trainers for two-tower and multi-task rankers, standard offline eval with counterfactual estimators, experiment library integration.
5. **Leave alone:** value-model weights, surface-specific features, re-ranking policies, UX-coupled logic.

Adoption: pick a lighthouse surface with pain (a small team spending most time on infra), deliver a measurable win (e.g. halved iteration time, metric gain from shared embeddings), and publish migration cost honestly. Build migration tooling (shadow mode, metric parity checks) and give teams a reason to move — shared embeddings that only exist on the platform, or the exploration/OPE stack. Never mandate migration before parity is proven; never freeze legacy stacks without a path.

Build vs buy: buy or adopt for commodity (vector index libraries, stream processing, orchestration); build where your scale or semantics are unique (event schema, feature consistency, embedding versioning). Governance: platform team owns SLOs and APIs; surface teams own models; a design council resolves conflicts; metrics for the platform itself: adoption, iteration time, incidents, cost per QPS.

Failure modes I would plan for: the platform becoming the bottleneck for all launches (mitigate with extension points), lowest-common-denominator abstractions that make the best team slower, and a second-system rewrite that never ships (mitigate by delivering year-1 value incrementally).

</details>

**Follow-ups:**

- Two flagship teams refuse to migrate. (Find what they need; let them contribute modules; accept partial adoption.)
- How do you measure platform ROI? (Iteration velocity, incident rate, infra cost, and attributed metric gains.)

**Red flags:**

- "One giant model for everything" as the plan
- No adoption or governance strategy

#### Q14.24 — Where LLMs belong in the recommendation stack: a three-year portfolio
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your CEO wants "LLM-powered recommendations" across the product, with a fixed budget of about 2,000 accelerators for three years. Your mature stack serves 1B requests per day. Where would you put LLMs in the stack, where would you deliberately not put them, and how would you sequence and measure the investment?

**Listen for:**

- Rejects "LLM ranks every request" on cost and latency grounds, with numbers.
- Distinguishes offline or nearline LLM use (item understanding, labels, Semantic IDs, synthetic data) from online use (conversational or intent surfaces, slate explanation).
- Ranks bets by expected value per unit of compute and by how reversible each bet is.
- Identifies the platform pieces that outlive any single model: item understanding service, evaluation harness, LLM-as-judge with human calibration.
- Talks about the org: who owns it, how wins are attributed, and when to kill a bet.

<details markdown="1">
<summary>Model answer</summary>

**Cost reality first.** 1B requests per day is about 12k QPS on average and about 30k at peak. Online LLM scoring of 100 candidates at about 500 tokens each is 50k tokens per request, or 1.5×10^9 tokens per second at peak. That is orders of magnitude beyond 2,000 accelerators. So LLMs run **on items and on aggregated user state, offline or nearline, and online only on a small slice of traffic.**

**Portfolio, in order of conviction:**

1. **Item understanding (year 1, about 30% of budget).** Run a multimodal LLM once per item, plus on edits, to produce structured attributes, topic taxonomies, quality and integrity signals, and content embeddings. With 50M new items per day at about 2k tokens each, that is 10^11 tokens per day, or about 1.2M tokens per second. A distilled 7–8B model can serve that on a few hundred accelerators. This benefits cold start, retrieval, ranking features and integrity all at once. It is low risk, easy to measure through feature ablations, and reversible.
2. **Semantic IDs and content-grounded retrieval (year 1–2).** Build on the item embeddings from bet 1. See [generative retrieval](./09_generative_retrieval.md). The main wins are cold start and tail coverage.
3. **Labels and judges (year 1, about 10%).** Use LLM-as-judge for relevance, satisfaction and "regret" labels on sampled slates, calibrated against human raters every quarter. This gives a training signal beyond clicks and makes offline evaluation faster. The risk is the judge's own biases. Keep a human gold set and measure agreement with it.
4. **User-intent summaries (year 2, about 20%).** A nearline LLM condenses long histories into natural-language or latent interest profiles, refreshed daily or per session, and these become ranker features. Spend compute on active users only. Value is less certain, so measure with holdouts.
5. **Conversational and intent surfaces (year 2–3, about 20%).** These are explicit-intent entry points ("find me something like X but calmer") where a lower QPS justifies online LLM cost. Treat them as a product bet with its own success metrics, not a home-feed replacement.
6. **Distillation into the core ranker (continuous, about 20%).** Distil LLM signals into the production DLRM or sequence model. This is how LLM value reaches the main 1B-request path at an affordable cost.

**Where I would not put them:** per-request scoring of the main feed; replacing the ranker end-to-end (the evidence is weak and serving cost is 100× higher); and generating explanations for every impression (no measured value, real hallucination risk).

**Measurement and governance:**

- Each bet gets a pre-registered metric and a kill date.
- Item understanding is judged by feature-ablation A/B tests.
- Labels and judges are judged by agreement with humans and by downstream lift.
- Conversational surfaces are judged by retention of the users who adopt them, with a long-term holdout.
- Keep a 1% "no-LLM-signal" holdout for a year to measure total contribution and to guard against LLM features quietly homogenising content.

**Org shape:** a small central LLM platform team owns item understanding, the judge harness and distillation tooling. Product recsys teams consume these as features. This avoids ten teams each fine-tuning their own 7B model. See [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).

**Multi-year view.** Inference costs fall by roughly 3–10× per year from hardware, distillation and quantisation. Design interfaces (an item-understanding API, user-profile features) so that, as costs fall, more of the work can move online without re-plumbing.

</details>

**Follow-ups:**

- After 9 months, item understanding shows +0.4% engagement but the conversational surface shows nothing. Do you kill the conversational surface?
- The board compares you with a competitor's "AI-native feed". How do you communicate a slower but compounding strategy?

**Red flags:**

- Proposes online LLM ranking for every request without cost numbers.
- No kill criteria and no holdout, so LLM value cannot be falsified.

#### Q14.25 — Regulation-ready recommenders: non-profiled feeds, user controls and audits
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You run recommendations for a very large platform operating in the EU and other regulated markets. Regulation (for example the EU Digital Services Act) requires you to offer at least one feed option not based on profiling, to explain the main ranking parameters, to give users meaningful controls, and to support systemic-risk audits. Other jurisdictions are drafting similar rules. Design the multi-year technical and organisational response, and tell me what it costs the business.

**Listen for:**

- Treats compliance as an architecture problem, not a policy patch: the ranking pipeline is parameterised by a "personalisation mode" from end to end.
- Defines what "not based on profiling" means technically: no personal history, inferred interests or cross-site signals, while contextual and aggregate signals are allowed.
- User controls that actually change the model's inputs or objective, not cosmetic toggles, and measurement of whether they work.
- Audit readiness: reproducible ranking, logged parameter snapshots, risk metrics computed by default.
- Quantifies business impact and turns compliance infrastructure into product and quality advantages.

<details markdown="1">
<summary>Model answer</summary>

**1. A personalisation mode as a first-class request attribute.** Each request carries a mode (`personalised`, `non_profiled`, and possibly `limited`, for example for minors). The mode controls:

- which features may be read, enforced by an allow-list in the feature service rather than by convention inside each model;
- which retrieval sources run (no user-tower ANN in `non_profiled`);
- which model variant scores the candidates.

If enforcement lives in the feature store and is logged, an auditor can verify it. Otherwise one team's "harmless" feature quietly leaks profiling.

**2. A non-profiled feed that is actually good.** Allowed inputs, subject to legal review: coarse location or language, time, device, the current session's explicit query, and item-level aggregates (popularity, quality, freshness, follows the user explicitly chose, depending on the interpretation). Build it as a real product: a quality-weighted trending ranker with locality, diversity and freshness, plus the contextual-bandit exploration that needs no user state. Expect engagement 10–40% below the personalised feed for users who opt in. Opt-in rates have typically been low single-digit percentages, so the platform-level cost is small. A bad non-profiled feed, however, is a regulatory and reputational risk of its own ("malicious compliance").

**3. Controls with causal teeth.** "Show less of this topic", "reset my recommendations", "hide this creator", and interest-category toggles must map onto concrete mechanisms:

- hard filters at re-ranking;
- down-weighting of history events in the sequence model's input;
- a real state reset that cuts the user's history off from the user tower, not just a UI reset.

Measure efficacy: after "show less of X", exposure to X should fall by at least an agreed amount within N requests. Run this continuously as an automated test. Mozilla-style audits have shown that controls on some platforms barely change exposure. Do not be that platform.

**4. Transparency and audit infrastructure:**

- **Versioned ranking snapshots.** Model versions, objective weights and policy rules, stored so that any past ranking can be replayed for an auditor.
- **"Main parameters" documentation** generated from the real value model, for example the weights on watch time, likes and integrity penalties. Keeping it auto-generated stops it drifting from reality.
- **Systemic-risk metrics computed by default:** exposure to borderline content by cohort (minors especially), concentration and diversity indices, amplification ratios of flagged categories compared with baseline. Sliced by the mode the user chose.
- **Researcher data access** through privacy-preserving aggregate APIs with differential-privacy noise, rather than raw logs.

**5. Organisation.** A recommender governance group made up of ML, legal, trust and safety, and policy owns the mode schema, the feature allow-lists and the risk-metric definitions. The design-review checklist for every new feature or objective asks: which modes may use it, what risk metrics could it move, and is it in the documented parameter set? Product teams keep shipping velocity because the guardrails are automated.

**6. Cost and upside.**

- Direct costs: engineering for the mode-aware pipeline (one-time, a few quarters), a second model family to maintain, and audit storage.
- Engagement cost: small, given low opt-in.
- Upside: user controls and the risk metrics become quality levers (fewer regretted sessions, better long-term retention). The same infrastructure also serves teen protections and advertiser brand-safety asks. Build it once, globally, rather than forking per jurisdiction. Forking multiplies cost with every new law.

Related reading: [responsible AI](./33_responsible_ai_fairness_and_llm_security.md) and [causal inference](./30_causal_inference_beyond_ab_tests.md) for amplification measurement.

</details>

**Follow-ups:**

- Legal says "follows" count as profiling in one market but not in another. How does the architecture absorb this without forking?
- An auditor asks you to prove the feed does not amplify a category of harmful content. What counterfactual baseline do you use?

**Red flags:**

- Builds a deliberately poor chronological feed to discourage opt-in.
- Treats controls as UI-only, with no measured effect on exposure.
- Plans separate stacks per jurisdiction.

## Case study / design exercise

**Prompt.** Design the recommendation system for the home feed of a short-video platform with 300M daily active users, 2B videos (50M uploaded per day), and 4M active creators. The product goal for the next year is "grow daily active users while keeping new-creator retention above its current level and borderline-content prevalence below 0.1% of impressions".

**Constraints and numbers.**

- Peak 1.5M feed requests per second; each request returns 10 items; p99 latency budget 150 ms server-side.
- Users swipe through on average 60 videos per session; signals: watch fraction, rewatch, like, share, follow, skip within 1 s, "not interested", report.
- 20% of daily views go to videos less than 48 hours old.
- Integrity classifiers exist for text and image; video-level classifier recall is about 80%.

**Expected phases (30-45 min).**

1. Clarify objectives and translate them into a value model plus constraints (5 min).
2. Candidate generation portfolio with quotas, fresh-content handling (8 min).
3. Ranking: multi-task heads, sequence features, real-time signals, calibration (8 min).
4. Re-ranking: diversity, creator constraint, integrity budget, exploration slot (7 min).
5. Feedback loops, logging, and evaluation: offline, counterfactual, A/B with long-term holdouts, creator-side experiments (7 min).
6. Scaling and failure modes (5 min).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Objectives | Value model with multiple heads and integrity guardrail | Constraints with dual-variable control; explicit plan to validate DAU surrogates; negotiates trade-offs with product |
| Retrieval | Multiple sources incl. two-tower and fresh pool, logQ-aware | Source quotas tuned by marginal value; ranker-as-oracle recall; RL candidate source as a staged bet |
| Ranking and re-ranking | Multi-task ranker, DPP/MMR diversity, calibration | Sliding-window DPP plus creator constraint plus exploration slot with propensities, all composed coherently |
| Feedback loops | Mentions popularity bias and exploration | Quantifies loop risks, designs long-term holdouts, creator-side randomization |
| Operations | Latency budget per stage, fallback paths | Cost model, cumulative-drift guardrails, governance of value-model changes |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Objectives.** DAU is slow and noisy; use surrogates: next-day return probability per user and session satisfaction (sampled surveys). Value model: $V = w_1 \hat p_{\text{watch}>50\%} + w_2 \widehat{\text{watch time}}^{\,\gamma} + w_3 \hat p_{\text{like}} + w_4 \hat p_{\text{share}} + w_5 \hat p_{\text{follow}} - w_6 \hat p_{\text{skip}} - w_7 \hat p_{\text{not interested}}$, plus a return-tomorrow head used as a multiplier tuned against long-term holdouts. Constraints: new-creator exposure share at least $\tau$ (dual variable $\mu_c$ controlled hourly); borderline prevalence at most 0.1% (dual $\mu_b$ plus a hard cap per session). Because classifier recall is 80%, set the internal threshold to target about 0.08% measured prevalence and verify via human-labeled impression samples.

**Retrieval (about 5k candidates).** Sources: two-tower ANN on a request-time user tower over the last 200 events (2k); item-to-item from the last 10 engaged videos (1k); followed creators' recent uploads (500); fresh pool: videos under 48 h scored by a content-based two-tower variant with exploration bonus (800); trending by locale (300); off-policy REINFORCE source (400, staged). Integrity filter applied to all sources before merge. Index refresh: fresh videos inserted into the ANN within minutes (a small real-time index merged with the main index).

**Pre-rank and rank.** Pre-rank: a small two-tower-like model scores 5k down to 500 in under 15 ms. Ranker: multi-task model (MMoE or PLE) with target attention over the last 1k events, real-time counters, creator features; per-head calibration. Cost: 500 candidates times about 50 MFLOPs is 25 GFLOPs per request, on GPU inference with batching.

**Re-rank.** Sliding-window DPP (window 5) on topic/creator embeddings; at most 1 video per creator per 5; dual boosts for new creators; integrity demotion and cap; one exploration slot in positions 4-10 filled by Thompson sampling from the fresh pool, with propensity logged.

**Logging and evaluation.** Log served features, positions, propensities. Offline: per-head AUC and calibration, recall of sources against ranker-as-oracle. OPE with DR on the exploration slice for re-rank changes. Online: user-randomized A/B for consumer metrics; creator-randomized boost eligibility for creator retention; a 1% long-term holdout refreshed annually; cumulative guardrails on concentration and prevalence.

**Failure modes.** Stream lag (staleness-aware features, fallback), ANN index build failure (serve previous version), runaway velocity features, classifier outages (fail closed for fresh content: no unclassified video gets more than an exploration budget).

</details>

## Rapid-fire round

1. Why is implicit ALS cost linear in nonzeros?
2. What does "example age" do in the YouTube DNN paper?
3. Sign of the logQ correction?
4. MMR penalizes what, exactly?
5. What does $\det(S_Y)$ measure geometrically?
6. Why smooth $q$ in Steck's calibration KL?
7. LinUCB bonus term?
8. Top-K correction multiplier and its limits?
9. SNIPS vs IPS in one line?
10. What diagnostic tells you OPE is unreliable?
11. Two distinct causes of filter bubbles?
12. What is partitioned normalization in STAR?
13. Why do creator experiments need creator-side randomization?
14. Why must integrity filters run on exploration pools?
15. Pixie's key trick for multi-pin queries?

<details markdown="1">
<summary>Answers</summary>

1. $Y^\top C^u Y = Y^\top Y + Y^\top(C^u - I)Y$, and $C^u - I$ is nonzero only on observed items; $Y^\top Y$ is shared.
2. Lets the model learn freshness preference from training-time age; set to zero (or slightly negative) at serving so predictions reflect "now".
3. Subtract: $s(u,j) - \log Q(j)$.
4. Maximum similarity of the candidate to any already-selected item, traded against relevance by $\lambda$.
5. Squared volume of the parallelepiped spanned by the selected items' feature vectors.
6. To keep KL finite when the list has zero mass on a genre in the user's profile.
7. $\alpha\sqrt{x^\top A_a^{-1}x}$, the scaled predictive standard deviation.
8. $K(1-\pi)^{K-1}$: about $K$ when $\pi \to 0$, about 0 when $\pi \to 1$.
9. SNIPS normalizes by the sum of importance weights: small bias, much lower variance.
10. Low effective sample size, or mean importance weight far from 1.
11. Static amplification of majority interests by top-K selection; dynamic homogenization through the feedback loop.
12. Domain-specific normalization statistics and affine parameters while sharing the rest of the network.
13. Creators are shared between user-randomized arms, so effects are diluted and spill over.
14. Exploration and fresh pools are exactly where newly uploaded violating content first gets exposure.
15. Random walks with restart from each query pin, boosting nodes visited from multiple pins and early stopping.

</details>

## Preparation notes for candidates

- **Derive, do not recite.** Practice deriving implicit ALS, logQ, LinUCB, top-K correction, and IPS/DR on paper until each takes under five minutes. Interviewers probe one level below the formula.
- **Always close the loop.** For every design, state what gets logged, what propensities exist, and how the next model will be trained and evaluated. Candidates who stop at "serve the slate" cap at Senior.
- **Separate objective from mechanism.** Practice articulating the value model and constraints before touching architecture.
- **Know your numbers.** Candidate counts per stage, latency budgets, FLOPs per candidate, exploration fractions, holdout sizes.
- **Build something small:** an implicit ALS plus two-tower plus MMR re-ranker on a public dataset (MovieLens, a public e-commerce session dataset), then simulate a feedback loop by retraining on your own recommendations and watching concentration rise. You will never forget the lesson.
- **Common traps:** treating diversity as a day-1 metric, trusting OPE without ESS, and confusing calibration (Steck) with probability calibration of a classifier.

## Further reading

- Hu, Koren, Volinsky, 2008, *Collaborative Filtering for Implicit Feedback Datasets* — the implicit ALS derivation and confidence weighting.
- Rendle et al., 2009, *BPR: Bayesian Personalized Ranking from Implicit Feedback* — pairwise ranking from implicit data.
- Covington, Adams, Sargin, 2016, *Deep Neural Networks for YouTube Recommendations* — the canonical two-stage deep recommender and its practical lessons.
- Yi et al., 2019, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* — logQ correction and streaming frequency estimation.
- Eksombatchai et al., 2018, *Pixie: A System for Recommending 3+ Billion Items to 200+ Million Users in Real-Time* — graph random-walk retrieval at scale.
- Carbonell and Goldstein, 1998, *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries* — MMR.
- Chen, Zhang, Zhou, 2018, *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity* — practical DPP inference.
- Wilhelm et al., 2018, *Practical Diversified Recommendations on YouTube with Determinantal Point Processes* — DPP in production.
- Steck, 2018, *Calibrated Recommendations* — the KL calibration objective and the static amplification argument.
- Li, Chu, Langford, Schapire, 2010, *A Contextual-Bandit Approach to Personalized News Article Recommendation* — LinUCB and replay evaluation.
- Chen et al., 2019, *Top-K Off-Policy Correction for a REINFORCE Recommender System* — off-policy RL in production recsys.
- Ie et al., 2019, *SlateQ: A Tractable Decomposition for Reinforcement Learning with Recommendation Sets* — slate RL.
- Sheng et al., 2021, *One Model to Serve All: Star Topology Adaptive Recommender for Multi-Domain CTR Prediction* — multi-scenario modeling.
- Kang and McAuley, 2018, *Self-Attentive Sequential Recommendation* — SASRec.
- Swaminathan et al., 2017, *Off-policy Evaluation for Slate Recommendation* — pseudo-inverse estimator.
- Dudík, Langford, Li, 2011, *Doubly Robust Policy Evaluation and Learning* — DR estimators.

[Contents](../README.md) | [Previous: User modeling](./13_user_modeling_and_embeddings.md) | [Next: Computational advertising](./15_computational_advertising.md)
