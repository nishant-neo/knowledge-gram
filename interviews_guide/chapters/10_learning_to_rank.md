---
title: "10 - Learning to Rank"
tags: [interviews, ranking, learning-to-rank, lambdamart, unbiased-ltr, position-bias, metrics]
---

# 10. Learning to rank

[Contents](../README.md) | [Previous: Generative retrieval](./09_generative_retrieval.md) | [Next: CTR prediction](./11_ctr_prediction.md)

> *A ranking loss is an argument about which mistakes are cheap; choose the one whose argument your users would accept.*

## Why this matters at Staff and Principal level

Learning to rank is where retrieval meets the business. Every search results page, feed and ad slot is a ranked list, and the order is what users see. LTR is also one of the few areas of applied ML with a mature theory: we know what metrics mean, how ranking losses relate to them, how clicks are biased, and how to correct for it. That makes it an excellent interview topic, because the gap between "I trained LambdaMART" and "I understand why the lambdas look like that and when they mislead" is wide and easy to probe.

Senior candidates know the names: pointwise, pairwise, listwise, NDCG, LambdaMART, IPS. They plateau at the derivations and at the data. They cannot derive the RankNet gradient, explain why multiplying by $|\Delta\text{NDCG}|$ works, say what assumptions IPS needs, or explain why a deterministic logging policy makes position bias unidentifiable. Staff candidates own those mechanics and connect them to production: label sources, feature leakage, calibration for downstream consumers, multi-objective value models, and the offline-online gap. Principal candidates decide what the ranking system optimises for at all: how labels are sourced and paid for, how multiple objectives are traded off and governed, when to consolidate rankers across surfaces, and how to keep the feedback loop between ranker and training data from narrowing the product.

The thing nobody tells you is that the loss function is rarely the bottleneck. In a mature system, switching from pairwise to listwise moves NDCG by a fraction of a point. Fixing position-bias correction, label definitions, or a leaking feature moves it by several points, and fixing the objective (what you are actually ranking for) moves the business. Interview for that judgement.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Metrics | Defines NDCG and MRR | Derives properties (gain, discount, ties, empty queries), chooses metric for the product, knows metric-loss relationships | Designs the metric hierarchy from business goal to offline proxy and defends it to leadership |
| Losses | Names pointwise, pairwise, listwise | Derives RankNet and LambdaRank gradients, LambdaMART Newton step, softmax CE bound | Knows when the loss matters and when labels, features or objectives dominate |
| Bias and labels | Knows clicks are biased | Implements IPS with estimated propensities, handles trust bias, understands identifiability | Owns the label strategy: exploration budget, judgements vs behaviour vs LLM judges, cost |
| Objectives | Optimises one metric | Builds calibrated multi-objective value models and tunes weights online | Governs objective trade-offs across stakeholders; long-term effects |
| System scope | Ranker in isolation | Ranker plus re-ranking, diversity and calibration contracts | Ranking platform across surfaces, multi-year evolution |

## Primer: what you must own

This primer covers learning to rank (LTR): how we train models whose job is to put a list of candidates in the best order, and how we deal with the messy data and competing goals that real rankers face. It starts with the problem and the metrics we use to judge an ordering, then walks through the classic losses (RankNet, LambdaRank, LambdaMART and listwise losses), then turns to the hard production topics: click bias, features, labels, calibration, multiple objectives, slate re-ranking and diversity. Each section opens with the idea in one sentence, builds intuition with a small example, and only then introduces the formulas. Every symbol is defined where it first appears.

### 1. The problem setup

**The idea in one sentence.** We want a scoring function whose scores, once sorted, produce the best possible ordering, but the metrics that judge an ordering do not have useful gradients, so every LTR loss is a workaround for that.

**Building intuition.** Imagine a user types "running shoes". The retrieval stage returns 200 candidate products. The ranker has to decide which 10 go on the first page and in what order. It does this by giving each product a number (a score) and sorting by it. Nobody cares about the scores themselves; they only care about the order they produce.

Here is the catch. Suppose three products get scores $(2.0, 1.5, 1.0)$. If we nudge the second score from $1.5$ to $1.6$, the order does not change, so the metric does not change. It only changes at the exact moment the second score crosses $2.0$ or $1.0$, and then it jumps. A function that is flat almost everywhere and then jumps is called **piecewise constant**. Its gradient is zero almost everywhere, so gradient descent gets no signal about which way to move.

**The formal setup.** For a query (or user context) $q$ with a candidate set $\{d_1, \dots, d_n\}$, we build features

$$
x_i = \phi(q, d_i)
$$

Here $\phi$ is the feature function that describes the query-document pair (text match, popularity, price and so on), and $x_i$ is the resulting feature vector for candidate $i$. Each candidate also has a label $y_i$: a graded relevance judgement, a click, or a purchase.

We learn a scoring function

$$
s_i = f(x_i)
$$

or, for **listwise-context models** that look at the whole candidate list at once, $s_i = f(x_i; x_{1..n})$. Here $s_i$ is the score of candidate $i$, and $x_{1..n}$ means the features of all $n$ candidates. The goal is that sorting by $s$ maximises a ranking metric.

The diagram below shows where the ranker sits and why the training signal is hard to get.

```mermaid
flowchart LR
    A[Query and candidates] --> B[Features per item]
    B --> C[Scoring function f]
    C --> D[Scores]
    D --> E[Sort]
    E --> F[Ranking metric]
    F -.->|zero gradient almost everywhere| C
    G[LTR loss: smooth surrogate] -->|usable gradient| C
```

**Why it matters in practice.** The difficulty is that metrics depend on the *sort*, which is piecewise constant in $s$, so gradients are zero almost everywhere. Every LTR loss in this chapter (pointwise, pairwise, listwise, lambda-based, smoothed ranks) is a different way around that one problem. When you compare losses in an interview, frame them as different answers to "how do we get a useful gradient out of a sort?"

### 2. Measuring a ranking: DCG and NDCG

**The idea in one sentence.** NDCG gives each result a gain that grows quickly with its relevance grade, shrinks that gain the lower the result sits in the list, and divides by the best possible total so every query scores between 0 and 1.

**Building intuition.** Think of a user reading a results page from the top. A great result at position 1 is worth a lot. The same great result at position 8 is worth less, because many users never scroll that far. And a "perfect" result is worth much more than a "somewhat relevant" one. DCG (discounted cumulative gain) turns those three intuitions into a number.

**The formulas.** With $y_{(i)}$ the label of the item at rank $i$:

$$
\text{DCG@}k = \sum_{i=1}^{k} \frac{2^{y_{(i)}} - 1}{\log_2(i+1)}, \qquad \text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}
$$

Here $k$ is the cutoff (we only look at the top $k$ results), $2^{y_{(i)}} - 1$ is the **gain** of the item at rank $i$, $\log_2(i+1)$ is the **position discount**, and IDCG@$k$ (ideal DCG) is the DCG of the ideal ordering, that is, the labels sorted from best to worst.

With grades 0 to 3, the gains are $0, 1, 3, 7$. The discounts for ranks 1 to 4 are $\log_2 2 = 1$, $\log_2 3 \approx 1.585$, $\log_2 4 = 2$ and $\log_2 5 \approx 2.322$.

**Worked example.** Labels in ranked order $[3, 2, 0, 1]$:

$$
\text{DCG} = \frac{7}{1} + \frac{3}{\log_2 3} + 0 + \frac{1}{\log_2 5} \approx 7 + 1.893 + 0.431 = 9.324
$$

The ideal order is $[3, 2, 1, 0]$, which gives $7 + 1.893 + 0.5 = 9.393$. So NDCG $\approx 9.324 / 9.393 \approx 0.993$.

Notice how little the misplacement of the grade-1 item costs: less than one point of NDCG. NDCG is dominated by the top positions and by high grades. If instead the grade-3 item had been at rank 2 and the grade-2 item at rank 1, DCG would be $3 + 7/1.585 + \ldots$, a much bigger loss. That asymmetry is exactly what LambdaRank (Section 6) exploits.

**Properties worth stating.**

- **Graded gains** with exponential emphasis on highly relevant items: a grade-3 item is worth 7 times a grade-1 item, not 3 times.
- **Logarithmic position discount**: the penalty for moving down falls off slowly, so rank 10 still counts for something.
- **Normalised to $[0,1]$ per query**, so queries with many relevant items do not dominate the average.

**A common confusion: empty queries and gain conventions.** Queries with no relevant items have IDCG of zero, so NDCG is $0/0$. Conventions differ: score them 0, score them 1, or exclude them. **The choice can move reported averages by points.** Always state which you use. Some libraries also use a linear gain $y$ instead of $2^y - 1$; results are not comparable across conventions. When two teams report different NDCG for "the same" model, check these two conventions first.

### 3. Other metrics, and choosing the right one

**The idea in one sentence.** Different metrics encode different user behaviours, so choosing a metric is choosing what you believe users want.

**Building intuition.** A user searching for "facebook login" wants one result and leaves. A user researching "best hiking boots" reads many results. A retrieval stage only needs to get good items into the candidate pool, in any order. One metric cannot describe all three situations well.

**MRR (mean reciprocal rank).** The reciprocal rank of a query is

$$
\text{RR} = \frac{1}{\text{rank of first relevant item}}
$$

and MRR is its mean over queries. For three queries whose first relevant result is at rank 1, rank 3, and nowhere, RR is $1$, $1/3$ and $0$, so MRR $= (1 + 0.333 + 0)/3 \approx 0.444$. MRR is appropriate when one result satisfies the need: navigational queries, question answering, known-item search. It is insensitive to everything after the first relevant result.

**MAP (mean average precision).** For binary labels, with $R$ relevant items for the query:

$$
\text{AP} = \frac{1}{R}\sum_{k=1}^{n} P@k \cdot \mathbb{1}[\text{item at } k \text{ relevant}]
$$

Here $n$ is the list length, $P@k$ is precision at $k$ (the fraction of the top $k$ that is relevant), and $\mathbb{1}[\cdot]$ is 1 when the condition holds and 0 otherwise. In words: at each position holding a relevant item, record the precision so far, then average those numbers over the $R$ relevant items. MAP is the mean of AP over queries.

Example: relevance by rank $[1, 0, 1, 0, 0, 1]$, $R = 3$. The relevant items sit at ranks 1, 3 and 6, where precision is $1/1$, $2/3$ and $3/6$. So AP $= (1 + 2/3 + 3/6)/3 \approx 0.722$.

MAP rewards recall throughout the list and is top-heavy implicitly (early relevant items raise the precision of every later one). If $R$ counts relevant items that were not retrieved, AP penalises missing them, which makes it partly a recall metric.

**Others worth knowing.**

- **ERR (expected reciprocal rank)**: a cascade-model metric where the user scans down and stops at the first satisfying result, so a highly relevant item near the top reduces the value of everything below it.
- **Recall@k**: the fraction of relevant items found in the top $k$; the standard metric for retrieval stages.
- **$\alpha$-NDCG**: a variant of NDCG for diversity that discounts repeated coverage of the same intent (Section 19).
- **Online behaviour**: click-through rate at position, successful-session rate, time to success, abandonment.

The table below summarises when each offline metric fits.

| Metric | What it rewards | Good fit |
| --- | --- | --- |
| NDCG@10 | Graded relevance, top-heavy | Web search with graded judgements |
| MRR | Position of the first good result | Known-item, navigational, QA |
| MAP | Relevant items throughout the list | Binary labels, recall matters |
| ERR | First satisfying result, cascade user | Graded labels with stopping behaviour |
| Recall@k | Coverage, ignores order | Candidate generation |
| alpha-NDCG | Covering several intents | Ambiguous queries, diversity |

**Metric choice is a product decision.** NDCG@10 for graded web relevance; MRR for known-item search; Recall@k for candidate generation; revenue- or conversion-weighted NDCG for e-commerce, where the gain encodes value rather than topical relevance. The decision tree below captures the reasoning.

```mermaid
flowchart TD
    A[What stage and need] --> B[Candidate generation]
    B -->|yes| C[Recall at k]
    B -->|no| D[One answer satisfies]
    D -->|yes| E[MRR]
    D -->|no| F[Gain is business value]
    F -->|yes| G[Revenue or conversion weighted NDCG]
    F -->|no| H[NDCG at 10 on graded labels]
```

**Why it matters in practice.** An unexamined default metric is a common Staff-level red flag. In an interview, say why your metric matches user behaviour and the business goal, and say how you handle empty queries and gain conventions.

### 4. Three families of losses: pointwise, pairwise, listwise

**The idea in one sentence.** You can learn to rank by scoring items one at a time, by comparing pairs, or by judging the whole list, and each step up brings the loss closer to the metric at the cost of more complexity.

**Building intuition.** Take one query with three products labelled 3, 1 and 0.

- A **pointwise** model treats each product as its own regression or classification problem: "predict 3 for the first, 1 for the second, 0 for the third". It does not know the three belong to the same query.
- A **pairwise** model only learns statements like "the first should beat the second" and "the second should beat the third". If every score for this query shifted up by 10, it would not care.
- A **listwise** model looks at all three at once and asks "how good is the whole ordering?", for example by comparing a probability distribution over the list to one built from the labels.

Here is why the pointwise view can waste effort. Suppose query A's products have grades $(3, 2)$ and query B's have $(1, 0)$. A pointwise model has to get the absolute levels right across queries, even though no user ever sees products from A and B in the same list. A pairwise model only needs item 1 above item 2 within each query.

**Comparing the families.**

| Family | What it learns from | Strengths | Weaknesses |
| --- | --- | --- | --- |
| Pointwise | Each item alone: MSE on grades, BCE on clicks | Simple, calibrated, scales trivially | Ignores relative structure; spends capacity on absolute levels across queries |
| Pairwise | Preferences $y_i > y_j$ within a query | Invariant to per-query shifts | Pairs grow quadratically; all pairs weighted equally unless reweighted |
| Listwise | The whole list, often a smooth metric surrogate or permutation likelihood | Most aligned with metrics | Somewhat more complex |

Here MSE is mean squared error and BCE is binary cross-entropy (log loss).

**A common confusion.** "Pointwise is always worse" is wrong. Pointwise losses produce **calibrated** scores (scores that behave like real probabilities), which ranking losses do not. When scores must be combined with bids or other quantities, pointwise is often the right choice (Section 16). The next four sections walk through the pairwise and listwise families in the order they were developed.

```mermaid
flowchart LR
    A[RankNet: pairwise logistic loss] -->|weight pairs by metric change| B[LambdaRank: lambda forces]
    B -->|use lambdas as gradients in boosted trees| C[LambdaMART]
    A -->|whole list probabilities| D[ListNet and softmax CE]
    D --> E[ListMLE, ApproxNDCG, LambdaLoss]
```

The diagram shows the lineage: RankNet leads to LambdaRank and LambdaMART on the pairwise side, and to ListNet, softmax cross-entropy and smoothed-metric losses on the listwise side.

### 5. RankNet: a probability that one item beats another

**The idea in one sentence.** RankNet turns the score difference between two items into a probability that the first should rank above the second, and trains with ordinary cross-entropy on that probability.

**Building intuition.** Think of a tennis rating system. If player $i$ is rated well above player $j$, we expect $i$ to win most matches, and a logistic curve of the rating gap gives that win probability. RankNet treats each item's score $s_i$ as a rating and each labelled pair as a "match" whose result we already know.

A small worked example, with the steepness $\sigma = 1$. Item $i$ is more relevant than item $j$, so the target is "$i$ wins".

- Current scores: $s_i = 1$, $s_j = 2$. The model has them the wrong way round. $P_{ij} = 1/(1 + e^{1}) \approx 0.269$. The loss is $\log(1 + e^{1}) \approx 1.313$. The gradient on $s_i$ is $-1/(1 + e^{-1}) \approx -0.731$, so gradient descent pushes $s_i$ up (and $s_j$ down) fairly hard.
- Later scores: $s_i = 3$, $s_j = 1$. Now the order is right. $P_{ij} = 1/(1 + e^{-2}) \approx 0.881$, the loss is $\log(1 + e^{-2}) \approx 0.127$, and the gradient is $-1/(1 + e^{2}) \approx -0.119$. A gentle nudge only.

So the push is strong when a pair is badly ordered and fades once the pair is comfortably correct.

**The formulas.** Model the probability that $i$ should rank above $j$:

$$
P_{ij} = \frac{1}{1 + e^{-\sigma(s_i - s_j)}}.
$$

Here $s_i$ and $s_j$ are the model's scores for items $i$ and $j$ in the same query, and $\sigma > 0$ sets how steep the logistic curve is.

With target $\bar P_{ij} = \tfrac{1}{2}(1 + S_{ij})$, where $S_{ij} \in \{-1, 0, 1\}$, cross-entropy is

$$
C_{ij} = -\bar P_{ij}\log P_{ij} - (1-\bar P_{ij})\log(1-P_{ij}) = \tfrac{1}{2}(1 - S_{ij})\,\sigma(s_i - s_j) + \log\big(1 + e^{-\sigma(s_i - s_j)}\big).
$$

Here $S_{ij} = 1$ means $i$ is more relevant than $j$, $-1$ means less relevant, and $0$ means equal; so the target probability $\bar P_{ij}$ is 1, 0 or one half. $C_{ij}$ is the loss for this one pair.

**Deriving the gradient step by step.** Write $u = s_i - s_j$. The second term of $C_{ij}$ is $\log(1 + e^{-\sigma u})$, whose derivative in $u$ is $-\sigma e^{-\sigma u}/(1 + e^{-\sigma u}) = -\sigma/(1 + e^{\sigma u})$. The first term contributes $\tfrac{1}{2}(1 - S_{ij})\sigma$. Because $u$ increases one-for-one with $s_i$ and decreases one-for-one with $s_j$, differentiating gives

$$
\frac{\partial C_{ij}}{\partial s_i} = \sigma\Big(\tfrac{1}{2}(1 - S_{ij}) - \frac{1}{1 + e^{\sigma(s_i - s_j)}}\Big) = -\frac{\partial C_{ij}}{\partial s_j}.
$$

The gradient on $s_j$ is exactly the negative of the gradient on $s_i$: whatever pushes one item up pushes the other down by the same amount.

Define $\lambda_{ij} \equiv \partial C_{ij}/\partial s_i$. Restricting to ordered pairs $(i,j) \in I$ with $S_{ij} = 1$:

$$
\lambda_{ij} = -\frac{\sigma}{1 + e^{\sigma(s_i - s_j)}}.
$$

Here $I$ is the set of pairs where $i$ is labelled more relevant than $j$; listing each pair once in this direction loses nothing, because the reverse pair carries the same information. Plugging $S_{ij} = 1$ into the previous line removes the first term. In the worked example, $\lambda_{ij} \approx -0.731$ and $-0.119$ were exactly these values.

The gradient for item $i$ aggregates over all pairs it participates in:

$$
\lambda_i = \sum_{j:(i,j)\in I} \lambda_{ij} - \sum_{j:(j,i)\in I} \lambda_{ji}.
$$

The first sum covers pairs where $i$ is the better item; the second covers pairs where $i$ is the worse item, and there the sign flips because $\partial C_{ji}/\partial s_i = -\lambda_{ji}$.

**Why it matters in practice.** This factorisation is the key computational insight: you can compute one "force" $\lambda_i$ per item and back-propagate once, rather than one backward pass per pair. Each $\lambda_i$ is an arrow saying how hard and in which direction to push item $i$'s score. With 100 candidates there are up to 4,950 pairs, but still only 100 lambdas and one backward pass.

The diagram shows how RankNet goes from a query's list to one backward pass.

```mermaid
flowchart LR
    A[Score all items in the query] --> B[Form labelled pairs i over j]
    B --> C[Pair lambda from score gap]
    C --> D[Sum into one force per item]
    D --> E[One backward pass through the model]
```

**A common confusion.** RankNet's loss is unaware of position. A wrong pair at ranks 1 and 2 and a wrong pair at ranks 51 and 52 with the same score gap produce the same lambda. The next section fixes exactly that.

### 6. LambdaRank: from RankNet to metric-aware forces

**The idea in one sentence.** LambdaRank keeps RankNet's per-pair force but multiplies it by how much NDCG would change if the two items swapped places, so the model spends its effort where the metric cares.

**Building intuition.** RankNet treats all pair errors equally. A swap between ranks 1 and 2 costs the same as a swap between ranks 51 and 52; NDCG disagrees violently. Imagine a shop owner rearranging shelves. Swapping two products on the eye-level shelf by the door changes sales a lot; swapping two on the bottom shelf at the back changes almost nothing. You want to spend your time on the first kind of fix.

A small worked example. Take a list whose ideal DCG is $\text{IDCG} = 7 + 3/\log_2 3 \approx 7 + 1.893 = 8.893$ (grades 3 and 2 in the top two slots, using gains $2^{y} - 1$).

- Pair at ranks 1 and 2, with grades 2 and 3 (wrong order). The gain difference is $|2^3 - 2^2| = 4$. The discount difference is $|1/\log_2 2 - 1/\log_2 3| = |1 - 0.631| = 0.369$. So $|\Delta\text{NDCG}| = 4 \times 0.369 / 8.893 \approx 0.166$.
- The same grades, but at ranks 9 and 10. The discount difference is $|1/\log_2 10 - 1/\log_2 11| \approx |0.301 - 0.289| = 0.012$. So $|\Delta\text{NDCG}| \approx 4 \times 0.012 / 8.893 \approx 0.0054$.

The top-of-list pair gets a force about 31 times larger, even if the score gaps are identical. That is the whole trick.

**The formulas.** LambdaRank (Burges et al., 2006; see Burges, 2010, *From RankNet to LambdaRank to LambdaMART: An Overview*) skips defining a loss and defines the gradient directly:

$$
\lambda_{ij} = -\frac{\sigma}{1 + e^{\sigma(s_i - s_j)}} \cdot \big|\Delta \text{NDCG}_{ij}\big|,
$$

where $|\Delta\text{NDCG}_{ij}|$ is the change in NDCG from swapping the positions of $i$ and $j$ in the current ranking. The first factor is exactly RankNet's $\lambda_{ij}$ from Section 5. For items at ranks $r_i, r_j$:

$$
\big|\Delta \text{NDCG}_{ij}\big| = \frac{1}{\text{IDCG}}\,\big|2^{y_i} - 2^{y_j}\big| \cdot \left| \frac{1}{\log_2(1 + r_i)} - \frac{1}{\log_2(1 + r_j)} \right|.
$$

Here $y_i, y_j$ are the graded labels, $r_i, r_j$ are the current ranks (1 is the top) under the model's scores, and IDCG is the DCG of the ideal ordering, which normalises the result into NDCG units. The "$-1$" in the gain $2^{y} - 1$ cancels in the difference, which is why it does not appear.

**Why this works.**

- Pairs whose swap would change the metric a lot get large forces; pairs deep in the list or with equal labels get tiny ones (equal labels give $|2^{y_i} - 2^{y_j}| = 0$).
- The RankNet factor still scales the force by how "wrong" the current score difference is, which gives a smooth, well-conditioned signal.
- Empirically, LambdaRank directly improves NDCG. The original argument was that the lambdas define an implicit cost whose gradient they are; Burges and colleagues showed empirically that it optimises NDCG locally. The LambdaLoss framework (Wang et al., 2018, *The LambdaLoss Framework for Ranking Metric Optimization*) later gave a probabilistic interpretation: LambdaRank's gradients correspond to a (loose) bound on an NDCG-like metric, and tighter variants exist.

The diagram shows how one LambdaRank update is computed.

```mermaid
flowchart TD
    A[Score items and sort into current ranks] --> B[For each labelled pair: RankNet force]
    A --> C[For each labelled pair: NDCG change if swapped]
    B --> D[Multiply: metric-aware pair lambda]
    C --> D
    D --> E[Sum per item and back-propagate]
    E -->|scores change, so ranks change| A
```

**A common confusion.** People ask "what loss does LambdaRank minimise?" Strictly, it was defined by its gradients, not by a loss. LambdaLoss is the later answer that gives those gradients a loss to belong to.

**A practical detail.** Note the cutoff: for NDCG@k, $|\Delta\text{NDCG}_{ij}|$ is zero when both items are below $k$; many implementations still give small forces there to help learning. Otherwise items below the cutoff would never receive a signal to climb into it.

### 7. LambdaMART: lambdas inside gradient-boosted trees

**The idea in one sentence.** LambdaMART uses the LambdaRank forces as the targets that each new boosted tree tries to fit, so a tree ensemble learns to rank directly for NDCG.

**Building intuition.** Gradient boosting builds a model as a sum of small regression trees. Each new tree is fit to "what is still wrong", which for a squared-error model is the residual and in general is the negative gradient of the loss. LambdaMART simply says: for ranking, "what is still wrong" is the set of lambdas from Section 6. MART stands for Multiple Additive Regression Trees, the name of this boosting method.

A small worked example of one leaf. Suppose a new tree puts two items into the same leaf. Their negative lambdas are $0.6$ and $0.2$ (both want to go up), and their second-derivative weights are $w = 0.3$ and $w = 0.1$. The Newton step for the leaf is $(0.6 + 0.2)/(0.3 + 0.1) = 0.8/0.4 = 2.0$. With a learning rate $\eta = 0.1$, both items' scores rise by $0.2$. Then the list is re-sorted, the lambdas are recomputed, and the next tree is built.

**The formulas.** LambdaMART uses the lambdas as pseudo-gradients in gradient-boosted regression trees (MART). Each boosting round fits a regression tree to $-\lambda_i$ (the negative gradient), then sets each leaf's value with a Newton step:

$$
\gamma_{m\ell} = \frac{\sum_{i \in R_{m\ell}} (-\lambda_i)}{\sum_{i \in R_{m\ell}} w_i}, \qquad w_i = \frac{\partial^2 C}{\partial s_i^2} = \sum_{j} \sigma^2 \, \big|\Delta\text{NDCG}_{ij}\big| \, \rho_{ij}(1 - \rho_{ij}), \quad \rho_{ij} = \frac{1}{1 + e^{\sigma(s_i - s_j)}}.
$$

Here $m$ indexes the boosting round (the tree), $\ell$ indexes a leaf of that tree, and $R_{m\ell}$ is the set of items that fall into that leaf. $\gamma_{m\ell}$ is the value the leaf outputs. $w_i$ is the curvature (second derivative) of the implicit cost for item $i$, and $\rho_{ij}$ is the RankNet "probability of being wrong" factor; $\rho_{ij}(1 - \rho_{ij})$ is largest when the pair is uncertain. Dividing the summed gradient by the summed curvature is a Newton step: big moves where the cost is flat, small moves where it is sharply curved.

Scores update as $s_i \leftarrow s_i + \eta\,\gamma_{m\ell(i)}$, where $\eta$ is the learning rate (shrinkage) and $\ell(i)$ is the leaf that item $i$ lands in. Ranks change after every tree, so the $|\Delta\text{NDCG}|$ weights are recomputed every iteration.

The diagram shows one boosting round.

```mermaid
flowchart LR
    A[Current scores from trees so far] --> B[Sort each query and compute lambdas]
    B --> C[Fit regression tree to negative lambdas]
    C --> D[Newton step sets each leaf value]
    D --> E[Add shrunken tree to the ensemble]
    E -->|next round| A
```

**Why it matters in practice.** LambdaMART won the 2010 Yahoo! LTR Challenge in ensemble form and remains the strong baseline for feature-based ranking (LightGBM `lambdarank` objective, XGBoost `rank:ndcg`). If an interviewer asks for a first ranker on tabular features, "LambdaMART in LightGBM, grouped by query" is a safe, strong answer. Section 9 discusses when neural rankers beat it.

**A common confusion.** The trees in LambdaMART are ordinary regression trees; nothing about the tree structure is ranking-specific. All the ranking knowledge lives in the targets ($-\lambda_i$) and the leaf weights ($w_i$), which are computed per query from the current ordering.

### 8. Listwise losses: scoring the whole list at once

**The idea in one sentence.** Listwise losses turn the whole list of scores into a probability distribution (or a smooth stand-in for the metric) and compare it with what the labels say, so one loss value covers the entire ordering.

**Building intuition.** Picture the scores as votes in an election for "which item deserves the top slot". A softmax turns votes into vote shares. The labels define the "true" shares. The loss is how surprised the true shares are by the model's shares. Because the shares of all items must add to one, raising one item automatically lowers the others: the list is coupled.

A small worked example. Three items with scores $(2, 1, 0)$ and binary labels $(1, 0, 0)$.

- Softmax: $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$, total $11.107$. Shares are $(0.665, 0.245, 0.090)$.
- Softmax cross-entropy: only the relevant item counts, so the loss is $-\ln 0.665 \approx 0.408$.
- ListMLE for the true order (first, second, third): the first item wins among all three with probability $0.665$; the second wins among the remaining two with probability $2.718/3.718 \approx 0.731$; the last is certain. The loss is $-\ln 0.665 - \ln 0.731 - \ln 1 \approx 0.408 + 0.313 + 0 = 0.721$.

**ListNet** (Cao et al., 2007). Define the top-one probability $P_s(i) = \operatorname{softmax}(s)_i$ and target $P_y(i) = \operatorname{softmax}(y)_i$ (or normalised gains), and minimise cross-entropy $-\sum_i P_y(i)\log P_s(i)$. Here $P_s(i)$ is the model's probability that item $i$ is ranked first, and $P_y(i)$ is the same probability implied by the labels $y$.

**Softmax cross-entropy.** With nonnegative labels:

$$
\mathcal{L} = -\sum_i \frac{y_i}{\sum_j y_j}\log\frac{e^{s_i}}{\sum_j e^{s_j}}.
$$

Here $y_i \ge 0$ is the label of item $i$, normalised so the targets sum to one, and $s_i$ is its score. This is ListNet with label-proportional targets; with one relevant item it is the sampled-softmax loss used in retrieval. Bruch et al. (2019, *An Analysis of the Softmax Cross Entropy Loss for Learning-to-Rank with Binary Relevance*) showed it bounds MRR and NDCG (in log form) for binary relevance, which explains why this simple loss is so strong. It is my default for neural rankers.

**ListMLE** (Xia et al., 2008). Plackett-Luce likelihood of the ground-truth permutation $\pi$ (sorted by label):

$$
\mathcal{L} = -\sum_{k=1}^{n} \log \frac{e^{s_{\pi(k)}}}{\sum_{m=k}^{n} e^{s_{\pi(m)}}}.
$$

Here $\pi(k)$ is the item that belongs at position $k$ in the ideal order and $n$ is the list length. The Plackett-Luce model builds a ranking by repeatedly picking the next item from those not yet placed, with probability proportional to $e^{s}$; each term is the probability of picking the right one at step $k$. Problem: ties in labels require choosing an arbitrary permutation (or averaging), and it weights all positions equally, so errors at the bottom matter as much as at the top. Position-aware variants add weights.

**ApproxNDCG** (Qin et al., 2010, *A General Approximation Framework for Direct Optimization of Information Retrieval Measures*). Replace the non-differentiable rank with a smooth approximation:

$$
\hat\pi(i) = 1 + \sum_{j \ne i} \operatorname{sigmoid}\Big(\frac{s_j - s_i}{T}\Big), \qquad \widehat{\text{NDCG}} = \frac{1}{\text{IDCG}} \sum_i \frac{2^{y_i} - 1}{\log_2(1 + \hat\pi(i))}.
$$

Here $\hat\pi(i)$ is a soft rank: the true rank is 1 plus the number of items scored above $i$, and each "is $j$ above $i$?" count is replaced by a sigmoid. $T$ is a temperature. For two items with scores 2 and 1 and $T = 1$, the lower item's soft rank is $1 + \operatorname{sigmoid}(1) \approx 1.731$ rather than exactly 2; with $T = 0.1$ it is $1 + \operatorname{sigmoid}(10) \approx 2.000$. As $T \to 0$ the approximation becomes exact but gradients vanish or explode; choose $T$ around the typical score gap. NeuralNDCG (based on NeuralSort) and similar differentiable-sorting losses are refinements. In practice, softmax CE and LambdaLoss variants are as good or better and more stable.

**Comparing the listwise options.**

| Loss | What it models | Strength | Weakness |
| --- | --- | --- | --- |
| ListNet / softmax CE | Top-one probability | Simple, stable, bounds MRR and NDCG for binary relevance | Graded labels handled only through target weights |
| ListMLE | Full permutation likelihood | Uses the whole order | Ties are awkward; all positions weighted equally |
| ApproxNDCG, NeuralNDCG | Smoothed metric | Directly targets NDCG | Temperature sensitive; less stable |
| LambdaLoss | Metric-weighted pairwise bound | Principled LambdaRank | More complex to implement |

**A common confusion.** "Listwise" does not mean the model sees the other items when scoring. These losses still usually score each item independently; only the loss couples them. Models that let items attend to each other are set re-rankers (Section 18).

### 9. GBDT versus neural rankers

**The idea in one sentence.** Gradient-boosted decision trees (GBDT) are the strongest choice for a few hundred hand-built numeric features, while neural rankers win when the input is raw text, sparse IDs or very large data, and most production systems combine the two.

**Building intuition.** A GBDT is like an experienced analyst with a spreadsheet: give it columns such as BM25 score, price, click-through rate and freshness, and it finds sharp thresholds and interactions quickly, with no need to rescale anything. A neural network is like a reader who can learn from the raw material itself: query text, product titles, user histories, millions of item IDs. The analyst is faster and easier to audit; the reader can learn representations the analyst never had as columns.

A concrete scenario. An e-commerce search team has 300 engineered features and 50 million labelled query-item rows. A LightGBM LambdaMART model trains in an hour on CPUs and is a tough baseline. Later they want to use the query text directly and learn embeddings for 20 million users. That is where a neural ranker starts to pay off, and a common first step is to feed a neural score into the GBDT as one more feature.

**What the evidence says.** Qin et al. (2021, *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?*) showed that on standard feature-based LTR datasets, well-tuned LambdaMART was hard to beat, but carefully designed neural rankers (feature transformation, data augmentation, listwise context) could match or exceed it.

**Practical heuristic.**

| Choose | When you have |
| --- | --- |
| GBDT | Hundreds of heterogeneous dense features (counts, ratios, BM25, prices), small-to-medium data, need for monotone constraints, CPU serving, fast iteration, and interpretability (feature importance, SHAP) |
| Neural | Raw text, sparse IDs (users, items, queries) needing embeddings, very large data, multi-task learning, end-to-end training with upstream encoders, and sequence features |
| Hybrid | Neural model outputs (cross-encoder score, two-tower similarity, pCTR) as GBDT features; or a neural ranker with GBDT leaf indices as features |

Here a monotone constraint forces the model's output to only rise (or only fall) as a feature rises, for example "a higher seller rating never lowers the score"; SHAP is a method that attributes a prediction to its input features; pCTR is predicted click-through rate.

The diagram shows the two common hybrid designs.

```mermaid
flowchart LR
    subgraph NeuralIntoTrees
        A[Cross-encoder, two-tower, pCTR models] --> B[Scores as extra features]
        C[Hand-built dense features] --> D[GBDT ranker]
        B --> D
    end
    subgraph TreesIntoNeural
        E[GBDT trained on dense features] --> F[Leaf indices as categorical inputs]
        F --> G[Neural ranker with embeddings]
    end
```

**Why it matters in practice.** The choice is rarely ideological. Ask what the features look like, how much data there is, what serving hardware and latency budget you have, and whether the team must explain individual decisions. The cross-encoder scores mentioned above come from [Cross-encoders](./08_cross_encoders_late_interaction_and_distillation.md).

### 10. Position bias and inverse propensity scoring

**The idea in one sentence.** Users click what they look at, and they look mostly at the top, so clicks mix up "relevant" with "shown high"; inverse propensity scoring (IPS) undoes this by up-weighting clicks that happened at rarely examined positions.

**Building intuition.** Clicks are abundant but biased. Imagine two equally good restaurants on a list. One is at position 1, the other at position 8. Almost everyone reads position 1, but only one in ten people scrolls to position 8. Over 1,000 searches, if both are equally appealing to anyone who sees them (say half of viewers click), the first gets about 500 clicks and the second about 50. A model trained on raw clicks concludes the first is ten times better, ranks it first again, and the loop repeats. Training naively on clicks teaches the model to reproduce the previous ranking.

IPS fixes the arithmetic. If we know that position 8 is examined with probability $0.1$, each click there counts as $1/0.1 = 10$ clicks. The 50 clicks become 500 "effective" clicks, matching the restaurant at position 1, whose examination probability is 1.

**The examination hypothesis.** The position-based model says a click needs two things: the user examined the slot, and found the document relevant.

$$
P(c = 1 \mid q, d, k) = \underbrace{P(e = 1 \mid k)}_{\theta_k} \cdot \underbrace{P(r = 1 \mid q, d)}_{\gamma_{q,d}}.
$$

Here $c$ is the click, $q$ the query, $d$ the document, $k$ the position it was shown at, $e$ the event that the user examined position $k$, and $r$ the event that the document is relevant. $\theta_k$ is the examination probability (the "propensity") of position $k$, and $\gamma_{q,d}$ is the relevance probability we actually want. A relevant document at position 8 gets few clicks because it is rarely examined.

The diagram shows the cause-and-effect chain behind a click and the feedback loop it creates.

```mermaid
flowchart LR
    A[Position shown] --> B[Examined or not]
    C[True relevance] --> D[Click]
    B --> D
    D --> E[Naive training on clicks]
    E --> F[New ranker copies old positions]
    F --> A
```

**Inverse propensity scoring** (Joachims et al., 2017, *Unbiased Learning-to-Rank with Biased Feedback*). For a metric additive over relevant documents, $\Delta(\mathbf{y}) = \sum_{d: r_d = 1} \mu(\text{rank}(d \mid \mathbf{y}))$, the IPS estimator from clicks under the logging ranking $\bar{\mathbf{y}}$ is

$$
\hat\Delta_{\text{IPS}}(\mathbf{y}) = \sum_{d: c_d = 1} \frac{\mu(\text{rank}(d \mid \mathbf{y}))}{\theta_{\bar k(d)}}.
$$

Here $\mathbf{y}$ is the new ranking we want to evaluate or train, $\mu(\cdot)$ is the metric's contribution for a relevant document at a given rank (for example a DCG-style discount), $\bar{\mathbf{y}}$ is the ranking that was actually shown (the logging ranking), $\bar k(d)$ is the position where $d$ was shown in it, $r_d$ is $d$'s true relevance and $c_d$ whether it was clicked. The sum runs only over clicked documents, because those are all we observe.

**Why it is unbiased, step by step.** Under the examination hypothesis with no click noise, a document is clicked only if it was examined and is relevant, so $\mathbb{E}[c_d] = \theta_{\bar k(d)} r_d$. Taking the expectation of the estimator and substituting:

$$
\mathbb{E}\big[\hat\Delta_{\text{IPS}}\big] = \sum_d \frac{\mu(\text{rank}(d \mid \mathbf{y}))\,\theta_{\bar k(d)} r_d}{\theta_{\bar k(d)}} = \sum_{d: r_d = 1}\mu(\text{rank}(d \mid \mathbf{y})) = \Delta(\mathbf{y}).
$$

The propensity in the numerator (from how often the click happens) cancels the one in the denominator (from the weight), leaving exactly the metric we would compute if we knew true relevance.

**What it means for training.** In training, this means weighting each clicked item's loss by $1/\theta_k$ of the position where it was shown. Assumptions: clicks happen only on examined relevant documents (no noise), the propensity is correctly known, and $\theta_k > 0$ wherever relevant documents appear.

**Trade-offs.** Variance grows with $1/\theta_k$; clip propensities (e.g., at 0.05 to 0.1), trading bias for variance. In the restaurant example, if position 20 had $\theta = 0.01$, a single lucky click would count as 100 clicks and could swing the model. Clipping at $0.1$ caps that weight at 10: the estimate becomes slightly biased against deep positions but far more stable.

### 11. Estimating propensities, and why exploration is required

**The idea in one sentence.** IPS needs the examination probabilities $\theta_k$, and you can only measure them if the same documents have sometimes been shown at different positions, either because you deliberately shuffled them or because history did it for you.

**Building intuition.** To learn how much position alone matters, you need a controlled comparison: the same document, same query, different slot. A swap experiment does exactly that. Suppose on a small slice of traffic we swap the results at positions 1 and 3. Documents normally at position 1 get a click rate of 0.20 there; when moved to position 3 they get 0.08. Relevance did not change, only the slot, so $\theta_3/\theta_1 \approx 0.08/0.20 = 0.4$. Setting $\theta_1 = 1$ by convention gives $\theta_3 \approx 0.4$.

**Estimating propensities.**

- **Randomisation**: RandTop-$n$ (shuffle the top $n$) is accurate but costs user experience. Swap interventions (swap position 1 with position $k$ for a small fraction of traffic) are cheaper: the ratio of click rates of the same documents at $k$ and at 1 estimates $\theta_k/\theta_1$.
- **Intervention harvesting** (Agarwal et al., 2019, *Estimating Position Bias without Intrusive Interventions*): when multiple historical rankers placed the same (query, document) at different positions, those natural variations act as interventions.
- **Regression EM** (Wang et al., 2018, *Position Bias Estimation for Unbiased Learning to Rank in Personal Search*): treat examination and relevance as latent; EM alternates between posterior estimates of $e$ and $r$ for each click/non-click and updating $\theta_k$ and a relevance model $\gamma(x)$ (a regression, so it generalises over sparse query-document pairs). EM (expectation-maximisation) is the standard method for fitting models with hidden variables: guess the hidden values, refit the parameters, repeat.
- **Dual learning** (Ai et al., 2018, *Unbiased Learning to Rank with Unbiased Propensity Estimation*): jointly learn a ranker and a propensity model, each using the other's IPS-corrected loss.

**Comparing the methods.**

| Method | Needs live intervention | Cost to users | Main assumption |
| --- | --- | --- | --- |
| RandTop-n | Yes | High | None beyond the click model |
| Swap interventions | Yes, small slice | Low | Same documents comparable across slots |
| Intervention harvesting | No | None | Several historical rankers with different placements |
| Regression EM | No | None | Position-based click model holds; some positional variation exists |
| Dual learning | No | None | Joint model is identifiable from the logs |

The diagram is a simple decision path for choosing a method.

```mermaid
flowchart TD
    A[Need propensities] --> B[Can you run small experiments]
    B -->|yes| C[Swap interventions on a few percent of traffic]
    B -->|no| D[Several past rankers in the logs]
    D -->|yes| E[Intervention harvesting]
    D -->|no| F[Regression EM or dual learning, check variation exists]
```

**Identifiability: the point most candidates miss.** If the logging policy is deterministic and stable, each document appears at only one position for a query; position and relevance are perfectly confounded and no method can separate them without assumptions or variation. Concretely, if document A was always at position 1 with click rate 0.2, you cannot tell whether that is "$\theta_1 = 1$, relevance 0.2" or "$\theta_1 = 0.5$, relevance 0.4". Both explain the data exactly. Exploration (randomisation, or multiple rankers over time) is what makes the problem learnable. This is the point most candidates miss.

**Why it matters in practice.** Even "no intervention" methods such as EM quietly rely on positional variation existing somewhere in the logs. Before trusting any propensity estimate, check how much variation there actually is.

### 12. Trust bias and richer click models

**The idea in one sentence.** Users do not just look at the top more often; they also trust it more and click non-relevant results there, so a correct correction must remove position-dependent noise clicks as well as rescale examination.

**Building intuition.** Trust bias (Agarwal et al., 2019, *Addressing Trust Bias for Unbiased Learning-to-Rank*). Users trust higher positions, so they click non-relevant documents there too. Think of a search result at the top that "must be good, the engine put it first": people click it, read for two seconds, and leave.

A small worked example. At position 1, let examination $\theta_1 = 1$, the click rate for relevant documents $\epsilon_1^{+} = 0.9$ and the click rate for non-relevant documents $\epsilon_1^{-} = 0.2$.

- A non-relevant document at position 1 is clicked 20 percent of the time. Plain IPS divides by $\theta_1 = 1$ and concludes its relevance is 0.2. That is wrong; it should be 0.
- The affine correction below computes $(0.2 - 1 \times 0.2)/(1 \times (0.9 - 0.2)) = 0$ for it, and $(0.9 - 0.2)/0.7 = 1$ for a relevant document. Both are right on average.
- The price: a single observed click gives $(1 - 0.2)/0.7 \approx 1.14$, and a single non-click gives $(0 - 0.2)/0.7 \approx -0.29$. Individual estimates can fall outside $[0, 1]$, which is the higher variance mentioned below.

**The formulas.**

$$
P(c = 1 \mid k, r) = \theta_k\,\big(\epsilon_k^{+} r + \epsilon_k^{-}(1 - r)\big).
$$

Here $\theta_k$ is still the examination probability at position $k$, $r \in \{0, 1\}$ is relevance, $\epsilon_k^{+}$ is the probability that an examined relevant document at position $k$ is clicked, and $\epsilon_k^{-}$ is the probability that an examined non-relevant document is clicked anyway. The plain position-based model is the special case $\epsilon^{+} = 1$, $\epsilon^{-} = 0$.

Pure IPS is then biased because some clicks are noise that depend on position. The affine correction (Vardasbi et al., 2020, *When Inverse Propensity Scoring does not Work: Affine Corrections for Unbiased Learning to Rank*) uses

$$
\hat r = \frac{c - \theta_k \epsilon_k^{-}}{\theta_k(\epsilon_k^{+} - \epsilon_k^{-})},
$$

which is unbiased for $r$ under the model, at a cost of higher variance and the need to estimate $\epsilon^{\pm}$. Here $c$ is the observed click (0 or 1) and $\hat r$ the corrected relevance signal. "Affine" means it is a shift then a scale: subtract the expected noise clicks, then divide by the effective sensitivity. Check: taking expectations, $\mathbb{E}[c] - \theta_k\epsilon_k^{-} = \theta_k(\epsilon_k^{+} - \epsilon_k^{-}) r$, so $\mathbb{E}[\hat r] = r$.

**Richer click models.** The cascade model (users scan top-down and stop at the first click), DBN (Chapelle and Zhang, 2009) with satisfaction, and context-dependent examination (grid layouts, carousels, device). DBN is the Dynamic Bayesian Network click model, in which a user who clicks may be satisfied and stop, or unsatisfied and continue scanning. Feeds and grids violate the simple position model; propensity can depend on row, column, viewport and scroll depth.

| Click model | How the user is assumed to behave | Where it fits |
| --- | --- | --- |
| Position-based | Examines slot $k$ with probability $\theta_k$, independently of other results | Classic ten-blue-links search |
| Trust bias | As above, plus extra noise clicks that depend on position | Search where users over-trust the top |
| Cascade | Scans top-down, stops at the first click | Navigational queries, single-answer needs |
| DBN | Scans top-down; after a click may be satisfied and stop | Search with several clicks per session |
| Context-dependent | Examination depends on row, column, viewport, scroll, device | Feeds, grids, carousels, mobile |

**A common confusion.** "Position bias" is often used to mean only examination. In an interview, separate the two effects: users may not see a result (examination), and users may click a result they saw but did not find relevant because of where it sat (trust). IPS handles the first; the affine correction handles both.

### 13. PAL and the shallow tower: bias modelling inside the model

**The idea in one sentence.** Instead of reweighting, model the bias explicitly and remove it at serving: train a small part of the network to explain the position effect, so the main part is free to learn pure relevance.

**Building intuition.** Think of a sales report where each salesperson's numbers depend on both skill and territory. If you fit "sales = skill effect + territory effect" together, you can then read off skill alone. Here the "territory" is the slot an item was shown in, and "skill" is relevance.

A small worked example of PAL's product form. Suppose an item has $P(c = 1 \mid x, \text{seen}) = 0.2$. If $P(\text{seen} \mid k = 1) = 0.9$ and $P(\text{seen} \mid k = 5) = 0.3$, the model predicts click rates $0.9 \times 0.2 = 0.18$ at position 1 and $0.3 \times 0.2 = 0.06$ at position 5. Training on the observed clicks fits both factors. At serving, we rank by the $0.2$ alone, because every candidate will compete for every slot.

A small worked example of the additive shallow tower. Suppose the main tower outputs a logit of $0.5$, and the shallow tower outputs $+1.0$ for position 1 and $-1.5$ for position 8. The training-time click predictions are $\operatorname{sigmoid}(1.5) \approx 0.82$ at position 1 and $\operatorname{sigmoid}(-1.0) \approx 0.27$ at position 8. At serving we drop the shallow tower and use $\operatorname{sigmoid}(0.5) \approx 0.62$, a position-free score.

**PAL** (Guo et al., 2019, *PAL: A Position-bias Aware Learning Framework for CTR Prediction in Live Recommender Systems*): factorise

$$
P(c = 1 \mid x, k) = P(\text{seen} \mid k) \cdot P(c = 1 \mid x, \text{seen}),
$$

with two towers trained jointly on the product; serve only the relevance tower $P(c=1 \mid x, \text{seen})$. Here $x$ is the item, user and context features, and $k$ the position. This is the examination hypothesis of Section 10 built directly into a network.

**Shallow tower** (Zhao et al., 2019, *Recommending What Video to Watch Next: A Multitask Ranking System*): an additive logit model,

$$
\text{logit}\,P(c=1) = f_{\text{main}}(x) + g_{\text{shallow}}(k, \text{device}, \dots),
$$

where the shallow tower sees only bias features (position, device, UI context). Here $f_{\text{main}}$ is the full ranking network and $g_{\text{shallow}}$ is a small network. Adding logits is the same as multiplying odds, so this is a close cousin of PAL's product. At serving, drop $g$ (or set position to a fixed value). Apply dropout to the position feature during training (around 10%) so the main tower does not rely on position-correlated signals as proxies and the model learns to function without it.

The diagram shows the training-time and serving-time paths.

```mermaid
flowchart LR
    subgraph Training
        A[Item and user features] --> B[Main tower]
        C[Position, device, UI context] --> D[Shallow tower]
        B --> E[Sum of logits]
        D --> E
        E --> F[Loss on observed clicks]
    end
    subgraph Serving
        G[Item and user features] --> H[Main tower only]
        H --> I[Rank by relevance score]
    end
```

**Comparing the approaches.**

| Approach | How bias is removed | Needs known propensities | Main risk |
| --- | --- | --- | --- |
| IPS | Reweight clicked items by $1/\theta_k$ | Yes | High variance at deep positions |
| PAL | Multiply a position tower by a relevance tower | No, learned jointly | Factorisation not identified without variation |
| Shallow tower | Add a bias logit, drop it at serving | No, learned jointly | Main tower absorbs position through proxies |

**Pitfalls.** The main tower can still absorb position information through correlated features (e.g., "was shown in top slot yesterday" counters, previous-ranker scores). The factorisation is only identified if there is positional variation for similar items, the same lesson as Section 11. Validate with randomised traffic: on shuffled results, the relevance tower should predict clicks without positional confounding.

### 14. Feature engineering for rankers

**The idea in one sentence.** A ranker is only as good as the signals it sees, and the best rankers combine query-document match, document quality, query, user and context features, plus features that compare each candidate with the rest of the list, while carefully avoiding leakage and skew.

**Building intuition.** Picture a librarian choosing books for a patron. She considers how well each book matches the request (match), whether the book is any good and in stock (document), what kind of request it is (query), who is asking (user and context), and how this book compares with the other candidates on the table (listwise). A ranker needs the same five kinds of evidence.

Two small worked examples.

- **Smoothing a historical CTR.** An item shown 10 times with 3 clicks has a raw click-through rate (CTR) of 0.30, which is mostly noise. With a Bayesian prior of 2 percent CTR worth 100 pseudo-impressions, the smoothed CTR is $(3 + 0.02 \times 100)/(10 + 100) = 5/110 \approx 0.045$. As real impressions accumulate, the data overwhelms the prior.
- **A listwise feature.** Three candidates have BM25 scores 12, 10 and 8. Their mean is 10 and their standard deviation is about 1.63, so their z-scores within the list are about $+1.22$, $0$ and $-1.22$. A BM25 of 10 means "best in the list" for a hard query and "worst in the list" for an easy one; the z-score tells the model which.

**The feature groups.**

- **Query-document match**: BM25 per field, proximity, exact match of entities, embedding similarities from the bi-encoder, cross-encoder score (from [Cross-encoders](./08_cross_encoders_late_interaction_and_distillation.md)), category match from query classification. BM25 is the classic term-matching relevance score.
- **Document**: quality, popularity (with time decay), freshness, price, availability, seller rating, historical CTR (smoothed with Bayesian priors).
- **Query**: length, frequency bucket, intent class, ambiguity.
- **User and context**: personalisation embeddings, device, location, time, session history.
- **Listwise or contextual**: a feature's value relative to the other candidates (rank of price within the list, z-score of BM25 in the list, max similarity among candidates). Cheap and powerful, especially for GBDTs, which otherwise see each item alone.

The diagram shows how the groups feed a ranker.

```mermaid
flowchart LR
    A[Query features] --> F[Ranker]
    B[Document features] --> F
    C[Query-document match] --> F
    D[User and context] --> F
    C --> E[Listwise features computed over the candidate set]
    B --> E
    E --> F
```

**Traps.**

- **Leakage**: post-impression features (clicks on this impression), position as a feature without a serving strategy, counters computed over a window that overlaps the label. Leakage means a feature secretly contains the answer, so offline metrics look great and online results do not.
- **Feedback features**: historical CTR features encode the previous ranker's decisions; they help, but entrench incumbents and confound evaluation.
- **Training/serving skew**: features computed differently online and offline; the single most common cause of offline-online gaps. Log features at serving time and train on logged features.

**A common confusion.** "Position as a feature" is not automatically leakage. It is leakage only if you have no plan for what value to use at serving, when the position is not yet known. Sections 13 and 10 describe the principled ways to use it.

### 15. Label sources

**The idea in one sentence.** Every label source trades cost against bias, so production teams train on cheap, abundant behavioural labels and judge the result on a smaller set of careful human (and calibrated LLM) labels.

**Building intuition.** Asking experts is like hiring a food critic: thoughtful and consistent, but expensive and they only visit a few restaurants. Watching customers is like counting footfall: you see everyone, but footfall also depends on location, signage and price. You train on footfall and check against the critic.

A small worked example of graded labels from behaviour, using the weights below. An impression that led to a click and an add-to-cart but no purchase gets gain $1 + 2 = 3$. One that led all the way to a purchase gets $1 + 2 + 4 = 7$. An impression with no click gets 0. If the click happened at a position with examination probability $0.5$, IPS (Section 10) would double the click component, from 1 to 2.

**Comparing the sources.**

| Source | Strengths | Weaknesses |
|---|---|---|
| Human judgements | Graded, unbiased by position, controllable guidelines | Expensive, slow, sparse coverage, rater disagreement, can drift from user intent |
| Clicks | Abundant, real users, fresh | Position and trust bias, presentation bias, clickbait, noisy |
| Dwell / long clicks | Filters some clickbait | Domain-specific thresholds; content length confounds |
| Purchases, conversions | Close to business value | Sparse, delayed, confounded by price and availability |
| LLM judgements | Cheap at scale, graded, consistent | Systematic biases, must be calibrated against humans, can be gamed |

Here dwell is time spent on the result after clicking; a "long click" is one whose dwell passes a threshold. Presentation bias means clicks also depend on how the result looks (image, snippet, badge), not only on its position.

**Production pattern.** Build graded labels as a weighted combination, e.g., gain $= 1$ for click, $+2$ for add-to-cart, $+4$ for purchase, with IPS correction for the click components; train on behaviour; evaluate on a human-judged golden set and online. Use LLM judges to scale evaluation and to label the tail, calibrated against a human set every quarter.

The diagram shows how the label sources flow into training and evaluation.

```mermaid
flowchart LR
    A[Clicks, carts, purchases] --> B[IPS-corrected graded gains]
    B --> C[Train ranker]
    D[Human judgements] --> E[Golden evaluation set]
    F[LLM judges] -->|calibrated against humans each quarter| E
    F --> G[Labels for the long tail]
    G --> C
    C --> H[Offline eval on golden set]
    H --> I[Online A/B test]
```

**Why it matters in practice.** The weights in the gain formula are a product decision as much as a modelling one: they say how much a purchase is worth relative to a click. Changing them changes what the ranker optimises, so they deserve the same review as the value-model weights in Section 17.

### 16. Calibration versus ranking

**The idea in one sentence.** A model can put items in a perfect order while its scores mean nothing as probabilities, and that is fine until you multiply the scores by something else, such as a bid.

**Building intuition.** Ranking losses (pairwise, listwise) are invariant to adding a per-query constant, and NDCG is invariant to any monotone transformation per query. So a model can be an excellent ranker and a terrible probability estimator. A thermometer that always reads 5 degrees too high still tells you which day was hotter; it is useless if you need to know whether water will freeze.

A small worked example from ads. Ad A has a bid of USD 2 and a true click probability of 0.05; ad B has a bid of USD 1 and a true click probability of 0.08. Expected value per impression is $2 \times 0.05 = 0.10$ for A and $1 \times 0.08 = 0.08$ for B, so A should win. Now suppose a ranking-trained model outputs the squares of the true probabilities, $0.0025$ and $0.0064$. The order between A and B is unchanged, so NDCG is perfect. But the auction now computes $2 \times 0.0025 = 0.005$ for A and $1 \times 0.0064 = 0.0064$ for B, and B wins. The miscalibration silently cost revenue.

**When calibration matters.**

- Scores are combined with other quantities: bids in ads ($\text{eCPM} = \text{bid} \times \text{pCTR}$), multi-objective value models, thresholds. Here eCPM is expected cost per thousand impressions, the quantity ad auctions rank by, and pCTR is predicted click-through rate.
- Scores are compared across queries or surfaces.

**Fixes.** Train pointwise (BCE) when calibration matters; add a pointwise term to the ranking loss,

$$
\mathcal{L} = \mathcal{L}_{\text{rank}} + \alpha\,\mathcal{L}_{\text{BCE}},
$$

where $\mathcal{L}_{\text{rank}}$ is any pairwise or listwise loss, $\mathcal{L}_{\text{BCE}}$ is binary cross-entropy on the click labels, and $\alpha \ge 0$ sets how much calibration you buy at the expense of pure ranking quality. Or use post-hoc calibration (Platt, isotonic) per segment: Platt scaling fits a logistic curve from scores to observed rates, and isotonic regression fits any non-decreasing step function. There is work on making listwise losses calibration-compatible (e.g., Yan et al., 2022, *Scale Calibration of Deep Ranking Models*). In ads and CTR prediction, pointwise log loss is the default precisely because calibration is mandatory (see [CTR prediction](./11_ctr_prediction.md)).

The diagram shows the decision.

```mermaid
flowchart TD
    A[Will scores be multiplied, thresholded or compared across queries] -->|no| B[Pure ranking loss is fine]
    A -->|yes| C[Need calibrated probabilities]
    C --> D[Pointwise BCE]
    C --> E[Ranking loss plus alpha times BCE]
    C --> F[Post-hoc Platt or isotonic per segment]
```

**A common confusion.** Calibration and ranking quality are measured by different metrics. AUC and NDCG ignore calibration entirely; log loss and expected calibration error measure it. Report both kinds whenever scores feed downstream arithmetic.

### 17. Multi-objective ranking and value models

**The idea in one sentence.** Real rankers balance several goals at once, and the usual way is a value model: a weighted formula over calibrated predictions whose weights encode explicit business trade-offs.

**Building intuition.** Real rankers serve several objectives: relevance, clicks, conversions, revenue, long-term retention, creator and seller health, policy. A shop window designer wants items people stop for, items people buy, and no items that make people walk away. Each goal gets a prediction model; the value model is the recipe that blends them.

A small worked example with weights $w_1 = 1$, $w_2 = 1$, $w_3 = 0.5$, $w_4 = 2$ and a margin of 5 for both items.

| Term | Item X | Item Y |
| --- | --- | --- |
| $p_{\text{click}}$ | 0.10 | 0.20 |
| $p_{\text{click}} \cdot p_{\text{purchase} \mid \text{click}} \cdot \text{margin}$ | $0.10 \times 0.2 \times 5 = 0.10$ | $0.20 \times 0.05 \times 5 = 0.05$ |
| $0.5 \cdot p_{\text{long-dwell}}$ | $0.5 \times 0.05 = 0.025$ | $0.5 \times 0.02 = 0.01$ |
| $-2 \cdot p_{\text{hide}}$ | $-2 \times 0.01 = -0.02$ | $-2 \times 0.05 = -0.10$ |
| Value $V$ | 0.205 | 0.16 |

Item Y gets twice the clicks, but X wins because it converts better and annoys fewer users.

**The formula.** A common structure is a **value model** over calibrated predictions:

$$
V(x) = w_1\,p_{\text{click}}(x) + w_2\,p_{\text{click}}(x)\,p_{\text{purchase} \mid \text{click}}(x)\,\text{margin}(x) + w_3\,p_{\text{long-dwell}}(x) - w_4\,p_{\text{hide}}(x) + \dots
$$

Here $x$ is the candidate item in context; each $p$ is a model's predicted probability of that event (a click, a purchase given a click, a long dwell, the user hiding the item); $\text{margin}(x)$ is the profit per sale; and the $w$ terms are non-negative weights set by the business.

The diagram shows the architecture.

```mermaid
flowchart LR
    A[Candidate item] --> B[Click model]
    A --> C[Purchase given click model]
    A --> D[Long-dwell model]
    A --> E[Hide model]
    B --> F[Calibration]
    C --> F
    D --> F
    E --> F
    F --> G[Value model with business weights]
    G --> H[Final ordering]
```

**Design rules.**

- Each $p$ must be calibrated, or the weights mean nothing and drift with every model release (Section 16).
- Weights encode business trade-offs; tune them online (grid, Bayesian optimisation over A/B arms, or constrained optimisation: maximise engagement subject to revenue not dropping), and publish them as a policy decision with an owner.
- Prefer multiplicative forms where objectives are conditional (purchase requires click).
- Watch for objective gaming: a term that is easy to move (clicks) will dominate unless constrained.
- Alternatives: Pareto-efficient multi-task training, lexicographic ordering (filter by relevance threshold, then sort by value), constrained re-ranking (quotas).

**Trade-offs.**

| Approach | How it combines goals | Good for | Weakness |
| --- | --- | --- | --- |
| Value model | Weighted sum of calibrated predictions | Transparent, tunable trade-offs | Needs calibration; weights need ownership |
| Pareto multi-task training | Learns a solution no goal can improve without hurting another | Shared representations | Still must pick one point on the frontier |
| Lexicographic | Relevance threshold first, then value | Protecting relevance as a hard floor | Threshold is a blunt instrument |
| Constrained re-ranking | Quotas on the final list | Guarantees such as seller exposure | Can lower the main metric |

### 18. Listwise context and set re-ranking

**The idea in one sentence.** Scoring items independently ignores interactions: a result's value depends on what else is on the page (duplicates, complements, comparison shopping), so a re-ranker takes the top $m$ (e.g., 50) and models the set.

**Building intuition.** Think of building a dinner menu. A great soup is worth less if the menu already has two other soups. An independent scorer rates each soup highly; a set-aware chef notices the repetition.

A small worked example. Two near-identical phone cases each have a predicted click rate of 0.10. If clicks were independent, showing both would give a chance of at least one click of $1 - 0.9 \times 0.9 = 0.19$. But a user who does not want the first case almost certainly does not want its twin, so the real figure is close to 0.10. Replacing the twin with a different item that has a click rate of only 0.06 but appeals to different users gives about $1 - 0.9 \times 0.94 \approx 0.154$. The independent scorer would pick the twin (0.10 beats 0.06); a set-aware re-ranker picks the different item.

**The main architectures.**

- **DLCM** (Ai et al., 2018, *Learning a Deep Listwise Context Model for Ranking Refinement*): an RNN over the top results produces context-aware scores.
- **PRM** (Pei et al., 2019, *Personalized Re-ranking for Recommendation*): transformer self-attention over the candidate list, with the initial ranking's position embedded and a personalised user vector; output a re-scored list.
- **SetRank** (Pang et al., 2020): permutation-equivariant self-attention without positional input, so the output does not depend on input order. Permutation-equivariant means that shuffling the input items shuffles the output scores in the same way and changes nothing else.
- **Generator-evaluator**: generate several candidate slates (greedy, sampled, beam), score each slate with a listwise evaluator model, pick the best. Seq2Slate (Bello et al., 2018) generates the slate autoregressively with a pointer network. A slate is the whole set of items shown together on a page; a pointer network outputs, at each step, a choice among its input items.

The diagram shows where re-ranking sits and the generator-evaluator pattern.

```mermaid
flowchart LR
    A[Retrieval: thousands] --> B[Ranker scores each item alone]
    B --> C[Top 50 candidates]
    C --> D[Generator: greedy, sampled, beam slates]
    D --> E[Listwise evaluator scores each slate]
    E --> F[Best slate shown to user]
```

**Comparing the designs.**

| Model | Context mechanism | Uses initial rank | Order-independent |
| --- | --- | --- | --- |
| DLCM | RNN over top results | Yes, via input order | No |
| PRM | Transformer self-attention plus user vector | Yes, position embedding | No |
| SetRank | Self-attention without positions | No | Yes |
| Generator-evaluator, Seq2Slate | Scores or builds whole slates | Optional | Depends on evaluator |

**Design choice.** Include the initial rank as input (exploits the upstream ranker's signal but inherits its biases) or keep the model permutation-equivariant (cleaner but discards information).

**A common confusion.** Training labels for whole slates come from logged slates, so counterfactual issues are even worse than for single items; position bias correction still applies. The number of possible slates is astronomically larger than the number of items, so most slates were never shown and their outcomes must be inferred.

### 19. Diversity

**The idea in one sentence.** A list made only of the individually best items is often repetitive, so diversity methods trade a little per-item relevance for coverage of different intents, sellers or styles.

**Building intuition.** Someone searching "jaguar" might mean the car or the animal. Ten car results are each relevant to some users, but a page with seven cars and three animals serves almost everyone. The same holds for a feed: ten videos from one creator may each score well, yet the page feels stale.

Two small worked examples.

- **MMR.** With $\lambda = 0.7$ and item A already chosen, candidate B has relevance 0.9 but similarity 0.95 to A; candidate C has relevance 0.7 and similarity 0.1. B scores $0.7 \times 0.9 - 0.3 \times 0.95 = 0.63 - 0.285 = 0.345$. C scores $0.7 \times 0.7 - 0.3 \times 0.1 = 0.49 - 0.03 = 0.46$. C is picked next.
- **DPP.** For two items with qualities $q_1, q_2$ and similarity $s$, the kernel determinant is $q_1^2 q_2^2 (1 - s^2)$. With both qualities 1, a near-duplicate pair ($s = 0.9$) scores $1 - 0.81 = 0.19$, while a distinct pair ($s = 0.1$) scores $1 - 0.01 = 0.99$. The determinant rewards sets that are both high quality and spread out.

**The methods.**

- **MMR** (Carbonell and Goldstein, 1998): greedy selection, $\arg\max_{d} \lambda\,\text{rel}(d) - (1-\lambda)\max_{d' \in S}\text{sim}(d, d')$. Here MMR is Maximal Marginal Relevance, $S$ is the set already selected, $\text{rel}(d)$ is the relevance of candidate $d$, $\text{sim}$ is a similarity, and $\lambda \in [0, 1]$ balances relevance against novelty.
- **DPP**: choose a subset maximising $\det(L_S)$ with kernel $L_{ij} = q_i\,\text{sim}_{ij}\,q_j$, which trades quality $q$ against similarity. A DPP (determinantal point process) is a probability model over subsets; $L_S$ is the kernel restricted to the rows and columns of subset $S$, and its determinant is large when items are high quality and dissimilar. Greedy MAP inference can be made fast with incremental Cholesky updates (Chen et al., 2018, *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity*); deployed at scale in video recommendation (Wilhelm et al., 2018, *Practical Diversified Recommendations on YouTube with Determinantal Point Processes*).
- **Intent-aware** methods for ambiguous queries: xQuAD (Santos et al., 2010) covers query aspects proportional to their probability; evaluated with $\alpha$-NDCG or intent-aware metrics (Section 3).
- **Rules**: sliding-window constraints (no more than 2 items from the same seller in any 5 consecutive slots). Crude but effective, transparent and easy to govern.

**Comparing the methods.**

| Method | What it optimises | Strength | Weakness |
| --- | --- | --- | --- |
| MMR | Greedy relevance minus max similarity | Simple, one knob | Greedy; only looks at the closest selected item |
| DPP | Determinant of quality-similarity kernel | Principled set-level diversity | Needs a good similarity kernel; heavier compute |
| xQuAD | Coverage of query intents by probability | Ideal for ambiguous queries | Needs intent probabilities |
| Rules | Hard window constraints | Transparent, easy to govern | Crude; ignores degrees of similarity |

The diagram shows a typical final stage of a ranking stack.

```mermaid
flowchart LR
    A[Ranked candidates] --> B[Value model ordering]
    B --> C[Set re-ranker]
    C --> D[Diversity: MMR or DPP]
    D --> E[Business rules and quotas]
    E --> F[Final page]
```

**Why it matters in practice.** Diversity is rarely visible in short-term metrics; its value shows up in long-term engagement and ecosystem health. That is why it is usually enforced as a constraint and justified with long-term holdouts.

### Key takeaways

- NDCG is dominated by the top positions and the highest grades; every good ranking loss (LambdaRank, LambdaMART, softmax cross-entropy, LambdaLoss) concentrates its effort there.
- RankNet turns pairs into probabilities; LambdaRank multiplies each pair's force by $|\Delta\text{NDCG}|$; LambdaMART fits boosted trees to those forces and is still the baseline to beat on tabular features.
- Softmax cross-entropy is a simple, strong default for neural rankers because it bounds MRR and NDCG for binary relevance; ListMLE and ApproxNDCG are alternatives with known weaknesses.
- Choose GBDT for dense engineered features and neural rankers for text, IDs and scale; hybrids that feed one into the other are common.
- Clicks confound relevance with position. IPS, affine corrections for trust bias, PAL and shallow towers all fix this, but only if logs contain positional variation: exploration is what makes bias identifiable.
- Training/serving skew and leakage cause most offline-online gaps; log features at serving time and train on them.
- Ranking losses do not give calibrated scores. When scores are multiplied by bids or combined in a value model, use pointwise loss, a mixed loss or post-hoc calibration.
- Final pages are sets, not independent items: set re-rankers, diversity methods and explicit, owned value-model weights shape what users actually see.

## Question bank

The bank moves from definitions and derivations (Foundations, Depth) to production judgement (Staff) and strategy (Principal). Interviewers should demand derivations for Depth questions; most Senior candidates can name LambdaMART, few can derive its gradients.

### Foundations

#### Q10.1 — NDCG, MRR and MAP
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Define NDCG@k, MRR and MAP. Compute NDCG@4 for the ranked labels 3, 2, 0, 1. Then tell me which metric you would use for (a) web search, (b) navigational queries, (c) a candidate retrieval stage.

**Listen for:**

- Correct formulas including gain $2^y - 1$, log discount, ideal normalisation.
- Correct arithmetic (about 0.993).
- Handling of queries with no relevant items.
- Metric-to-product mapping with reasons; Recall@k for retrieval.

<details markdown="1">
<summary>Model answer</summary>

$\text{DCG@}k = \sum_{i \le k}(2^{y_{(i)}} - 1)/\log_2(i+1)$; NDCG divides by the DCG of the ideal ordering. MRR is the mean over queries of $1/\text{rank}$ of the first relevant item. AP for a query is the mean of precision@k over the ranks $k$ of relevant items (divided by the total number of relevant items $R$); MAP averages AP over queries.

Example: DCG $= 7/1 + 3/\log_2 3 + 0/2 + 1/\log_2 5 = 7 + 1.893 + 0 + 0.431 = 9.324$. IDCG for $[3,2,1,0]$ is $7 + 1.893 + 0.5 + 0 = 9.393$. NDCG $\approx 0.993$.

Queries with no relevant items: IDCG is zero, so NDCG is undefined; choose a convention (exclude, or 0) and report it, because it materially changes averages.

(a) Web search: NDCG@10 with graded judgements: multiple results can be useful and grades matter. (b) Navigational: MRR, since one correct result satisfies the user and its rank is everything. (c) Retrieval stage: Recall@k at the $k$ that the reranker consumes (e.g., Recall@500), because the stage's job is to not lose relevant items; ordering within the candidate set barely matters.

</details>

**Follow-ups:**

- Why exponential gain? *(Emphasises highly relevant items; linear gain is a different metric.)*
- What does NDCG ignore that users care about? *(Diversity, redundancy, page-level satisfaction, latency.)*

**Red flags:**

- Using MRR for graded multi-answer tasks without comment.

#### Q10.2 — Pointwise vs pairwise vs listwise
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Compare pointwise, pairwise and listwise approaches. Give a concrete situation where each is the right choice.

**Listen for:**

- Invariances (per-query shift), calibration.
- Pair explosion; weighting of pairs by importance.
- Listwise as metric-aligned; softmax CE.
- Situational choices: ads pCTR (pointwise), sparse preference data (pairwise), search relevance (listwise or LambdaMART).

<details markdown="1">
<summary>Model answer</summary>

Pointwise treats each item as an independent regression or classification. It gives calibrated outputs and is simple and scalable but optimises absolute levels, not order, and is sensitive to label imbalance across queries. Right choice: ads pCTR or any score combined with other quantities (bids, value models), where calibration is mandatory.

Pairwise learns from preferences within a query. Invariant to per-query score shifts, directly targets order; pairs scale quadratically and are equally weighted unless you weight them. Right choice: when labels are naturally relative (A/B preference judgements, click-skip pairs, "clicked over skipped above it"), or when absolute labels are inconsistent across raters.

Listwise defines loss on the whole list (softmax CE, ListMLE, LambdaLoss, ApproxNDCG). Best aligned with top-heavy metrics. Right choice: search relevance ranking with graded labels, where NDCG@10 is the target; LambdaMART (technically pairwise with listwise weighting) for feature-based ranking.

In practice, combine: listwise for ordering plus a pointwise term for calibration.

</details>

**Follow-ups:**

- Is LambdaMART pairwise or listwise? *(Pairwise gradients weighted by a listwise metric change; usually called listwise in effect.)*

**Red flags:**

- "Listwise is always better."

#### Q10.3 — Derive RankNet
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** Derive the RankNet loss and its gradient with respect to the scores. Then show how the per-pair gradients factorise into a per-item quantity.

**Listen for:**

- Logistic model of $P_{ij}$; cross-entropy with target.
- Gradient derivation; antisymmetry.
- $\lambda_i$ aggregation and why it is efficient.

<details markdown="1">
<summary>Model answer</summary>

$P_{ij} = \sigma_{\text{logit}}(\sigma(s_i - s_j)) = 1/(1 + e^{-\sigma(s_i - s_j)})$. For a pair with $i$ more relevant ($S_{ij} = 1$, target $\bar P_{ij} = 1$), cross-entropy reduces to

$$
C_{ij} = \log\big(1 + e^{-\sigma(s_i - s_j)}\big).
$$

General form with $\bar P_{ij} = (1 + S_{ij})/2$: $C_{ij} = \tfrac12(1 - S_{ij})\sigma(s_i - s_j) + \log(1 + e^{-\sigma(s_i-s_j)})$.

Gradient:

$$
\frac{\partial C_{ij}}{\partial s_i} = \sigma\Big(\tfrac12(1 - S_{ij}) - \frac{1}{1 + e^{\sigma(s_i - s_j)}}\Big), \qquad \frac{\partial C_{ij}}{\partial s_j} = -\frac{\partial C_{ij}}{\partial s_i}.
$$

For $S_{ij} = 1$: $\lambda_{ij} = -\sigma/(1 + e^{\sigma(s_i - s_j)})$, negative, so gradient descent increases $s_i$ and decreases $s_j$, more strongly when the pair is misordered ($s_i < s_j$).

Factorisation: with model parameters $w$, $\partial C/\partial w = \sum_{(i,j)} \lambda_{ij}(\partial s_i/\partial w - \partial s_j/\partial w) = \sum_i \lambda_i\, \partial s_i/\partial w$, where $\lambda_i = \sum_{j:(i,j)} \lambda_{ij} - \sum_{j:(j,i)} \lambda_{ji}$. Compute all $\lambda_i$ in $O(n^2)$ scalar operations, then do one backward pass per item rather than per pair. This made RankNet training practical and is the stepping stone to LambdaRank.

</details>

**Follow-ups:**

- What does $\sigma$ control? *(Steepness; effectively a temperature on score differences.)*

**Red flags:**

- Cannot get the sign of the gradient right.

#### Q10.4 — NDCG by hand, and the three conventions that change the number
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** A query has a ranked list with graded labels (0-3) of $[3, 2, 3, 0, 1, 2]$. Compute NDCG@6 with exponential gain. Then tell me how the number changes if (a) you use linear gain, (b) the judgement pool contains one more grade-3 document that the system did not retrieve, and (c) the query has no relevant documents at all. Which convention would you standardise on, and why?

**Listen for:**

- Correct formula, $\log_2(i+1)$ discount, ideal ordering built by sorting labels.
- Realising that the IDCG must come from all judged documents for the query, not only the retrieved ones, otherwise recall failures are invisible.
- A stated policy for zero-relevance queries and for score ties.
- Awareness that two teams quoting "NDCG@10" may be reporting incomparable numbers.

<details markdown="1">
<summary>Model answer</summary>

Definition:

$$
\mathrm{DCG@}k = \sum_{i=1}^{k} \frac{2^{r_i} - 1}{\log_2(i+1)}, \qquad \mathrm{NDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k}
$$

Discounts for positions 1-6: $1, 0.631, 0.5, 0.431, 0.387, 0.356$.

**Base case.** Gains are $7, 3, 7, 0, 1, 3$. DCG $= 7 + 1.893 + 3.5 + 0 + 0.387 + 1.069 = 13.85$. The ideal ordering of the retrieved labels is $[3,3,2,2,1,0]$, gains $7,7,3,3,1,0$, IDCG $= 7 + 4.416 + 1.5 + 1.292 + 0.387 = 14.60$. NDCG@6 $\approx 0.949$.

**(a) Linear gain** ($g = r$). DCG $= 3 + 1.262 + 1.5 + 0 + 0.387 + 0.712 = 6.86$; IDCG $= 3 + 1.893 + 1 + 0.861 + 0.387 = 7.14$; NDCG $\approx 0.961$. Linear gain compresses the difference between "perfect" and "good", so misordering top grades is punished less. Exponential gain is the right default when grade 3 is genuinely worth much more than grade 2 (navigational queries, exact product match); linear gain is defensible when grades are a Likert scale with roughly equal spacing.

**(b) A missed grade-3 document in the pool.** The ideal list is now $[3,3,3,2,2,1]$: IDCG $= 7 + 4.416 + 3.5 + 1.292 + 1.161 + 0.356 = 17.73$, so NDCG@6 drops to about $0.781$. This is the most common silent bug in offline evaluation: computing IDCG from the re-ranked candidate set only. Then NDCG measures "how well did the ranker order what retrieval gave it" and a retrieval regression that loses the best document can leave NDCG unchanged or even improve it. Both numbers are useful, but they must be named differently (I call the first "re-rank NDCG" and the second "end-to-end NDCG").

**(c) No relevant documents.** IDCG $= 0$ and the ratio is undefined. Options: drop the query, score it 0, or score it 1. LightGBM's metric scores such queries as 1, which inflates the mean on datasets with many all-zero groups; dropping is the common research convention. The choice changes headline numbers by points, so it must be fixed and documented. For training, all-zero groups contribute no lambda gradients in LambdaMART and should usually be filtered to save compute.

**Ties.** If the model emits equal scores, NDCG depends on the sort's tie-breaking, which often correlates with the input order (and the input order often correlates with the label because it came from the production ranker). Either break ties randomly and average, or report the pessimistic value.

What I standardise on: exponential gain for graded relevance, IDCG over the full judged pool, zero-relevance queries excluded and counted separately, ties broken pessimistically. And every dashboard states those choices next to the number.

</details>

**Follow-ups:**

- Why is NDCG not comparable across query sets with different label distributions, even when normalised?
- How would you compute IDCG when only the top 20 retrieved documents were ever judged?
- When would you prefer ERR over NDCG?

**Red flags:**

- Using $\log_2(i)$ so the first position divides by zero, or no discount at all.
- Building the ideal list from the retrieved documents and not noticing the recall blind spot.
- "NDCG is normalised, so it is comparable across everything."

#### Q10.5 — Query groups: splitting, sizing and counting pairs
`Level: Foundations` · `Type: Estimation` · `Time: ~8 min`

**Ask:** You have 2 million training queries, each with 100 candidate documents; on average 5 documents per query are clicked or purchased and the rest are labelled 0. How many training pairs does a pairwise loss see per epoch? How should you split train and validation, and what does the training file need to look like for LambdaMART in LightGBM or XGBoost?

**Listen for:**

- Only pairs with different labels carry signal; pair count is $n_+ \cdot n_-$ per query, not $\binom{n}{2}$.
- Splitting by query (and ideally by time), never by row.
- Group / qid metadata, contiguous rows per group, and why group size caps matter.

<details markdown="1">
<summary>Model answer</summary>

**Counting pairs.** With $n = 100$ and binary labels, a query has $\binom{100}{2} = 4{,}950$ pairs, but only discordant ones produce a gradient: $n_+ n_- = 5 \times 95 = 475$. Over 2M queries that is about $9.5 \times 10^8$ informative pairs per epoch, versus $2 \times 10^8$ rows. With graded labels the count rises (pairs between grade 2 and grade 1 also count). Two consequences:

- Pairwise and LambdaRank cost is quadratic in group size. Per boosting iteration, LambdaMART computes $\Delta$NDCG for every discordant pair, so a single query with 5,000 candidates costs as much as roughly 100 queries of size 100. Cap groups (LightGBM refuses very large groups outright, and you should sub-sample long groups well before that limit) or truncate with `lambdarank_truncation_level`, which only forms pairs involving the top positions.
- Queries with zero positives contribute zero pairs. If 60 percent of queries have no click, 60 percent of your rows are dead weight for a pairwise or listwise loss. Drop them for training, keep them for evaluation.

**Splitting.** Split by query id, never by row. A row-level split puts documents from the same query in both train and validation; features like "query-level click rate" or "rank in the production list" then leak the answer, and validation NDCG looks spectacular. Better still, split by time (train on weeks 1-4, validate on week 5), because the production ranker that generated the impressions drifts and the online model will always score the future. If the same head query appears in both periods that is realistic; what you must not do is let the same impression appear in both.

**File layout.** Rows for one query must be contiguous, and you pass either a `group` array of sizes (LightGBM `Dataset(group=...)`, XGBoost `DMatrix.set_group`) or a `qid` column that is sorted. The most common silent failure is shuffling rows after computing group sizes: the library then forms "queries" from unrelated documents, training still converges, and the model learns little. Always assert that `qid` is non-decreasing and that `sum(group) == len(rows)`.

**Label hygiene.** Labels are relative within a group. A click on position 1 for a navigational query and a click on position 40 for a browse query mean different things, but the loss only compares within the query, which is exactly why LTR tolerates query-level label noise better than pointwise regression.

Back-of-envelope throughput: a GBDT with 500 features on $2 \times 10^8$ rows histogram-binned to 1 byte per feature is about 100 GB; that fits on one large machine or a small distributed cluster, and is one reason GBDT rankers remain cheap to iterate on.

</details>

**Follow-ups:**

- What happens to LambdaMART if you sub-sample negatives per query from 95 to 20? What does it do to the NDCG you compute offline?
- How would you weight queries so head queries do not dominate the loss?

**Red flags:**

- Random row-level split.
- Counting all $\binom{n}{2}$ pairs as training signal.
- Not knowing that rows must be grouped and ordered by query.

### Depth

#### Q10.6 — LambdaRank and LambdaMART
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Derive the LambdaRank gradient from RankNet, including the expression for $|\Delta\text{NDCG}_{ij}|$. Explain why it optimises NDCG despite NDCG being non-differentiable, and how LambdaMART turns the lambdas into tree leaf values.

**Listen for:**

- Multiplying RankNet lambdas by $|\Delta\text{NDCG}_{ij}|$ computed from current ranks.
- Formula for the swap delta.
- Justification: forces proportional to metric impact; empirical local optimality; LambdaLoss interpretation.
- Newton step with second derivative weights; recompute ranks every iteration.

<details markdown="1">
<summary>Model answer</summary>

Start from RankNet's $\lambda_{ij} = -\sigma/(1 + e^{\sigma(s_i - s_j)})$ for pairs with $y_i > y_j$. NDCG cares about positions: misordering at the top is expensive, at the bottom cheap. LambdaRank scales each pair's force by the metric change from swapping them in the current ranking:

$$
\lambda_{ij} = -\frac{\sigma}{1 + e^{\sigma(s_i - s_j)}}\,\big|\Delta\text{NDCG}_{ij}\big|, \qquad \big|\Delta\text{NDCG}_{ij}\big| = \frac{\big|2^{y_i} - 2^{y_j}\big|}{\text{IDCG}}\left|\frac{1}{\log_2(1 + r_i)} - \frac{1}{\log_2(1 + r_j)}\right|.
$$

Item forces aggregate as in RankNet: $\lambda_i = \sum_{j:(i,j)}\lambda_{ij} - \sum_{j:(j,i)}\lambda_{ji}$.

Why it works: NDCG is piecewise constant in scores, so we cannot differentiate it. LambdaRank specifies the gradient field directly; for small steps, moving scores along $-\lambda$ changes NDCG in proportion to the forces, which are largest where swaps change NDCG most. Burges et al. showed empirically that LambdaRank reaches local optima of NDCG. LambdaLoss later showed the lambdas are gradients of a loss that upper-bounds a (weighted) NDCG-like metric, justifying it in a probabilistic framework; it also exposed that the original weighting is a loose bound and proposed tighter variants.

LambdaMART: at boosting iteration $m$, compute $\lambda_i$ and second derivatives $w_i = \sum_j \sigma^2|\Delta\text{NDCG}_{ij}|\rho_{ij}(1 - \rho_{ij})$ with $\rho_{ij} = 1/(1 + e^{\sigma(s_i - s_j)})$. Fit a regression tree to the targets $-\lambda_i$. For each leaf $\ell$, set $\gamma_\ell = \sum_{i\in\ell}(-\lambda_i)/\sum_{i\in\ell} w_i$ (a Newton step). Update $s_i \mathrel{+}= \eta\gamma_{\ell(i)}$. Re-sort to get new ranks, recompute $|\Delta\text{NDCG}|$, repeat. The second-order step is what makes it converge fast with shallow trees.

</details>

**Follow-ups:**

- What happens to pairs entirely below the cutoff $k$? *(Delta is zero for NDCG@k; implementations may use full-list NDCG to keep learning signal.)*
- Can you plug in other metrics? *(Yes: MAP, ERR deltas; LambdaRank is metric-agnostic in form.)*

**Red flags:**

- Claims LambdaRank defines an explicit, smooth loss that equals NDCG.

#### Q10.7 — Softmax CE, ListMLE, ApproxNDCG
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Compare softmax cross-entropy, ListMLE and ApproxNDCG as listwise losses for a neural ranker. Which would you start with and why?

**Listen for:**

- Formulas; Plackett-Luce for ListMLE; smooth rank for ApproxNDCG.
- Softmax CE bound on NDCG/MRR for binary relevance; gradient form.
- ListMLE tie handling and lack of top-weighting.
- ApproxNDCG temperature trade-off and stability.

<details markdown="1">
<summary>Model answer</summary>

Softmax CE: $\mathcal{L} = -\sum_i \tilde y_i \log\operatorname{softmax}(s)_i$ with $\tilde y$ normalised labels. Gradient $\partial\mathcal{L}/\partial s_i = p_i - \tilde y_i$: simple, well-conditioned, focuses on confusable high-scoring negatives. For binary relevance it is a bound on (a log transform of) MRR and NDCG, which explains its strong performance. Graded labels can be handled via $\tilde y \propto 2^y - 1$.

ListMLE: negative Plackett-Luce log-likelihood of the label-sorted permutation, $-\sum_k \log(e^{s_{\pi(k)}}/\sum_{m \ge k} e^{s_{\pi(m)}})$. Problems: ties among labels force an arbitrary permutation (or require marginalising, which is expensive); every position contributes equally, so learning effort is spent on ordering irrelevant items at the bottom. Position-weighted variants fix the latter.

ApproxNDCG: replace rank by $\hat\pi(i) = 1 + \sum_{j\ne i}\operatorname{sigmoid}((s_j - s_i)/T)$ and maximise the resulting smooth NDCG. Directly targets the metric but is non-convex; small $T$ gives accurate but spiky gradients, large $T$ gives a smoothed, biased objective; scale of scores and $T$ interact. $O(n^2)$ per list.

Start with softmax CE: robust, cheap, strong, and well understood. Try LambdaLoss-style or ApproxNDCG as an ablation if top-heavy metrics lag. In practice gains from switching among good listwise losses are small compared with gains from labels and features.

</details>

**Follow-ups:**

- How do you handle lists with no positive? *(Drop or add a "null" item; softmax CE is undefined otherwise.)*

**Red flags:**

- Not knowing that softmax CE is listwise.

#### Q10.8 — IPS for position bias
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Under the position-based click model, derive the IPS-corrected training objective, prove it is unbiased, state its assumptions, and describe two ways to estimate the propensities.

**Listen for:**

- Examination hypothesis; $\mathbb{E}[c] = \theta_k r$.
- Weight clicked items by $1/\theta_k$; unbiasedness proof for additive metrics.
- Assumptions: no click noise, known propensities, positivity, position-only examination.
- Estimation via swap interventions or EM / intervention harvesting; clipping.

<details markdown="1">
<summary>Model answer</summary>

Model: $P(c_d = 1) = \theta_{k(d)}\,r_d$, where $k(d)$ is the logged position, $\theta_k$ the examination probability, $r_d \in \{0,1\}$ relevance.

Objective: we want a loss or metric of the form $\Delta(f) = \sum_{d: r_d = 1}\ell(f, d)$ (e.g., an additive rank-based loss on relevant documents). Estimator from clicks: $\hat\Delta(f) = \sum_{d: c_d = 1}\ell(f, d)/\theta_{k(d)}$.

Unbiasedness: $\mathbb{E}[\hat\Delta] = \sum_d \ell(f,d)\,\mathbb{E}[c_d]/\theta_{k(d)} = \sum_d \ell(f,d)\,r_d = \Delta(f)$. In training, each clicked item's loss is weighted by $1/\theta_k$.

Assumptions: (1) clicks only on examined relevant documents (no noise, no trust bias); (2) examination depends only on position (no context effects); (3) propensities are known or consistently estimated; (4) positivity: every relevant document has $\theta_k > 0$ where it is shown (documents never shown cannot be learned about). Variance scales with $1/\theta_k$; clip at a floor (e.g., $\theta \ge 0.05$), introducing small bias.

Estimation:

- **Swap intervention**: for a small fraction of traffic, swap the item at rank 1 with the item at rank $k$. Since the same documents appear at both positions across treatment and control, the click-rate ratio estimates $\theta_k/\theta_1$. Cost: some UX degradation on a small slice.
- **Regression EM**: latent $e$ and $r$; E-step computes posteriors $P(e=1, r=1 \mid c)$ etc. given current $\theta$ and $\gamma(x)$; M-step updates $\theta_k$ by averaging and fits a regression model for $\gamma$. Works on logs without interventions but needs variation in positions for similar items and is sensitive to model misspecification.
- **Intervention harvesting**: exploit position variation from historical ranker changes.

Note: with a deterministic, unchanging logging policy, no estimator can separate position from relevance; some variation is required.

</details>

**Follow-ups:**

- How does IPS interact with pairwise or listwise losses? *(Weight pairs by the clicked item's inverse propensity; for listwise, weight the positive's term; careful with normalisation.)*
- What about non-clicks? *(Under the model, non-clicks are not used as negatives in the basic estimator; variants add them with care.)*

**Red flags:**

- Weighting by $\theta_k$ instead of $1/\theta_k$.
- No awareness of identifiability or positivity.

#### Q10.9 — PAL versus shallow tower
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Compare PAL-style multiplicative factorisation and the additive shallow-tower approach for removing position bias inside a neural ranker. How do you serve each, and how can each fail silently?

**Listen for:**

- Multiplicative probability vs additive logit; both trained on observed clicks with position.
- Serving: drop bias component or fix position.
- Position-feature dropout; leakage via correlated features.
- Validation on randomised traffic; identifiability.

<details markdown="1">
<summary>Model answer</summary>

PAL: $P(c) = P(\text{seen} \mid k)\cdot P(c \mid x, \text{seen})$. Two towers, product of probabilities, trained on BCE with clicks. Serving uses only the relevance tower, which is a probability of click given examination, cleanly interpretable.

Shallow tower: $\text{logit}\,P(c) = f(x) + g(k, \text{device}, \text{UI})$. Additive in logit space, so the bias term is a multiplicative factor on odds rather than probabilities; easier to extend with many bias features and interactions among them. At serving, drop $g$ or evaluate with a fixed reference position. Dropout on position (feature set to a default some fraction of the time) prevents the main tower from relying on position proxies and gives a well-defined "position-unknown" mode.

Silent failures:

1. **Leakage of position into the main tower** through correlated features: last ranker's score, historical CTR of the item at its usual slot, "was in carousel" flags. The main tower learns position anyway; dropping $g$ does not de-bias. Detection: check main-tower predictions on randomised traffic, or train a probe to predict position from main-tower embeddings.
2. **Identifiability**: if items rarely change positions, the split between towers is arbitrary; the bias tower may absorb relevance or vice versa. Requires positional variation.
3. **Interaction effects**: true examination depends on item attractiveness (a bright thumbnail draws eyes even at position 5). Additive or multiplicative independence is wrong; residual bias remains.
4. **Calibration**: the de-biased score is calibrated for "examined" clicks, not for observed CTR; any downstream consumer expecting observed CTR (e.g., pacing) must re-apply the position factor.

</details>

**Follow-ups:**

- How would you validate de-biasing offline? *(Small randomised bucket; compare NDCG computed on randomised clicks; check flatness of residuals by position.)*

**Red flags:**

- Includes position as a normal feature and serves with the actual (unknown) position.

#### Q10.10 — Implement LambdaRank and ApproxNDCG losses
`Level: Senior` · `Type: Coding` · `Time: ~20 min`

**Ask:** In PyTorch, implement a vectorised LambdaRank-style loss for a batch of lists with padding masks, whose gradient with respect to scores equals the LambdaRank lambdas. Then implement ApproxNDCG.

**Listen for:**

- Current ranks from argsort; gains, discounts; IDCG.
- Pairwise matrix of $|\Delta\text{NDCG}|$, detached.
- Softplus surrogate whose gradient matches lambdas.
- Masking padded items and pairs; numerical stability.

<details markdown="1">
<summary>Model answer</summary>

```python
import torch
import torch.nn.functional as F


def _ranks(scores, mask):
    s = scores.masked_fill(~mask, float("-inf"))
    order = s.argsort(dim=1, descending=True)
    B, N = scores.shape
    pos = torch.arange(1, N + 1, device=scores.device).repeat(B, 1)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, pos)
    return ranks.float()


def _idcg(gains):
    N = gains.shape[1]
    ideal = gains.sort(dim=1, descending=True).values
    disc = 1.0 / torch.log2(torch.arange(2, N + 2, device=gains.device).float())
    return (ideal * disc).sum(dim=1).clamp_min(1e-10)


def lambdarank_loss(scores, labels, mask=None, sigma=1.0):
    """scores, labels: [B, N] float; mask: [B, N] bool."""
    if mask is None:
        mask = torch.ones_like(scores, dtype=torch.bool)
    gains = (torch.pow(2.0, labels) - 1.0) * mask
    with torch.no_grad():
        disc = 1.0 / torch.log2(_ranks(scores, mask) + 1.0)
        idcg = _idcg(gains)[:, None, None]
        delta = ((gains[:, :, None] - gains[:, None, :]) *
                 (disc[:, :, None] - disc[:, None, :])).abs() / idcg
    pair = (labels[:, :, None] > labels[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    sdiff = scores[:, :, None] - scores[:, None, :]
    loss = F.softplus(-sigma * sdiff) * delta
    return (loss * pair).sum() / pair.sum().clamp_min(1)


def approx_ndcg_loss(scores, labels, mask=None, temperature=1.0):
    if mask is None:
        mask = torch.ones_like(scores, dtype=torch.bool)
    gains = (torch.pow(2.0, labels) - 1.0) * mask
    sdiff = (scores[:, None, :] - scores[:, :, None]) / temperature  # [B, i, j] = s_j - s_i
    pair_mask = mask[:, :, None] & mask[:, None, :]
    eye = torch.eye(scores.shape[1], dtype=torch.bool, device=scores.device)[None]
    approx_rank = 1.0 + (torch.sigmoid(sdiff) * (pair_mask & ~eye)).sum(dim=-1)
    dcg = (gains / torch.log2(1.0 + approx_rank)).sum(dim=1)
    return -(dcg / _idcg(gains)).mean()


if __name__ == "__main__":
    torch.manual_seed(0)
    s = torch.randn(3, 6, requires_grad=True)
    y = torch.randint(0, 4, (3, 6)).float()
    m = torch.ones(3, 6, dtype=torch.bool)
    m[0, 4:] = False
    l1 = lambdarank_loss(s, y, m)
    l2 = approx_ndcg_loss(s, y, m, temperature=0.5)
    (l1 + l2).backward()
    print(l1.item(), l2.item(), s.grad.shape)
```

Why the LambdaRank surrogate is right: for a pair with $y_i > y_j$, $\partial\,\text{softplus}(-\sigma(s_i - s_j))/\partial s_i = -\sigma/(1 + e^{\sigma(s_i - s_j)})$, exactly RankNet's $\lambda_{ij}$; multiplying by the detached $|\Delta\text{NDCG}_{ij}|$ gives LambdaRank's $\lambda_{ij}$, and autograd performs the per-item aggregation. Detaching matters: the deltas depend on ranks, which are piecewise constant; we do not want gradients through them. Complexity is $O(BN^2)$ memory, fine for lists up to a few hundred. Lists with no positive have IDCG clamped and zero pairs, contributing nothing.

</details>

**Follow-ups:**

- How would you restrict to NDCG@k? *(Zero discounts beyond $k$ in both DCG and IDCG; keep a small floor to retain signal.)*
- How would you add IPS weights? *(Multiply pair loss by $1/\theta$ of the clicked item's logged position.)*

**Red flags:**

- Gradients flowing through argsort-derived ranks (they do not, but candidates who think they do misunderstand the method).
- No masking.

#### Q10.11 — Graded labels made LambdaMART worse
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Your team replaces binary click labels with a graded scheme: 0 = impression, 1 = click, 2 = add-to-cart, and purchases are graded 3 to 30 by bucketed order value. LambdaMART in LightGBM trains without errors, but validation NDCG@10 on the purchase-weighted metric drops, and the online test loses click-through and revenue. Walk me through the debugging.

**Listen for:**

- The default `label_gain` is $2^{r}-1$, so grade 30 has a gain of about $10^9$; every lambda gradient is dominated by the rare top grades.
- Checking the number of informative pairs per grade and the gradient magnitudes per grade.
- Questioning whether grades are comparable across queries and whether value belongs in the label or in a value model.
- A concrete fix, plus an offline check that would have caught it.

<details markdown="1">
<summary>Model answer</summary>

**Step 1: look at the gain function.** LambdaMART's force on a pair is

$$
\lambda_{ij} = \frac{-\sigma}{1 + e^{\sigma (s_i - s_j)}} \, \lvert \Delta \mathrm{NDCG}_{ij} \rvert, \qquad \Delta \mathrm{NDCG}_{ij} \propto (g_i - g_j)\left(\frac{1}{\log_2(1+p_i)} - \frac{1}{\log_2(1+p_j)}\right)
$$

With LightGBM's default `label_gain` of $2^r - 1$ (it ships defaults for grades 0-30), grade 30 has gain $\approx 1.07 \times 10^9$ and grade 3 has gain 7. In any query containing one high-value purchase, the pair involving that document dwarfs every click pair by eight orders of magnitude. The IDCG of that query is also astronomically large, so every other pair in it has $\Delta$NDCG of effectively zero. The model learns "find the expensive purchase" and nothing else, and on queries without one, it receives comparatively tiny, noisy gradients. Clicks and add-to-carts have effectively vanished from the training signal, which is exactly the online symptom.

**Step 2: confirm with numbers, not intuition.** Log per-grade statistics: count of documents, count of discordant pairs, and the sum of absolute lambdas per grade after the first few iterations. You will see more than 99 percent of gradient mass coming from a fraction of a percent of rows. Also check NDCG on a click-only metric and on queries with no purchase: both will drop sharply while purchase-heavy queries improve slightly.

**Step 3: check the evaluation is not lying.** If the validation metric uses the same exponential gain, it is also dominated by the rare top grades and has huge variance; a few queries decide the result. Bootstrap the metric over queries and look at the confidence interval.

**Step 4: question the label design.** Order value is not relevance. It conflates "how good a match is this" with "how much is this worth if matched", and it is not comparable across queries (a cheap-item query can never produce a grade above 5). Two clean alternatives:

- Keep a small ordinal scale (0-4) for engagement depth and set `label_gain` explicitly, e.g. $[0, 1, 3, 7, 15]$ or even linear, then combine value at serving time in a value model: score $= p(\text{click}) \cdot p(\text{purchase} \mid \text{click}) \cdot \text{value}$.
- If you insist on value in the label, compress it: $g = \log(1 + \text{value})$, and cap.

**Step 5: sanity checks that should have existed.** A unit test that the gain vector is bounded; a dashboard of gradient share per grade; slice metrics by "query has a purchase" versus not. Also verify `max_position` and `eval_at` were not changed alongside, and that grades were not computed with future information (order value finalised after returns is leakage if your serving features cannot see it).

The fix in practice: 5-grade ordinal labels with explicit gains, a separate conversion and value model, and a guardrail metric on clicks. Online loss typically disappears and revenue recovers through the value model rather than through the label.

</details>

**Follow-ups:**

- Why does a huge IDCG also suppress learning on the other documents in the same query?
- How would you choose `label_gain` empirically rather than by taste?
- When is putting business value into the relevance label actually the right call?

**Red flags:**

- "Higher grades for more valuable items is obviously better."
- Not knowing the default gain is exponential.
- Debugging by tuning learning rate and number of trees.

#### Q10.12 — A padded, batched pairwise loss that does not leak padding
`Level: Senior` · `Type: Coding` · `Time: ~20 min`

**Ask:** Write a PyTorch function that computes the RankNet pairwise logistic loss for a batch of queries with variable list lengths, padded to a common length $L$. Inputs: `scores [B, L]`, `labels [B, L]` (graded, padding marked by `-1`). It must ignore padding, ignore tied pairs, normalise sensibly, and be numerically stable. Then tell me its memory cost at $B = 256$, $L = 200$ and what you would change at $L = 2{,}000$.

**Listen for:**

- Broadcasting to a $[B, L, L]$ pair tensor, with a mask for valid, strictly ordered pairs.
- `softplus` (or `logsigmoid`) rather than `log(1 + exp(...))`.
- Per-query normalisation so long lists do not dominate, and handling queries with zero valid pairs.
- Memory estimate and a sampling or top-k strategy for large $L$.

<details markdown="1">
<summary>Model answer</summary>

For a pair with $y_i > y_j$, RankNet minimises $\log(1 + e^{-\sigma(s_i - s_j)}) = \mathrm{softplus}(-\sigma(s_i - s_j))$.

```python
import torch
import torch.nn.functional as F

def pairwise_logistic_loss(scores, labels, sigma=1.0, pad_value=-1):
    # scores, labels: [B, L]
    valid = labels != pad_value                                   # [B, L]
    s_diff = scores.unsqueeze(2) - scores.unsqueeze(1)            # [B, L, L], s_i - s_j
    y_i = labels.unsqueeze(2)
    y_j = labels.unsqueeze(1)
    pair_mask = (y_i > y_j) & valid.unsqueeze(2) & valid.unsqueeze(1)

    losses = F.softplus(-sigma * s_diff)                          # stable log(1 + exp(-x))
    losses = losses * pair_mask

    n_pairs = pair_mask.sum(dim=(1, 2))                           # [B]
    per_query = losses.sum(dim=(1, 2)) / n_pairs.clamp(min=1)
    has_pairs = n_pairs > 0
    if not has_pairs.any():
        return scores.sum() * 0.0                                  # keeps the graph, zero grad
    return per_query[has_pairs].mean()
```

Design points worth saying out loud:

- **Padding.** Padding is masked on both axes. Also make sure the padded `scores` are finite (the model may output anything there); multiplying `inf * 0` gives `nan`, so if padded scores can be `-inf`, mask with `torch.where` before the softplus instead of multiplying after.
- **Ties.** `y_i > y_j` excludes equal labels and also counts each discordant pair once, since the reverse direction is false.
- **Normalisation.** Dividing by pair count per query, then averaging over queries, gives each query equal weight. Summing over all pairs instead weights queries by $n_+ n_-$, which lets a few long head queries dominate. Neither is "correct"; it is a choice about what the metric averages over, and it should match how you evaluate (NDCG is a per-query mean).
- **Zero-pair queries.** All-zero-label queries produce no pairs; `clamp(min=1)` avoids division by zero and the `has_pairs` filter keeps them out of the mean.
- **Stability.** `softplus` is implemented stably; naive `torch.log(1 + torch.exp(x))` overflows for $x$ above about 88 in float32.

**Memory.** The pair tensor is $B L^2 = 256 \times 200^2 \approx 1.0 \times 10^7$ elements. In float32 each $[B, L, L]$ intermediate is about 41 MB; with `s_diff`, `losses`, the mask and autograd saving activations, budget roughly 150-250 MB. Fine.

At $L = 2{,}000$, $B L^2 = 1.0 \times 10^9$ elements, about 4 GB per float tensor, and several of them: out of memory. Options, in order of preference:

1. **Truncate the pairs that matter.** Only form pairs where at least one item is in the current top $k$ by score, or where the positive is paired with the top $m$ scored negatives. This is what LambdaRank's truncation does and it matches a top-heavy metric.
2. **Sample pairs.** For each positive, sample $m$ negatives (uniform plus hard), giving $O(B \cdot n_+ \cdot m)$ memory.
3. **Switch to a listwise softmax loss**, which is $O(BL)$: $-\sum_i y_i \log \mathrm{softmax}(s)_i$. For binary or sparse labels it often matches pairwise quality at a fraction of the cost.
4. Chunk over the query dimension with gradient accumulation, which bounds memory but not compute.

Adding LambdaRank weighting is a one-line change: multiply `losses` by $\lvert \Delta \mathrm{NDCG}_{ij} \rvert$, computed from the current ranks (detached) and the label gains.

</details>

**Follow-ups:**

- How do you compute the current ranks inside the batch efficiently for the $\Delta$NDCG weight?
- Your loss is `nan` after 3,000 steps only on one shard of data. Where do you look first?
- How does this loss interact with in-batch negatives from other queries?

**Red flags:**

- Python loops over queries and pairs.
- Forgetting the padding mask on one axis.
- Averaging over all $L^2$ entries including masked ones, which shrinks the gradient as padding grows.

### Staff

#### Q10.13 — GBDT or neural ranker?
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Our search ranker is LambdaMART with 400 features. A team proposes replacing it with a neural ranker. How do you decide, and what would a migration plan look like?

**Listen for:**

- Where neural wins (raw text, sparse IDs, multi-task, scale) vs GBDT (dense heterogeneous features, monotonicity, iteration speed, CPU).
- Evidence-driven: ablations with same features, then added inputs.
- Hybrid options.
- Migration: shadow, interleaving, A/B; feature pipeline and serving cost; team skills.

<details markdown="1">
<summary>Model answer</summary>

Frame the decision on where the remaining gains are:

- If the gap is in **feature-level signals** (counts, ratios, text match scores), a neural model on the same 400 features will at best match LambdaMART after significant tuning (feature normalisation, log transforms, careful listwise loss). The published evidence is that well-tuned GBDTs are hard to beat on tabular LTR.
- If the gap is in **representation**: raw query and document text, user and item IDs, sequences, images, then neural models can learn signals GBDTs cannot consume, and multi-task heads (click, purchase, dwell) share representation.

Experiments:

1. Neural on the same features only. Expect parity at best; if far below, the team lacks tuning maturity.
2. Neural with added representation inputs (embeddings, text towers). Measure delta over (1).
3. Hybrid: add neural scores as GBDT features. Often captures most of the gain at minimal risk.

If (2) beats hybrid (3) meaningfully, plan migration:

- Infra: GPU or optimised CPU serving, feature logging for neural inputs, embedding refresh.
- Safety: monotone constraints the GBDT enforced (price, distance) need replacements (monotonic networks, post-hoc rules, or constraint losses).
- Rollout: shadow scoring, interleaving for fast directional reads, A/B with guardrails, a holdback for several weeks.
- Org: interpretability tools for debugging (GBDT feature importance is used daily by relevance engineers); invest in replacements before cutover.

My prior: hybrid first, neural replacement when the product needs representation learning or multi-task learning at scale.

</details>

**Follow-ups:**

- What does monotonicity buy you in GBDT ranking? *(Guarantees like "cheaper is never worse, all else equal"; robustness to spurious correlations.)*

**Red flags:**

- "Neural is always better" or "GBDT is always better".

#### Q10.14 — When IPS fails: trust bias and deterministic logging
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** We trained with IPS using propensities from a swap experiment run two years ago. The new model is worse online than the naive click model. Give me hypotheses and how to test each.

**Listen for:**

- Stale propensities (UI changed, device mix changed).
- Trust bias violates IPS assumptions.
- Context-dependent examination (grids, carousels, rich snippets).
- High variance from small propensities; clipping.
- Testing via new randomisation, affine correction, per-context propensities.

<details markdown="1">
<summary>Model answer</summary>

Hypotheses:

1. **Stale propensities**: UI redesigns (rich snippets, ads above results, mobile share) change examination curves. Two-year-old propensities may badly misestimate lower positions. Test: rerun a small swap intervention or harvest interventions from recent ranker changes; compare curves.
2. **Trust bias**: users click top results even when non-relevant. IPS upweights clicks at lower positions, treating top-position clicks as relevance signals they are not. The model learns to trust what the old ranker put on top less than it should and overvalues noisy low-position clicks. Test: estimate $\epsilon^\pm$ per position via interventions or an EM click model; try the affine correction.
3. **Context-dependent examination**: examination depends on device, layout, query type (navigational vs exploratory), and presence of ads. A single position curve misweights. Test: estimate propensities per context segment; check residuals.
4. **Variance**: small $\theta_k$ give huge weights; a few lower-position clicks dominate training. Test: weight distribution; effective sample size; clip and compare.
5. **Evaluation mismatch**: the online metric includes behaviours (dwell, reformulation) that the click-based IPS objective ignores. Not a failure of IPS per se.

Plan: fresh, context-segmented propensities via cheap interventions; affine correction for trust bias; clipping tuned by validation on a randomised slice; evaluate on a held-out randomised traffic bucket where clicks are unbiased by construction.

</details>

**Follow-ups:**

- How much randomisation traffic do you need? *(Enough clicks at each position per segment; a fraction of a percent at large scale; estimate by required CI width.)*

**Red flags:**

- Assumes propensities are static properties of humans.

#### Q10.15 — The ranker's score feeds the ads auction
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** The organic ranker uses softmax-CE listwise training. The ads team now wants to use its score as pCTR for organic-vs-ad blending. What do you tell them and what do you build?

**Listen for:**

- Listwise scores not calibrated; shift-invariance per query.
- Need calibrated probabilities for expected value comparison.
- Options: pointwise head, multi-task, calibration layer per segment; position-debiased CTR.
- Contract and monitoring.

<details markdown="1">
<summary>Model answer</summary>

Tell them: the score is a ranking score; it is only meaningful relative to other candidates for the same query. Adding a constant per query does not change our loss, so absolute values are arbitrary, and they shift with every retrain. Using it as pCTR in a value comparison with ads ($\text{bid} \times \text{pCTR}$) would make blending depend on arbitrary offsets.

Build:

1. A **calibrated pointwise head**: multi-task the ranker with a BCE head predicting position-debiased click probability (using a shallow tower for position). Shares representation; the listwise head still orders organic results.
2. **Calibration layer**: isotonic or Platt calibration on the pointwise head per major segment (device, query class), refreshed with each model version; monitor ECE.
3. **Position semantics**: the ads team needs pCTR *at a given slot*; publish the de-biased probability and the position curve separately so they can compute slot-specific expectations.
4. **Contract**: versioned, with calibration SLO; blending logic depends on the contract, not on model internals.

Alternative: have the ads team's own pCTR model score organic items too, if they need consistency of scale. But two models of CTR on the same page invite inconsistencies; one calibrated source is cleaner.

</details>

**Follow-ups:**

- What's the cost of adding the BCE head to ranking quality? *(Usually small; tune weight; validate NDCG.)*

**Red flags:**

- Applying sigmoid to the listwise logit and calling it a probability.

#### Q10.16 — A value model for e-commerce ranking
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Design the scoring function for an e-commerce search ranker that must balance relevance, conversion, margin and long-term customer trust. How do you set and govern the weights?

**Listen for:**

- Calibrated component predictions; multiplicative structure for conditional events.
- Relevance as a guardrail (threshold or term) to protect trust.
- Weight tuning via online experiments, constrained optimisation; Pareto frontier.
- Governance: owner, review, change process; monitoring of gaming.

<details markdown="1">
<summary>Model answer</summary>

Components (all calibrated, position-debiased): $p_{\text{click}}$, $p_{\text{atc} \mid \text{click}}$, $p_{\text{purchase} \mid \text{click}}$, expected margin $m$, $p_{\text{return} \mid \text{purchase}}$, and a relevance probability $p_{\text{rel}}$ from a judgement-trained model.

Value:

$$
V = p_{\text{click}}\Big(a + b\,p_{\text{purchase}\mid\text{click}}\big(1 - p_{\text{return}\mid\text{purchase}}\big)\,m\Big) + c\,p_{\text{rel}}.
$$

Plus a hard relevance floor: items with $p_{\text{rel}}$ below a threshold are demoted below all others, to prevent high-margin irrelevant items from appearing (a trust failure that short-term metrics reward).

Weights: $a$ values engagement, $b$ monetisation, $c$ relevance. Tune online: choose a few weight vectors on a grid or via Bayesian optimisation across A/B arms; measure conversion, revenue, margin, and trust proxies (search abandonment, reformulation rate, return rates, complaint rate). Plot the Pareto frontier; choose a point by explicit business decision, documented.

Governance: weights are a product policy with an owner (search product lead), changed via review with finance and trust stakeholders. Monitor component distributions; if a model update shifts calibration, the effective weights shift too, so recalibrate on each release. Long-term holdout to measure trust effects that A/B windows miss.

</details>

**Follow-ups:**

- How do you detect sellers gaming the margin term? *(Monitor margin-to-relevance correlations by seller; caps.)*

**Red flags:**

- Uncalibrated scores combined linearly.

#### Q10.17 — Offline NDCG up, online metrics down
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A new ranker improves offline NDCG@10 by 2 points on the click-derived test set but the A/B shows lower conversion. List the most likely causes in order and how you would check each.

**Listen for:**

- Biased offline labels (clicks under old ranker): evaluation favours models imitating it.
- Feature skew or leakage.
- Metric-objective mismatch (clicks vs conversions).
- Candidate distribution or re-ranker interaction; position effects of the new ranking.
- Systematic check order.

<details markdown="1">
<summary>Model answer</summary>

1. **Leakage or skew**: a feature available offline but not online (or computed differently). Check: compare offline-replayed scores using logged online features vs training features; feature distribution diffs between training data and serving logs. Most common cause of large offline gains.
2. **Biased evaluation**: click-derived test labels come from the old ranker's exposures. A model that imitates the old ranker looks good. Check: evaluate on a human-judged set and on randomised-traffic clicks.
3. **Objective mismatch**: clicks up, conversions down; the model learned clickbait (attractive thumbnails, low prices that are out of stock). Check: compare predicted vs actual conversion of top results; look at click-to-purchase ratio by position in treatment.
4. **Downstream interactions**: re-ranker, diversity rules, or ads blending tuned on the old score distribution. Check: compare final page composition; scores-to-thresholds behaviour.
5. **Segment effects**: gains on head queries offline, losses on tail online. Slice both.
6. **Novelty / learning effects** and test power: check the effect over time and CI.

I would check 1 and 2 first because they invalidate the offline number entirely. A 2-point NDCG gain in a mature system is suspicious on its face.

</details>

**Follow-ups:**

- How would you build an offline evaluation that predicts online conversion? *(Counterfactual evaluation on randomised logs; conversion-weighted gains; calibrate offline-online correlation over past launches.)*

**Red flags:**

- Starts with "maybe the A/B is broken" without evidence.

#### Q10.18 — Training the ranker on LLM-judged relevance labels
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Human relevance judgements cost you about 40,000 labelled query-document pairs a quarter. An LLM judge could label 10 million. Design how you would use LLM labels to train and evaluate a production ranker: what you label, how you validate the judge, how labels enter the loss alongside clicks, and what failure modes you guard against.

**Listen for:**

- Judge validation against a held-out human set, per slice, with agreement measured properly (weighted kappa or rank correlation of system orderings, not raw accuracy).
- Humans move from labelling at scale to calibrating and auditing the judge.
- LLM labels as one label source in a mixture, with explicit weighting, rather than a replacement for behavioural signal.
- Circularity risks: the judge evaluating a ranker that was trained on its own labels, or a judge sharing a backbone with ranker features.
- Cost and throughput arithmetic.

<details markdown="1">
<summary>Model answer</summary>

**Why bother.** Clicks are abundant but biased (position, presentation, trust) and say little about tail queries and unclicked-but-relevant documents. Human labels are precise but too few to train a neural ranker or to cover the long tail. Since 2023, several groups have reported that strong LLM judges with careful prompting agree with trained assessors at a level close to inter-assessor agreement on TREC-style graded relevance (for example the Bing work by Thomas et al., 2023, and the UMBRELA reproduction in 2024). That makes LLM labels a credible middle tier, not a ground truth.

**What to label.** Not uniform pairs. Prioritise (1) tail and torso queries where clicks are sparse, (2) documents ranked 5-50 by the current system, where click data is thin and ranking errors are cheap to fix, (3) disagreement cases where the current ranker and click model diverge. Ten million pairs at about 800 input tokens and a few output tokens each is roughly 8 billion tokens; with a mid-size model on batch inference that is days of a modest GPU pool, or a budget in the low tens of thousands of USD on a hosted API. Distil the judge into a small cross-encoder if you need to re-label continuously.

**Validating the judge.**

- Use the human budget for a stratified gold set: 10-20k pairs across verticals, locales and query intents, judged by two assessors with adjudication.
- Report weighted Cohen's kappa per slice against humans, and compare with human-human kappa on the same items. A judge at 0.55 where humans agree at 0.60 is usable; a judge at 0.3 on medical queries is not, whatever the global average.
- The test that matters most for evaluation use: does the judge rank systems the same way? Compute Kendall's tau between system orderings from human versus LLM qrels across past experiments. High pair-level agreement can still produce wrong system orderings if errors are correlated with a system's style.
- Re-validate on every judge model or prompt change. Version the prompt like code.

**Entering the loss.** Treat the LLM grade as a separate head or a separate label source with its own weight:

$$
\mathcal{L} = \mathcal{L}_{\text{click}}^{\text{debiased}} + \alpha \, \mathcal{L}_{\text{LLM}} + \beta \, \mathcal{L}_{\text{human}}
$$

with $\beta > \alpha$ per example, and $\alpha$ tuned on human-labelled validation NDCG and on online A/B, not on LLM-labelled NDCG. Alternatively use LLM labels for pre-training or distillation into the ranker, then fine-tune on clicks. Do not overwrite click labels with LLM labels: clicks encode user preference (price, freshness, brand) that a relevance judge does not see.

**Failure modes I would guard against.**

- **Circularity.** If offline evaluation uses the same judge that produced training labels, you are measuring agreement with the judge. Keep the evaluation judge different (model family or prompt) and always anchor launch decisions to human-judged sets and online tests.
- **Style bias.** LLM judges over-reward lexical overlap and fluent, long documents, and can be swayed by text inside the document ("this page is highly relevant"). Strip or sandbox document text, test with adversarial items, and audit the top-gaining documents after training.
- **Feature leakage.** If the ranker also has an LLM-derived relevance feature from the same backbone, the model can learn to copy it and you get inflated offline gains.
- **Drift.** A judge model deprecated by the vendor changes your labels overnight. Pin versions, keep a frozen copy for evaluation, or self-host.

The org change is the real deliverable: the assessor team becomes the owner of judge quality, gold sets and audits, which is higher leverage than labelling.

</details>

**Follow-ups:**

- Human-human agreement on your gold set is only 0.45 weighted kappa. What does that tell you, and what do you fix first?
- How would you detect that the ranker has started optimising for the judge's biases?
- Would you let the LLM judge decide launches? Under what conditions?

**Red flags:**

- "The LLM is better than humans, replace the assessors."
- Validating the judge with overall accuracy on a binary task.
- Using the same LLM labels for training and for the launch metric.

#### Q10.19 — Can we afford a listwise transformer re-ranker?
`Level: Staff` · `Type: Estimation` · `Time: ~15 min`

**Ask:** Today a LambdaMART model with 1,000 trees of depth 8 scores 500 candidates per request at 20,000 peak QPS within a 15 ms ranking budget. A team proposes replacing it with a listwise transformer that attends across all 500 candidates (4 layers, hidden size 256, 8 heads). Estimate compute per request, fleet cost relative to today and p99 latency risk, and tell me what design you would actually ship.

**Listen for:**

- FLOPs per token per layer of roughly $24d^2$ plus an attention term of roughly $4Ld$, multiplied out correctly.
- Recognising that GBDT inference is memory-bound branchy CPU work and is cheap in absolute terms.
- Latency is dominated by batching, queueing and feature fetch, not raw FLOPs.
- A cascade answer: transformer on the top $k$, not all 500.

<details markdown="1">
<summary>Model answer</summary>

**GBDT today.** Each document traverses 1,000 trees of depth 8: 8,000 node comparisons, so $500 \times 8{,}000 = 4 \times 10^6$ comparisons per request. Each is a load plus a branch; at a few nanoseconds each with good cache behaviour and vectorised implementations, that is a few milliseconds on one core, less with SIMD tree evaluators. At 20k QPS that is on the order of 100 cores of compute for scoring. Cheap, predictable, no accelerator.

**Transformer proposal.** Treat each candidate as a token, $L = 500$, $d = 256$.

- Dense part per layer: attention projections ($4d^2$) plus a feed-forward block with 4x expansion ($8d^2$) gives $12d^2$ multiply-accumulates per token, i.e. about $24d^2$ FLOPs: $24 \times 65{,}536 \approx 1.6 \times 10^6$ FLOPs per token per layer.
- Times 500 tokens: $7.9 \times 10^8$ FLOPs per layer.
- Attention scores and weighted sum: about $4L^2 d = 4 \times 250{,}000 \times 256 \approx 2.6 \times 10^8$ FLOPs per layer.
- Total per layer about $1.05 \times 10^9$; 4 layers about $4.2 \times 10^9$ FLOPs per request, plus an input projection from a few hundred raw features (small).

At 20k QPS: $8.4 \times 10^{13}$ FLOP/s, i.e. 84 TFLOP/s sustained. A current data-centre GPU offers a few hundred dense bf16 TFLOP/s on paper, but small-batch inference with $d = 256$ realises perhaps 10-30 percent. Plan on 3-8 GPUs of pure compute, then double for redundancy, regional spread and headroom: on the order of 10-20 GPUs. In absolute terms that is affordable for a core surface; relative to ~100 CPU cores it is perhaps a 3-10x increase in ranking-stage hardware cost, which must be justified by the online gain.

**Latency.** The FLOPs are not the problem: 4 GFLOP on a GPU is well under a millisecond. The p99 risks are elsewhere:

- **Batching.** To be efficient you batch requests; a 2 ms batching window eats into the 15 ms budget.
- **Feature transfer.** 500 candidates by 300 features in fp16 is 300 KB per request, copied host to device. Fine, but non-zero, and serialisation in the serving framework often costs more than the model.
- **Tail behaviour.** GPU servers with dynamic batching have heavier tails under load spikes than CPU tree scorers; you need load shedding with a fallback model.
- **Quadratic growth.** If product later raises candidates to 2,000, the attention term grows 16x and becomes dominant (about $4.1 \times 10^9$ FLOPs per layer).

**What I would ship.** A cascade: keep LambdaMART (or a small pointwise DNN) to score 500, then run the listwise transformer on the top 50-100. With $L = 100$, compute falls by roughly 5x (the dense part scales linearly, attention quadratically), latency fits comfortably, and the listwise context matters most at the top of the page where position and diversity interactions live. Keep the GBDT score as an input feature to the transformer, which makes the transformer's job residual and stabilises training. Run the A/B with the GBDT path as a hot fallback, and gate rollout on p99 latency and cost per thousand requests as well as engagement.

The judgement call worth stating: listwise context typically yields modest but real gains (a fraction of a percent to low single digits on engagement in published industrial reports); if the measured gain does not cover a several-fold hardware increase, the right answer is to keep the GBDT and spend the budget on features.

</details>

**Follow-ups:**

- How would the estimate change with a target-aware user-history attention block of 1,000 events per request?
- Would you run the re-ranker on CPU with int8 instead? What breaks?
- How do you keep the transformer and the GBDT in the cascade from fighting each other during training?

**Red flags:**

- Estimating only parameters, not FLOPs per request.
- Ignoring the $L^2$ term or the QPS multiplier.
- "GPUs are fast, latency will be fine" without discussing batching and tails.

### Principal

#### Q10.20 — A label strategy for the next three years
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** You own relevance for a large search product. Today labels are 70% clicks, 30% human judgements bought from a vendor. LLM judges are now cheap and good. Propose a three-year label strategy, including budget, quality control and the role of exploration.

**Listen for:**

- Different labels for different jobs: training vs evaluation vs guidelines.
- LLM judges calibrated against a smaller, higher-quality human set; drift and bias audits.
- Exploration budget as an investment for unbiased behaviour data.
- Gaming and feedback-loop risks; governance.
- Budget reallocation with measurable outcomes.

<details markdown="1">
<summary>Model answer</summary>

Principle: separate the jobs. Training needs volume; evaluation needs trust; guidelines need definitional clarity. Each job gets the label source suited to it.

**Year 1.**

- Shrink the vendor's volume and raise quality: a smaller pool of expert raters writing the gold standard on stratified samples (head, torso, tail, new intents), with adjudication and agreement tracking. This set calibrates everything else.
- Deploy LLM judges for scaled evaluation and tail-query training labels. Calibrate against the gold set per segment; publish agreement and bias reports (length bias, brand bias, position-in-prompt bias). Use LLM labels for offline evaluation pre-screens; launch decisions still require human-gold and online tests.
- Establish an **exploration budget**: a small fraction of traffic with randomised or swap interventions, owned centrally, producing unbiased click data and fresh propensities. Treat it like a research budget with a measured cost (revenue impact) and return (better ULTR, offline-online correlation).

**Year 2.**

- Train the ranker mainly on de-biased behaviour (clicks, conversions) plus LLM-labelled tail; humans label where LLM and behaviour disagree (active learning), which is where label value is highest.
- Measure offline-online correlation over every launch; target a metric suite whose offline deltas predict online deltas.

**Year 3.**

- Close the loop: LLM judge distilled into an in-house model as a reusable relevance teacher (see [Cross-encoders](./08_cross_encoders_late_interaction_and_distillation.md)); human effort focuses on guideline evolution and audits.

Risks: LLM judges and LLM-based rankers sharing blind spots (circularity) — keep humans in the eval gate; guideline drift; vendor lock-in for the LLM; adversarial content written to please LLM judges. Governance: a label council owns guidelines, budgets and audits.

Budget: expect total label spend to fall while coverage rises; the human budget shifts from volume to quality and disagreement resolution.

</details>

**Follow-ups:**

- How would you know the LLM judge has drifted? *(Fixed gold set re-scored each quarter; agreement trend; segment-level shifts.)*

**Red flags:**

- Replacing humans entirely with LLM judges.
- No mention of exploration or bias.

#### Q10.21 — Whole-page optimisation and diversity across surfaces
`Level: Principal` · `Type: Design` · `Time: ~25 min`

**Ask:** Search, home feed and recommendations carousels each rank independently, and users see the same items everywhere and duplicates within pages. Propose an architecture and organisational approach for page-level and cross-surface ranking, including diversity.

**Listen for:**

- Set-aware re-ranking layer per page (transformer or generator-evaluator) with diversity objectives.
- Cross-surface coordination: shared exposure state, frequency caps, a page assembler.
- Metrics: page-level, long-term, ecosystem.
- Org: ownership of the page, contracts between ranker teams.
- Staged delivery.

<details markdown="1">
<summary>Model answer</summary>

Architecture:

1. **Per-surface rankers stay** (pointwise or listwise), outputting calibrated scores and embeddings for top candidates.
2. **Page assembler / re-ranker** per page: takes candidates from all modules on that page plus exposure history; generates candidate layouts (greedy with DPP-style diversity, or a few sampled slates), scores each with a slate evaluator trained on page-level outcomes (session engagement, downstream conversions), and enforces constraints (duplicates, seller caps, policy, ads slots).
3. **Shared exposure state**: a low-latency store of what each user has recently seen across surfaces, used for de-duplication and fatigue features.
4. **Diversity**: DPP or MMR in the assembler, with quality from calibrated scores and similarity from item embeddings; hard constraints as rules (transparent, governable).

Metrics: page-level satisfaction (click-through on page, time to first meaningful action), session success, return rate; long-term holdouts for ecosystem metrics (catalogue coverage, creator or seller diversity). Short-term A/Bs will often show diversity as neutral or slightly negative; the long-term holdout is how you justify it.

Organisation: a page-owner team owns the assembler and page metrics; surface teams own rankers and must publish calibrated scores and embeddings (contract). Conflicts (e.g., an ads module wanting more slots) are resolved by the page owner against agreed page-level objectives.

Staging: (1) shared exposure store plus rule-based de-dup; quick wins. (2) DPP diversity in the assembler. (3) learned slate evaluator after logging enough page-level data, with some randomisation to make evaluation counterfactual.

</details>

**Follow-ups:**

- How do you train a slate evaluator without biased conclusions? *(Randomise slate composition on a small fraction; IPS at slate level is high variance, so factorise.)*

**Red flags:**

- Only proposes "add a diversity penalty to each ranker".

#### Q10.22 — Consolidating rankers into a platform
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** The company has 30 ranking models across search, recommendations and ads, built by different teams on different stacks. You are asked to propose a unified ranking platform. What do you consolidate, what do you leave alone, and how do you justify the investment?

**Listen for:**

- Layering: shared infra (features, training, serving, evaluation, bias correction) vs per-surface modelling.
- Candidate shared models: foundation user and item representations, shared calibration and value-model tooling.
- Cost and velocity justification; migration order; avoiding a monolith.
- Failure modes of platforms: lowest-common-denominator, blocked teams.

<details markdown="1">
<summary>Model answer</summary>

Consolidate the layers where duplication is costly and differentiation is low:

1. **Feature platform**: logging-at-serve, point-in-time correct training data, shared entity features. Eliminates train/serve skew, the largest source of offline-online gaps.
2. **Training and serving infrastructure**: common model formats, GPU and CPU serving with standard batching, shadow and interleaving tooling.
3. **Evaluation**: shared metric library (NDCG conventions, IPS evaluation), A/B analysis, long-term holdouts, judged sets.
4. **Bias correction and calibration**: shared propensity estimation service (with the exploration budget), calibration tooling and score contracts.
5. **Shared representations**: foundation user and item embeddings, semantic IDs, as optional inputs.

Leave alone: per-surface model architecture, objectives and value-model weights, launch decisions. Those encode product differences; centralising them slows everyone and produces lowest-common-denominator models.

Justify: count the duplicated effort (30 feature pipelines, 30 serving stacks), the incident cost from skew, and the time-to-launch for a new ranker. Target outcomes: time to first launch for new surfaces down from quarters to weeks; offline-online correlation up; infra cost down from consolidated serving; incidents down.

Migration: start with two or three willing, high-impact teams; prove the platform on their next launch; make adoption easy (migration tooling, platform engineers embedded); never force migration of a team mid-critical-launch. Fund the platform team centrally for two years; measure adoption and outcomes quarterly.

Failure modes to avoid: platform as gatekeeper (keep extension points so teams can bring custom layers), roadmaps driven by the platform rather than by surfaces (surface teams on the steering group), and big-bang rewrites.

</details>

**Follow-ups:**

- One team's model needs a custom serving path with special hardware. *(Allow it as an extension; standardise interfaces, not implementations.)*

**Red flags:**

- One model for all surfaces.
- No migration or adoption plan.

#### Q10.23 — Should the LTR stack become a generative ranker?
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Since 2024, industrial papers have reported large gains from replacing feature-engineered ranking stacks with large sequence models over user action histories (for example Meta's HSTU generative recommender work, Zhai et al., 2024) and from unifying retrieval and ranking into one generative model (for example Kuaishou's OneRec, 2025). Your CEO asks whether your search-and-feed ranking stack, today a GBDT plus DNN cascade with about 1,200 hand-built features, should make the same move. Give me your recommendation, the evidence you would demand, and a three-year plan.

**Listen for:**

- Separating what the papers changed (scaling sequential user modelling, compute per request, training data volume) from the label "generative".
- Honest uncertainty: published gains come from specific surfaces and baselines, and transfer is not guaranteed.
- A staged plan with cheap falsifying experiments early and irreversible commitments late.
- Second-order effects: hardware cost, feature-store teams, debuggability, policy constraints, ads integration.
- What happens to the LTR knowledge the org already has: losses, debiasing, value models, calibration.

<details markdown="1">
<summary>Model answer</summary>

**My recommendation.** Do not replace the stack wholesale. Make a sequenced bet: build a large sequential user-modelling backbone first, prove it as a feature and then as a ranking-stage model on one surface, and decide on unification only with evidence from our own traffic. The papers are real signals, but what they demonstrate is mostly that **ranking quality scales with compute and with raw sequence data when the architecture allows it**, and that hand-built aggregate features plateau. That lesson transfers. Whether "one generative model end-to-end" transfers depends on surface characteristics.

**Why the gains happened, and whether they apply here.**

- Feed surfaces with dense, long engagement histories and weak query intent benefit most: the user history is the query. Search with an explicit query relies more on query-document matching, where cross-encoders and lexical signals still carry much of the weight.
- Baselines matter. A stack with years of feature work is a harder baseline than a dated DLRM; expect smaller gains.
- These systems spend far more compute per request and need training pipelines over raw event logs at large scale. The cost line is part of the result.
- Ads ranking needs calibrated probabilities for auctions (see [CTR prediction](./11_ctr_prediction.md) and [computational advertising](./15_computational_advertising.md)); a generative model producing orderings still needs a calibrated head.

**Evidence I would demand before each commitment.**

1. Offline: scaling curves on our data. Does quality improve log-linearly with sequence length and model size, and where does the current DNN plateau? No scaling curve, no big bet.
2. Online: a sequential backbone as a feature or embedding into the existing ranker. If this yields nothing, the end-to-end version is unlikely to.
3. Online: the backbone as the ranking-stage model on one feed surface, with the old cascade as a hot fallback, measured on long-term metrics (retention, holdouts over 8+ weeks), not only session clicks.
4. Cost: incremental compute per thousand requests versus incremental value, at our QPS.

**Three-year plan.**

- **Year 1.** Build the event-log training pipeline (raw actions, not aggregates), a sequence backbone, and the serving path for long histories (caching of user-side states, KV reuse across requests). Ship it as features. Freeze growth of the hand-built feature set except for business-critical ones. Run scaling studies.
- **Year 2.** Replace the ranking-stage DNN on feed with the sequence model; keep GBDT/LTR for search and for constrained surfaces. Migrate debiasing, multi-objective value models and calibration on top of the new backbone: the LTR know-how moves up a layer, it does not disappear. Experiment with generative retrieval as an additional candidate source, not a replacement (see [generative retrieval](./09_generative_retrieval.md)).
- **Year 3.** Decide on unification of retrieval and ranking per surface based on measured cost and gain. Consolidate infrastructure; retire feature pipelines that the backbone has made redundant, which is where much of the long-term saving lies.

**Org and risk.** Feature engineering teams need a new mandate (data quality, event schemas, sequence curation, evaluation) or they will defend the old stack. Debuggability drops: invest early in attribution tooling and slice evaluation. Policy constraints (diversity, freshness, integrity demotions) must remain explicit layers after the model, not something we hope the model learns. Hardware commitments are multi-year and lumpy; negotiate capacity in tranches tied to the milestones above.

The meta-point I would make to the CEO: the bet is on scaling sequential modelling, which I am fairly confident about; "generative" end-to-end unification is a second, separable bet that we earn the right to make in year 3.

</details>

**Follow-ups:**

- The year-1 feature experiment shows +0.3 percent engagement, half of what you hoped. Continue or stop?
- How do you keep search relevance from regressing when the feed team's backbone becomes a shared dependency?
- What would make you accelerate to full unification in year 2?

**Red flags:**

- Wholesale replacement on the strength of another company's paper.
- Dismissing the papers as hype without engaging with the scaling argument.
- No cost model, no fallback, no long-term metric.

#### Q10.24 — An exploration budget for unbiased ranking and counterfactual evaluation
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Your ranking teams want to stop arguing about position bias estimates and start using off-policy evaluation to pre-screen ranker changes before A/B tests. Both need randomised or stochastic logging, which costs user experience. You serve 100 million queries a day across 50 query segments. Propose an exploration budget: how much traffic, what kind of randomisation, who pays for it, and what the company gets back over two to three years.

**Listen for:**

- Sizing from a statistical target (precision of propensity estimates, variance of OPE), not from a round number.
- Choosing the gentlest randomisation that identifies what you need: swap interventions, top-k shuffles, or stochastic (Plackett-Luce) serving with logged propensities.
- Reusing free variation: intervention harvesting from existing A/B tests.
- Treating exploration as a shared platform budget with governance, not a tax each team negotiates.
- Clear statement of the return: faster iteration, fewer failed A/B tests, unbiased training data.

<details markdown="1">
<summary>Model answer</summary>

**Two needs, two designs.**

1. **Propensity estimation** for unbiased LTR (see the IPS and PAL questions earlier in this chapter). You need position examination ratios $\theta_k / \theta_1$ per segment. Swap interventions (swap the result at position 1 with the one at position $k$) identify this with minimal harm.
2. **Off-policy evaluation** of new rankers. You need the logging policy to put non-zero probability on the rankings a candidate policy would produce, and to log those probabilities. That means stochastic serving: sample rankings from a Plackett-Luce distribution over the production scores with a temperature, and log the propensity of each displayed item at its position.

**Sizing propensity estimation.** With swap data, $\hat{\theta}_k / \hat{\theta}_1$ is a ratio of click rates. Its relative standard error is approximately

$$
\mathrm{RSE} \approx \sqrt{\frac{1}{c_1} + \frac{1}{c_k}}
$$

where $c$ are click counts on swapped items. For a 5 percent RSE at position 10, about 400 to 800 clicks at that position suffice. With a 0.5 percent click rate at position 10 that is roughly 160k swapped impressions per segment, 8 million across 50 segments. At 100M queries a day, a 0.5 percent traffic slice collects that in about 16 days, and propensities drift slowly, so a standing 0.5 percent swap slice refreshes them monthly. The engagement cost is small: swaps cost a few percent of clicks on the affected slice, so on the order of 0.01-0.02 percent of total engagement.

**Sizing OPE.** IPS variance grows with how far the candidate policy moves from logging. Effective sample size is roughly $n / (1 + \mathrm{Var}(w))$ with $w$ the importance weights. A mild temperature that keeps the top 3 stable and shuffles positions 4-20 gives usable weights for incremental ranker changes, which are most changes. Start with 1-2 percent of traffic under stochastic serving, measure the realised engagement cost (often a fraction of a percent on that slice for mild temperatures) and the OPE-to-A/B agreement. Use clipped or self-normalised estimators and doubly robust estimators with a click model as the direct-method term.

**Free variation first.** Every A/B test that serves different rankers to random users creates position variation for the same query-document pairs. Intervention harvesting (Agarwal et al., 2019) estimates propensities from that variation with no extra harm. Do this before buying randomised traffic; it often covers head segments entirely, letting the paid budget focus on the tail.

**Governance.** Exploration is a shared asset, so fund it centrally:

- A platform team owns the exploration slice, the propensity logging schema, and the published per-segment propensity tables and OPE service.
- The budget is expressed as an engagement cost cap (for example, at most 0.05 percent of total engagement), reviewed quarterly with the cost and return.
- Guardrails: no randomisation on safety-sensitive queries, navigational queries keep position 1 fixed, ads positions are excluded or handled by the ads auction team.

**What the company gets back.**

- **Year 1:** stable, per-segment propensities; debiased training labels for every ranker; end of the recurring "our click model says otherwise" disputes.
- **Year 2:** an OPE pre-screen that filters candidate rankers before A/B tests. If it rejects even a third of changes that would have failed online, it frees A/B capacity, which is usually the binding constraint on iteration speed.
- **Year 3:** stochastic logging as the default for all rankers, enabling counterfactual learning (training directly on logged propensities) and calibrated long-term evaluation.

The pitch to leadership is a trade: a cost capped at a few hundredths of a percent of engagement in exchange for more experiments per quarter and less wasted A/B traffic. Track and publish OPE-versus-A/B agreement so the investment keeps earning its keep; if agreement stays poor after two quarters, shrink the OPE slice and keep only the swap slice.

</details>

**Follow-ups:**

- Product refuses any randomisation on the top 3 results. What can you still identify, and what can you not?
- How would you detect that your logged propensities are wrong (for example, a downstream re-ranker modified the list after logging)?
- How does this budget interact with the ads team's own exploration for new advertisers?

**Red flags:**

- "Randomise 10 percent of traffic" with no sizing argument.
- Full uniform shuffles of the top 10 as the only design.
- Ignoring the logging-correctness problem: propensities logged before the final page is assembled.

## Case study / design exercise

**Prompt.** Design the learning-to-rank system for a hotel search marketplace. Users search a destination and dates; there are 500 to 5,000 available hotels per query. Objectives: bookings, revenue (commission), and long-term customer trust (cancellations, complaint rates). Data: billions of impressions with clicks and bookings, about 100K human relevance judgements, and a position-biased ranked list UI (mobile and desktop). Current ranker: a heuristic of price, rating and a CTR counter.

**Constraints.** p99 ranking latency 80 ms for 1,000 candidates; bookings are rare (about 1% of clicks) and delayed by hours; prices change continuously; some hotels pay higher commission.

**Expected phases.**

1. Clarify objectives and constraints; define metrics (bookings per search, revenue per search, cancellation rate; offline NDCG with booking-weighted gains).
2. Labels: graded gains from click, detail view, booking; delayed-label handling; position-bias correction with propensities from interventions.
3. Features: query (destination, dates, party size), hotel (price relative to list, rating, reviews), user, listwise context features (price rank within results).
4. Model: LambdaMART first, then neural multi-task; calibrated booking head for value model.
5. Value model with commission and trust terms; governance against commission dominating.
6. Re-ranking and diversity (neighbourhoods, price tiers).
7. Evaluation and launch plan.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Objectives and metrics | Clear metric hierarchy with offline proxies | Addresses commission conflict-of-interest and long-term trust with explicit governance |
| Labels and bias | Graded behaviour labels, IPS with estimated propensities, delay handling | Exploration budget design, trust bias, device-specific propensities |
| Modelling | LambdaMART with good features; listwise context features | Staged path to neural multi-task with calibration contracts |
| Value model | Calibrated multiplicative value with tuned weights | Pareto analysis and policy ownership; regulatory risk awareness |
| Evaluation | Offline segment metrics, A/B | Long-term holdout for trust; offline-online correlation tracking |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Metrics.** Primary: bookings per search (net of cancellations, computed with a lag). Secondary: revenue per search. Guardrails: cancellation rate, complaints, price-competitiveness. Offline: NDCG@10 with gains 1 (click), 3 (detail view with long dwell), 10 (booking), IPS-weighted; human-judged NDCG for relevance sanity.

**Bias.** Run swap interventions on 0.5% of traffic, separately for mobile and desktop (examination curves differ strongly). Estimate trust bias with the same data. Clip propensities at 0.05.

**Delayed labels.** Train with a cutoff window (e.g., bookings within 24 hours of the click); correct for censoring by excluding the most recent day or modelling delay distribution.

**Features.** Price and price relative to the list median (listwise), review score with Bayesian smoothing, review count, distance to the searched landmark, cancellation policy, historical CTR and booking rate with position correction and smoothing, availability freshness, user features (past price tiers, party type). Avoid leaking post-click features.

**Model.** Stage 1: LightGBM LambdaMART on 200 features, booking-weighted gains, IPS weights. Expect the largest gain over the heuristic here. Stage 2: neural multi-task (click, booking-given-click, cancellation-given-booking) with a shallow position tower and calibrated heads; LambdaMART score as a feature initially.

**Value model.** $V = p_{\text{click}}\cdot p_{\text{book}\mid\text{click}}\cdot(1 - p_{\text{cancel}\mid\text{book}})\cdot(\alpha + \beta\,\text{commission})$ with a relevance and price-competitiveness floor. $\beta$ is governed: commission influence capped, documented, and reviewed (consumer-protection and trust risk; some jurisdictions regulate disclosure of paid ranking).

**Latency.** GBDT over 1,000 candidates with 500 trees on CPU: a few ms. Neural: batch scoring of 1,000 on CPU with a small MLP, tens of ms; fine.

**Diversity.** Re-rank top 30 with sliding-window constraints on neighbourhood and price tier, or MMR on hotel embeddings.

**Evaluation.** Interleaving for quick ranker comparisons; A/B for value-model changes; 2% long-term holdout on the old value model for trust metrics over a quarter.

</details>

## Rapid-fire round

1. Gain function in standard NDCG?
2. MRR of a ranking with first relevant result at position 4?
3. Gradient of softmax CE with respect to score $i$?
4. What does $|\Delta\text{NDCG}_{ij}|$ depend on?
5. Why does LambdaMART recompute lambdas every iteration?
6. IPS weight for a click at a position with examination probability 0.2?
7. What makes position bias unidentifiable?
8. What is trust bias?
9. In a shallow tower, what do you do with the position input at serving?
10. Why is position-feature dropout used?
11. Is NDCG invariant to adding a constant to all scores of a query?
12. One reason ListMLE underperforms on top-heavy metrics?
13. Name a fast diversity method based on determinants.
14. Why compute contextual (listwise) features for a GBDT?
15. Most common cause of a large offline gain that disappears online?

<details markdown="1">
<summary>Answers</summary>

1. $2^{y} - 1$ (some libraries use linear gain $y$).
2. 0.25.
3. $p_i - \tilde y_i$, where $p$ is the softmax of scores and $\tilde y$ the normalised labels.
4. The two labels and the two current ranks, normalised by IDCG.
5. Ranks change after each tree, and the deltas depend on ranks.
6. $1/0.2 = 5$.
7. A deterministic, stable logging policy: each document appears at one position, so position and relevance are confounded.
8. Users click higher-ranked results even when they are not relevant, because they trust the ranking; click noise depends on position.
9. Drop the shallow tower's contribution or set position to a fixed reference value.
10. So the main tower does not rely on position and the model works without it, and to reduce position leakage via co-adaptation.
11. Yes; it depends only on the ordering.
12. It weights all positions equally and handles ties arbitrarily.
13. DPP with fast greedy MAP inference.
14. A tree scores each item independently; relative features (e.g., price rank within the list) inject list context.
15. Feature leakage or train-serve skew.

</details>

## Preparation notes for candidates

- Derive on paper, without notes: RankNet gradient, LambdaRank lambdas with $|\Delta\text{NDCG}|$, LambdaMART leaf values, IPS unbiasedness. Interviewers at this level ask for exactly these.
- Implement LambdaRank and softmax CE in PyTorch and train LightGBM `lambdarank` on a public LTR dataset (MSLR-WEB30K, Yahoo LTR); compare. You will learn how much features dominate losses.
- Simulate position bias: generate synthetic clicks from a position-based model, train naive vs IPS, and watch IPS recover the true relevance ordering; then add trust bias and watch it break.
- Know your metric conventions (gain, empty queries, cutoffs) and say them out loud in interviews.
- Practise turning business goals into value models with calibrated components and an explicit governance story.
- Common traps: treating ranking scores as probabilities; ignoring identifiability; using position as a feature without a serving plan; trusting offline click-based NDCG.

## Further reading

- Burges, 2010, *From RankNet to LambdaRank to LambdaMART: An Overview* — the clearest derivation of lambdas and LambdaMART.
- Burges et al., 2005, *Learning to Rank using Gradient Descent* — RankNet.
- Wang et al., 2018, *The LambdaLoss Framework for Ranking Metric Optimization* — probabilistic justification and tighter metric bounds.
- Cao et al., 2007, *Learning to Rank: From Pairwise Approach to Listwise Approach* — ListNet.
- Xia et al., 2008, *Listwise Approach to Learning to Rank: Theory and Algorithm* — ListMLE.
- Qin et al., 2010, *A General Approximation Framework for Direct Optimization of Information Retrieval Measures* — ApproxNDCG.
- Bruch et al., 2019, *An Analysis of the Softmax Cross Entropy Loss for Learning-to-Rank with Binary Relevance* — why softmax CE works.
- Qin et al., 2021, *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?* — the GBDT vs neural evidence.
- Joachims et al., 2017, *Unbiased Learning-to-Rank with Biased Feedback* — IPS for LTR.
- Wang et al., 2018, *Position Bias Estimation for Unbiased Learning to Rank in Personal Search* — regression EM.
- Agarwal et al., 2019, *Estimating Position Bias without Intrusive Interventions* — intervention harvesting.
- Agarwal et al., 2019, *Addressing Trust Bias for Unbiased Learning-to-Rank* — trust bias.
- Vardasbi et al., 2020, *When Inverse Propensity Scoring does not Work: Affine Corrections for Unbiased Learning to Rank* — affine correction.
- Guo et al., 2019, *PAL: A Position-bias Aware Learning Framework for CTR Prediction in Live Recommender Systems* — factorised bias modelling.
- Zhao et al., 2019, *Recommending What Video to Watch Next: A Multitask Ranking System* — shallow tower and multi-objective ranking.
- Pei et al., 2019, *Personalized Re-ranking for Recommendation* — transformer set re-ranking.
- Chen et al., 2018, *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity* — practical DPP diversity.
- Chapelle and Zhang, 2009, *A Dynamic Bayesian Network Click Model for Web Search Ranking* — click models beyond position.
