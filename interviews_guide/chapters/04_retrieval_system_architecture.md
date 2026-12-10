---
title: "04 - Retrieval System Architecture"
tags: [interviews, retrieval, search, recommendation, ads, system-design, architecture]
---

# 04. Retrieval system architecture

[Contents](../README.md) | [Previous: Deep learning fundamentals](./03_deep_learning_fundamentals.md) | [Next: Lexical and learned sparse retrieval](./05_lexical_and_learned_sparse_retrieval.md)

> *Every stage of a funnel is a promise to the next one; most outages of quality are broken promises nobody wrote down.*

## Why this matters at Staff and Principal level

Almost every search, recommendation and ads system on the planet is the same shape: a corpus of $10^6$ to $10^{10}$ items, a request that must be answered in 50 to 300 milliseconds, and a model budget that can afford to score with its best model only a few hundred items. The multi-stage funnel is the engineering answer to that mismatch. A Senior engineer can draw the funnel. A Staff engineer can tell you *how much recall each stage is allowed to lose, why, and how they would measure it*. A Principal engineer can tell you which stage the organisation should invest in next year, what the funnel will look like when the corpus grows 10x, and which coupling between stages is silently capping the business metric.

This chapter tests systems thinking applied to learning systems. The candidate must reason about latency budgets with fan-out tail math, about recall as a quantity that only means something relative to a downstream ranker, about selection bias that flows backwards through the funnel into training data, and about cost as a first-class design constraint. Questions here are rarely about one model; they are about the contracts between models.

Where senior candidates plateau: they optimise each stage in isolation ("we improved retrieval recall@1000 by 8%") without asking whether the ranker can use the new candidates, whether the new candidates were ever exposed so that the ranker has a calibrated opinion of them, or whether the gain survives blending and business rules. They quote averages where tails matter. They treat "hybrid retrieval" as a fusion formula rather than as a portfolio decision with quotas, budgets and an owner.

The thing nobody tells you: in mature systems, the largest wins usually come from fixing the interfaces between stages (consistent features, exposure of new candidates, aligned objectives, quota policies) rather than from a better model inside any one stage.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Mechanism depth | Knows the stages and typical models for each | Quantifies recall and latency budgets per stage; knows fusion and indexing internals | Reasons about the funnel as one stochastic system; predicts second-order effects of changes |
| Trade-off reasoning | Picks a reasonable design | Justifies candidate counts, quotas and fusion choice with numbers and experiments | Frames trade-offs as portfolio and cost curves; knows where the marginal dollar or millisecond buys most |
| Measurement | Offline recall@K against labels | Recall against the downstream ranker; per-stage attribution; counterfactual logging | Designs org-wide funnel observability and an experimentation strategy for coupled stages |
| Production judgement | Handles caching and freshness at a basic level | Handles tail latency, partial failures, backfills, stage skew | Plans multi-year evolution, migration paths, build vs buy for indexes and serving |
| Influence | Owns a stage | Owns cross-stage contracts and their metrics | Sets the funnel strategy across search, recs and ads; aligns teams on shared infrastructure |

## Primer: what you must own

This primer explains how a large search, recommendation or ads system is put together: why it is split into a funnel of stages, how to budget recall, latency and cost across those stages, and how the pieces (candidate sources, fusion, sharded indexes, freshness, caching) fit together. It closes with the subtle parts that separate senior from Staff answers: how stages bias each other's training data, how to evaluate each stage honestly, and how to turn cost into a design input. Each section starts with the idea in one sentence, builds intuition with a small worked example, and only then introduces formulas, with every symbol defined where it appears.

### 1. The funnel and why it exists

**The idea in one sentence.** No model good enough to produce the final page is cheap enough to score every item, so systems use a chain of progressively more expensive models, each scoring fewer items than the one before.

**Building intuition.** Think of hiring for one job with 10,000 applicants. You do not interview everyone for a full day. A recruiter skims CVs for a few seconds each, a phone screen takes 30 minutes for the top 200, and only the top 10 get a full onsite. Each step is allowed to be crude, as long as it does not throw away the people the onsite panel would have loved.

Now the numbers. The cost of scoring $N$ items with a model whose per-item cost is $c$ is

$$
\text{Cost} = N c
$$

Here $N$ is the number of items scored and $c$ is the compute time to score one item. A modern ranker with a few hundred features and a deep cross network costs on the order of 10 to 100 microseconds of accelerator time per item; a cross-encoder or LLM-based ranker costs milliseconds. Take a corpus of $N = 10^8$ items and the cheap end of the ranker, 10 microseconds per item:

$$
10^8 \times 10^{-5}\ \text{s} = 1000\ \text{s}
$$

That is about 17 minutes of accelerator time for one request, against a budget of roughly 100 ms. Exhaustive scoring is impossible inside 100 ms. If instead retrieval cuts the pool to 1,000 candidates first, the ranker needs $1000 \times 10^{-5} = 0.01$ s, which is 10 ms and fits. The funnel trades a little expected quality for orders of magnitude of compute.

The diagram below shows the usual stages and how much each one shrinks the candidate set.

```mermaid
flowchart LR
    Q[Request and context] --> R[Retrieval - 100M to 10k]
    R --> P[Pre-ranking - 10k to 1k]
    P --> K[Ranking - 1k to 100]
    K --> B[Re-ranking and blending - 100 to 10]
    B --> U[Page shown to user]
```

**Typical shape.** The table gives the usual sizes, model families and per-item costs. "Amortised" means the cost per item averaged over the whole corpus; an approximate nearest neighbour (ANN) index, for example, never touches most items, so its cost spread across the corpus is tiny.

| Stage | Input size | Output size | Model class | Per-item cost |
|---|---|---|---|---|
| Retrieval | $10^6$ to $10^{10}$ | $10^3$ to $10^4$ | BM25, two-tower ANN, graph walks, rules | sub-microsecond amortised |
| Pre-ranking | $10^3$ to $10^4$ | $10^2$ to $10^3$ | small two-tower or tiny MLP, distilled from ranker | ~1 to 10 microseconds |
| Ranking | $10^2$ to $10^3$ | $10^1$ to $10^2$ | large DNN with cross features, multi-task heads | ~10 to 100 microseconds |
| Re-ranking / blending | $10^1$ to $10^2$ | page | listwise model, diversity, business rules, auction | page-level |

A few terms from the table: BM25 is the classic keyword-matching score ([Chapter 5](./05_lexical_and_learned_sparse_retrieval.md)); a two-tower model encodes query and item separately into vectors so item vectors can be precomputed ([Chapter 6](./06_bi_encoders_and_contrastive_learning.md)); "distilled from ranker" means the small model is trained to imitate the big ranker's scores; a listwise model scores the whole page together so it can trade off diversity and position effects.

**The key mental model.** Each stage is a *filter that is only required to keep the items the next stage would have liked*. Retrieval does not need to be precise; it needs to not lose the items the ranker would have placed at the top. Putting a mediocre item into the candidate set costs a little compute. Dropping a great item costs quality that no later stage can recover, because later stages never see it.

**A common confusion.** People often judge retrieval by its own ranking quality (for example, NDCG of the retrieval list). That is the wrong target. Order inside the retrieved set barely matters, because the ranker reorders everything. What matters is whether the right items are *in* the set.

### 2. Recall and precision budgets

**The idea in one sentence.** Every stage loses a few of the items the final ranker would have wanted, those losses multiply, so early stages must be tuned for recall and the loss at each stage should be budgeted and monitored like any other service level.

**Building intuition.** Imagine a perfect world where the ranker could score the entire corpus. It would produce some ideal top 10. The real system shows a page of 10 that has passed through retrieval and pre-ranking. If 8 of the 10 items shown are also in the ideal top 10, the funnel has recovered 80% of what the ranker would have wanted. The other two slots went to substitutes because the ideal items were dropped somewhere upstream.

**The formula.** Define $S^*_k$ as the final top-$k$ set the system would produce if the ranker could score the entire corpus. Each stage $i$ keeps a candidate set $C_i$. The *funnel recall* of the final page is

$$
\text{FunnelRecall}@k = \frac{|S_k^{\text{shown}} \cap S^*_k|}{k}
$$

Here $S_k^{\text{shown}}$ is the set of $k$ items actually shown, $\cap$ means "items in both sets", $|\cdot|$ counts items, and $k$ is the page size. In the example, $k = 10$ and the overlap is 8, so funnel recall is 0.8.

**How losses compound.** If stage losses were independent (they are not, but this is the right first approximation), the end-to-end recall is roughly the product of per-stage conditional recalls:

$$
R_{\text{e2e}} \approx \prod_i R_i, \qquad R_i = P(\text{item survives stage } i \mid \text{item in } S^*_k, \text{ survived stages } < i)
$$

Here $R_{\text{e2e}}$ is the end-to-end recall, $\prod_i$ means "multiply over all stages", and $R_i$ is the probability that an item the ranker wants survives stage $i$, given that it survived every earlier stage. "Conditional" matters: stage 2 is only judged on the items stage 1 let through.

Worked example: three stages each at 0.95 give $0.95 \times 0.95 \times 0.95 \approx 0.86$. Each stage looks fine on its own dashboard, yet the system loses about one in seven of the items it should have shown.

This is why the earliest stages must be recall-heavy and the latest stages precision-heavy.

**Budget the loss.** Treat the allowed loss like an error budget. For example, decide that retrieval may lose at most 5% of the ranker's top-50, and pre-ranking at most 3%. Together that caps the upstream loss at roughly $1 - 0.95 \times 0.97 \approx 8\%$. Then make those numbers monitored SLOs (service level objectives: targets with dashboards and alerts), so a regression in one stage is caught even when the end-to-end A/B metric moves too little to notice.

**Where precision fits.** Precision matters at the early stages only through cost: every useless candidate consumes ranker capacity. The precision budget of retrieval is effectively "the ranker can afford $K$ candidates"; the job is to maximise recall at that fixed $K$. In other words, retrieval is not asked "how many of your items are good?" but "given exactly $K$ slots, how many of the ranker's favourites did you include?"

**Why it matters in practice.** This framing turns vague debates ("is the new retriever better?") into a measurable question with a clear unit: recall of the ranker's top-$k$ at production depth. Section 10 shows how to measure it.

### 3. Latency budgets

**The idea in one sentence.** The whole request has a fixed time limit at the 99th percentile, and that limit must be divided up in advance among the stages, with explicit slack for the network and the unexpected.

**Building intuition.** A latency budget works like a household budget. If rent, food and transport are not given fixed amounts, whichever team spends first leaves nothing for the rest. In serving, the team that adds 20 ms to feature fetching quietly takes those 20 ms from the ranker.

Budgets are set at **p99**, the 99th percentile latency: 99% of requests must finish faster than this. Averages hide the slow requests that users actually notice, and at large traffic volumes 1% of requests is still millions of page views a day.

Typical end-to-end p99 budgets:

- Recommendation feed: 150 to 250 ms.
- Web search: 200 to 500 ms.
- Ads auctions: often 50 to 100 ms, because the ad server is itself a dependency of the page. The page cannot render its ad slots until the ad server answers, so the ad server gets only a slice of the page's own budget.

**A sample breakdown for a 200 ms p99 feed.** "Candidate feature hydration" means fetching the features of each candidate item (counts, embeddings, metadata) from feature stores before the models can score them.

| Component | p99 budget |
|---|---|
| Request parsing, user feature fetch | 15 ms |
| Retrieval (parallel sources, ANN) | 30 ms |
| Candidate feature hydration | 25 ms |
| Pre-ranking | 15 ms |
| Ranking | 50 ms |
| Re-ranking, blending, rules | 15 ms |
| Network and slack | 50 ms |

The rows add up to exactly 200 ms. Note two things. Ranking gets the largest single share, because it is where model quality pays off most. And a full quarter of the budget is network and slack: percentiles do not add up neatly (the p99 of a sum is not the sum of p99s), and the system needs room for retries, garbage collection pauses and noisy neighbours.

### 4. Fan-out math: tail amplification and parallel sources

**The idea in one sentence.** When a request waits for many servers at once, it is as slow as the slowest of them, so a rare slow event on one server becomes a common slow event for the whole request.

Two pieces of math every candidate must own.

**Fan-out tail amplification: building intuition.** Roll one die: the chance of a six is 1 in 6. Roll ten dice and wait to see whether *any* shows a six: that happens about 84% of the time. A sharded index is the same. Each shard is usually fast, but a query that must hear back from every shard almost always meets at least one slow one.

**The formula.** If a request fans out to $n$ shards and waits for all of them, and each shard independently exceeds latency $t$ with probability $p$, the request exceeds $t$ with probability

$$
P(\text{request slow}) = 1 - (1-p)^n \approx np \quad \text{for small } np
$$

Here $n$ is the number of shards, $p$ is one shard's probability of being slower than $t$, and $(1-p)^n$ is the probability that all $n$ shards are fast. The approximation $np$ holds only when $np$ is well below 1.

**Worked example.** With $n = 100$ shards and per-shard $p = 0.01$ (each shard's p99), the request exceeds that latency with probability $1 - 0.99^{100} \approx 1 - 0.366 = 0.634$, so 63% of the time. The shard p99 becomes roughly the request p37. (Here $np = 1$, so the simple $np$ approximation is already badly off; use the exact form.)

**Working backwards.** To keep request p99 at $t$, we need $1 - (1-p)^n \le 0.01$. Solving gives

$$
p \le 1 - 0.99^{1/n} \approx \frac{0.01}{n}
$$

For $n = 100$, that is $p \le 10^{-4}$: each shard must meet $t$ at its p99.99. Every tenfold increase in fan-out demands roughly one more "nine" from each shard.

**Mitigations**, in order of how often they matter:

1. **Hedged requests.** Send a backup request to another replica if the first has not answered by the shard p95. This costs ~5% extra load (only the slowest 5% of calls get a duplicate) and removes most of the tail, because both copies being slow is far less likely than one.
2. **Partial results with a deadline.** Return whatever has arrived when the deadline hits. This is acceptable for retrieval because recall degrades gracefully: missing one shard out of 100 loses about 1% of candidates, not the whole answer.
3. **Reduce fan-out** by using bigger shards or replica-level routing.
4. **Tied requests with cancellation.** Send to two replicas at once, and whichever starts work first tells the other to cancel.
5. **Micro-partitioning.** Cut data into many more pieces than machines, so pieces on a straggling machine can be rebalanced to others.

The diagram shows the scatter-gather pattern and where hedging and deadlines plug in.

```mermaid
flowchart LR
    Q[Query] --> S1[Shard 1]
    Q --> S2[Shard 2]
    Q --> S3[Shard 100]
    S3 -->|slow past p95| H[Hedged copy on replica]
    S1 --> M[Merge with deadline]
    S2 --> M
    H --> M
    M --> R[Top-K candidates]
```

**Parallel sources.** Retrieval sources (Section 5) run in parallel, so stage latency is the max over sources, which is dominated by the slowest source's tail. A single slow source (for example a graph walk with variable degree, where a popular node may have millions of neighbours) sets the stage p99. Give each source its own deadline and drop late sources rather than waiting. Losing one source for one request costs a little recall; waiting for it costs every request's latency.

### 5. Candidate sources and mixing

**The idea in one sentence.** No single retriever covers all user intents, so mature systems run a portfolio of retrievers in parallel and need a policy for how many candidates each one contributes.

**Building intuition.** Picture a shopping search for "Sony WH-1000XM5". An embedding retriever may return lots of similar noise-cancelling headphones but miss the exact model, because it matches meaning, not exact strings. A keyword retriever nails the exact model. For the vague query "something relaxing for a long flight", the keyword retriever finds little and the embedding retriever shines. For the home feed, with no query at all, the best candidates may come from "people who bought what you bought" co-engagement graphs. Each source has blind spots that others cover.

**The portfolio.**

- **Lexical** (BM25, learned sparse): exact match, rare entities, SKUs, names, out-of-domain queries. See [Lexical and learned sparse retrieval](./05_lexical_and_learned_sparse_retrieval.md).
- **Embedding** (two-tower, ANN): semantic match, personalisation, long-tail paraphrases. See [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md) and [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md).
- **Graph and collaborative**: item-to-item co-engagement ("users who engaged with X engaged with Y"), random walks (Pixie-style, after Pinterest's system that walks a user-item graph from the user's recent items), session-based neighbours. Strong for recommendations, cheap, and very fresh if built on streaming co-occurrence counts.
- **Rules and business**: followed creators, subscriptions, re-engagement, sponsored inventory, legally mandated items.
- **Trending / fresh / exploration**: popularity in a time window, new items needing exposure, explicit exploration slots.
- **Generative retrieval**: a sequence model decodes semantic IDs (short token codes that name items) directly; see [Generative retrieval](./09_generative_retrieval.md).

The diagram shows the sources feeding a mixer that hands one deduplicated set to the next stage.

```mermaid
flowchart LR
    U[Request] --> L[Lexical]
    U --> E[Embedding ANN]
    U --> G[Graph and co-engagement]
    U --> B[Rules and business]
    U --> T[Trending and exploration]
    U --> V[Generative retrieval]
    L --> M[Mixer: dedupe and allocate slots]
    E --> M
    G --> M
    B --> M
    T --> M
    V --> M
    M --> P[Pre-ranker]
```

**Mixing strategies.** Suppose the ranker can afford 1,000 candidates. How should they be split?

1. **Quota merge**: each source gets a fixed slot count (say lexical 300, embedding 400, graph 200, trending 100), dedupe, pass the union to the ranker. Simple, debuggable, and robust. Weakness: quotas are static and are rarely revisited, so they drift away from optimal as sources improve or traffic changes.
2. **Score fusion**: normalise scores and combine (RRF or weighted; see Section 6). Useful when the next stage is cheap or when the union is larger than the ranker budget.
3. **Learned candidate allocation**: a light model or bandit (an online learner that balances trying options with exploiting the best known one) decides per request how many slots each source gets based on context (query type, user tenure). A brand-new user might get more trending slots; a navigational query more lexical slots. This is where Staff candidates should land for mature systems.
4. **Let the ranker decide**: pass the union through a pre-ranker that is source-agnostic, with source id as a feature. This is the dominant pattern in large recommendation systems.

| Strategy | Adapts per request | Complexity | Main risk |
|---|---|---|---|
| Quota merge | No | Low | Stale quotas |
| Score fusion | Partly | Low to medium | Score scales not comparable |
| Learned allocation | Yes | Medium to high | Needs good counterfactual data |
| Ranker decides | Yes | Medium | Source-id feature bias, below |

**The thing nobody tells you.** Source-id as a ranker feature is both helpful and dangerous. It lets the ranker learn source quality, but it also memorises historical source mix and penalises new sources that have no exposure history. A new retriever arrives, its items carry a source id the ranker has never seen win, so they score low, rarely get shown, and never collect the clicks that would prove their worth. Give new sources a warm-up exposure budget: a guaranteed small share of impressions until the ranker has enough data to judge them fairly.

### 6. Hybrid retrieval and fusion

**The idea in one sentence.** When a lexical and a dense retriever each return a ranked list, you must combine them before the expensive stage, either by rank (RRF), by normalised score, by a learned model, or simply by taking the union and letting the reranker sort it out.

**Building intuition.** BM25 scores might range from 0 to 40; cosine scores sit in $[-1, 1]$. Adding them directly is like adding prices in yen to prices in dollars. You either convert both to a common scale (normalisation) or throw away the scores and use only positions in each list (rank fusion).

**Reciprocal Rank Fusion** (Cormack et al., 2009):

$$
\text{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \text{rank}_r(d)}, \qquad k \approx 60
$$

Here $d$ is a document, $r$ ranges over the retrievers, $\text{rank}_r(d)$ is the position of $d$ in retriever $r$'s list (1 for the top), and $k$ is a smoothing constant.

RRF is rank-based, so it needs no score calibration across retrievers whose scores live on different scales (BM25 is unbounded, cosine is in $[-1,1]$). The constant $k$ flattens the head: with $k = 60$, rank 1 gives $1/61$ and rank 10 gives $1/70$, so agreement between retrievers matters more than any single retriever's top position. Missing documents contribute zero (or a rank of list length plus one).

**Worked example.** Three documents, $k = 60$:

| Document | Lexical rank | Dense rank | RRF score |
|---|---|---|---|
| A | 1 | 20 | $1/61 + 1/80 \approx 0.0164 + 0.0125 = 0.0289$ |
| B | 5 | 5 | $1/65 + 1/65 \approx 0.0308$ |
| C | 1 | missing | $1/61 \approx 0.0164$ |

Document B, which both retrievers liked moderately, beats A, which one retriever loved. C, found by only one retriever, falls far behind. That is the "agreement matters" behaviour in numbers.

**Convex combination of normalised scores**:

$$
s(d) = \alpha \, \tilde s_{\text{dense}}(d) + (1-\alpha) \, \tilde s_{\text{sparse}}(d)
$$

Here $\tilde s_{\text{dense}}$ and $\tilde s_{\text{sparse}}$ are the dense and sparse scores after normalisation, and $\alpha$ between 0 and 1 is the weight on dense. Normalisation is min-max (rescale so the query's best score is 1 and worst is 0) or z-score (subtract the mean and divide by the standard deviation), done per query. For example, with $\alpha = 0.7$, a document with normalised dense 0.9 and sparse 0.2 scores $0.63 + 0.06 = 0.69$, while one with dense 0.4 and sparse 1.0 scores $0.28 + 0.30 = 0.58$.

Bruch et al. (2023) showed that tuned convex combination generally beats RRF in-domain and is more sample-efficient to tune, while RRF is a strong zero-shot default. Normalisation is per query and is sensitive to list depth, so a fixed $\alpha$ can behave very differently across query types. For instance, min-max over the top 10 and over the top 1,000 give the same document very different normalised values, because the minimum changes.

**Learned fusion**: a small model (GBDT, gradient-boosted decision trees, or MLP) over features such as each retriever's score, rank, presence flags, query length, query-type classifiers and document priors. Trained against the downstream ranker's labels or human relevance. This is the Staff answer for a mature system, because the optimal weight is query-dependent (navigational queries want lexical, vague exploratory queries want dense).

**Union then rerank**: often the simplest and best. If the reranker can afford the union of top-$K$ from each retriever, fusion only needs to decide *membership*, not order.

The decision tree below summarises when to use which.

```mermaid
flowchart TD
    A[Can the reranker afford the full union] -->|yes| B[Union then rerank]
    A -->|no| C[Have in-domain labels]
    C -->|no| D[RRF with k about 60]
    C -->|some| E[Tuned convex combination]
    C -->|plenty, varied query types| F[Learned fusion model]
```

| Method | Needs labels | Handles scale mismatch | Query-dependent weights |
|---|---|---|---|
| RRF | No | Yes, uses ranks only | No |
| Convex combination | A few, to tune $\alpha$ | Via per-query normalisation | No, single $\alpha$ |
| Learned fusion | Yes | Yes | Yes |
| Union then rerank | No extra | Not needed | Reranker handles it |

### 7. Index sharding and replication

**The idea in one sentence.** Sharding splits the index so each machine holds a manageable piece and answers fast, while replication copies each piece so the system can handle more queries per second.

**Building intuition.** A library with one enormous catalogue is slow to search. Split the catalogue across 50 librarians, each searching their own drawer at the same time, and each search is quick (that is sharding). If too many patrons queue up, hire several librarians per drawer, each with an identical copy (that is replication). Sharding buys latency and memory; replication buys throughput and fault tolerance.

**Two orthogonal axes.**

- **Document (horizontal) sharding**: split the corpus into $S$ shards; every query goes to every shard (scatter-gather); merge top-$K$ from each. Latency scales with shard size, tail scales with $S$ (Section 4).
- **Replication**: each shard has $R$ replicas; queries load-balance across replicas. Throughput scales with $R$.

**Capacity math.** If one replica of a shard handles $q$ QPS at target latency, and peak traffic is $Q$, then

$$
R \ge \frac{Q}{q} \ \text{plus headroom}, \qquad \text{total machines} = S \times R
$$

Here $q$ is the queries per second one replica can serve within the latency target, $Q$ is peak queries per second, and headroom is either N+2 (two spare replicas for maintenance and failure) or 30 to 50% extra. Worked example: $Q = 20{,}000$ QPS, $q = 500$ QPS per replica, so $R \ge 40$; with 30% headroom, $R = 52$. With $S = 10$ shards that is $10 \times 52 = 520$ machines.

**Term or cluster partitioning.** Instead of random document sharding, each shard can own a region of the vector space or a set of terms. This reduces fan-out (route queries to only the relevant partitions) at the cost of load imbalance (popular regions get hammered) and recall loss when routing misses (the right item sits in a partition the router did not pick). IVF-style routed sharding, where IVF (inverted file) clusters vectors around centroids and the query visits only the nearest clusters, is common for very large ANN deployments; see [Chapter 7](./07_ann_search_and_vector_indexing.md).

| Partitioning | Fan-out | Load balance | Recall risk |
|---|---|---|---|
| Document, random | All shards | Even | None from routing |
| Term or cluster, routed | Few shards | Uneven | Misses when routing is wrong |

**How many results to ask each shard for.** Per-shard top-$K'$ matters: to get global top-$K$ exactly from $S$ shards you need $K' = K$ from each, which is wasteful, since in the worst case all $K$ winners could sit on one shard. If documents are randomly assigned, the number of global top-$K$ items on one shard is approximately $\text{Binomial}(K, 1/S)$: each of the $K$ winners independently lands on a given shard with probability $1/S$. Its mean is $K/S$ and its standard deviation is about $\sqrt{K/S}$. Asking each shard for the mean plus a few standard deviations is enough:

$$
K' = \frac{K}{S} + c\sqrt{\frac{K}{S}}, \qquad c \approx 3 \text{ to } 4
$$

Here $c$ is how many standard deviations of safety margin to add. With this choice, a shard holds more than $K'$ global winners only very rarely, so the merge loses almost nothing.

**Worked example.** With $K = 1000$ and $S = 50$: $K/S = 20$, $\sqrt{20} \approx 4.5$, so $K' = 20 + 4 \times 4.5 \approx 38$ rather than 1000. That is a 26-fold cut in data each shard serialises, sends and the merger sorts.

### 8. Freshness and real-time indexing

**The idea in one sentence.** Rebuilding a big optimised index is slow, so systems pair a large periodically rebuilt base index with a small real-time index for recent changes and query both together.

**Building intuition.** A printed encyclopedia is reprinted once a year, but a newspaper insert brings the latest news each day. You read both and trust the insert when they disagree. A search index works the same way: the base index is the encyclopedia, the delta index is the insert.

**How fresh is fresh enough.** Freshness requirements differ by product:

| Product | Typical freshness need |
|---|---|
| News and social | seconds to minutes |
| E-commerce price and availability | seconds |
| Long-tail catalogues | hours tolerated |

**The standard architecture** is **lambda-style**: a large, optimised base index rebuilt periodically (daily or hourly), plus a small real-time delta index for new and updated items, queried together and merged. Deletes use tombstones (a bitmap filter checked at query time, one bit per item meaning "do not return this") because physically removing from most ANN graphs or compressed postings is expensive: an item in a graph index is wired to many neighbours, and compressed posting lists must be rewritten.

The diagram shows the two paths and the query-time merge.

```mermaid
flowchart LR
    S[Item updates stream] --> D[Real-time delta index]
    W[Full catalogue snapshot] --> B[Base index rebuilt hourly or daily]
    Q[Query] --> D
    Q --> B
    D --> M[Merge results]
    B --> M
    T[Tombstone bitmap] --> M
    M --> R[Fresh candidates]
```

When the base index is rebuilt, everything in the delta up to the snapshot time folds into it and the delta is cleared, so the delta stays small.

**Three freshness gaps to separate.** "The item is not showing up" can have three quite different causes:

1. **Index freshness**: how long until a new item is retrievable at all.
2. **Embedding freshness**: the item embedding needs content features (fine, available at upload) or engagement features (not available yet for new items; cold-start). A new video can be embedded from its title and frames immediately, but a "co-watched with" signal only exists after people watch it.
3. **Model freshness**: the query tower and item tower must be from the same model version. Mixing versions silently breaks dot-product compatibility. Each model version learns its own coordinate system; a query vector from version 2 dotted with item vectors from version 1 produces numbers that look plausible but mean nothing. No error is raised, only quality drops. Roll out new towers together, for example by building the new item index fully, then switching query traffic and index in one step.

### 9. Caching

**The idea in one sentence.** Caching reuses work across requests, which pays off enormously when many requests look alike (head queries in web search) and much less when every request is personal (a home feed).

**Building intuition.** A coffee shop that sells mostly lattes can pre-steam milk; one that makes a custom drink for every customer cannot. Search traffic has a few very common queries ("weather", "facebook") that make up a large share of volume, so caching their answers works well. A personalised feed is a custom drink for every user, so a whole-page cache almost never hits, but parts of the work (the user's embedding, their candidate list) can still be reused for a few minutes.

**Caches exist at several levels.**

| Cache | Key to value | Hit rate and use |
|---|---|---|
| Result cache | query to final page | high hit rate in web search for head queries, near zero in personalised feeds |
| Retrieval candidate cache | user to candidates | refreshed every few minutes, which turns retrieval into an offline or nearline job |
| Embedding cache | user to user embedding | computed once per session |
| Feature cache | entity to features | avoids repeated feature-store reads |

"Nearline" means computed shortly before it is needed by a background job, rather than on the request path (online) or in a daily batch (offline). Personalised systems often precompute candidates nearline for active users and only run real-time retrieval for the incremental part, such as items published in the last few minutes or signals from the current session.

The diagram shows where the caches sit on the request path, and the safety filter that must come after them.

```mermaid
flowchart LR
    Q[Request] --> RC[Result cache]
    RC -->|miss| EC[Embedding cache]
    EC --> CC[Candidate cache plus real-time delta]
    CC --> RK[Ranking with feature cache]
    RK --> F[Block and delete filter]
    RC -->|hit| F
    F --> U[Page]
```

**Correctness, not just speed.** Cache invalidation is a freshness and correctness problem: blocked or deleted items must be filtered after the cache, never only before it. If a creator is banned at 10:00 and a cached page from 09:58 still contains their post, only a filter applied at serve time stops it from being shown.

**Why head-query caching works.** Query result cache hit rate follows the query frequency distribution, typically Zipfian: the $r$-th most popular query has frequency roughly proportional to $1/r^{s}$, where $s$ is the exponent. With exponent near 1, caching the top 1% of distinct queries can cover 30 to 60% of traffic in web search, which is why head-query caching is so effective and why tail-query latency defines the capacity plan.

**Worked example.** Suppose peak traffic is 100,000 QPS and the cache covers 40% of it. The backend still serves 60,000 QPS, and those are the rare, long-tail queries that are hardest to answer and slowest to score. So the backend must be sized for the tail, not for the average: the cache lowers cost but does not let you skip planning for uncached traffic, and a cache flush (for example after a deploy) briefly sends all 100,000 QPS to the backend.

### 10. Stage consistency and selection bias

**The idea in one sentence.** Each stage learns only from what earlier stages let through, so the stages bias each other's training data, and unless you design against it the funnel slowly narrows onto what it already shows.

**Building intuition.** A restaurant critic who only ever eats at restaurants their friend recommends will form opinions only about those restaurants. Asked to rate a new place, they are guessing. Worse, if the friend then reads the critic's reviews to decide what to recommend next, the two reinforce each other and never discover anywhere new. Retrieval and ranking are the friend and the critic.

Each later stage is trained on data produced by the earlier stages: the ranker only ever sees labels on items that retrieval surfaced and the previous ranker showed. This creates four problems.

- **Sample selection bias** (the classic ESMM motivation; ESMM, Entire Space Multi-task Model, is covered in [Chapter 12](./12_cvr_and_multi_task_learning.md)): the ranker learns $P(\text{click} \mid \text{shown})$, the probability of a click given that the item was shown, but is applied to items that were never shown, including retrieval candidates far from historical exposure. Its predictions there are extrapolations.
- **Feedback loops**: retrieval trained on clicks learns to retrieve what the ranker showed; the ranker learns from what retrieval retrieved. Diversity collapses unless exploration is injected.
- **Objective misalignment**: retrieval optimised for clicks while ranking optimises for watch time or revenue. Retrieval then wastes budget on items the ranker will demote, for example clickbait that gets clicks but short watch time.
- **Feature skew between stages**: pre-ranker computes features differently from the ranker (say, a 7-day click count from a different pipeline with different lag), so distillation transfers a different function.

The diagram shows the feedback loop.

```mermaid
flowchart LR
    R[Retrieval model] --> C[Candidates]
    C --> K[Ranker]
    K --> S[Shown items]
    S --> L[Click logs]
    L -->|trains| R
    L -->|trains| K
    X[Exploration traffic] -.->|breaks the loop| S
```

**A small example of the damage.** Suppose 1,000 candidates are retrieved per request but only 10 are shown. The ranker's training labels come from those 10, which is 1% of what it scores at serve time. The other 99% of candidates, including every item a new retriever contributes, have no labels at all.

**Remedies.**

1. **Train retrieval and pre-ranking against the ranker's outputs**: distillation, or labels defined as "in ranker top-$k$". This aligns early stages with what the later stage actually wants (Section 2) instead of with sparse clicks.
2. **Log the full candidate set with ranker scores** for a sampled fraction of traffic, not only what was shown. This gives early stages labels on unshown items and powers the evaluation in Section 11.
3. **Use unexposed candidates as negatives with care**: an unshown item is not necessarily bad; it may simply have lost a close race.
4. **Inject exploration traffic**: a small share of slots for items the system is uncertain about, so the logs contain outcomes beyond the current policy.
5. **Keep one feature store for all stages**, so a feature means the same thing everywhere.

### 11. Evaluating each stage

**The idea in one sentence.** Judge an early stage by how many of the ranker's favourite items it recovers, then confirm end to end online, using ablations to learn what each source really adds.

**Building intuition.** If you want to know whether a talent scout is any good, check how many of the players the head coach would have picked appear on the scout's shortlist. Checking only against players who already made the team is biased, because those players were picked from earlier shortlists.

**Offline: recall against the downstream ranker.** Measure **recall against the downstream ranker**, not only against clicks. Procedure:

1. For sampled requests, take a large candidate pool: the union of all sources at large depth, say 10k.
2. Score all of them with the production ranker.
3. Define $S^*_k$ as the ranker's top-$k$ in that pool.
4. Compute the fraction of $S^*_k$ recovered by the stage under test at its production depth.

The diagram shows the procedure.

```mermaid
flowchart TD
    A[Sampled requests] --> B[Union of all sources at depth 10k]
    B --> C[Score all with production ranker]
    C --> D[Ranker top-k is the target set]
    A --> E[Stage under test at production depth]
    D --> F[Recall: share of target set recovered]
    E --> F
```

**Worked example.** With $k = 50$, suppose the new embedding retriever at its production depth of 500 returns 44 of the ranker's top 50. Its recall against the ranker is $44 / 50 = 0.88$. If the old retriever returned 41, the new one recovers 3 more of the ranker's favourites per request.

This metric directly answers "does this stage lose items the ranker wanted?" Complement with recall against engaged items (which suffers from exposure bias: users can only engage with what they were shown) and human-judged relevance for search.

**Online: A/B and per-stage diagnostics.** A/B test end to end, but also log per-stage diagnostics:

- share of final page from each source;
- number of new unique items reaching ranking;
- ranker score distribution of new candidates;
- latency per stage.

A retrieval change that adds candidates the ranker never promotes is a pure cost.

**Attribution across stages.** Attribution is hard because stages interact; use ablations (turn a source off for 1% of traffic) to measure marginal contribution. The marginal contribution of a source is almost always smaller than its "share of final page" because other sources would have filled the slots with substitutes. For example, a graph source may supply 20% of shown items, yet turning it off may lower engagement by only 2%, because the embedding source fills most of those slots with similar items.

### 12. Cost modelling

**The idea in one sentence.** Cost is a design input, not an afterthought: a one-line formula turns candidate counts and model sizes into accelerator counts, and the right design sits at the knee of the quality-versus-cost curve.

**Building intuition.** Every extra candidate you send to the ranker is paid for on every request, all day, every day. Small per-item numbers multiplied by tens of thousands of requests per second become hundreds of GPUs.

**A simple model per stage:**

$$
\text{Cost} = \text{QPS} \times \left( c_{\text{fixed}} + N_{\text{in}} \cdot c_{\text{item}} \right) \times \text{seconds per month}
$$

Here QPS is queries per second, $c_{\text{fixed}}$ is the per-request cost that does not depend on candidate count (parsing, user embedding), $N_{\text{in}}$ is the number of candidates entering the stage, $c_{\text{item}}$ is the compute per candidate, and seconds per month (about $2.6 \times 10^6$) converts a rate into a monthly bill. Cost is priced in accelerator-seconds or CPU-core-seconds, plus memory for indexes (replicated $R$ times, Section 7).

**Worked example.** 50k QPS peak; the ranker scores 500 items at 20 microseconds GPU time each:

1. Per request: $500 \times 20\ \mu\text{s} = 10$ ms of GPU time.
2. Per second: $50{,}000 \times 0.01\ \text{s} = 500$ GPU-seconds per second, i.e. 500 GPUs at full utilisation.
3. At a realistic 50% utilisation: ~1000 GPUs.

Halving candidates from 500 to 250 saves 500 GPUs. The question is how much quality it costs, which is exactly the recall-at-depth curve against the ranker (Section 11): if recall of the ranker's top-50 barely drops between depth 500 and 250, the saving is nearly free.

**Find the knee.** Plot "business metric vs cost" for candidate count and ranker size; the knee of that curve is where the system should sit. Left of the knee, each extra GPU buys real metric gains. Right of it, you pay a lot for almost nothing, and that budget is better spent elsewhere, for example on a bigger ranker with fewer candidates.

### Key takeaways

- The funnel exists because exhaustive scoring costs $N c$; with $N = 10^8$ and microsecond-scale rankers, it cannot fit in 100 ms. Each stage only needs to keep what the next stage would have liked.
- Per-stage recalls multiply: three stages at 0.95 give about 0.86. Budget the loss per stage (for example 5% for retrieval, 3% for pre-ranking) and monitor it as an SLO; early stages maximise recall at a fixed candidate count $K$.
- Split the p99 latency budget explicitly across stages with real slack. Fan-out amplifies tails: $1 - (1-p)^n$ means 100 shards at p99 give a slow request 63% of the time; use hedging, deadlines and partial results, and give each source its own deadline.
- Run a portfolio of sources (lexical, embedding, graph, rules, trending, generative) and mix them with quotas, fusion, learned allocation or a source-aware pre-ranker; give new sources a warm-up exposure budget.
- RRF ($k \approx 60$) is the zero-shot fusion default; tuned convex combination usually wins in-domain; learned fusion handles query-dependent weights; union then rerank is often simplest.
- Shard for latency, replicate for throughput, and ask each shard for $K/S + c\sqrt{K/S}$ results rather than $K$. Pair a base index with a real-time delta and tombstones, and never mix tower versions.
- Stages bias each other's training data; distil from the ranker, log full candidate sets, explore, and share one feature store. Evaluate early stages by recall against the ranker, and use ablations because marginal contribution is smaller than page share.
- Treat cost as a design input: QPS times per-item cost times candidates gives GPU counts, and the right design sits at the knee of the business-metric-versus-cost curve.

## Question bank

The questions progress from mechanics to cross-stage reasoning to organisational strategy; interviewers should pick two or three and escalate rather than cover many shallowly.

### Foundations

#### Q04.1 — Why a multi-stage funnel
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Why do large-scale search and recommendation systems use a multi-stage funnel rather than one model, and what is each stage optimising for?

**Listen for:**

- Compute argument with actual orders of magnitude (corpus size times per-item cost vs latency budget)
- Recall-oriented early stages, precision-oriented late stages
- Each stage approximates the next one on a narrower set
- Mentions that late stages can use expensive cross features unavailable to early stages
- Awareness that funnel losses compound

<details markdown="1">
<summary>Model answer</summary>

The best available model (a ranker with user-item cross features, sequence features, multi-task heads, or a cross-encoder) costs roughly 10 microseconds to several milliseconds per item. With a corpus of $10^8$ items and a 100 ms budget, exhaustive scoring would cost $10^8 \times 10^{-5}\,\text{s} = 1000$ seconds of compute per request. Impossible.

So we factor the problem. Retrieval uses models whose scoring decomposes, such as $s(q,d) = f(q)^\top g(d)$ or inverted-index term matches, so the corpus side can be precomputed and indexed, and sublinear search (ANN, WAND) finds the top few thousand in milliseconds. Its objective is recall at a fixed depth: do not lose what the ranker would have liked. Pre-ranking is a cheap model (often a small two-tower or a tiny MLP over precomputed embeddings) that narrows thousands to hundreds; its objective is to approximate the ranker's ordering, ideally trained by distillation. Ranking uses the expensive model with full features and is optimised for calibrated, precise predictions of the business objectives (click, conversion, dwell). Re-ranking applies page-level concerns: diversity, deduplication, freshness, fairness, ad insertion and auctions, and policy.

Losses compound: end-to-end recall is approximately the product of stage-conditional recalls. That is why early stages are generous with depth and why their quality is defined relative to the later stages. The funnel also allows independent iteration and different freshness: retrieval indexes can be rebuilt hourly while rankers update continuously.

</details>

**Follow-ups:**

- What would you need for a single-stage system to be viable? (Decomposable scorer plus ANN at quality parity; generative retrieval is one attempt.)
- When would you remove the pre-ranking stage? (When retrieval output already fits the ranker budget.)

**Red flags:**

- "Retrieval should maximise precision."
- No numbers at all.

#### Q04.2 — Fan-out tail latency
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** A retrieval service scatters each query to 200 shards and waits for all of them. Each shard has p99 latency of 20 ms. What is the approximate p99 of the request, and what would you do about it?

**Listen for:**

- $1 - 0.99^{200} \approx 0.87$: the shard p99 is roughly the request p13
- Required per-shard percentile for request p99: $0.01/200$, i.e. p99.995
- Hedged or backup requests, deadlines with partial results
- Reducing fan-out, better shard balance, removing stragglers
- Distinguishing independent from correlated slowness (GC pauses, hot shards)

<details markdown="1">
<summary>Model answer</summary>

If each shard independently exceeds 20 ms with probability 0.01, the request (max over 200) exceeds 20 ms with probability $1 - 0.99^{200} = 1 - e^{200 \ln 0.99} \approx 1 - e^{-2.01} \approx 0.87$. So 87% of requests are slower than the shard p99; the request p99 is set by the shard p99.995 since we need $1-(1-p)^{200} = 0.01 \Rightarrow p \approx 5 \times 10^{-5}$. If the shard latency tail is heavy (GC, compaction, noisy neighbour), that could be 100 ms or more.

What to do, in order:

1. **Deadline plus partial results.** Retrieval degrades gracefully: missing 1 of 200 shards loses about 0.5% of candidates in expectation. Return at 25 ms with whatever has arrived; monitor the fraction of missing shards.
2. **Hedged requests.** If a shard has not responded by its p95, send a duplicate to another replica and take the first answer. Extra load is ~5%, and the tail collapses because two independent draws both being slow is rare. Tied requests with cross-cancellation reduce the duplicate work further.
3. **Reduce fan-out.** Fewer larger shards (if per-shard latency stays within budget), or route queries to a subset of partitions (cluster-based routing for ANN).
4. **Fix correlated causes.** Hot shards, synchronised compactions or index swaps, GC pauses. Hedging does not fix correlated slowness across replicas.
5. **Two-level aggregation.** Intermediate aggregators reduce the root's merge work and network incast, though they add a hop.

</details>

**Follow-ups:**

- How does the answer change if shard latencies are correlated? (Hedging helps less; need to remove the common cause.)
- What is the recall cost of dropping the slowest 1% of shards? (About 1% of candidates if randomly sharded; worse if sharded by cluster.)

**Red flags:**

- Assumes request p99 equals shard p99.
- Only solution is "add more machines".

#### Q04.3 — Reciprocal Rank Fusion
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** You have a BM25 retriever and a dense retriever. Explain Reciprocal Rank Fusion, why it works without calibration, and when you would prefer something else.

**Listen for:**

- Formula and role of $k$
- Rank-based so scale-free; rewards agreement
- Alternatives: normalised convex combination, learned fusion, union then rerank
- Query-dependent optimal weighting
- Handling of documents missing from one list

<details markdown="1">
<summary>Model answer</summary>

$\text{RRF}(d) = \sum_r 1/(k + \text{rank}_r(d))$ with $k$ typically 60. BM25 scores are unbounded and query-length-dependent; dense cosine scores are bounded and compressed. Adding them raw is meaningless. RRF discards scores and uses only ranks, so it needs no calibration and no training data. The constant $k$ controls how top-heavy the fusion is: with large $k$ the contributions of ranks 1 and 20 are similar ($1/61$ vs $1/80$), so a document ranked moderately high by both retrievers beats a document ranked first by one and absent from the other. That agreement bias is a decent prior because the two retrievers have different error modes.

Prefer something else when:

- **You have labels.** A tuned convex combination of normalised scores typically beats RRF in-domain (Bruch et al., 2023), because scores carry confidence information that ranks throw away. A dense score gap of 0.3 between rank 1 and 2 means something; RRF ignores it.
- **Optimal weighting is query-dependent.** Navigational and SKU-like queries should trust lexical; vague natural-language queries should trust dense. A learned fusion model with query features captures this.
- **The reranker can afford the union.** Then fusion only decides membership; take top-$K_1$ from BM25 and top-$K_2$ from dense, dedupe, and let the cross-encoder order them. This is often the best option.

Missing documents: treat as rank infinity (contribution zero) or as rank list-length-plus-one. The choice matters little if lists are deep.

</details>

**Follow-ups:**

- How would you set $k$? (Grid search on a dev set; or keep 60 if there are no labels.)
- What happens when one retriever is much weaker? (RRF still gives it equal votes; weighted RRF or learned fusion fixes this.)

**Red flags:**

- Adds raw BM25 and cosine scores.
- Believes RRF is always optimal.

#### Q04.4 — Per-shard depth
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** You need the global top 1,000 from a corpus randomly split across 50 shards. How many results should each shard return, and why not 1,000?

**Listen for:**

- Binomial model of how many global top-$K$ land on one shard
- Mean $K/S$, standard deviation about $\sqrt{K/S}$
- Pick $K'$ a few standard deviations above the mean
- Network and merge cost of $S \times K$
- Caveat: non-random sharding breaks the assumption

<details markdown="1">
<summary>Model answer</summary>

Under random assignment, each of the global top-$K$ documents lands on a given shard independently with probability $1/S$. The count on a shard is $\text{Binomial}(K, 1/S)$ with mean $K/S = 20$ and variance $K(1/S)(1-1/S) \approx 19.6$, standard deviation about 4.4. Returning $K' = 20 + 4 \times 4.4 \approx 38$ per shard makes the probability any single shard truncates a global top-$K$ item roughly the Poisson tail $P(X > 38 \mid \lambda = 20) \approx 10^{-4}$, and even then you lose only the lowest-ranked global items. Over 50 shards the expected number of lost items is tiny and they are at the bottom of the top-1000.

Returning 1,000 per shard means 50,000 items over the network, merged at the root: 25 times more payload and merge work, and if each result carries features, that is megabytes per query. Cost and latency both suffer for zero benefit.

Caveat: if sharding is not random (by category, by time, by IVF cluster), top results concentrate on a few shards, and you need adaptive depth or a two-round protocol (get top-$K'$ scores, compute a global threshold, fetch more from shards whose $K'$-th score exceeds the threshold).

</details>

**Follow-ups:**

- What if shards are partitioned by embedding cluster?
- How do you exactly guarantee global top-$K$ with minimal communication? (Threshold algorithm style two-round protocol.)

**Red flags:**

- Insists each shard return the full $K$ "to be safe" without discussing cost.

#### Q04.5 — Compounding recall through the funnel
`Level: Foundations` · `Type: Math` · `Time: ~6 min`

**Ask:** Your funnel has three stages. Offline you measure: candidate generation keeps 90% of the items a human judge would call relevant, the pre-ranker keeps 92% of the relevant items it receives, and the ranker places 95% of the relevant items it receives into the final top 20. What end-to-end recall do you expect, when is that estimate wrong, and what does adding a second, independent candidate source with 60% recall buy you?

**Listen for:**

- Stage recalls multiply only under a conditional definition: each stage's recall is measured on what it actually receives.
- $0.90 \times 0.92 \times 0.95 \approx 0.787$, so roughly one relevant item in five is lost before the user sees anything.
- Stage losses are correlated in practice; the estimate can be optimistic or pessimistic depending on the direction.
- Union recall for independent sources is $1 - \prod_i (1 - r_i)$, and overlap makes the real gain smaller.
- The candidate knows which stage to measure first: the one with the lowest conditional recall, not the most expensive one.

<details markdown="1">
<summary>Model answer</summary>

Define $R$ as the set of relevant items for a query and $S_k$ as the set surviving stage $k$. The conditional recall of stage $k$ is

$$
r_k = \frac{|R \cap S_k|}{|R \cap S_{k-1}|},
$$

and end-to-end recall telescopes exactly:

$$
\frac{|R \cap S_3|}{|R|} = r_1 \, r_2 \, r_3 = 0.90 \times 0.92 \times 0.95 \approx 0.787.
$$

That identity is exact per query, so the product is not an approximation in itself. The trap is how people measure the $r_k$. If you measure the pre-ranker's recall on a held-out set of "all relevant items" rather than on the items candidate generation actually delivered, you get an unconditional number, and multiplying unconditional numbers assumes the stages fail on independent items. They do not. Relevant items that candidate generation finds tend to be the easy, popular, lexically obvious ones; the pre-ranker also likes those. So on the surviving set the downstream stages look better than their unconditional recall, and multiplying unconditional numbers is pessimistic. The opposite case exists too: if candidate generation is an embedding model and the pre-ranker is distilled from the same teacher, they share blind spots, and the pre-ranker's losses concentrate on items that were already marginal, which again makes the naive product pessimistic. Averages across queries add another wrinkle: the mean of products is not the product of means, and the tail queries with near-zero recall dominate user pain.

The practical lesson is the one nobody puts on a slide: 79% end-to-end means the ranker, which got the headcount and the GPUs, cannot recover the 21% that never reached it. Measure the conditional recall of each stage against the same judged set and attack the smallest factor. Moving candidate generation from 0.90 to 0.95 lifts end-to-end recall to about 0.83, the same gain as a heroic ranker improvement from 0.95 to 1.0.

For a second candidate source with recall $r_2' = 0.60$, if failures were independent, union recall would be

$$
1 - (1 - 0.90)(1 - 0.60) = 1 - 0.10 \times 0.40 = 0.96.
$$

In reality the sources overlap heavily on head items, so the measured union might be 0.92 to 0.93. The number that matters is the marginal recall: the fraction of relevant items found only by the new source. A 60% recall source with 3% unique contribution is mostly cost; a 30% recall source with 8% unique contribution (say, a collaborative-filtering source finding items the text model cannot) is worth its quota. Also remember the downstream cost: the union is only useful if the pre-ranker has budget to score the extra candidates, otherwise you have moved the loss one stage later.

</details>

**Follow-ups:**

- How would you measure $|R|$ when you cannot judge the whole corpus? (Pooling from several systems plus exhaustive brute-force retrieval on a sample.)
- The ranker's conditional recall rises after you add a source. Is that good news?
- Why can end-to-end recall go down when candidate recall goes up?

**Red flags:**

- Multiplies numbers without saying what each recall is conditioned on.
- Assumes independent sources and quotes 0.96 as the expected union.
- Invests in the ranker first because "that is where the model capacity is."

#### Q04.6 — Filters: before, during or after retrieval
`Level: Foundations` · `Type: Concept` · `Time: ~7 min`

**Ask:** A marketplace query arrives with hard constraints: "in stock, ships to Germany, under 50 euros." Your embedding retrieval returns the top 1,000 nearest neighbours. Where should the constraints be applied, and what goes wrong with each choice when the filter keeps 2% of the catalogue?

**Listen for:**

- Three options: post-filter, pre-filter, and filter-aware search inside the index.
- Post-filter math: with selectivity $s$, you need about $k / s$ candidates to keep $k$ after filtering.
- Pre-filtering breaks graph indexes at low selectivity because the graph becomes disconnected.
- Partitioning by high-cardinality, frequently used constraints (market, language) is a design decision, not a query-time trick.
- Freshness of filter attributes (stock, price) differs from freshness of embeddings.

<details markdown="1">
<summary>Model answer</summary>

There are three places to apply a hard constraint, and the right answer depends on its selectivity $s$, the fraction of the corpus that passes.

**Post-filter.** Retrieve the top $K$ by similarity, then drop items that fail the filter. If the filter were independent of similarity, you would keep about $sK$ items. To end with $k = 500$ survivors at $s = 0.02$ you would need $K \approx 25{,}000$, which blows the ANN budget and the network payload. Worse, the filter is usually correlated with the query: "ships to Germany" correlates weakly with the embedding, so you cannot rely on luck. Post-filtering is fine for loose filters ($s > 0.3$) and for soft business rules, and it is the default bug in naive vector-database setups: users get 7 results for a query that has 40,000 matching items.

**Pre-filter.** Compute the set of eligible items first (an inverted index or bitmap on attributes), then search only among them. For tiny eligible sets, brute-force dot products over the survivors is exact and cheap: 2% of 50 million items is 1 million vectors, and 1 million 128-dimensional int8 dot products is about 128 MB of reads, which is roughly 5 to 15 ms on one memory-bandwidth-bound core and a millisecond or two once spread across shards. The problem is the middle ground. Graph indexes such as HNSW navigate through neighbours; if 98% of nodes are forbidden, the greedy walk hits dead ends and recall collapses. IVF indexes degrade more gracefully because you can simply skip forbidden entries in each probed list, but you must probe more lists to collect enough survivors.

**Filter-aware search.** Modern engines push the predicate into the traversal: they still walk through forbidden nodes for navigation but only admit allowed nodes into the result heap, and they switch to brute force when the estimated eligible count is below a threshold. Some build per-attribute or per-label subgraphs for the most common filters (the Filtered-DiskANN line of work is the usual reference). A cost-based planner, exactly as in a relational database, picks pre-filter, filtered traversal or post-filter based on estimated selectivity.

**Partitioning.** For constraints that almost every query carries and that split the corpus cleanly (country, language, tenant), do not filter at all: build separate indexes or shards. That turns a 2% filter into a 100% filter inside the right partition and is the single biggest win.

Two production details people miss. First, stock and price change by the minute while embeddings change by the day, so keep filter attributes in a separate, fast-updating column store or bitmap and apply them at query time, rather than baking them into the index rebuild. Second, always log the post-filter survivor count; "retrieval returned fewer than $k$" is a leading indicator for empty-result pages and is invisible in recall@k computed on unfiltered offline sets.

See [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md) for the index internals.

</details>

**Follow-ups:**

- How would you estimate selectivity at query time cheaply? (Bitmap cardinality, histograms, sampled counts.)
- A filter is soft ("prefer free shipping"). Where does it go now?
- How does this change for lexical retrieval?

**Red flags:**

- "Just retrieve more and filter" without computing $k / s$.
- Puts frequently changing attributes into the embedding index build.

### Depth

#### Q04.7 — Measuring retrieval recall correctly
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your team reports that a new two-tower retriever improves recall@500 on held-out clicks by 6%, but the A/B test is flat. Explain how that can happen, and design the offline metric you would trust instead.

**Listen for:**

- Click labels are exposure-biased: only items earlier funnels surfaced can be clicked
- Recall against the ranker's top-$k$ over a large candidate pool
- Substitution: other sources already supplied those items
- Ranker may not promote unexposed items (no calibrated opinion)
- Proposes source ablation and union-level recall

<details markdown="1">
<summary>Model answer</summary>

Several mechanisms, often simultaneously:

1. **Exposure bias in labels.** Held-out clicks come from items the production funnel showed. A retriever trained on the same logs learns to retrieve historically shown items; it looks better on clicks without finding anything new.
2. **Substitution.** Recall@500 of one source in isolation ignores that the union already contained those items from other sources. The marginal recall of the union may be unchanged.
3. **The ranker does not promote the new candidates.** If the new items are unlike anything the ranker has seen exposed, its predictions on them may be poorly calibrated or low, so they never reach the page.
4. **Depth mismatch.** Gains at depth 500 matter only if the ranker sees 500 from this source; if the quota is 200, measure recall@200.
5. **Objective mismatch.** Clicks vs the business metric the ranker and A/B test optimise (e.g., long watch time).

Metric I would trust: **union recall against the ranker.** Sample requests; build a large pool (all sources at depth 5 to 10 times production, say 10k); score with the production ranker plus re-ranking logic; define the target set as the ranker's top-$k$ (with $k$ matching the page or the top of the ranker output). Then compute, for the production union with and without the new source (at production quotas), the fraction of the target set recovered. The delta is the marginal value of the source. Complement with: how many items reach the final page that only the new source supplied, and their ranker scores.

Validate the metric: it should correlate across past launches with A/B outcomes. If it does not, the ranker itself may be the bottleneck.

</details>

**Follow-ups:**

- What bias remains in "recall against the ranker"? (The ranker is itself trained on exposed data; you are measuring agreement with a biased teacher.)
- How would you get unbiased evaluation of new candidates? (Exploration traffic, randomised slots, human labels in search.)

**Red flags:**

- Trusts recall@K on clicks as the decision metric.
- Does not mention other sources.

#### Q04.8 — Hybrid retrieval design for product search
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Design the retrieval layer for an e-commerce search engine with 200M products. Queries include brand names, part numbers, long natural-language descriptions and misspellings. How do you combine sources, and how do you decide candidate quotas?

**Listen for:**

- Lexical for exact identifiers, dense for semantics, spelling correction or n-gram fallback
- Structured filters (category, availability, region) as hard constraints
- Query understanding steering source weights
- Quotas tuned via recall-against-ranker curves and marginal value
- Latency, freshness (price/stock), and fallback behaviour

<details markdown="1">
<summary>Model answer</summary>

Sources:

- **Lexical (BM25 over title, brand, attributes, with field boosts)** plus an identifier index (exact match on part numbers, GTINs, model numbers, normalised by stripping hyphens and case). Identifiers must never depend on dense retrieval; dense models blur "RTX 4070" and "RTX 4080".
- **Learned sparse (SPLADE-style)** as an upgrade over BM25 if latency allows; it adds term expansion while keeping exact match.
- **Dense two-tower** trained on query-product engagement with hard negatives, for long descriptive queries and vocabulary mismatch.
- **Spelling and query rewriting**: correction before lexical; rewrite candidates as additional lexical queries.
- **Behavioural (query-to-product co-click graph)** for head queries: extremely high precision, cached.

Constraints: availability, region, and category filters are applied inside retrieval (filtered ANN or pre-filtered postings), not afterwards, otherwise restrictive filters starve the candidate set.

Steering and quotas: a query classifier (identifier-like, brand, category, descriptive) sets per-source quotas, e.g., identifier queries get 80% lexical; descriptive queries get 60% dense. Start from fixed quotas, then measure the marginal recall-against-ranker of each source as a function of its depth, per query class. Allocate depth where the marginal recall per millisecond (or per candidate) is highest, equalising marginal gains across sources: that is the optimal allocation of a fixed ranker budget under diminishing returns. Later, a learned allocator conditioned on query features.

Fusion: union then rerank if the ranker can afford ~1,000; otherwise learned fusion with presence/rank/score features.

Freshness: price and stock change in seconds; keep them out of the index as filterable attributes served from a fast key-value store, or update via a real-time delta index. Fallback: if dense times out, lexical still answers; if lexical returns nothing, relax the query (drop terms, use dense only).

</details>

**Follow-ups:**

- How do you evaluate the identifier path? (Dedicated test set of identifier queries; exact-match success rate must be near 100%.)
- Where would SPLADE replace BM25 and where would it not? (Not for strict identifier lookup.)

**Red flags:**

- Dense only.
- Applies hard filters after top-$K$ retrieval without discussing starvation.

#### Q04.9 — Pre-ranker design and distillation
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your ranker can afford 400 candidates, but retrieval returns 8,000. Design the pre-ranking stage: architecture, training data, objective and evaluation.

**Listen for:**

- Cheap architecture: two-tower or light interaction (e.g., small MLP over user and item embeddings plus few cross features)
- Training on the ranker's outputs, over the retrieval distribution, not just exposed items
- Ranking/distillation loss rather than pointwise click loss
- Evaluation: recall of ranker top-$k$ within pre-ranker top-400
- Latency per item and feature-hydration cost

<details markdown="1">
<summary>Model answer</summary>

Architecture: at 8,000 items in about 15 ms, the budget is about 2 microseconds per item including feature fetch. Options: (a) a two-tower model with precomputed item embeddings (a matrix multiply of 8,000 by 64 is trivial), (b) a slightly richer model that takes the user embedding and item embedding plus a few cheap cross features (category match, price relative to user history) through a 2-layer MLP, batched on GPU. Feature hydration is often the real cost, so use only features already in memory with the candidates.

Training data: the critical decision. If trained on exposed clicks, it learns only on items that survived the old pre-ranker and ranker; but it is applied to the full 8,000-item retrieval distribution. Instead, log the retrieval candidate sets for a sample of traffic, score them with the production ranker offline (or log ranker scores on a randomised subset), and train the pre-ranker to reproduce the ranker's ordering over that full distribution.

Objective: the task is set selection, not calibration. Use a listwise or pairwise distillation loss: e.g., softmax cross-entropy where the target distribution is the ranker's softmax over the candidate list at temperature $T$, or a loss directly targeting "is in ranker top-400". Optionally mix in real labels for exposed items to keep it grounded.

Evaluation: the primary metric is recall of the ranker's top-$k$ (e.g., top-50, which determines the page) within the pre-ranker's top-400 on unshown candidate sets. Secondary: end-to-end A/B, latency, and the ratio of ranker compute saved.

Production caveat: the pre-ranker must be retrained whenever the ranker changes materially, or it will keep selecting for the old ranker. Tie their release cadences.

</details>

**Follow-ups:**

- What happens if the ranker is retrained but the pre-ranker is not? (Silent recall loss; the pre-ranker selects for stale preferences.)
- How would you choose 400 versus 600? (Recall-versus-depth curve; marginal business value versus marginal GPU cost.)

**Red flags:**

- Trains pre-ranker on clicks with logloss and calls it done.
- Ignores feature-fetch cost.

#### Q04.10 — Real-time indexing for fresh content
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Newly uploaded videos must be retrievable by the embedding retriever within 60 seconds. The base ANN index over 2 billion items is rebuilt daily. Design the freshness path.

**Listen for:**

- Base plus delta index, merged at query time
- Content-only item tower for new items; engagement features later
- Deletes via tombstones; delta compaction into base
- Same model version for query and item embeddings
- Exposure guarantees so new items collect signal

<details markdown="1">
<summary>Model answer</summary>

Architecture: upload event on a stream, a nearline embedding service computes the item embedding using only features available at upload (title, description, thumbnail and audio embeddings, creator embedding), writes it to a **delta index** (small HNSW or flat index in memory, e.g., up to tens of millions of items, replicated). Queries search base and delta in parallel; results merge by score (same model, so scores are comparable). The daily rebuild absorbs the delta and resets it.

Details:

- **Version consistency.** The delta must be embedded with the same model version as the base index and the query tower. During a model rollout, maintain two full stacks (old and new) and switch atomically per request.
- **Updates and deletes.** Tombstone bitmap checked during search, shared by base and delta. Takedowns must be enforced after any cache too.
- **Re-embedding as signals arrive.** After a few hours, engagement features make a better embedding; re-embed and upsert into the delta. Graph indexes handle upserts as delete plus insert.
- **Cold-start bias.** A content-only embedding for new items lives in a slightly different region than engagement-rich embeddings. Train the item tower with feature dropout on engagement features so content-only embeddings are calibrated, or have a dedicated fresh-content retriever with its own quota.
- **Exposure.** Retrieval eligibility is not exposure. Reserve exploration slots for fresh items so they collect signal; otherwise the ranker, lacking engagement features, demotes them forever.
- **Capacity.** If the delta grows too large between rebuilds, its latency grows; trigger intermediate merges (LSM-style tiers).

</details>

**Follow-ups:**

- What breaks if the delta index uses a newer model than the base?
- How would you monitor freshness? (Time-to-first-retrieval and time-to-first-impression distributions for new items.)

**Red flags:**

- Proposes rebuilding the 2B index every minute.
- Forgets the query tower must match.

#### Q04.11 — Selection bias across stages
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Explain how training data for the ranker and the retriever is shaped by the funnel itself, what failure modes this causes, and what you would change in logging and training.

**Listen for:**

- Labels exist only for exposed items; models applied to unexposed distribution
- Feedback loops and popularity concentration
- Retriever negatives: in-batch random vs unexposed candidates vs shown-not-clicked
- Logging full candidate sets with stage scores; exploration
- Propensity or counterfactual correction where feasible

<details markdown="1">
<summary>Model answer</summary>

Every label is conditioned on survival: an item got a click only because retrieval surfaced it, the ranker placed it, and the user saw it. The ranker is trained on $P(y \mid x, \text{shown})$ but deployed on all retrieved candidates; retrieval is trained on positives that previous retrieval found. Consequences:

- **Covariate shift at serving.** The ranker sees candidates from a new retriever that occupy regions where it has never been trained. Its scores there are extrapolations, often overconfident or arbitrarily low.
- **Feedback loops.** Items shown get labels, become positives, get retrieved more, get shown more. Popularity and incumbency compound; new sources and new items struggle.
- **Mislabelled negatives.** Treating "retrieved but not shown" as negatives teaches the retriever to imitate the ranker's past decisions, including its mistakes, and false negatives abound.

Changes:

1. **Log candidates, not just impressions.** For a sample (1 to 5%) of requests, log the full retrieval union with per-stage scores and positions. This enables pre-ranker distillation, recall-against-ranker metrics, and counterfactual analysis.
2. **Exploration.** Reserve a small randomised slot budget (e.g., 1 to 2% of impressions) where items are chosen with known propensity from deeper in the candidate set. These give unbiased labels and propensities for inverse propensity weighting.
3. **Training retrieval with the right negatives.** Mixed negatives: in-batch (corrected with logQ), random corpus negatives for global calibration, and a limited number of hard negatives from shown-not-engaged. See [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md).
4. **Entire-space modelling** for CVR-like tasks (ESMM) to avoid training only on clicked samples; see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md).
5. **Distill from the ranker** over the candidate distribution so early stages align to the final objective rather than to raw exposure.

</details>

**Follow-ups:**

- Why is IPS rarely used for retrieval training at scale? (Propensities of deep funnels are hard to estimate and variance explodes.)
- How would you detect a feedback loop? (Diversity and catalogue coverage trending down; share of impressions to new items declining.)

**Red flags:**

- Thinks the problem is solved by "more data".

#### Q04.12 — Caching personalised retrieval
`Level: Senior` · `Type: Design` · `Time: ~10 min`

**Ask:** Retrieval for a personalised home feed is 40% of your serving cost. Someone proposes caching each user's retrieval candidates for 30 minutes. Evaluate the proposal.

**Listen for:**

- Hit rate depends on session revisit patterns, not query popularity
- Staleness vs in-session adaptation; real-time signals bypass
- Hybrid: cached nearline candidates plus small real-time retrieval
- Correctness: deletes, blocks, policy filters applied post-cache
- Memory and invalidation cost

<details markdown="1">
<summary>Model answer</summary>

Hit rate: personalised feeds have near-zero cross-user sharing, so the hit rate equals the fraction of requests that are repeat requests by the same user within 30 minutes (pagination, refreshes, returning in a session). For engaged users that can be 50 to 80% of requests; it is very product-dependent. Measure it from logs before building.

Quality risk: the main loss is in-session responsiveness. If a user just engaged with cooking videos, the cached candidates will not reflect it. Mitigation: cache the *expensive, slowly changing* part (long-term-interest retrieval, graph walks) and always run a cheap real-time source keyed on the last few interactions (item-to-item neighbours of recent engagements). The ranker still runs fresh, so ranking reacts immediately, and the cache only restricts the pool.

Correctness: items deleted, blocked by the user, or taken down by policy must be filtered after the cache, every request. Already-seen items must be removed using a seen-set.

Cost: storing 2,000 candidate IDs (8 bytes each plus scores) per active user is about 20 to 30 KB; for 100M daily active users, 2 to 3 TB in a distributed cache, which is cheap relative to retrieval compute. Alternatively precompute candidates nearline for users predicted to return soon.

Verdict: good idea with a real-time complement and post-cache filtering, validated by an A/B test measuring both cost and engagement; also consider a shorter TTL triggered by engagement events (invalidate when the user does something significant).

</details>

**Follow-ups:**

- How would you choose TTL? (Plot engagement loss versus TTL from A/B arms or from replay; event-triggered invalidation.)

**Red flags:**

- Assumes hit rate is like search query caching.
- Forgets post-cache filtering of deleted or blocked items.

#### Q04.13 — Code a candidate mixer with quotas and backfill
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Five candidate sources each return a ranked list of (item_id, score). Write a function that produces a merged list of at most $N$ items where each source has a guaranteed quota, duplicates are removed (an item counts against the first source that claims it in priority order, but remembers every source that found it), unused quota is backfilled from the remaining sources, and sources that time out are simply missing. Then tell me what you would log.

**Listen for:**

- Quota phase then backfill phase; deterministic tie-breaking.
- Dedup preserves provenance (a set of sources per item), which becomes a ranker feature.
- Never compares raw scores across sources during backfill.
- Handles missing or short sources without crashing and without leaving slots empty.
- Logging of per-source contribution and unique contribution.

<details markdown="1">
<summary>Model answer</summary>

Raw scores from a BM25 source, a two-tower source and a "trending" source live on different scales, so the mixer must not sort by them. Allocation is by quota and by within-source rank; the pre-ranker is where items get compared on one scale.

```python
from collections import OrderedDict
from typing import Dict, List, Tuple

def mix_candidates(
    results: Dict[str, List[Tuple[str, float]]],
    quotas: Dict[str, int],
    priority: List[str],
    n_total: int,
) -> List[dict]:
    merged: "OrderedDict[str, dict]" = OrderedDict()
    cursors = {s: 0 for s in priority}

    def take_next(source: str) -> bool:
        lst = results.get(source) or []
        while cursors[source] < len(lst):
            item, score = lst[cursors[source]]
            rank = cursors[source]
            cursors[source] += 1
            if item in merged:
                merged[item]["sources"][source] = rank
                continue
            merged[item] = {"item": item, "owner": source,
                            "sources": {source: rank}}
            return True
        return False

    # Phase 1: guaranteed quotas in priority order.
    for s in priority:
        filled = 0
        while filled < quotas.get(s, 0) and len(merged) < n_total:
            if not take_next(s):
                break
            filled += 1

    # Phase 2: round-robin backfill from sources that still have items.
    active = [s for s in priority if results.get(s)]
    while len(merged) < n_total and active:
        still_active = []
        for s in active:
            if len(merged) >= n_total:
                break
            if take_next(s):
                still_active.append(s)
        active = still_active

    # Record remaining provenance for items found deeper by other sources.
    for s in priority:
        for rank, (item, _) in enumerate(results.get(s) or []):
            if item in merged and s not in merged[item]["sources"]:
                merged[item]["sources"][s] = rank
    return list(merged.values())
```

Design notes worth saying aloud:

- **Timeouts** appear as a missing key, so `results.get(s) or []` makes a dead source contribute nothing, and phase 2 redistributes its quota. That is the graceful-degradation behaviour you want; the alternative, leaving slots empty, silently shrinks the funnel.
- **Provenance** (`sources` with per-source rank) is the most underrated feature in retrieval. "Found by three sources, rank 2 in lexical" is a strong relevance signal, and the ranker should see it. It also lets you compute each source's unique contribution offline.
- **Round-robin backfill** is the simple choice. A better one allocates backfill proportionally to each source's measured marginal precision, which you can learn offline; it is still rank-based, not score-based.
- **Complexity** is $O(\sum_s L_s)$ with dictionary lookups; at a few thousand candidates this is microseconds, so do not optimise it, but avoid re-sorting.
- **Determinism**: the same inputs must produce the same output, otherwise debugging replay and cache keys break. Ties are resolved by priority order and rank.

What to log per request: per-source returned count, latency and timeout flag; per-source owned count after dedup; overlap matrix counts (or a sample); and, joined later with engagement, per-source contribution to clicks and conversions. Without the owned-versus-found distinction you will credit the highest-priority source with everything and never be able to retire a redundant one.

</details>

**Follow-ups:**

- The final provenance loop is quadratic-looking. Is it? (No: linear in total list length with hash lookups.)
- How would you make quotas adaptive per query class?
- A new source has zero quota. How does it ever prove itself? (Exploration slots, shadow logging.)

**Red flags:**

- Merges by sorting on raw scores across sources.
- Drops provenance during dedup.

#### Q04.14 — p99 doubled after adding a candidate source
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** You added a sixth candidate source that runs in parallel with the other five. Its own p99 in load tests is 18 ms, below the 25 ms retrieval budget, and the other sources also sit around 18 to 20 ms at p99. After launch, retrieval-stage p99 jumps from 24 ms to 41 ms and p50 barely moves. Walk me through the investigation and the fixes.

**Listen for:**

- Max-of-parallel-calls math: adding a branch raises the tail even if that branch is within budget.
- Load-test p99 versus production p99 under shared resources (thread pools, network, garbage collection).
- Checks for a shared bottleneck: connection pool, feature fetch, fan-out to the same shards.
- Fixes: per-source deadlines with partial results, hedged requests, isolating thread pools, dropping the source when it misses.
- Measures the tail correctly (coordinated omission, per-source latency at the caller).

<details markdown="1">
<summary>Model answer</summary>

Start with the arithmetic, because it rules out the comforting story. Retrieval latency is the maximum over parallel sources. If each of $m$ sources independently exceeds a threshold $t$ with probability $p$, the stage exceeds $t$ with probability $1 - (1 - p)^m$. With each source at 1% above 20 ms, five sources give about 4.9% above 20 ms, six give about 5.9%. So adding one independent in-budget source moves the stage p99 up modestly, a few milliseconds, not 17. A jump from 24 to 41 ms means the sources are not independent anymore or the new source's production tail is much worse than in the load test. Both are common.

Investigation, in order:

1. **Per-source latency at the caller.** Plot client-side p99 and p99.9 per source before and after. If only the new source has a 40 ms tail, its load test was unrepresentative: cold caches, a smaller index, synthetic queries that miss the long tail, or a dependency (a feature store for user embeddings) that the test mocked.
2. **Correlation across sources.** If every source's tail moved, look for a shared resource. Typical culprits: a shared async thread pool or connection pool in the retrieval service now saturated by six concurrent calls per request; the new source fetching the same user features and doubling load on the feature store; or the new source hitting the same ANN shards, raising their utilisation. Queueing delay is nonlinear in utilisation, roughly $\rho / (1 - \rho)$ in the M/M/1 approximation, so going from 70% to 85% utilisation more than doubles waiting time.
3. **Garbage collection and memory.** A source that allocates large candidate lists can trigger GC pauses that stall every in-flight request on that process. Look at GC pause histograms aligned with tail spikes.
4. **Measurement hygiene.** Make sure the "before" number was not suffering from coordinated omission in the load generator and that the dashboards aggregate percentiles correctly (averaging per-host p99s is wrong; merge histograms).

Fixes, cheapest first:

- **Per-source deadlines with partial results.** Give each source a hard 22 ms deadline; if it misses, proceed without it and let the mixer backfill. A source that misses 1% of the time costs 1% of its recall contribution, which is almost always cheaper than 17 ms on every tail request.
- **Isolate resources.** Separate pools per source so one slow dependency cannot starve the rest; cap in-flight requests per source.
- **Hedged requests** for sources with replicated backends: send a second request after the source's p95, take whichever returns first. This cuts the tail sharply for about 5% extra load, but only helps when slowness is per-replica, not when the shared dependency itself is saturated.
- **Remove the duplication.** If two sources fetch the same user embedding, fetch it once upstream and pass it in.
- **Re-justify the source.** Compute its unique recall contribution; if it is small, move it to an asynchronous or cached path, or gate it to query classes where it helps.

The thing nobody tells you is that p50 barely moving is the clue: averages are dominated by the common fast path, and only shared-resource contention and fan-out show up first in the tail.

</details>

**Follow-ups:**

- When do hedged requests make things worse? (When the bottleneck is shared, hedging adds load and raises utilisation.)
- How do you set the per-source deadline without guessing?
- How do you detect the recall cost of deadline-dropped sources?

**Red flags:**

- "Each source is under 25 ms so the stage should be too."
- Averages per-host p99 values.

### Staff

#### Q04.15 — Funnel capacity planning
`Level: Staff` · `Type: Math` · `Time: ~15 min`

**Ask:** A feed serves 80k peak QPS. Retrieval returns 3,000 candidates, pre-ranking keeps 500, ranking scores 500 with a model costing 15 microseconds of GPU time per item (batched), pre-ranking costs 0.5 microseconds per item. Estimate the GPU fleet, and tell me what levers you would pull to cut cost 30% with minimal quality loss.

**Listen for:**

- Correct arithmetic and utilisation headroom
- Recall-versus-depth curve to choose candidate counts
- Distillation, quantisation, caching user-side computation
- Cost and quality jointly, with an experiment plan
- Redundancy and regional failover

<details markdown="1">
<summary>Model answer</summary>

Ranking: $80{,}000 \times 500 \times 15\,\mu\text{s} = 600$ GPU-seconds per second, so 600 fully utilised GPUs. Pre-ranking: $80{,}000 \times 3{,}000 \times 0.5\,\mu\text{s} = 120$ GPU-seconds per second. Total 720 GPU-equivalents at 100% utilisation. Real utilisation for latency-bound inference is 40 to 60%, so about 1,200 to 1,800 GPUs, plus N+1 regional failover capacity (if traffic from a failed region must be absorbed, each region of three needs 50% headroom). Call it ~2,000 GPUs.

Levers for 30%:

1. **Candidate depth.** Measure the ranker-top-50 recall as a function of pre-ranker output size. If recall at 350 is 99% of recall at 500, cutting to 350 saves 30% of ranking compute (about 180 GPUs). Usually the cheapest win.
2. **User-side computation reuse.** In many rankers a big part of compute is user-side (sequence encoders over history). Compute it once per request rather than per candidate (it should already be, but often isn't in feature-crossing architectures), or cache per session.
3. **Model efficiency.** Mixed precision or int8 inference, kernel fusion, larger batch via request coalescing. Often 1.5 to 2x.
4. **Distillation.** Distil to a smaller ranker; measure the quality hit.
5. **Adaptive depth.** Spend more candidates on high-value requests (engaged users, high ad-load pages) and fewer on low-value ones (bots, low-engagement sessions). Same average cost, better quality, or same quality at lower cost.
6. **Traffic shaping.** Precompute for prefetch requests; drop or degrade crawler traffic.

Plan: build the cost-quality curve for each lever offline, then A/B the two or three most efficient combined. Report savings in GPUs and dollars along with the metric delta and its confidence interval.

</details>

**Follow-ups:**

- How do you decide value-dependent depth? (Predict request value; allocate depth to equalise marginal value per GPU-ms.)
- What is the risk of cutting depth? (Long-tail and new items disproportionately lost; check coverage metrics.)

**Red flags:**

- Arithmetic off by orders of magnitude.
- Ignores utilisation and failover headroom.

#### Q04.16 — Objective alignment across stages
`Level: Staff` · `Type: Strategy` · `Time: ~12 min`

**Ask:** Retrieval is trained for clicks, the ranker for a weighted combination of click, long watch and share, and the re-ranker enforces diversity. The business metric is weekly active time. Where are the misalignments, and how would you fix them without merging all teams?

**Listen for:**

- Retrieval wasting budget on clickbait the ranker demotes
- Diversity constraints applied late after candidate pool lacks diversity
- Shared target definition and distillation as interface
- Stage-level metrics defined relative to downstream stages
- Governance: contracts and SLOs, not reorganisation

<details markdown="1">
<summary>Model answer</summary>

Misalignments:

- Retrieval optimises clicks; the ranker values long watch and shares. Retrieval spends budget on clicky, short items the ranker demotes. Recall against the ranker is low even though retrieval "looks good" on clicks.
- Diversity is enforced only at re-ranking; if the candidate pool is homogeneous, the re-ranker has nothing to diversify with. Diversity must be a property of the pool.
- Weekly active time is a long-horizon metric; all stages optimise immediate engagement proxies. Some proxies (shares, return visits) correlate better than others; the ranker's weights should be chosen by their correlation with long-term outcomes (proxy-metric studies via historical A/B tests).

Fixes:

1. **One target definition.** The ranker's value function (the weighted multi-task score) becomes the shared definition of "good". Retrieval is evaluated by recall against that value function and trained with labels derived from it (multi-objective positives, weighted by value) or by distillation from the ranker.
2. **Contracts.** Each stage publishes SLOs: retrieval recall of ranker top-$k$ at production depth, pool diversity (number of distinct topics or creators in the pool), latency. These are monitored and part of launch review.
3. **Joint launch review for objective changes.** Changing ranker weights triggers retraining or re-evaluation of retrieval and pre-ranking.
4. **Long-term metric guardrails.** Use holdouts and surrogate metrics to evaluate stage launches against weekly active time.

No reorganisation is needed if the interfaces (target definition, candidate logs, shared metrics) are owned by someone; that someone is usually the Staff engineer.

</details>

**Follow-ups:**

- How would you train a retriever on a multi-objective value? (Weighted positives, or a sampled softmax with value-weighted positives, or distillation.)
- What if the ranker's value weights change monthly? (Distillation pipeline that refreshes automatically.)

**Red flags:**

- Proposes training everything end to end as one model without discussing cost.

#### Q04.17 — Debugging a quality drop after an index rebuild
`Level: Staff` · `Type: Debugging` · `Time: ~12 min`

**Ask:** After the nightly ANN index rebuild, engagement on the home feed drops 2% and does not recover. Nothing in the model code changed. Walk me through your investigation.

**Listen for:**

- Version skew between query tower and item embeddings
- Index parameters or build failures (partial index, wrong quantiser training)
- Data pipeline issues: missing features, null embeddings, filtering bugs
- Per-stage diagnostics: candidate counts, recall probes, score distributions
- Rollback first, investigate second

<details markdown="1">
<summary>Model answer</summary>

First, mitigate: roll back to yesterday's index (keep the last two indexes for this reason). If engagement recovers, the cause is in the index or its inputs.

Then investigate systematically:

1. **Version skew.** Did a new model version get picked up for item embeddings but not for the query tower (or vice versa)? Dot products between towers of different versions are meaningless. Check model version metadata in the index manifest against the serving query tower.
2. **Build integrity.** Count of items indexed versus catalogue size; shards that failed silently; quantiser codebooks trained on a bad sample (e.g., only new items); HNSW parameters changed by a config push.
3. **Input data.** Fraction of zero or null embeddings (an upstream feature outage produces default embeddings, which cluster and dominate results), embedding norm distributions, duplicates.
4. **Recall probes.** Keep a fixed set of probe queries with exact brute-force ground truth; compute ANN recall@100 on every build and gate publication on it. Compare yesterday and today.
5. **Downstream view.** Candidate source share on the final page, ranker score distribution of retrieved items, catalogue coverage, latency (a slower index may hit timeouts and silently drop the source).
6. **Filtering.** A changed eligibility filter (region, policy) that excludes valid items.

Prevention: automated build validation (counts, norm stats, recall probes, version checks), canary publication to 1% of traffic with automatic rollback, and an index manifest that encodes model version and build parameters.

</details>

**Follow-ups:**

- What would cause a recall drop that the probe set misses? (Probes not representative; drift in query distribution.)

**Red flags:**

- Starts retraining models before rolling back.
- Never mentions version consistency.

#### Q04.18 — Upgrading the embedding model under a live billion-item index
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** You have a better two-tower model. The item index holds 1.2 billion items, re-embedding them takes days, and queries, items, caches and three downstream teams all consume the current embeddings. Design the migration. How long does the backfill take, what does it cost, and how do you avoid a week of mixed-version garbage?

**Listen for:**

- Query and item embeddings from different model versions are not comparable unless trained to be.
- Back-of-envelope for re-embedding throughput and index memory during dual-running.
- Dual index with atomic cutover at the serving layer, keyed by model version.
- Backward-compatible training as an option, and its cost in quality.
- Downstream consumers and caches keyed by version.

<details markdown="1">
<summary>Model answer</summary>

The core fact: a two-tower model defines its own geometry. A new item tower's vectors are meaningless against the old query tower's vectors. So there is no in-place, item-by-item upgrade unless you deliberately train for compatibility.

**Sizing the backfill.** Suppose the item tower is a 100M-parameter text encoder over 128-token inputs. Forward cost is about $2 \times 10^8 \times 128 \approx 2.6 \times 10^{10}$ FLOPs per item, so 1.2 billion items is about $3 \times 10^{19}$ FLOPs. A data-centre GPU sustaining an effective $10^{14}$ FLOPs per second on this inference needs about $3 \times 10^{5}$ GPU-seconds, roughly 85 GPU-hours; in practice data loading, tokenisation and vector writes push real throughput to perhaps 3,000 items per second per GPU, so about 110 GPU-hours. On 32 GPUs that is under four hours of compute, and a few hundred dollars' worth at cloud prices is not the constraint. The wall-clock bottleneck is usually reading item features from the warehouse and building the ANN index, which for a billion vectors with product quantisation is several hours per shard set. The days quoted in the question are usually pipeline friction, not FLOPs, and that is worth challenging.

**Memory during dual-running.** 1.2 billion vectors at 128 dimensions in int8 is about 154 GB raw, more with graph links or IVF overhead, so perhaps 250 to 400 GB per full replica. Running old and new side by side doubles this per replica set for the migration window. Budget it explicitly, or migrate one replica group at a time.

**Migration plan.**

1. Build the new index offline as a complete snapshot, including items created during the build via a replay of the change log from the snapshot timestamp.
2. Serve both indexes. Every query carries a model version; the retrieval service computes the query embedding with the matching query tower and searches only the matching index. Never mix.
3. Shadow traffic, then an A/B test by user bucket, comparing recall against judged sets and online metrics.
4. Atomic cutover by flipping the version in config, with the old index kept warm for a rollback window.
5. Every cache key (query embedding cache, retrieval result cache, user embedding cache) includes the model version, so cutover invalidates naturally rather than serving stale cross-version results.

**Compatibility as an alternative.** You can train the new item tower with an extra loss that keeps new item vectors usable with the old query tower (backward-compatible representation learning, for example Shen et al., 2020, "Towards Backward-Compatible Representation Learning"). That allows incremental backfill and avoids dual indexes, but it constrains the new geometry and usually gives up part of the quality gain. It is worth it when consumers you do not control store your embeddings, and not worth it when you own the whole path.

**Downstream consumers.** Three teams using the embeddings as features will see a distribution shift. Publish embeddings as versioned artefacts with a deprecation window, and give consumers a compatibility contract rather than letting them discover it from a metric drop.

The Staff-level point is that the migration path is a product of the platform: if every model upgrade is a bespoke week of firefighting, teams stop upgrading, and the retrieval quality quietly ages.

</details>

**Follow-ups:**

- Items created during the eight-hour build: how exactly do they get into the new index?
- The A/B test shows +2% recall but -0.5% revenue. What do you check?
- How would you make re-embedding incremental for items whose content did not change?

**Red flags:**

- Rolls out new item vectors gradually against the old query tower.
- Forgets version in cache keys.

#### Q04.19 — Fitting an LLM stage into a 200 ms funnel
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Product wants an LLM in the search funnel: query rewriting before retrieval and an LLM reranker on the final results. The end-to-end budget is 200 ms at p99, current usage is 150 ms, traffic is 20,000 queries per second at peak. Where can an LLM go, what does it cost, and what would you ship first?

**Listen for:**

- Separates the synchronous path from asynchronous and cached paths.
- Back-of-envelope on tokens per second and GPU count for a reranker over top-$k$.
- Query rewriting is cacheable on the head; reranking is per-query-and-candidate and much less cacheable.
- Distillation of the LLM into the existing ranker as the default first ship.
- Guardrails: timeouts with fallback to the non-LLM path.

<details markdown="1">
<summary>Model answer</summary>

Start with the budget: 50 ms of headroom at p99 is not enough for autoregressive generation on the critical path. A small model producing a 20-token rewrite at 10 ms per token is 200 ms by itself. So the design question is which LLM work can move off the synchronous path.

**Query rewriting: cache it.** Query distributions are heavy-tailed. Typically the top few million distinct queries cover 60 to 80% of traffic. Rewrite them offline with a large model, store the results in a key-value store keyed by normalised query, and refresh daily. Online cost is one lookup, about 1 ms. For tail queries, either skip rewriting or run a small, fast model with a hard 30 ms deadline and fall back to the raw query. The tail is where rewriting helps most, so measure the gap honestly; an asynchronous fill that rewrites a tail query after its first sighting covers repeats within the day.

**LLM reranking: do the arithmetic.** Reranking the top 20 with a pointwise cross-encoder-style LLM means 20 forward passes of maybe 150 tokens each (query plus item text), that is 3,000 prefill tokens per query and no generation if you read a relevance score from a logit. At 20,000 QPS that is $6 \times 10^7$ prefill tokens per second. For a 1B-parameter model, prefill costs about $2 \times 10^9$ FLOPs per token, so $1.2 \times 10^{17}$ FLOPs per second. At an effective $3 \times 10^{14}$ FLOPs per second per GPU (realistic utilisation on a strong accelerator), you need about 400 GPUs at peak, plus headroom and replicas for tail latency, so 500 to 700. A 7B model makes that several thousand. That number usually ends the conversation about running it on all traffic.

**What to ship first.** In order:

1. **Distil.** Use the LLM offline to label query-item pairs at scale, and train the existing ranker or a small cross-encoder on those labels. Zero serving cost, usually most of the quality gain. See [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md).
2. **Cached head rewriting** as above.
3. **Targeted online LLM reranking** only for query classes where offline analysis shows a large gap (long, natural-language queries, perhaps 5 to 10% of traffic), with a small model, top 10 only, shared prefix caching of the query tokens, and a 40 ms deadline that falls back to the existing ranking.

**Guardrails.** Every LLM call has a deadline and a fallback; the LLM path is a feature flag with its own SLO dashboard; you log disagreements between LLM and production rankings, because a reranker that quietly drifts on a model-provider update is a silent incident. Rewrites that change intent ("cheap flights to Paris" rewritten to drop "cheap") must be checked by an offline eval set before each refresh.

The Staff move is refusing the framing "where do we put the LLM" and replacing it with "where does the LLM's knowledge pay for itself," which is mostly offline.

</details>

**Follow-ups:**

- Listwise LLM reranking with generation: how does the cost change?
- How would you detect that the cached rewrites have gone stale?
- What if leadership insists on LLM reranking for all traffic?

**Red flags:**

- Puts autoregressive generation on the synchronous path without a cost estimate.
- No fallback path when the LLM times out.

### Principal

#### Q04.20 — Unifying funnels across search, recommendations and ads
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your company runs three separate funnels: search, home-feed recommendations and ads, each with its own retrieval, feature pipelines and indexes. Leadership asks whether to unify them on shared infrastructure. What is your recommendation and multi-year plan?

**Listen for:**

- Separates layers that should be shared (indexing, ANN serving, feature store, embedding platform, logging) from those that should not (objectives, rankers, auction logic)
- Quantified benefits: cost, velocity, consistency, cross-surface signal
- Risks: coupled release cycles, lowest-common-denominator platform, migration cost, ads latency and compliance constraints
- Phased migration with exit criteria; platform team vs embedded model
- Success metrics at org level

<details markdown="1">
<summary>Model answer</summary>

Recommendation: unify infrastructure and representations, not objectives.

Share:

- **Index and ANN serving platform.** All three need sharded, replicated, filtered vector and inverted indexes with real-time updates. Building it three times is waste, and the shared version gets better engineering (hedging, autoscaling, recall probes, versioning).
- **Feature store and logging.** One definition of user and item features, one candidate-logging format with per-stage scores. This alone removes the train-serve and stage-to-stage skew that costs months of debugging.
- **Foundation embeddings.** Shared user and item embeddings trained on cross-surface behaviour (a search query and an ad click are evidence about the same user). Each surface fine-tunes or adds a head.
- **Experimentation and evaluation tooling.** Recall-against-ranker, funnel dashboards.

Keep separate:

- **Objectives and rankers.** Search optimises relevance and satisfaction; feeds optimise long-term engagement; ads optimise advertiser value times platform value under auction constraints and calibration requirements. Merging them yields compromises nobody wants.
- **Ads-specific constraints.** Budget pacing, auction, policy and legal review, stricter latency. Ads needs isolation (blast radius) and auditability.

Risks and mitigations: a platform that serves everyone slowly (mitigate with a thin, composable API and surfaces owning their configs); coupled releases (independent deploy units per tenant on shared code); migration cost and the temptation to stall (migrate one surface at a time, starting with the one gaining most).

Plan:

- **Year 0 to 0.5:** common logging and feature definitions; measure duplicated cost; pick the index platform (build vs buy: evaluate open-source engines vs in-house against scale, filtering, freshness needs).
- **Year 0.5 to 1.5:** migrate recommendations retrieval to shared index platform; then search; ads last with isolated deployment.
- **Year 1 to 2:** shared foundation user and item embeddings; surfaces consume them; measure lift on each surface.
- **Year 2+:** cross-surface candidate sources (search intent feeding recommendations, recommendation interest feeding ads targeting) under privacy and policy constraints.

Org model: a platform team owns infrastructure with surface teams as customers; success measured by cost per query, time-to-launch a new candidate source, and surface metric wins attributable to shared embeddings.

</details>

**Follow-ups:**

- Ads team refuses to migrate citing latency. How do you respond? (Dedicated capacity, SLO contract, prove with shadow traffic.)
- What would make you abandon the unified embedding? (Negative transfer measured on one surface; keep surface-specific towers.)

**Red flags:**

- "Merge everything into one model."
- No migration or risk plan.

#### Q04.21 — Where to invest the next year
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You have one year and a team of twelve for a mature recommendation funnel. How do you decide whether to invest in retrieval, pre-ranking, ranking or re-ranking? Make the decision process concrete.

**Listen for:**

- Headroom analysis per stage: oracle experiments
- Measured funnel losses and their business value
- Cost of each improvement path and risk
- Portfolio thinking: one big bet plus incremental wins
- Organisational constraints and dependencies

<details markdown="1">
<summary>Model answer</summary>

Decide with **headroom measurements**, not intuitions.

1. **Retrieval headroom.** Run an oracle: for a sample of traffic, expand retrieval depth 5 to 10x (offline, or online in a small arm with extra compute) and let the ranker choose. The lift of "ranker with a much bigger pool" bounds the value of better retrieval. If the lift is 0.3%, retrieval is not the bottleneck.
2. **Pre-ranking headroom.** Bypass the pre-ranker in a small arm (send all candidates to the ranker with extra compute). Gap equals the pre-ranker's loss.
3. **Ranking headroom.** Harder; estimate from offline-to-online correlation of past ranker launches, the gap between the production ranker and a much larger offline model, and label noise ceilings.
4. **Re-ranking headroom.** Page-level effects: compare with an arm that removes or randomises re-ranking constraints; analyse diversity and satisfaction metrics.

Multiply each headroom by achievable fraction (historically, teams capture 30 to 50% of measured headroom in a year) and divide by cost (headcount, compute, risk). Also consider strategic value not visible in short-term metrics: e.g., a retrieval platform that makes new candidate sources cheap enables future wins; a generative retrieval research bet might be a 2-year option.

Portfolio for twelve people: say six on the stage with the largest captured-headroom-per-cost, three on a cross-stage contract improvement (candidate logging and distillation pipeline, which benefits every stage), two on a research bet with explicit milestones and kill criteria, and one on cost efficiency to self-fund compute for the others.

Revisit quarterly; headroom moves once you capture some.

</details>

**Follow-ups:**

- The oracle shows retrieval headroom of 2%, but every retrieval launch for a year has been flat. What is happening? (Ranker cannot exploit new candidates; exposure bias; quotas.)

**Red flags:**

- Picks a stage based on what is fashionable.
- No measurement plan.

#### Q04.22 — Post-mortem: the funnel that ate its own diversity
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Over eighteen months, catalogue coverage (fraction of items getting any impressions) of a marketplace dropped from 40% to 18%, while short-term engagement rose steadily. Sellers are churning. Write the post-mortem: likely causes across the funnel and the systemic fixes.

**Listen for:**

- Each launch individually positive on short-term metrics; cumulative feedback loop
- Retrieval and ranker trained on own exposure; popularity bias amplified
- Metrics that did not measure ecosystem health (supply side)
- Fixes: exploration budgets, coverage guardrails, long-term holdouts, supply-side objectives
- Governance changes in launch criteria

<details markdown="1">
<summary>Model answer</summary>

Root cause: a closed feedback loop optimised against a myopic objective with no ecosystem guardrail. No single launch was wrong by its own criteria.

Contributing causes:

- **Retrieval trained on engagement logs** with in-batch negatives and no (or broken) logQ correction, which over-retrieves popular items; or with correction, still only positives from exposed items. Each retraining narrowed the pool further.
- **Ranker features dominated by historical engagement counts** that are zero for unexposed items, so new and long-tail items are scored low regardless of quality.
- **Re-ranking diversity applied at page level** (no two items from the same seller per page) but not at population level; the same few hundred sellers fill every page.
- **Launch criteria** were 2-week A/B engagement. Coverage decline is slow and invisible inside a 2-week test, and the treatment arm shares the ecosystem with control (marketplace interference), hiding the supply-side effect.
- **No owner for supply health.**

Fixes:

1. **Metrics and governance.** Add supply-side guardrails (catalogue coverage, Gini of impressions across sellers, new-seller time-to-first-sale) to launch review. Maintain a long-term holdout (e.g., 1 to 2% of users on a frozen funnel for 6 to 12 months) to measure cumulative effects.
2. **Exploration as a budget.** A fixed share of impressions for exploration of new or under-exposed items, with propensity logging; treat it as an investment with measured return (items discovered that later become top sellers).
3. **Debiasing.** Proper logQ correction, popularity-aware negatives, cold-start features (content-based), and features normalised by exposure (CTR with Bayesian shrinkage instead of raw counts).
4. **Objective.** Include a long-term value or supply-side term in the ranker's value function, e.g., value of information for under-exposed items.
5. **Experiment design.** Seller-side or market-level randomisation (switchback, cluster randomisation) for launches likely to affect supply.

The meta-lesson: optimisation pressure finds every unguarded dimension. The Principal's job is to make sure the metrics the org optimises include the things that kill the business slowly.

</details>

**Follow-ups:**

- How would you put a price on exploration? (Estimate future value of discovered items; compare to immediate engagement cost.)

**Red flags:**

- Blames one model.
- Proposes only "add diversity re-ranking".

#### Q04.23 — Build, buy or converge: the retrieval platform decision
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your company runs four retrieval stacks: a home-grown ANN service for recommendations, an open-source lexical engine for search, a managed vector database a product team adopted for an LLM assistant, and an ads index with its own budget-aware filtering. The CTO asks you for a three-year plan: converge on one platform, buy a vendor, or keep the four. What do you recommend and how do you defend it?

**Listen for:**

- Separates the layers: index engines, serving and orchestration, feature and embedding pipelines, evaluation.
- Decision criteria grounded in scale, differentiation and switching cost, not taste.
- Identifies where requirements truly differ (ads budgets and pacing, freshness, filtering, hybrid scoring).
- Phased plan with measurable exit criteria and a reversible first step.
- Org and ownership model, including what happens to the teams that own the stacks today.

<details markdown="1">
<summary>Model answer</summary>

I would not recommend any of the three options as stated. I would converge the layers that are commodity and expensive to duplicate, keep the engines pluggable, and buy only where we are not differentiated and scale is modest.

**Decompose.** A retrieval stack has four layers: (1) the index engine (ANN, inverted index, filtering); (2) the serving layer (fan-out, deadlines, mixing, caching, versioning); (3) pipelines (embedding generation, index builds, real-time updates); (4) evaluation (judged sets, recall measurement, shadow traffic, attribution). Duplication hurts most in layers 2 to 4: four teams each building model-version cutover, deadline handling and recall dashboards. Engine diversity hurts less and is sometimes justified.

**Where requirements really differ.** Ads needs budget-aware eligibility, pacing-driven filtering updated in seconds, and auction-aware candidate selection; forcing it onto a generic vector database risks revenue. Search needs strong lexical matching and hybrid fusion. The LLM assistant needs moderate scale, fast iteration and access control at document level. Recommendations need the largest ANN scale and the cheapest cost per query.

**Recommendation.**

- **Year 1:** build a common serving and evaluation layer: one request contract, one mixer, one versioned embedding registry, one recall-measurement harness. Engines plug in behind an interface. This is reversible and pays off immediately because every stack gets deadlines, versioning and shadow traffic for free. Exit criterion: three of four stacks serve through it, with no latency regression.
- **Year 2:** consolidate engines where the data says so. Benchmark the home-grown ANN against the managed vector database and a mature open-source engine on our own workloads: recall at fixed latency, cost per thousand queries at our QPS, update throughput, filter performance at low selectivity. At recommendation scale (billions of vectors, hundreds of thousands of QPS) owning the engine is usually cheaper; at assistant scale (tens of millions of documents) the managed product is usually cheaper once engineer time is counted. Keep ads on its own engine unless the benchmark shows parity on budget filtering.
- **Year 3:** unify pipelines (embedding generation and real-time indexing) and retire the stacks that lost the benchmark.

**Costs and risks.** Vendor lock-in is real but bounded if the serving layer owns the interface and embeddings stay in our storage. The larger risk is organisational: platform programmes fail when they promise savings in year one and ship nothing users feel. Fund the platform team from the teams whose duplicated work it removes, and give product teams a written escape hatch: they may bypass the platform if it misses an agreed SLO for a quarter.

**People.** The teams that own the stacks become engine owners or move into the platform; their expertise is the asset. Announcing "we are replacing your system" before the benchmark is the fastest way to lose the people who know where the bodies are buried.

See [Production ML systems](./22_production_ml_systems.md) and [Staff and Principal leadership](./24_staff_and_principal_leadership.md) for the operational and organisational side.

</details>

**Follow-ups:**

- The managed vector database wins every benchmark. Do you move recommendations onto it?
- How do you measure whether the platform is working in year 1?
- Ads leadership refuses to join. Now what?

**Red flags:**

- Picks a vendor or a full rewrite on technology preference alone.
- Treats all four workloads as having the same requirements.

#### Q04.24 — When the consumer of retrieval is an agent, not a person
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Within two years you expect a large share of your search traffic to come from LLM agents: your own assistant and third-party agents calling your search API on behalf of users. What breaks in a funnel that was designed for a human scanning ten blue links, and what would you change in the architecture, metrics and business model over the next three years?

**Listen for:**

- Different consumption pattern: agents read more results, issue many reformulated queries, and do not click.
- Metrics shift from click-based to task completion and answer-grounding quality.
- Funnel changes: deeper result sets, passage-level retrieval, structured outputs, higher recall over precision at top positions.
- Cost and abuse: query volume per task, rate limits, pricing, caching of agent query patterns.
- Ads and attribution when the "user" never sees a page.

<details markdown="1">
<summary>Model answer</summary>

Several funnel assumptions change at once.

**Assumption 1: position bias and a top-10 cutoff.** A human looks at the first few results; precision at the top dominates. An agent can read 50 results in a single context window and synthesise. Recall within the top 50 to 100 now matters more than the order of the first three, which changes the optimisation target for the ranker and the depth the funnel must deliver at low latency. The funnel's last stage should output well-calibrated relevance and coverage across intents, not just a sorted list.

**Assumption 2: one query per need.** Agents decompose tasks and fire many queries, often 5 to 20 per user task, with programmatic reformulations. Traffic can grow several-fold with no growth in users. Capacity planning moves from QPS per user to queries per task, and caching changes: agent queries are long, templated and highly repetitive across users, so semantic caching of results (keyed by normalised intent, with care for personalisation and freshness) becomes much more valuable.

**Assumption 3: documents as the unit.** Agents want passages, structured attributes and provenance to ground answers. The index needs passage-level or chunk-level retrieval, structured fields exposed in the response, and stable identifiers so the agent can cite. This is where retrieval and the retrieval-augmented generation stack in [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md) converge.

**Assumption 4: clicks as labels.** Agents do not click, so the main training signal for learning to rank disappears for that traffic. Replace it with: which results the agent cited in its final answer, downstream task success (did the user accept the answer, buy the item, book the flight), and LLM-judge relevance labels calibrated against human judgements. Each of these has biases; citation is positionally biased exactly like clicks, so the debiasing toolkit transfers. See [Evaluation metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

**Assumption 5: ads on a page.** Sponsored results shown to an agent may never reach a person, or reach them paraphrased. The business needs new formats (sponsored, clearly labelled structured offers the agent must disclose), new attribution (conversion after an agent-mediated task) and pricing for third-party agent API access. This is a commercial decision as much as a technical one, and the retrieval architecture should make it possible, for example by returning sponsored items in a separate, labelled field rather than mixed into organic results.

**Three-year plan.**

- **Year 1:** segment traffic by consumer type (human, first-party agent, third-party agent) everywhere: logging, metrics, rate limits, cost. You cannot manage what you cannot separate. Ship passage-level retrieval and a structured response format. Start collecting citation and task-success signals.
- **Year 2:** train ranking objectives per consumer type; the agent path optimises recall at depth and grounding quality, the human path keeps top-heavy metrics. Build semantic caching for agent traffic. Price third-party access by cost to serve.
- **Year 3:** treat the agent interface as a first-class product with SLOs, versioned contracts and an evaluation suite of agent tasks, and fold ads into it with explicit disclosure rules.

**Bets and hedges.** The bet is that agent traffic grows; the hedge is that segmentation and structured responses help human search too (rich results, comparisons), so year-1 work pays off even if agent adoption is slower. The risk to name is cannibalisation: a perfect agent answer reduces page views and ad impressions, and the organisation must decide openly whether it optimises for user value or for current revenue per query.

</details>

**Follow-ups:**

- A third-party agent scrapes your API at 10 times expected volume. What controls exist in the architecture?
- How do you prevent an agent from being steered by adversarial content in retrieved documents?
- Which current metric would you be most willing to stop reporting to leadership?

**Red flags:**

- Assumes the existing click-trained ranker transfers to agent traffic unchanged.
- Ignores the cost and revenue implications of query volume per task.

## Case study / design exercise

**Prompt.** Design the retrieval architecture for a short-video platform's "For You" feed. 1.5 billion videos, 50 million new per day, 300M daily active users, 150k peak QPS, end-to-end p99 of 250 ms. New videos must be recommendable within 5 minutes. The product cares about long-term retention and creator ecosystem health.

**Constraints and numbers to give when asked.**

- Ranker can afford 1,000 candidates per request at current GPU budget.
- Item embeddings: 128-d; user histories average 2,000 interactions.
- Budget for retrieval stage: 40 ms p99.
- Retrieval infrastructure budget: comparable to 20% of ranking cost.

**Expected phases.**

1. Clarify objectives and constraints (5 min): what "good" means, freshness, creator health, regions.
2. Funnel design and budgets (10 min): stages, candidate counts, latency budget per stage, recall SLOs.
3. Candidate sources (10 min): long-term interest two-tower, short-term session item-to-item, following, fresh, trending, exploration; quotas and allocation.
4. Indexing and freshness (5 to 10 min): base plus delta, sharding, memory math, versioning.
5. Evaluation and iteration (5 to 10 min): recall against ranker, source ablations, coverage guardrails, long-term holdouts.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Funnel and budgets | Sensible stages and counts with latency split | Derives counts from recall curves and cost; plans adaptive depth |
| Candidate sources | Multiple sources with quotas | Learned allocation; exploration as budgeted investment with measured return |
| Indexing | Base plus delta, sharding, memory math correct | Multi-region, version rollouts, build validation and canary |
| Evaluation | Recall against ranker and A/B | Funnel attribution, supply-side guardrails, long-term holdouts |
| Ecosystem | Mentions diversity | Treats creator health as an objective with mechanism and governance |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Budgets.** 250 ms p99: 20 ms user context and features; 40 ms retrieval; 25 ms hydration; 15 ms pre-ranking (5,000 to 1,000); 80 ms ranking; 20 ms re-ranking and policy; remainder slack.

**Sources and quotas (initial).**

- Long-term interest two-tower over ANN: 2,000 candidates. Multiple user embeddings (multi-interest, e.g., 4 to 8 interest vectors) each retrieving 250 to 500 to avoid the single-vector averaging problem.
- Short-term session: item-to-item neighbours of the last 10 engaged videos, from a co-engagement graph updated in streaming: 1,000.
- Following: recent posts by followed creators: 500.
- Fresh content retriever: delta index restricted to the last 24 hours, content-only embeddings: 500.
- Trending by region and topic: 300.
- Exploration: 200 sampled from under-exposed eligible items with logged propensities.

Union about 4,500 after dedupe; pre-ranker (distilled from ranker) reduces to 1,000.

**Indexing.** 1.5B times 128-d float32 = 768 GB raw; with PQ to 32 bytes per vector, 48 GB plus graph or IVF overhead; shard into ~16 shards of about 100M items each, replicated per QPS (150k QPS with each replica doing ~2k QPS for the two-tower query implies ~75 replicas per shard group, or fewer with GPU indexes). Fresh delta: 50M per day in a separate in-memory index with full-precision vectors; base rebuilt daily. Tombstones for takedowns. Index manifest carries model version; query and item towers are released together, with blue-green index stacks during model upgrades.

**Evaluation.** Daily recall-against-ranker on 0.5% logged candidate sets; per-source marginal ablations monthly; latency and timeout dashboards per source; freshness SLO (time-to-first-impression of new videos); coverage and creator-level Gini as launch guardrails; 1% long-term holdout.

**Evolution.** Learned quota allocation conditioned on user tenure and session context; multi-interest models; later, evaluate generative retrieval as an additional source rather than a replacement.

</details>

## Rapid-fire round

1. What is the probability a request fanning out to 50 shards hits at least one shard p99?
2. Why does RRF need no score calibration?
3. Default $k$ in RRF?
4. Name three non-embedding candidate sources for recommendations.
5. Why log full candidate sets on a sample of traffic?
6. What is a tombstone?
7. Why must query and item towers share a model version?
8. Why apply policy filters after the candidate cache?
9. Pre-ranker's primary offline metric?
10. Two ways to cut tail latency without adding capacity.
11. Why is per-shard depth $K/S + c\sqrt{K/S}$ enough?
12. Why does a source's share of final impressions overstate its marginal value?

<details markdown="1">
<summary>Answers</summary>

1. $1 - 0.99^{50} \approx 0.39$.
2. It uses only ranks, which are scale-free.
3. 60.
4. Co-engagement item-to-item graph, followed creators, trending, rules, fresh content, exploration.
5. To measure recall against the ranker, distil pre-rankers and correct selection bias.
6. A deletion marker checked at query time instead of physically removing the item from the index.
7. Dot products between embeddings from different models are not meaningful.
8. Because cached candidates may include items deleted, blocked or taken down since caching.
9. Recall of the ranker's top-$k$ within the pre-ranker's output.
10. Hedged requests and deadline-bounded partial results (also tied requests, reducing fan-out).
11. The count of global top-$K$ on a shard is approximately Binomial with mean $K/S$ and standard deviation about $\sqrt{K/S}$.
12. Other sources would have supplied substitutes for many of those slots.

</details>

## Preparation notes for candidates

- Practise the arithmetic until it is automatic: fan-out tails, capacity (QPS times items times per-item cost), index memory (items times dimensions times bytes), per-shard depth.
- For every stage, be able to state what it is optimising, how it is evaluated relative to the next stage, and what data it trains on.
- Prepare one real story of a cross-stage issue (version skew, exposure bias, objective misalignment) and how you diagnosed it.
- Common traps: quoting averages instead of tails, measuring retrieval against clicks only, ignoring other sources when measuring a new one, forgetting freshness and deletes.
- Build a toy: BM25 plus a dense retriever over a public corpus, fuse with RRF and convex combination, rerank with a cross-encoder, and measure recall against the reranker at different depths.

## Further reading

- Covington et al., 2016, *Deep Neural Networks for YouTube Recommendations* — the canonical two-stage candidate generation and ranking architecture.
- Dean and Barroso, 2013, *The Tail at Scale* — fan-out tail amplification and hedged requests.
- Cormack et al., 2009, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* — the RRF paper.
- Bruch et al., 2023, *An Analysis of Fusion Functions for Hybrid Retrieval* — when convex combination beats RRF.
- Ma et al., 2018, *Entire Space Multi-Task Model* (ESMM) — sample selection bias in staged funnels.
- Yi et al., 2019, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* — retrieval training at YouTube scale.
- Eksombatchai et al., 2018, *Pixie: A System for Recommending 3+ Billion Items to 200+ Million Users in Real-Time* — graph-based candidate generation.
- Wang et al., 2020, *COLD: Towards the Next Generation of Pre-Ranking System* — pre-ranking design trade-offs.
- Chen et al., 2019, *Top-K Off-Policy Correction for a REINFORCE Recommender System* — exposure bias and off-policy correction in recommendation funnels.
