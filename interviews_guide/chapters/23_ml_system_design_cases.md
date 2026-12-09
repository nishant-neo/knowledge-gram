---
title: "23 - ML System Design Cases"
tags: [interviews, system-design, recommendation, search, ads, rag, generative-retrieval, notifications]
---

# 23. ML system design cases

[Contents](../README.md) | [Previous: Production ML systems](./22_production_ml_systems.md) | [Next: Staff and principal leadership](./24_staff_and_principal_leadership.md)

> *A design is a list of the things you chose not to build, defended.*

## Why this matters at Staff and Principal level

The ML system design interview is where the loop decides the level. Coding rounds filter; depth rounds verify knowledge; the design round reveals whether a candidate can hold a whole system in their head, reason from numbers, make trade-offs under uncertainty, and lead a conversation with someone who knows more than they do about some part of it. It is the closest proxy we have for what a Staff or Principal engineer does on a Tuesday afternoon in a design review.

Senior candidates plateau in recognisable ways. They draw the canonical funnel (retrieval, ranking, re-ranking) and then fill it with model names. They do not ask what success means, they do not compute anything, and they do not say what they would build first. When probed, they go deeper into the model and further away from the system. Staff candidates anchor every box to a number (latency, QPS, memory, label volume), explain the objective and how it will be measured, sequence the work, and name the two or three decisions that matter most. Principal candidates do all of that and also reason about the system over years: how it evolves, what the organisation needs to build it, what platform bets it implies, and what will break at 10x.

This chapter is a set of full mock interviews. Each case is written so that an interviewer can run it from the page and a candidate can practise against it. The model answers are deliberately opinionated: they represent one strong path, not the only one. Interviewers should reward well-argued alternatives.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Problem framing | Accepts the prompt as given | Clarifies objective, constraints and success metric; reframes when needed | Questions whether this is the right problem; connects to business strategy and adjacent systems |
| Quantitative grounding | Few numbers | Back-of-envelope for QPS, latency, memory, label volume drive design choices | Uses numbers to rule out whole design families; models cost and capacity over years |
| Architecture | Canonical funnel with plausible components | Funnel with justified stage sizes, objectives per stage, data flows and feedback loops | Platform-level view: shared components, evolution path, build vs buy, failure isolation |
| Depth on demand | Goes deep on one model | Goes deep on any probed area with mechanism and trade-offs | Goes deep and connects the detail back to system-level consequences |
| Evaluation and iteration | Mentions A/B test | Offline-online plan, guardrails, launch sequence, V0 to V2 roadmap | Long-term measurement, org design, risk management and research bets |

## How to run a design interview

### Time-boxing a 45-60 minute round

| Phase | Time | Interviewer goal |
|---|---|---|
| Framing and clarification | 5-8 min | Does the candidate define the objective, users, constraints and success? |
| Back-of-envelope | 3-5 min | Do numbers drive decisions? |
| High-level architecture | 8-10 min | Is the skeleton sound, with justified stages and data flows? |
| Deep dives | 20-25 min | Two or three probes chosen by the interviewer; this is where levelling happens |
| Evaluation, launch, evolution | 5-8 min | Offline-online plan, risks, roadmap |
| Candidate questions or wrap | 2-3 min | |

### Phases and what to listen for

1. **Framing.** Strong candidates ask about the product goal before the model goal, then pin a measurable objective. Weak ones ask about data formats.
2. **Numbers.** Request volume, catalogue size, latency budget, label rates. A strong candidate converts these into stage sizes ("1,000 candidates times 200 features in 50 ms means a heavy model can't see all of them").
3. **Architecture.** Look for explicit interfaces between stages, who owns what objective, where features come from, and where the feedback loop closes.
4. **Deep dives.** The interviewer drives. Pick areas the candidate glossed over, or areas closest to the team's work. Escalate until the candidate reaches the edge of their knowledge; how they behave there is the signal.
5. **Evaluation and evolution.** What ships first, how it is measured, what is V2, what is risky.

### Steering

- If the candidate is stuck in clarification for more than 8 minutes, say "Assume X and Y; go."
- If they sprint to models, ask "What are we optimising, and how will you know it worked?"
- If they stay at boxes-and-arrows, pick a box and ask "How exactly does this work, and what does it cost?"
- If they go deep too early, ask "Before we go there, give me the end-to-end path."
- Never rescue silently. If you give a hint, note it; hints are information for levelling.

### Levelling

Senior: sound canonical design, good depth in one or two areas, needs steering. Staff: drives the conversation, makes numbers-backed choices, handles any probe with mechanism, names risks and sequencing unprompted. Principal: everything at Staff plus reframing the problem when warranted, evolution over years, org and platform implications, and a crisp articulation of the two or three bets that matter. A candidate who designs a beautiful system for the wrong objective does not pass at Staff.

## Case 1: Home-feed recommendation for a video platform at 500M DAU

### Prompt

"Design the home feed for a video platform with 500M daily active users. Users open the app and see a scrollable feed of videos (mixed long-form and short-form). Design the recommendation system end to end."

### Clarifying questions to expect

- What is the business objective: watch time, retention, satisfaction, creator ecosystem health? Is there ads revenue in the feed?
- Long-form vs short-form mix; autoplay or click-to-play; full-screen or grid?
- Catalogue size and upload rate; how important is fresh content?
- Latency budget per feed request; page size; how often is a feed refreshed?
- Existing signals: watch history, likes, follows, search history, surveys?
- Policy constraints: integrity, borderline content, regional rules, minors.

### Scale numbers

| Quantity | Assumption | Consequence |
|---|---|---|
| DAU | 500M, about 8 feed sessions per user per day, 2 requests per session | About 8B feed requests per day, average 90K QPS, peak 250K QPS |
| Catalogue | 2B videos total, about 300M eligible after quality and recency filters | Retrieval must use ANN or inverted indices; no full scoring |
| Uploads | 30M per day | Cold-start pipeline must index within minutes |
| Latency | 200 ms p99 server-side for the feed request | About 30 ms retrieval, 20 ms pre-rank, 60-80 ms heavy rank, 20 ms re-rank |
| Labels | About 100B impressions per day | Training data is abundant; sampling and storage cost dominate |

### Reference architecture

```mermaid
flowchart LR
  U[User request] --> F[Feature fetch user and context]
  F --> R1[Two-tower ANN]
  F --> R2[Follow graph and subscriptions]
  F --> R3[Item-to-item from recent watches]
  F --> R4[Fresh and trending]
  F --> R5[Exploration source]
  R1 --> M[Merge and dedupe about 3000]
  R2 --> M
  R3 --> M
  R4 --> M
  R5 --> M
  M --> P[Pre-rank about 500]
  P --> H[Heavy multi-task ranker]
  H --> V[Value model blend]
  V --> RR[Re-rank diversity integrity ads slots]
  RR --> S[Served page]
  S --> L[Impression and engagement logs]
  L --> T[Training pipelines]
  T --> R1
  T --> H
```

### Deep-dive probes

**Probe 1.1: What is the objective, concretely?**

<details markdown="1">
<summary>Model answer</summary>

I would not optimise raw watch time. It rewards long, low-quality content and compulsive sessions and is easily gamed. The feed's objective is a value model:

$$
V(u, i) = \sum_k w_k \, \hat p_k(u, i) \cdot g_k
$$

over heads $k$ such as click/start, expected watch seconds (capped and normalised by video length to avoid favouring long videos), completion, like, share, follow-creator, and negative heads (hide, "not interested", report, skip within 3 seconds) with negative weights. Weights are set so each head contributes in a common currency, ideally "expected satisfied seconds", fitted by regressing survey satisfaction and long-term retention on the heads.

Decision metric for experiments: satisfied watch time per user (watch time weighted by a survey-trained satisfaction model) with guardrails on daily active days, negative feedback rate, creator exposure distribution, and latency. North star: 28-day retention or weekly active days.

Long-form and short-form need normalisation: watch seconds for a 30-second clip and a 30-minute video are not comparable. Use expected watch fraction and a per-format calibration so the blend does not systematically favour one format.

</details>

**Probe 1.2: Retrieval design and how many candidates from each source.**

<details markdown="1">
<summary>Model answer</summary>

Sources and roles:

- **Two-tower ANN** (main personalised source): user tower over recent watch sequence, long-term interest embedding, demographics, context; item tower over content embeddings (video, audio, title via a multimodal encoder), creator, freshness. Trained with sampled softmax with in-batch plus mixed negatives and logQ correction for popularity. Retrieves about 1,000 from an ANN index of 300M items (IVF-PQ or ScaNN-style; at 64 dims INT8 that is about 20 GB, sharded across replicas).
- **Multi-interest retrieval**: 4-8 user interest vectors (e.g., via clustering of history or a capsule-style extractor), 150 each, to avoid one dominant interest swamping others.
- **Follow/subscriptions**: recent uploads from followed creators, about 300.
- **Item-to-item**: from the last 10 watched videos, nearest neighbours by co-watch embeddings, about 500.
- **Fresh/trending**: per-region and per-language trending, about 200.
- **Exploration**: new uploads with predicted quality, about 100, with randomised selection.

Quotas are tuned by incremental contribution: for each source, the fraction of final-page items that only it supplied. A source with zero incremental contribution over a month is cut. Merging dedupes by video ID and by near-duplicate content hash (re-uploads).

Latency: sources run in parallel; ANN p99 under 15 ms; the merge yields about 3,000 candidates.

</details>

**Probe 1.3: The heavy ranker: architecture, features, training data.**

<details markdown="1">
<summary>Model answer</summary>

**Architecture**: multi-task model with shared bottom over feature interactions (a DCN-v2 style cross network plus deep MLP), a user-history encoder (target attention over the last 200-1,000 watches; long-sequence via retrieval-based sub-sequence selection), and task towers per head with MMoE or PLE-style gating to reduce negative transfer between engagement and satisfaction tasks. Position and device as a shallow bias tower used at training and dropped at serving to reduce position bias.

**Features**: user (history sequence, long-term embeddings, activity), item (content embeddings, creator stats, age, counters at 1h/1d/7d), user-item cross (has watched creator before, topic affinity), context (time, device, network).

**Training data**: viewed impressions (not merely served), with labels from engagement within the session. Negative downsampling for click/start heads with calibration correction. Continuous training: streaming updates every 15-30 minutes for sparse embeddings; daily warm start; monthly full retrain.

**Serving**: about 500 candidates times about 1,500 features in 60 ms. GPU inference with batched candidates; user-side computation (sequence encoder) done once per request and broadcast. Model size: a few billion sparse parameters, about 100M dense.

</details>

**Probe 1.4: Cold start for new videos and new users.**

<details markdown="1">
<summary>Model answer</summary>

**New videos (30M per day)**: content embeddings available within minutes of upload (multimodal encoder); index them into a dedicated fresh-content ANN index updated every few minutes (the main index rebuilds daily). The ranker sees content features and creator features, so it can score new videos without ID embeddings. A dedicated exploration budget (e.g., 2-5% of impressions) is allocated to new uploads, routed via a bandit that targets audiences predicted from content similarity, then graduates videos with good early signals to normal ranking. Measure: share of new uploads that get at least N impressions within 24 hours, and the eventual engagement of graduated videos.

**New users**: onboarding interest selection; context (country, language, device, acquisition channel); popular-in-region with diversity; fast in-session adaptation via the sequence model (it updates as soon as the user watches 2-3 videos). Evaluate day-1 and day-7 retention for new users as a guardrail on every launch.

</details>

**Probe 1.5: Re-ranking and feedback loops.**

<details markdown="1">
<summary>Model answer</summary>

Re-ranking takes the top 100 by value and builds the page: diversity (no more than 2 from the same creator in 10; topic spread via MMR or a DPP-style kernel over a fixed topic embedding), format mix, integrity demotions (borderline content classifiers), ad slot insertion (ads ranked by a separate system; slots placed at policy-defined positions), and freshness boosts.

Feedback loops: the model trains on what it shows. Symptoms: narrowing interests, rising impression Gini, creators unable to break out. Mitigations: exploration traffic with logged propensities; multi-interest retrieval; diversity in re-ranking; monitoring coverage and per-user topic entropy over weeks; long-term holdback to see cumulative effects.

</details>

### Failure modes

- Optimising watch time without satisfaction penalties; a slow drift to compulsive or borderline content.
- Format bias: long-form dominates because expected seconds are larger.
- Retrieval index staleness: new content missing for hours.
- Calibration drift across heads silently reweighting the blend.
- Training on served-but-unseen impressions as negatives.
- Creator ecosystem collapse from popularity feedback loops.

### Rubric

| Area | Staff bar | Principal bar |
|---|---|---|
| Objective | Multi-head value model with satisfaction and negative signals; decision metric and guardrails | Explicit common-currency weights fitted to long-term outcomes; creator ecosystem as a first-class objective |
| Retrieval | Multiple sources with quotas justified by incremental recall; ANN sizing | Multi-interest and exploration sources; deprecation process for sources; index freshness architecture |
| Ranking | MTL with sequence modelling, position debiasing, calibration | Negative transfer handling, cost per candidate trade-off, long-sequence strategy |
| Cold start | Content features, fresh index, exploration budget | Graduation bandit with measured ecosystem outcomes |
| Evaluation | Offline per stage, A/B with guardrails | Long-term holdback, surrogate for retention, offline-online correlation tracking |

## Case 2: E-commerce product search with hybrid retrieval and LLM reranking

### Prompt

"Design product search for a large e-commerce marketplace. Users type queries; we return a ranked list of products. Leadership wants to use LLMs to improve relevance. Design the system."

### Clarifying questions to expect

- Objective: conversion, GMV, relevance, long-term trust? Sponsored products in results?
- Catalogue size, update rate (price and stock change constantly), seller count.
- Query distribution: head vs tail; languages; voice; typos.
- Latency budget; mobile vs desktop.
- Do we have human relevance judgements? Budget for them?
- LLM budget: cost per query allowed; can we host our own models?

### Scale numbers

| Quantity | Assumption | Consequence |
|---|---|---|
| Queries | 1B per day, peak 30K QPS | LLM in the hot path for every query is costly |
| Catalogue | 500M SKUs, 10% change price or stock daily | Index must support real-time attribute updates |
| Query distribution | Top 10K queries are 35% of traffic; 60% of distinct queries seen once per month | Cache for head; generalisation for tail |
| Latency | 300 ms p99 end-to-end, 150 ms for ranking | LLM reranker only on a small top-K or offline |
| Labels | Clicks, add-to-cart, purchases; 50K human-judged query-product pairs per month | LLM-as-judge can scale labels |

### Reference architecture

```mermaid
flowchart LR
  Q[Query] --> QU[Query understanding]
  QU --> LEX[Lexical BM25 index]
  QU --> DEN[Dense bi-encoder ANN]
  QU --> STR[Structured filters category brand price]
  LEX --> M[Merge about 2000]
  DEN --> M
  STR --> M
  M --> L1[GBDT or small NN ranker about 200]
  L1 --> L2[Cross-encoder relevance plus LTR about 50]
  L2 --> B[Business blend ads diversity]
  B --> SERP[Results page]
  QU --> C[Head query cache with LLM precomputed reranks]
  C --> B
```

### Deep-dive probes

**Probe 2.1: Why hybrid retrieval, and how do you merge?**

<details markdown="1">
<summary>Model answer</summary>

Lexical retrieval (BM25 over title, brand, attributes, with field boosts) is precise for exact-match queries: model numbers, brands, specific attributes ("iphone 15 pro 256gb"). Dense retrieval (a bi-encoder fine-tuned on query-purchase pairs with hard negatives) handles vocabulary mismatch and intent ("shoes for standing all day"). Each fails where the other wins; on e-commerce benchmarks, hybrid typically improves recall at 1,000 by several points over either alone, with the largest gains on tail queries.

Merging: union candidates from each source with per-source quotas, then let the L1 ranker score the union with features from both (BM25 score, dense similarity, field matches). Avoid score-level fusion with fixed weights in the retrieval layer; reciprocal rank fusion is a reasonable baseline when no learned ranker exists. Learned sparse retrieval (SPLADE-style) is an alternative that gets some semantic matching inside an inverted index, which simplifies infrastructure; worth evaluating when operating two stacks is the bottleneck.

Attribute constraints from query understanding (category, brand, price, size) are applied as filters at retrieval where confident, and as features where not; hard filtering on a misclassified category is a top cause of zero-result queries.

</details>

**Probe 2.2: Where exactly do LLMs go, given cost?**

<details markdown="1">
<summary>Model answer</summary>

Options, cheapest first:

1. **Offline, for labels.** Use a strong LLM as relevance judge (with a rubric: exact, substitute, complement, irrelevant) on millions of query-product pairs. Calibrate against human judgements (measure agreement, e.g., Cohen's kappa; expect 0.6-0.8 with a good prompt). Use the labels to train the cross-encoder and the LTR model. Highest ROI.
2. **Offline, for query understanding.** For the top few million queries, precompute LLM-derived rewrites, attribute extraction, and intent classification; cache. Covers most traffic.
3. **Offline, for item enrichment.** Generate structured attributes and normalised titles from messy seller listings; improves both lexical and dense retrieval.
4. **Distilled online models.** Distil the LLM judge into a cross-encoder of 100-300M parameters that scores top 50 in about 20-40 ms on GPU.
5. **Online LLM reranking** of top 10-20 for tail queries only, under a strict latency and cost budget. At 30K QPS, a 7B model scoring 20 products per query (about 2K tokens each request) is on the order of 60M tokens/s, which is a very large GPU fleet; restrict to queries where the distilled model is uncertain, perhaps 5% of traffic, and consider async (rerank on scroll).
6. **Head query precompute.** For the top 100K queries, run expensive LLM reranking offline hourly and cache the ordering; blend with real-time signals (stock, price).

My design: 1, 2, 3, 4 and 6 at launch; 5 as an experiment.

</details>

**Probe 2.3: Ranking objective: relevance vs conversion.**

<details markdown="1">
<summary>Model answer</summary>

Pure conversion optimisation promotes cheap, popular items regardless of query fit and leads to "why am I seeing this" moments that erode trust. Pure relevance ignores price, reviews and availability. I would use a two-component score: a relevance model (cross-encoder trained on LLM and human labels) and an engagement model (LTR on purchases, add-to-cart, clicks, with position debiasing), combined with relevance as a gate: items below a relevance threshold cannot be boosted by engagement. The final LTR model can take relevance as a feature, but a hard floor prevents the engagement model from overriding relevance on head queries with strong purchase priors.

Metrics: offline NDCG on human/LLM judgements for relevance; online conversion rate, GMV per search, null and abandonment rate, reformulation rate as a negative signal, and a periodic human-rated relevance audit (defect rate in top 10).

</details>

**Probe 2.4: Freshness of price and stock.**

<details markdown="1">
<summary>Model answer</summary>

Out-of-stock items in results are a top complaint. Index design separates static content (title, description, embeddings, rebuilt daily or on change) from volatile attributes (price, stock, delivery promise) stored in a fast key-value store or updated in the search engine via partial updates within seconds. Filtering on stock happens after retrieval using the live store; retrieve more candidates than needed to absorb filtered items. Ranking features read live price and delivery estimates. Cached head-query rankings are post-filtered and re-blended with live attributes before serving.

</details>

### Failure modes

- LLM judge bias (prefers verbose titles, brand-name items) leaking into ranking; mitigated by human calibration sets and audits.
- Hard filters from query understanding wrongly excluding relevant items.
- Cached head rankings serving out-of-stock or stale prices.
- Sponsored results degrading relevance without a relevance floor.
- Vocabulary drift in dense retrieval for new product categories.

### Rubric

| Area | Staff bar | Principal bar |
|---|---|---|
| Retrieval | Hybrid lexical plus dense with justification and merge strategy | Evaluates learned sparse as consolidation; query-class-specific routing |
| LLM usage | Offline labels and distilled cross-encoder; explicit cost math | Portfolio of LLM uses ranked by ROI; long-term plan as LLM cost falls |
| Objective | Relevance gate plus engagement LTR | Trust metrics, seller ecosystem effects, sponsored-organic balance policy |
| Freshness | Separation of static and volatile attributes | End-to-end consistency guarantees and SLOs |
| Evaluation | Human and LLM judgements plus A/B | Judge calibration programme; defect-rate audits; offline-online correlation tracking |

## Case 3: Ads ranking and bidding with CTR/CVR and autobidding

### Prompt

"Design the ads ranking and delivery system for a social platform's feed ads. Advertisers set budgets and objectives (clicks, conversions, app installs). Design the ranking, auction and bidding."

### Clarifying questions to expect

- Auction type (second-price, GSP, VCG, first-price)? Pricing rules?
- Advertiser objectives and bid types: manual CPC, target CPA, maximise conversions, ROAS?
- How are ads interleaved with organic content? Ad load policy?
- Attribution windows; conversion sources (pixels, server-side APIs, app SDKs)?
- Number of advertisers and active ads; budget sizes.
- Privacy constraints on conversion tracking.

### Scale numbers

| Quantity | Assumption | Consequence |
|---|---|---|
| Ad requests | 50B per day, peak 1.5M QPS | Ranking cost per ad request is a key constraint |
| Active ads | 20M ads from 5M advertisers | Retrieval and targeting filters needed |
| Latency | 100 ms p99 for ad selection | About 15 ms retrieval, 50 ms ranking |
| CTR | About 1%; CVR given click about 2-5% | Conversions are sparse; need transfer learning and delayed feedback handling |
| Budgets | Daily budgets; many small advertisers | Pacing must be smooth and robust |

### Reference architecture

```mermaid
flowchart LR
  R[Ad request] --> T[Targeting and eligibility filters]
  T --> AR[Ad retrieval two-tower and rules about 2000]
  AR --> LR[Light ranker about 200]
  LR --> HR[Heavy ranker pCTR pCVR heads]
  HR --> BID[Bid computation per objective]
  BID --> AU[Auction eCPM plus quality]
  AU --> AL[Ad load and placement policy]
  AL --> S[Served ad]
  S --> LOG[Impression click conversion logs]
  LOG --> CAL[Calibration and training]
  LOG --> PACE[Budget pacing controller]
  PACE --> BID
```

### Deep-dive probes

**Probe 3.1: How do ads rank, and why does calibration matter so much here?**

<details markdown="1">
<summary>Model answer</summary>

Each eligible ad's expected value to the platform for this impression is

$$
\text{eCPM} = 1000 \times b \times \hat p_{\text{action} \mid \text{imp}}
$$

where $b$ is the bid per action. For a CPA campaign, $\hat p_{\text{action} \mid \text{imp}} = \hat p_{ctr} \cdot \hat p_{cvr}$. Ranking by eCPM plus a quality term (to penalise ads users dislike: predicted hide or negative feedback) gives the total value score.

Calibration matters because predictions are multiplied by money. If $\hat p_{cvr}$ is 20% high for one advertiser vertical, those advertisers win auctions they should not and, under conversion-based billing or autobidding targets, their actual CPA misses targets; under click billing with second-price, they also pay prices set by miscalibrated competitors. Calibration errors across segments transfer money between advertisers and erode trust. That is why ads models are judged primarily on NE and segment-level calibration, not AUC.

Pricing: generalized second price charges the winner the minimum bid needed to keep its rank, $\text{price} = \text{eCPM}_{\text{next}} / (1000 \cdot \hat p_{\text{winner}})$ per action, plus reserve price. Many platforms have moved to first-price auctions with bid shading, or use VCG-style pricing for multi-slot; the choice interacts with autobidding.

</details>

**Probe 3.2: Autobidding for target-CPA campaigns.**

<details markdown="1">
<summary>Model answer</summary>

Advertisers specify a target CPA $T$ and budget $B$. The platform bids on their behalf. In a truthful auction, bidding $b = T \cdot \hat p_{cvr \mid imp}$ per impression would meet the target in expectation if predictions are calibrated. But budget constraints require pacing: if the budget would run out by noon, bid less.

Formulation: maximise conversions subject to spend at most $B$ and average CPA at most $T$. The Lagrangian solution bids

$$
b_i = \frac{\hat v_i}{1 + \lambda} \quad \text{with } \hat v_i = T \cdot \hat p_i
$$

where $\lambda \ge 0$ is the budget constraint's dual variable (with an additional term for the CPA constraint when it binds). The controller updates $\lambda$ online: if spend is ahead of the target pacing curve (adjusted for expected traffic by time of day), increase $\lambda$; behind, decrease. A PID controller or a dual gradient step per minute is standard.

Practical issues: delayed conversions make CPA observable only with lag (use predicted conversions plus delay-corrected actuals); small advertisers have too little data for stable control (pool information, use priors); cold-start campaigns need a learning phase with exploration; calibration errors directly cause CPA misses, so per-advertiser calibration correction is common.

</details>

**Probe 3.3: CVR modelling: sample selection bias and delayed feedback.**

<details markdown="1">
<summary>Model answer</summary>

CVR is observed only for clicked impressions, but we need $p(\text{conv} \mid \text{imp})$ across all impressions. Training CVR on clicks only gives $p(\text{conv} \mid \text{click})$ on the click distribution; applying it to all impressions is biased (sample selection bias). ESMM-style modelling trains on all impressions with $p(\text{ctcvr}) = p(\text{ctr}) \cdot p(\text{cvr})$, supervising both CTR and CTCVR so the CVR tower is learned over the entire impression space.

Delayed feedback: conversions arrive over days; use fake-negative weighting or a delay model for continuous training, plus matured-label retraining to anchor calibration (see [Production ML systems](./22_production_ml_systems.md)).

Conversion signal loss from privacy changes (limited tracking on mobile) means modelled conversions and aggregated reporting; calibrate the CVR model to aggregated advertiser-reported totals.

</details>

**Probe 3.4: Ad load and organic trade-off.**

<details markdown="1">
<summary>Model answer</summary>

Ad load is a long-term trade-off: more ads raise short-term revenue and reduce engagement and retention slowly. Policy: allocate ad slots based on a combined score comparing ad value to the opportunity cost of displacing organic content, $\text{eCPM} + \text{quality} > \alpha \cdot \text{organic value}$, where $\alpha$ converts organic engagement to revenue using an exchange rate estimated from long-running ad-load experiments. Per-user ad load can vary (users less sensitive to ads see more), but must be bounded by policy and monitored for long-term effects with holdbacks.

</details>

### Failure modes

- Miscalibration by segment silently transferring spend and breaking CPA targets.
- Pacing oscillation (bang-bang spend) or early budget exhaustion.
- Feedback loops: new ads never get exposure; incumbent ads dominate.
- Conversion tracking outages interpreted as model failures (or vice versa).
- Short-term revenue launches eroding long-term engagement.

### Rubric

| Area | Staff bar | Principal bar |
|---|---|---|
| Ranking | eCPM with quality; calibrated pCTR and pCVR; NE and segment calibration | Auction design choices and their incentive properties; reserve prices |
| Bidding | Autobidding with pacing controller; delayed conversion handling | Dual formulation, multi-constraint campaigns, advertiser cold start, auction-bidder interaction |
| Modelling | ESMM-style CVR, delayed feedback, downsampling correction | Privacy-era conversion modelling and aggregated calibration |
| Marketplace | Ad load policy with exchange rate | Long-term holdback programme, advertiser value and ecosystem health |
| Operations | Calibration monitoring and alerts | Billing reproducibility, incident policy for spend anomalies |

## Case 4: Enterprise RAG and semantic search

### Prompt

"Design a semantic search and question-answering system over a large enterprise's internal documents: wikis, tickets, code, chat, PDFs. Employees ask questions in natural language and get answers with citations."

### Clarifying questions to expect

- Who are users and what tasks? Finding documents, or getting answers?
- Corpus size, types, update frequency; languages.
- Access control: per-document ACLs? Must answers respect them?
- Latency expectations; cost budget per query.
- Hallucination tolerance; regulated domains?
- Can we use hosted LLM APIs or must we self-host?

### Scale numbers

| Quantity | Assumption | Consequence |
|---|---|---|
| Corpus | 50M documents, about 500M chunks of 300-500 tokens | Dense index of 500M vectors; at 768 dims FP16, about 770 GB raw; compress with PQ or smaller dims |
| Updates | 1M document changes per day | Incremental indexing with ACL propagation |
| Users | 100K employees, about 500K queries per day, peak 50 QPS | LLM cost manageable; latency driven by generation |
| Latency | First token under 2 s; full answer under 8 s | Retrieval and rerank under 500 ms |
| ACLs | Per-document groups; changes hourly | Security trimming must be exact |

### Reference architecture

```mermaid
flowchart LR
  Q[Question] --> QR[Query rewrite and routing]
  QR --> HY[Hybrid retrieval BM25 plus dense]
  HY --> ACL[ACL filter by user groups]
  ACL --> RR[Cross-encoder rerank top 20]
  RR --> G[LLM generation with citations]
  G --> V[Citation and groundedness check]
  V --> A[Answer]
  D[Document connectors] --> P[Parse chunk enrich]
  P --> E[Embed and index]
  E --> HY
  P --> AC[ACL sync]
  AC --> ACL
```

### Deep-dive probes

**Probe 4.1: Chunking and indexing.**

<details markdown="1">
<summary>Model answer</summary>

Chunking matters more than embedding model choice in most enterprise RAG systems. Rules: split on structure (headings, sections, code functions, ticket comments), target 200-500 tokens with modest overlap, prepend context (document title, section path, author, date) to each chunk before embedding so chunks are self-describing. Tables and PDFs need layout-aware parsing; poor PDF extraction is a top quality issue.

Index both lexical (BM25 handles exact identifiers, error codes, ticket IDs, which are very common in enterprise queries) and dense. Store metadata (source, date, ACL groups, document type) as filterable fields.

Embedding model: start with a strong general-purpose open embedding model; fine-tune on in-domain pairs once you have click or feedback logs, or synthetic queries generated by an LLM from chunks (with filtering). Expect fine-tuning gains of several points of Recall@20 for domain jargon.

</details>

**Probe 4.2: Access control.**

<details markdown="1">
<summary>Model answer</summary>

Leaking a document a user can't access via an LLM answer is a severe incident. Security trimming must happen at retrieval, before reranking and generation, never after generation. Approaches:

- **Pre-filter**: ANN search with a filter on ACL groups intersecting the user's groups. Efficient if the index supports filtered search well; selective filters degrade HNSW recall, so use partitioning by large ACL groups or filtered-search-aware indices.
- **Post-filter with over-fetch**: retrieve 10x more and drop inaccessible results; simple, but may return too few results for users with narrow access.
- **Per-tenant or per-group indices** for very sensitive partitions.

ACL sync latency is a security property: if a user loses access, the index must reflect it within a defined SLA (e.g., 1 hour), with a real-time check against the source system for the final top-k as a backstop. Caches (including semantic caches of answers) must be keyed by permission set, or disabled for sensitive content.

</details>

**Probe 4.3: Groundedness and evaluation.**

<details markdown="1">
<summary>Model answer</summary>

Evaluate retrieval and generation separately:

- **Retrieval**: Recall@k on a labelled set of question-to-relevant-chunk pairs (build 500-2,000 from real queries with SME labels, augment with LLM-generated questions). Track by source type.
- **Generation**: faithfulness (every claim supported by cited chunks), answer relevance, citation precision and recall. LLM-as-judge with rubric, calibrated against human ratings on a few hundred examples.
- **Online**: thumbs up/down, copy rate, follow-up rate, escalations to humans, time to resolution for support use cases.

Groundedness mechanisms: instruct the model to answer only from provided context and cite chunk IDs; post-hoc verification (an NLI or LLM check that each sentence is entailed by cited text); abstain when retrieval confidence is low ("I couldn't find this"). Abstention is a feature: measure precision of answered questions and the abstention rate.

</details>

**Probe 4.4: Freshness, conflicting documents and cost.**

<details markdown="1">
<summary>Model answer</summary>

Enterprises have many stale and contradictory documents. Use recency and authority as ranking features (official policy pages over chat threads), expose dates in citations, and let the LLM see dates and sources so it can prefer recent authoritative content. Deduplicate near-identical chunks.

Cost: at 500K queries/day with about 4K input tokens and 300 output tokens each, roughly 2B input tokens per day; with a mid-size hosted model that is a modest budget, but long contexts and agentic multi-step retrieval multiply it. Route simple lookups (navigational, "where is the doc for X") to search results without generation; use a smaller model for most answers and a larger one for complex questions.

</details>

### Failure modes

- ACL leakage via caches, summaries or stale ACL sync.
- Poor parsing of PDFs and tables producing garbage chunks.
- Exact-identifier queries failing with dense-only retrieval.
- Confident answers from stale or contradictory documents.
- Evaluation only via LLM-as-judge without human calibration.

### Rubric

| Area | Staff bar | Principal bar |
|---|---|---|
| Ingestion | Structure-aware chunking, metadata, hybrid indexing | Connector platform, parsing quality measurement, incremental indexing SLOs |
| Security | Retrieval-time ACL trimming with sync SLA | Threat model including caches, prompts, logs; audit and red-teaming |
| Retrieval quality | Hybrid plus rerank; domain fine-tuning | Query routing by intent; continuous learning from feedback |
| Generation | Grounded generation with citations and abstention | Verification pipeline, model routing by cost, risk tiers by domain |
| Evaluation | Retrieval and generation metrics; calibrated LLM judge | Evaluation as a product with SME loops; business outcome metrics |

## Case 5: Migrating a two-tower retrieval stack to generative retrieval with semantic IDs

### Prompt

"Your recommendations platform uses a two-tower model with ANN retrieval. Research suggests generative retrieval with semantic IDs could improve quality. You are asked to lead the migration. Design the target system and the migration plan."

### Clarifying questions to expect

- What problem are we solving: recall quality, cold start, unifying sources, simplifying infra? What evidence motivates this?
- Catalogue size and churn rate; how stable are items?
- Latency and compute budget for retrieval?
- Will generative retrieval replace two-tower or add a source?
- Team size and timeline; tolerance for regressions.

### Scale numbers

| Quantity | Assumption | Consequence |
|---|---|---|
| Catalogue | 100M items, 2M new per day | Semantic ID assignment must handle new items daily |
| Requests | 20K QPS peak for retrieval | Beam search cost per request is critical |
| Latency | 40 ms p99 retrieval budget | Decoder must be small; beam width limited |
| Semantic IDs | 3-4 levels of codebook, 256-1024 codes per level | Space of 256^4 IDs, about 4B, far above catalogue size |
| Current recall | Two-tower Recall@500 of 0.38 on held-out engagements | Target: improve incremental recall without latency regression |

### Reference architecture

```mermaid
flowchart LR
  I[Item content and CF embeddings] --> RQ[Residual quantiser RQ-VAE]
  RQ --> SID[Semantic ID table]
  H[User history as semantic ID tokens] --> DEC[Seq2seq or decoder-only model]
  SID --> DEC
  DEC --> BS[Constrained beam search over valid IDs]
  BS --> MAP[ID to items lookup]
  MAP --> MERGE[Merge with two-tower and other sources]
  MERGE --> RANK[Existing ranking stack]
```

### Deep-dive probes

**Probe 5.1: How do semantic IDs work and what are the design choices?**

<details markdown="1">
<summary>Model answer</summary>

Each item gets a short tuple of discrete codes $(c_1, c_2, c_3, c_4)$ produced by residual quantisation of an item embedding: $c_1$ is the nearest centroid in codebook 1; the residual is quantised by codebook 2; and so on. Items with similar embeddings share prefixes, giving a coarse-to-fine hierarchy. A generative model (encoder-decoder or decoder-only transformer) takes the user's history (as semantic ID tokens plus features) and autoregressively decodes the next item's semantic ID. Retrieval is beam search over the code tree; each beam yields an ID mapping to one or a few items.

Design choices:

- **Embedding source**: content-only embeddings help cold start (new items get IDs from content immediately) but lose collaborative signal; CF-informed embeddings encode behaviour but don't exist for new items. A common compromise: content embedding fine-tuned with a collaborative objective, or a hybrid.
- **Codebook sizes and depth**: more levels and larger codebooks reduce collisions but lengthen decoding and enlarge the softmax. With 100M items, 3 levels of 1,024 (about 1B IDs) or 4 of 256 is typical; add a final disambiguation token for collisions.
- **Quantiser**: RQ-VAE (learned) vs residual k-means (simpler, stabler). Codebook collapse (few codes used) must be monitored; k-means init and dead-code reset help.
- **Model**: a few hundred million parameters to fit latency; constrained decoding via a prefix trie of valid IDs to avoid generating non-existent items.

</details>

**Probe 5.2: Is this migration worth it? What evidence would you need?**

<details markdown="1">
<summary>Model answer</summary>

I would not frame it as a migration until the evidence says so. Published results show generative retrieval can match or beat two-tower on some benchmarks, especially for cold start and when combined with dense retrieval, but production evidence is mixed and costs are higher: beam search at width 100-500 through a transformer is much more expensive than an ANN lookup, and catalogue churn requires ID maintenance.

Plan:

1. **Offline study** (1 quarter): train on the same logs; compare standalone Recall@K and, more importantly, incremental recall when added to the existing source mix, by item segment (head, tail, new). Measure inference cost per request at the beam width needed.
2. **Additive online source** (1 quarter): ship as a new retrieval source with a quota; A/B on decision metric. Measure its contribution to final slates.
3. **Expand or stop**: if it subsumes sources (its candidates cover what two-tower and item-to-item provide), consider consolidating. Replacement of two-tower requires that it wins on quality, latency, cost and operability.

Success criteria stated upfront: e.g., +X% incremental recall on new items, decision metric positive, cost per 1K requests within Y.

</details>

**Probe 5.3: Catalogue churn and ID stability.**

<details markdown="1">
<summary>Model answer</summary>

New items (2M per day) need IDs. With a fixed quantiser, encode new items' content embeddings with existing codebooks; they get IDs immediately, but the decoder has never seen those IDs as targets. Prefix sharing helps: the decoder has learned prefixes, so new items in a well-populated prefix are reachable. Fine-tune the decoder frequently (daily) on recent data.

Retraining the quantiser reassigns IDs for all items, invalidating the decoder; this is the generative equivalent of an embedding version change. Strategies: keep the quantiser fixed for long periods and only retrain the decoder; when the quantiser must change, retrain the decoder in lockstep and swap atomically (version-locked bundle); monitor collision rates and codebook utilisation as the catalogue drifts, and trigger re-quantisation by threshold rather than by calendar.

Removed items: prune from the constraint trie immediately so decoding never yields them.

</details>

**Probe 5.4: Serving cost and latency.**

<details markdown="1">
<summary>Model answer</summary>

Decoding 4 tokens with beam width $B$: each step runs the decoder on $B$ sequences. The user-history encoding (say 200 tokens) is computed once and its KV cache shared across beams. Cost per request is roughly encoder pass plus $4 \times B$ decoder token steps. With a 300M-parameter model, $B = 256$, and 20K QPS, that is about 20M decoder token-steps per second, which needs a sizeable GPU fleet; compare with ANN at sub-millisecond CPU cost per query. Levers: smaller decoder, shallow decoding heads (first level via a classifier over codebook 1, then expand), distillation, caching for users whose history hasn't changed, and returning multiple items per ID leaf.

This cost comparison is often the deciding factor; it must be part of the success criteria.

</details>

### Failure modes

- Codebook collapse; many items share IDs, collapsing diversity.
- Popularity bias amplification: decoder favours prefixes of popular items.
- Quantiser retrain without decoder retrain; garbage retrieval.
- Cost explosion from wide beams.
- Migration driven by novelty rather than measured incremental value.

### Rubric

| Area | Staff bar | Principal bar |
|---|---|---|
| Mechanism | Explains RQ semantic IDs, constrained beam search, design knobs | Compares quantiser choices and embedding sources with cold start and churn implications |
| Evaluation | Incremental recall by segment; additive source A/B | Clear go/no-go criteria on quality, cost and operability; plan to retire sources |
| Operations | ID maintenance for new and removed items; version-locked bundles | Re-quantisation policy by drift thresholds; long-term ID stability strategy |
| Cost | Beam-search cost estimate vs ANN | Cost-quality frontier and roadmap to bring cost down |
| Leadership | Phased plan with milestones | Research bet framing; staffing, risk and exit criteria |

## Case 6: People you may know (user-user recommendation)

### Prompt

"Design a 'people you may know' system for a social network with 1B users. Recommend accounts a user might want to connect with."

### Clarifying questions to expect

- Objective: accepted connection requests, or downstream value (messages, engagement, retention)?
- Symmetric (friendship) or asymmetric (follow) graph?
- Privacy constraints: contact uploads, location, mutual connections visibility?
- Where is it surfaced: dedicated page, feed units, onboarding?
- Safety: avoid recommending harassers, minors to adults, blocked users.

### Scale numbers

| Quantity | Assumption | Consequence |
|---|---|---|
| Users | 1B, average 300 connections | Graph has about 150B edges; friends-of-friends of a user can be 90K accounts |
| Requests | 200M PYMK impressions per day | Precompute candidates offline; light online ranking |
| Label | Request sent and accepted | Two-sided: both parties' interest matters |
| Freshness | New users need suggestions within minutes | Online candidate generation for new users |

### Reference architecture

```mermaid
flowchart LR
  G[Social graph] --> FOF[Friends of friends with counts]
  C[Contact uploads with consent] --> CC[Contact matches]
  O[Shared orgs schools groups] --> OC[Org and group co-membership]
  E[Graph embeddings] --> ANN[Embedding ANN]
  FOF --> M[Merge about 1000]
  CC --> M
  OC --> M
  ANN --> M
  M --> SF[Safety and privacy filters]
  SF --> RK[Ranker p send times p accept times downstream value]
  RK --> UI[PYMK surfaces]
  UI --> LOG[Impressions sends accepts]
  LOG --> RK
```

### Deep-dive probes

**Probe 6.1: Candidate generation at graph scale.**

<details markdown="1">
<summary>Model answer</summary>

Friends-of-friends (FoF) is the strongest source but the expansion is huge: with 300 connections each, 2-hop neighbourhoods reach about 90K, and super-nodes (celebrities, accounts with 100K connections) explode it. Compute FoF offline in a distributed graph job with mutual-friend counts, capping fan-out through super-nodes (skip or downsample hubs, since a shared connection to a celebrity is weak evidence), keeping the top 1,000 by mutual count and recency of edges. Refresh daily, plus an online incremental update when the user adds a new connection (expand only the new neighbour's connections).

Other sources: graph embeddings (node2vec-style or GNN, e.g., trained on link prediction) via ANN for non-obvious matches; shared organisations, schools, groups; contact-book matches with consent; recent interactions (viewed profile, commented on same posts). Personalised PageRank from the user is a strong but expensive source; approximate with Monte Carlo random walks.

</details>

**Probe 6.2: Ranking objective in a two-sided setting.**

<details markdown="1">
<summary>Model answer</summary>

A recommendation's value requires both sides: the viewer sends a request, the recipient accepts, and ideally the connection produces interaction. Score:

$$
s(u, v) = \hat p(\text{send} \mid u, v) \cdot \hat p(\text{accept} \mid u, v, \text{send}) \cdot \big(1 + \beta \, \hat E[\text{interaction value}]\big)
$$

Ignoring $p(\text{accept})$ produces spammy requests to popular accounts and annoyance for recipients. Recipient-side fatigue matters too: cap how often any user is recommended to others per day, especially for popular or vulnerable users, and include recipient's predicted willingness.

Features: mutual counts and their strength (interaction-weighted), graph embedding similarity, shared contexts, profile completeness, activity, geography, recency of edges, reciprocity signals (did $v$ view $u$'s profile). Train on impressions with labels for send and accept (accept delayed by days; use delay-aware labels).

</details>

**Probe 6.3: Privacy and safety.**

<details markdown="1">
<summary>Model answer</summary>

Real harms: revealing sensitive relationships (e.g., suggesting a therapist's other patients to each other via shared contact uploads; revealing an anonymous account's real identity via contact matching), recommending adults to minors, resurfacing abusers. Policies: never use certain signals (health-related contacts, location co-occurrence without consent); exclude blocked, reported and hidden pairs in both directions; age-based restrictions; rate limits; explainability ("12 mutual friends") using only signals the user can already see. Run privacy reviews on every new signal and audit for inference attacks.

</details>

**Probe 6.4: Measuring success beyond accepted requests.**

<details markdown="1">
<summary>Model answer</summary>

Accepted connections are a proxy. The valuable connections produce interaction and retention, particularly for new users whose network density predicts retention strongly. Metrics: accepted connections that lead to interaction within 30 days; new-user network density at day 7; recipient-side negative signals (ignored or declined requests, blocks); long-term retention in holdbacks. Network effects mean A/B tests have interference: treatment users send requests to control users. Use cluster-randomised experiments (graph clustering, randomise clusters) for major changes and measure the bias against user-level randomisation.

</details>

### Failure modes

- Super-node explosion in FoF computation.
- Spam-like requests to popular accounts; recipient fatigue.
- Privacy leakage through contact-based suggestions.
- Interference biasing A/B tests.
- Optimising accepts that produce no subsequent interaction.

### Rubric

| Area | Staff bar | Principal bar |
|---|---|---|
| Candidates | FoF with hub handling, embeddings, contexts; offline plus online | Approximate PPR, incremental graph updates, cost-aware design |
| Objective | Two-sided score with accept and downstream value | Recipient protection, network-level objectives such as new-user density |
| Safety and privacy | Exclusion rules, minor protections | Threat modelling of inference attacks; signal governance |
| Evaluation | Downstream interaction metrics | Cluster-randomised experiments and interference quantification |

## Case 7: Notifications ranking with fatigue

### Prompt

"Design the system that decides which push notifications to send to users of a social or content app, and when. Many teams want to send notifications; users are getting annoyed."

### Clarifying questions to expect

- Notification types: social (someone liked your post), content recommendations, reminders, marketing, transactional?
- Which are mandatory (security, transactional) and exempt?
- Objective: sessions, retention; and costs: disables, uninstalls?
- Channels: push, email, in-app; OS-level constraints?
- Current volume per user per day; any existing caps?

### Scale numbers

| Quantity | Assumption | Consequence |
|---|---|---|
| Users | 300M with push enabled | Decisions are per-user, per-candidate, continuous |
| Candidates | About 50 candidate notifications per user per day, from 20 producer teams | Central arbitration needed |
| Sends | Target 2-5 per user per day on average, personalised | Most candidates must be dropped or batched |
| Labels | Open within 1 hour; disable notifications; uninstall | Negative outcomes are rare but costly; delayed |
| Latency | Real-time for social events (seconds), batch for digests | Two decision paths |

### Reference architecture

```mermaid
flowchart LR
  P[Producer teams emit candidates] --> Q[Candidate queue per user]
  Q --> F[Eligibility mandatory exemptions quiet hours]
  F --> S[Scoring p open value p disable]
  S --> D[Send decision threshold and budget]
  D --> T[Timing model]
  T --> SEND[Delivery service]
  D --> AGG[Aggregate or digest]
  SEND --> LOG[Opens disables uninstalls]
  LOG --> S
  LOG --> B[Per-user budget controller]
  B --> D
```

### Deep-dive probes

**Probe 7.1: The decision: send, drop or defer.**

<details markdown="1">
<summary>Model answer</summary>

For each candidate notification $n$ for user $u$ at time $t$, estimate the incremental value of sending versus not sending:

$$
\Delta(u, n, t) = \hat p_{\text{open}} \cdot \hat v_{\text{session}} - \lambda_u \cdot \hat p_{\text{disable}} \cdot C_{\text{disable}} - \mu_u \cdot \text{fatigue}(u, t)
$$

Send if $\Delta > \tau_u$. Key subtlety: the value should be *incremental*. Many opens are from users who would have opened the app anyway. Uplift modelling (treatment: send; control: hold) using randomised holdout data estimates the causal effect. Sending to users who would visit anyway adds annoyance with no benefit.

The cost of a disable is large: it removes the channel permanently for most users. Estimate $C_{\text{disable}}$ as the long-term value of the notification channel for that user (from holdout studies of users without push).

Fatigue: the marginal value of the $k$-th notification today declines; model it explicitly with recent-send features and a per-user budget.

</details>

**Probe 7.2: Volume control across producer teams.**

<details markdown="1">
<summary>Model answer</summary>

Without central arbitration, each team optimises its own opens and the user receives the sum. The platform owns a per-user budget and arbitrates: candidates from all teams are ranked in a single queue by $\Delta$. Per-user budget (daily expected sends) is learned: users with high open rates and low disable risk get more; a budget controller adjusts the threshold $\tau_u$ to hit a target volume while maximising value, similar to pacing in ads. Teams get credit for downstream value of their notifications, not for volume, which removes the incentive to spam. Transactional and security notifications bypass but count toward fatigue features.

Batching: low-value social notifications ("3 people liked your post") are aggregated into digests rather than sent individually.

</details>

**Probe 7.3: Timing.**

<details markdown="1">
<summary>Model answer</summary>

Many notifications are not time-sensitive. A timing model predicts open probability as a function of send time for each user (based on historical app usage by hour, timezone, day of week). For deferrable notifications, schedule at the best slot within a validity window. Respect quiet hours (local time) by policy. Real-time events (direct messages, live events starting) bypass timing.

</details>

**Probe 7.4: Evaluating notifications.**

<details markdown="1">
<summary>Model answer</summary>

Opens and CTR are misleading: sending more raises opens while harming retention. The decision metric is long-term: daily active users or sessions over 4+ weeks, with guardrails on disable and uninstall rates. Experiments need long durations because disables accumulate and their cost shows up later. Maintain a long-term holdback with reduced or no notifications to measure the channel's total value, which also calibrates $C_{\text{disable}}$. Use uplift metrics (incremental sessions per notification sent) when comparing policies.

</details>

### Failure modes

- Teams optimising opens, leading to channel exhaustion.
- Non-incremental sends to users who would visit anyway.
- Disables rising slowly and noticed only quarters later.
- Timing ignoring timezones and quiet hours.
- Feedback loop: heavy users get more notifications, light users get fewer and churn.

### Rubric

| Area | Staff bar | Principal bar |
|---|---|---|
| Decision model | Send-value minus disable cost with threshold; fatigue | Uplift modelling with randomised holdouts; channel value estimation |
| Arbitration | Central queue across producers with per-user budget | Incentive design for producer teams; governance |
| Timing | Per-user send-time model with quiet hours | Joint timing and selection optimisation; digest strategy |
| Evaluation | Long-term metrics with disable guardrails | Long-term holdbacks, exchange rates for channel health |

## Preparation notes for candidates

- Practise out loud with a timer. Most candidates who fail design rounds know enough; they run out of time in clarification or stay at boxes-and-arrows.
- For every design, produce: one objective sentence, five numbers, one diagram, three deep-dive-ready areas, a launch and evaluation plan, and a V2.
- Memorise orders of magnitude: ANN latency and memory per 100M vectors at common dimensions and compressions; GPU throughput for a 100M-parameter ranker; LLM token costs; QPS from DAU.
- Name trade-offs explicitly ("I am choosing X over Y because of constraint Z; if Z changes, I would revisit").
- Prepare one migration story and one cost story; Principal interviewers probe evolution and economics.
- Related chapters: [Retrieval system architecture](./04_retrieval_system_architecture.md), [Recommender systems end to end](./14_recommender_systems_end_to_end.md), [Computational advertising](./15_computational_advertising.md), [Generative retrieval](./09_generative_retrieval.md), [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md), [Evaluation and metrics](./21_evaluation_metrics_and_the_online_offline_gap.md), [Production ML systems](./22_production_ml_systems.md).

## Further reading

- Covington, Adams and Sargin, 2016, *Deep Neural Networks for YouTube Recommendations*: the canonical two-stage video recommendation design.
- Zhao et al., 2019, *Recommending What Video to Watch Next: A Multitask Ranking System*: MMoE ranking and position-bias tower.
- Yi et al., 2019, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*: logQ correction for two-tower retrieval.
- Ma et al., 2018, *Entire Space Multi-Task Model*: ESMM for CVR sample selection bias.
- Aggarwal, Badanidiyuru and Mehta, 2019, *Autobidding with Constraints*: the theory behind constrained autobidding.
- Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*: the RAG formulation.
- Tay et al., 2022, *Transformer Memory as a Differentiable Search Index*: generative retrieval origins.
- Rajput et al., 2023, *Recommender Systems with Generative Retrieval*: semantic IDs via RQ-VAE for recommendation.
- Gupta et al., 2013, *WTF: The Who to Follow Service at Twitter*: large-scale user recommendation.
- Gao et al., 2018, *Near Real-Time Optimization of Activity-based Notifications*: notification volume optimisation in production.
- Ugander et al., 2013, *Graph Cluster Randomization: Network Exposure to Multiple Universes*: experiments under network interference.
