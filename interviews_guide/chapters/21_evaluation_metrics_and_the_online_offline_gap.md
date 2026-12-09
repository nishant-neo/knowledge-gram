---
title: "21 - Evaluation, Metrics and the Online-Offline Gap"
tags: [interviews, evaluation, metrics, ab-testing, counterfactual, ranking, recommendation, ads]
---

# 21. Evaluation, metrics and the online-offline gap

[Contents](../README.md) | [Previous: Efficient inference and serving](./20_efficient_inference_and_serving.md) | [Next: Production ML systems](./22_production_ml_systems.md)

> *Your offline metric is a rumour about the future, told by the model you are trying to replace.*

## Why this matters at Staff and Principal level

Every retrieval and ranking team eventually discovers that its most expensive bug is not in the model; it is in the ruler. A team that ships six "+2% NDCG" models in a year and sees flat engagement has not been unlucky. It has been measuring the wrong thing, measuring the right thing on the wrong distribution, or measuring the right thing with too little power to see it. At Staff level the question is no longer "what is NDCG" but "why should I believe this number predicts the business outcome, and what would I do if it does not".

Senior candidates usually know the formulas. They plateau in three places. First, they treat offline metrics as ground truth rather than as estimators with bias and variance whose bias comes from the logging policy. Second, they treat an A/B test as an oracle and do not reason about sensitivity, novelty effects, interference, or the gap between a two-week readout and a two-year outcome. Third, they cannot design a metric system: a north star, a small set of decision metrics, guardrails, and diagnostics, with explicit rules for trade-offs, so that hundreds of engineers optimising locally do not collectively Goodhart the product.

Principal candidates are expected to own the evaluation strategy as an organisational asset. That means investing in offline-online correlation as a measured quantity, funding long-term holdbacks even when they are politically unpopular, building surrogate indices for slow outcomes, and being the person in launch review who can explain why a statistically significant win should not ship.

For the interviewer, this chapter is one of the highest-signal areas in the loop: it is hard to fake, it exposes whether someone has actually shipped and owned outcomes, and it reveals judgement under ambiguity. For the candidate, it is the chapter where production scars count more than paper knowledge.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Metric mechanics | Computes NDCG, AUC, log loss correctly; knows when each applies | Knows the estimator properties: sampled-metric bias, GAUC weighting, NE baselines, calibration decomposition | Chooses and retires metrics for an org; knows which ones have historically correlated with online wins and by how much |
| Offline-online gap | Names position bias and leakage | Diagnoses a specific neutral A/B with a structured tree; quantifies selection bias; uses IPS/DR replay with variance control | Builds systems that measure and shrink the gap over time: interleaving, counterfactual platforms, offline-online correlation dashboards |
| Experimentation | Reads a p-value and confidence interval | Designs power, variance reduction, guardrails, ramp plans; spots novelty and interference | Owns long-term holdbacks, surrogate indices, and the governance for trade-offs across teams |
| Metric design | Picks a sensible metric for a model | Designs north star, decision metrics, guardrails and diagnostics for a surface | Aligns metric hierarchies across surfaces and orgs; anticipates Goodhart and builds counter-metrics |
| Launch judgement | Ships when significant | Will block a significant win with a principled reason; writes clear launch criteria | Sets launch policy; adjudicates cross-team trade-offs with exchange rates and is accountable for long-term outcomes |

## Primer: what you must own

### The evaluation ladder

Treat evaluation as a ladder of increasingly expensive, increasingly faithful estimators of the quantity you actually care about: long-run user and business value.

```mermaid
flowchart LR
  A[Offline metrics on logged data] --> B[Counterfactual replay IPS DR]
  B --> C[Simulation and human ratings]
  C --> D[Interleaving]
  D --> E[A/B test 1-4 weeks]
  E --> F[Long-term holdback months]
  F --> G[North star outcome]
```

Each rung is cheaper and faster than the one to its right, and each is biased relative to it. The craft is knowing, for your system, how much each rung's signal predicts the next, and spending budget where the correlation breaks. A mature team can quote numbers like "an offline NDCG@10 gain of 1% has historically mapped to 0.1-0.3% session-time gain with a 60% sign agreement". An immature team cannot, and therefore cannot prioritise.

### Ranking and retrieval metrics

Let a query (or request) $q$ have a ranked list of items $d_1, \dots, d_K$ with graded relevance $rel_i$, and let $R_q$ be the set of relevant items.

**Recall@K** is the fraction of relevant items retrieved in the top $K$:

$$
\text{Recall@}K = \frac{|\{d_1,\dots,d_K\} \cap R_q|}{|R_q|}
$$

It is the right metric for candidate generation, because the job of retrieval is to not lose good items; order within the top $K$ is someone else's job. Choose $K$ to match the actual handoff size to the next stage (often 500-2000), not 10.

**Precision@K** is the fraction of the top $K$ that is relevant. Rarely the primary metric, but useful in sparse-judgement settings.

**MRR** (mean reciprocal rank) uses only the first relevant item:

$$
\text{MRR} = \frac{1}{|Q|}\sum_{q} \frac{1}{\text{rank}_q}
$$

Right for navigational search and question answering where one good answer satisfies. Wrong for feeds.

**Average precision** for a query averages precision at each relevant position: $\text{AP} = \frac{1}{|R_q|}\sum_{k: d_k \in R_q} \text{P@}k$. **MAP** averages AP over queries. It is binary-relevance and top-heavy; it penalises missed relevant items everywhere in the list.

**DCG and NDCG** handle graded relevance and position discount:

$$
\text{DCG@}K = \sum_{i=1}^{K} \frac{2^{rel_i} - 1}{\log_2(i+1)}, \qquad \text{NDCG@}K = \frac{\text{DCG@}K}{\text{IDCG@}K}
$$

IDCG is the DCG of the ideal ordering of the *judged* items for that query. Three subtleties interviewers probe: (1) queries with no relevant items have IDCG of zero and must be excluded or set by convention, and this choice changes the mean; (2) the gain $2^{rel}-1$ versus linear $rel$ matters when grades are 0-4; (3) NDCG computed over the model's own retrieved set, with unjudged items treated as irrelevant, rewards models that look like the judged pool (pooling bias).

### Classification metrics for CTR and CVR

**AUC** is the probability that a random positive scores above a random negative. It is invariant to any monotone transform of scores, which means it is blind to calibration. For a ranker that feeds an auction or a multi-objective blend, that blindness is a liability.

**GAUC** (group AUC) computes AUC per user (or per request) and averages with weights, typically impressions or clicks:

$$
\text{GAUC} = \frac{\sum_u w_u \, \text{AUC}_u}{\sum_u w_u}
$$

Global AUC rewards a model for separating heavy clickers from light clickers, which is a between-user signal that does not change any ranking decision inside a single request. GAUC removes that, and in practice correlates better with online ranking gains. Users with only positives or only negatives are dropped, which silently biases GAUC toward active users.

**Log loss** is $-\frac{1}{N}\sum_i [y_i \log p_i + (1-y_i)\log(1-p_i)]$. It is a strictly proper scoring rule: it is minimised in expectation by reporting the true probability. It mixes ranking quality and calibration.

**Normalised entropy (NE)** divides log loss by the entropy of the background rate $\bar p$:

$$
\text{NE} = \frac{-\frac{1}{N}\sum_i [y_i \log p_i + (1-y_i)\log(1-p_i)]}{-[\bar p \log \bar p + (1-\bar p)\log(1-\bar p)]}
$$

NE of 1.0 means "no better than predicting the base rate". It makes log loss comparable across days and segments whose base CTR differs, which raw log loss is not. Production rule of thumb from large ads systems: NE improvements of 0.1-0.2% relative are meaningful and often ship; 1% is a large win.

**Calibration.** Define calibration ratio as $\sum p_i / \sum y_i$ (predicted over observed). Expected calibration error bins predictions:

$$
\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}\,\left|\bar y_b - \bar p_b\right|
$$

ECE depends on binning (equal-width bins put almost everything in the first bin at 1% CTR; use equal-mass bins or log-spaced bins). Log loss decomposes (Murphy-style) into a calibration term, a resolution term and an irreducible uncertainty term, which is why you can improve log loss purely by recalibrating.

Where calibration matters: anything that multiplies or adds predictions. Ads ($\text{eCPM} = \text{bid} \times p_{ctr} \times p_{cvr}$), multi-objective blends ($w_1 p_{click} + w_2 p_{like} + \dots$), thresholding (notifications), and budget pacing. Where it does not: a pure single-objective sort.

### Beyond accuracy: coverage, diversity, novelty, serendipity

- **Catalogue coverage**: fraction of items recommended at least once over a period. Also the Gini coefficient of impressions across items. Low coverage signals popularity collapse and starves new-item learning.
- **Intra-list diversity (ILD)**: mean pairwise distance within a slate, $\frac{2}{K(K-1)}\sum_{i<j}(1 - \cos(e_i, e_j))$. Depends entirely on the embedding you choose; use a fixed, independent embedding or category taxonomy so the metric does not move when the model changes its own representation.
- **Novelty**: mean self-information of recommended items, $-\log_2 p(i)$, where $p(i)$ is item popularity. Rewards long-tail exposure.
- **Serendipity**: relevant and unexpected. Operationally: fraction of positively engaged items that a baseline (e.g., popularity or the user's history-similarity model) would not have recommended. Hard to measure offline; usually needs surveys or long-term retention signals.

These are not decoration. They are the leading indicators of feedback-loop damage that a short A/B test cannot see.

### Choosing metrics per stage

| Stage | Primary offline metric | Why | Common mistake |
|---|---|---|---|
| Candidate retrieval | Recall@K at handoff K, per source | Job is not to lose good items | Reporting NDCG@10 of a retriever |
| Pre-ranking | Recall of final ranker's top-N within pre-rank top-M | Pre-rank should agree with the heavy ranker | Training and scoring on clicks only |
| Heavy ranking | GAUC, NE, per-task log loss, NDCG on sessions | Within-request ordering plus calibration | Global AUC only |
| Re-ranking and slate | Diversity, coverage, constraint satisfaction, value per slate | Optimises set-level properties | Evaluating items independently |
| Ads | NE, calibration ratio per segment, revenue replay | Calibrated eCPM drives auction | Optimising AUC and breaking pricing |

### Why offline gains do not transfer

This is the core of the chapter. The mechanisms, roughly in order of how often they bite:

1. **Selection (exposure) bias.** Logged data contains labels only for items the production policy chose to show. A new model that ranks unseen items highly is evaluated as if those items were negatives, or not evaluated at all. Offline metrics therefore favour models that imitate the logging policy. This is the single biggest reason that "more different" models look worse offline and better online, and "more similar" models the reverse.
2. **Position bias.** Clicks depend on rank: $P(\text{click}) \approx P(\text{examine} \mid \text{pos})\,P(\text{relevant})$. A model that learns position as a proxy will look great offline and do nothing online. Mitigate with position as a training feature set to a constant at serving, a separate shallow position tower, or IPS weighting with estimated propensities from randomisation (e.g., RandPair or top-k swap experiments).
3. **Feedback loops.** The production model generated the training data for the candidate model. The candidate learns to agree with the incumbent. Popular items get more exposure, more labels, higher scores. Over months, this narrows coverage and inflates offline metrics while degrading long-term satisfaction.
4. **Distribution shift.** Training on last month, serving next week: new items, trends, seasonality, and the shift caused by the new model itself (it changes what users see, therefore what they do).
5. **Metric mismatch.** Offline target is click; business cares about long dwell, retention, or revenue. Offline unit is item; online unit is session or user. Offline averages over impressions (heavy users dominate); online decision metric is per-user (each user counts once).
6. **Leakage.** Features computed with future information (post-impression counters, label-derived features, non-point-in-time joins), or random splits that put the same session in train and test. Leakage yields offline gains that are physically impossible to realise online.
7. **System effects.** Latency increases (a 20 ms p99 regression can wipe out a ranking gain), timeouts falling back to a worse model, caching, candidate-set differences between offline replay and online serving, and features that are fresh offline but stale online (training-serving skew; see [Production ML systems](./22_production_ml_systems.md)).
8. **Interference and marketplace effects.** In ads and two-sided markets, changing one user's ranking changes budget depletion, prices and supply for others. A/B tests randomised by user are biased when treatment and control share budget or inventory.

### Counterfactual and replay evaluation

Given logs $(x_i, a_i, r_i, \mu(a_i \mid x_i))$ from logging policy $\mu$, estimate the value of a target policy $\pi$.

**Inverse propensity scoring (IPS):**

$$
\hat V_{\text{IPS}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{\pi(a_i \mid x_i)}{\mu(a_i \mid x_i)}\, r_i
$$

Unbiased if $\mu(a \mid x) > 0$ wherever $\pi(a \mid x) > 0$ and propensities are correct. Variance scales with the importance weights, which explode for deterministic rankers and large action spaces.

**Self-normalised IPS (SNIPS)** divides by $\sum_i w_i$ instead of $n$: slightly biased, much lower variance, and invariant to adding a constant to rewards.

**Clipped IPS** caps $w_i \le M$: trades bias for variance.

**Doubly robust (DR)** combines a reward model $\hat r(x,a)$ with IPS correction:

$$
\hat V_{\text{DR}}(\pi) = \frac{1}{n}\sum_i \Big[ \sum_a \pi(a \mid x_i)\hat r(x_i, a) + \frac{\pi(a_i \mid x_i)}{\mu(a_i \mid x_i)}\big(r_i - \hat r(x_i, a_i)\big) \Big]
$$

Unbiased if either the propensities or the reward model is correct; variance lower than IPS when $\hat r$ is decent.

**Replay (rejection sampling)** for uniformly randomised logs: keep only events where the target policy's choice matches the logged action, and average their rewards (Li et al., 2011). Unbiased under uniform logging, but discards most data; needs a randomised traffic bucket.

**Slates and rankings.** Full-slate propensities are astronomically small. Practical estimators factorise: the pseudo-inverse estimator (Swaminathan et al., 2017) assumes additive slot rewards; position-based click models give per-position propensities. In production, the pragmatic path is: run a small exploration bucket (0.5-2% of traffic) with controlled randomisation (e.g., shuffle within top-k, or epsilon-greedy insertions), log propensities, and use it for both unbiased evaluation and debiased training.

The thing nobody tells you: the logging propensity is a production artefact. If you do not log the exact score, temperature, candidate set and randomisation seed at serving time, you cannot reconstruct it later, and no amount of modelling cleverness will save the estimator.

### Interleaving

Team-draft interleaving merges two rankers' lists into one, attributing each click to the ranker that contributed the item. It is 10-100x more sensitive than an A/B test for ranking quality because each user is their own control. It answers "which ranker do users prefer at the margin" and not "does this increase revenue or retention", and it does not capture slate-level or long-term effects. Use it as a fast filter before A/B.

### Simulation

User simulators (rule-based, model-based, or increasingly LLM-based agents) let you evaluate long-horizon policies and feedback loops without production traffic. Their weakness is that the simulator is itself a model of user behaviour learned from the same biased logs. Use simulation to compare *relative* policy behaviour on mechanisms (does this policy collapse diversity over 100 steps?) rather than to predict absolute online numbers.

### Online evaluation: A/B tests, holdouts and long-term holdbacks

Fundamentals live in [Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md); here, what matters specifically for ranking systems:

- **Unit of randomisation** is usually the user. Use the same unit for analysis; ratio metrics (CTR = clicks / impressions) need the delta method because impressions are random and correlated within user.
- **Variance reduction** with CUPED (pre-period covariate adjustment) commonly gives 20-50% variance reduction on engagement metrics, equivalent to 1.25-2x traffic.
- **Novelty and primacy effects**: visible UI or ranking changes cause transient behaviour. Plot the treatment effect by day-since-exposure, not by calendar day.
- **Long-term holdbacks**: keep 1-5% of users on a frozen or "launch-reverted" experience for 3-12 months. The cumulative effect of a quarter's launches is often 30-60% of the sum of individual A/B readouts, because of overlap, novelty decay and metric gaming. Without a holdback you will never know.
- **Surrogate indices**: combine short-term outcomes $S$ into a predictor of long-term outcome $Y$ (e.g., 6-month retention), trained on historical experiments or observational data, under the assumption that the treatment affects $Y$ only through $S$ (Athey et al., 2019, *The Surrogate Index*). The assumption is strong; validate it on past experiments where you have both.

### Metric system design

A healthy metric system for a surface has four layers:

| Layer | Purpose | Example for a video feed |
|---|---|---|
| North star | Long-term value; rarely moved by one test | Weekly active days, 28-day retention |
| Decision metric(s) | What A/B tests are judged on | Satisfied watch time per user, survey-weighted |
| Guardrails | Must not regress beyond threshold | Crash rate, latency p99, reports, unfollows, creator-side exposure Gini, revenue |
| Diagnostics | Explain why | CTR, completion rate, coverage, per-source recall |

Two properties to demand of any decision metric. **Sensitivity**: can a realistic change move it detectably within two weeks at your traffic? Measure it as the fraction of historical experiments that reached significance. **Directionality**: does movement in it agree in sign with the north star on experiments where both were measured? A metric that is sensitive but not directional is worse than useless; it gives you confident wrong answers.

**Goodhart's law** in recsys looks like: optimising CTR produces clickbait; optimising watch time produces autoplay loops and late-night binges; optimising likes produces outrage. The defence is a portfolio: a decision metric that includes a quality component (survey satisfaction, dwell above a threshold, negative feedback penalty), explicit counter-metrics, and periodic re-validation of directionality.

### Launch review criteria

A launch memo that a Principal would sign has: the pre-registered decision metric and minimum detectable effect; results with confidence intervals, not just p-values; guardrails with their thresholds and readouts; segment analysis (new vs tenured users, platforms, geos, cold-start items) with multiple-comparison awareness; the novelty curve; the cost (serving, training, latency) and the exchange rate used to trade it off; an offline-to-online consistency check; and a holdback plan. "Stat-sig positive on the primary metric" is necessary, not sufficient.

### Debugging a neutral A/B test

When offline is positive and online is flat, walk the tree in this order, cheapest first:

```mermaid
flowchart TD
  A[Offline win online neutral] --> B{Did treatment actually run}
  B -->|No| B1[Exposure logging, triggering, fallback rate, timeouts]
  B -->|Yes| C{Do online predictions match offline}
  C -->|No| C1[Training-serving skew, feature freshness, missing features]
  C -->|Yes| D{Did rankings actually change}
  D -->|Barely| D1[Downstream stage or business rules dominate]
  D -->|Yes| E{Is the test powered}
  E -->|No| E1[Dilution, MDE too large, variance reduction]
  E -->|Yes| F{Was the offline gain real}
  F -->|No| F1[Leakage, selection bias, metric mismatch]
  F -->|Yes| G[Effect cancels across segments or objectives]
```

Each node has concrete checks: treatment trigger rate and fallback percentage; logged online score distribution versus offline replay on the same requests; rank correlation (Kendall tau) between control and treatment final slates; the share of impressions where the change could matter (dilution); and heterogeneous effects across segments that sum to zero.

## Question bank

The questions escalate from metric mechanics to organisational metric strategy. Interviewers should pick two or three and push hard on follow-ups rather than sampling widely.

### Foundations

#### Q21.1 — Computing and interpreting NDCG
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** A query has judged items with grades A=3, B=2, C=0, D=1. Your model returns the order C, A, D, B. Compute NDCG@4 and tell me two ways this number could mislead you in production.

**Listen for:**

- Correct gain and discount; correct ideal ordering A, B, D, C
- Handling of unjudged items and queries with no relevant items
- Awareness of pooling bias and that NDCG is a per-query average
- Connects grades to how they were produced (human labels vs clicks)

<details markdown="1">
<summary>Model answer</summary>

Using gain $2^{rel}-1$ and discount $1/\log_2(i+1)$:

Model order C, A, D, B has gains 0, 7, 1, 3 and discounts 1, 0.631, 0.5, 0.431.

$$
\text{DCG} = 0 + 7(0.631) + 1(0.5) + 3(0.431) = 4.417 + 0.5 + 1.292 = 6.209
$$

Ideal order A, B, D, C has gains 7, 3, 1, 0:

$$
\text{IDCG} = 7 + 3(0.631) + 1(0.5) + 0 = 7 + 1.893 + 0.5 = 9.393
$$

$\text{NDCG@4} = 6.209 / 9.393 \approx 0.661$.

With linear gain ($rel$ itself) you get DCG $= 3(0.631)+1(0.5)+2(0.431) = 3.255$ and IDCG $= 3 + 2(0.631) + 0.5 = 4.762$, NDCG $\approx 0.684$. The choice of gain changes conclusions when grades are coarse.

Ways it misleads:

1. **Unjudged items.** If the model retrieves items outside the judged pool, they are typically scored as irrelevant. A new retriever that surfaces genuinely good unseen items is penalised. Fix: judge the union of top-k from both systems (pooling) before comparing, or report "judged@k" coverage alongside.
2. **Per-query normalisation hides volume.** NDCG averages queries equally; head queries carrying 40% of traffic count the same as a tail query seen once. Report traffic-weighted and uniform versions; they answer different questions.
3. **Labels from clicks inherit position bias.** If grades come from historical clicks, the ideal ordering partly encodes the old ranker's positions.
4. **Queries with IDCG = 0.** Exclude or define as 0 or 1; different conventions change the mean by several points when 20% of queries have no relevant item.

</details>

**Follow-ups:**

- Why $2^{rel}-1$ rather than linear? It emphasises highly relevant items; appropriate when "perfect" is much more valuable than "good".
- How would you compute a confidence interval on a difference in NDCG between two models? Paired bootstrap over queries.
- When would MRR be strictly better? Navigational queries with one correct answer.

**Red flags:**

- Computes IDCG over the model's own ordering or forgets to sort
- Treats NDCG as comparable across query sets with different judgement depth

#### Q21.2 — AUC, log loss and NE
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Your CTR model's AUC went up from 0.780 to 0.785, but log loss got worse. What could be happening, and which would you trust for an ads ranking system?

**Listen for:**

- AUC is rank-only and invariant to monotone transforms; log loss includes calibration
- Recognises miscalibration as the likely cause and that ads need calibrated probabilities
- Mentions NE to normalise for base rate
- Suggests checking calibration ratio by segment

<details markdown="1">
<summary>Model answer</summary>

AUC measures pairwise ordering: the probability a random positive outscores a random negative. Any monotone transform of scores leaves it unchanged. Log loss is a proper scoring rule that rewards both discrimination and calibration. So "AUC up, log loss down" almost always means the new model orders better but its probabilities are off: over-confident (e.g., trained with negative downsampling and not corrected), shifted (calibration ratio not 1.0), or badly calibrated in a particular segment that dominates log loss.

Diagnostics: compute calibration ratio $\sum p / \sum y$ overall and per segment (country, placement, position, new advertisers); plot a reliability diagram on equal-mass bins; fit a post-hoc isotonic or Platt calibration on a held-out day and recompute log loss. If calibrated log loss beats the baseline, the model is genuinely better and you have a calibration problem, not a modelling one.

Negative downsampling at rate $w$ (keeping a fraction $w$ of negatives) inflates odds by $1/w$; the correction is

$$
p = \frac{p'}{p' + (1-p')/w}
$$

Forgetting it is the most common production cause of this exact symptom.

For ads I trust NE (log loss normalised by base-rate entropy) plus calibration ratio, because eCPM $= \text{bid} \times pCTR$ is used for both ranking and pricing. A model that ranks better within a request but overpredicts by 15% on one advertiser segment will over-charge or misallocate budget. AUC is a useful diagnostic, and GAUC is better for within-request ordering, but neither alone can approve an ads model.

For a pure single-objective organic feed with no thresholding or blending, AUC or GAUC improvements with worse log loss are more acceptable, but the moment you blend objectives you need calibration again.

</details>

**Follow-ups:**

- Why is NE preferred over raw log loss across days? Base CTR changes day to day; raw log loss moves even if the model is unchanged.
- Can log loss improve while AUC drops? Yes, by better calibration alone.
- How much NE gain is "real"? Depends on daily variance; measure day-over-day NE noise on a frozen model first.

**Red flags:**

- "Higher AUC is always better"
- Does not know about downsampling correction

#### Q21.3 — Why GAUC
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Explain why many recommendation teams report GAUC rather than AUC. Construct a tiny example where global AUC improves but nothing changes for any user.

**Listen for:**

- Global AUC rewards between-user separation that has no ranking consequence
- A concrete constructed example
- Weighting choice and the bias from dropping single-class users
- Relationship to within-request ranking metrics

<details markdown="1">
<summary>Model answer</summary>

Ranking decisions happen within a request: we sort candidates for one user at one moment. Global AUC compares a positive from user A with a negative from user B, which is irrelevant to any decision we make.

Example. User A is a heavy clicker, user B a light clicker. Model 1 scores: A's items {pos 0.6, neg 0.5}, B's items {pos 0.3, neg 0.2}. Within each user the positive is on top, so per-user AUC is 1.0 for both. Globally, pairs: (A pos vs A neg) correct, (A pos vs B neg) correct, (B pos vs A neg) wrong since 0.3 < 0.5, (B pos vs B neg) correct. Global AUC = 3/4.

Model 2 adds a per-user offset learned from a user-level feature: +0.25 to all of B's items. Now A {0.6, 0.5}, B {0.55, 0.45}. Every cross-user pair is correct (0.6 > 0.45 and 0.55 > 0.5), so global AUC = 1.0. Within-user orderings are identical, so served rankings are identical and online impact is zero. Global AUC rose 25 points from a feature that only shifts scores *between* users. In real data the same effect appears when a model learns user click propensity (heavy clickers get uniformly higher scores): global AUC rewards it, no ranking decision changes.

GAUC $= \sum_u w_u \text{AUC}_u / \sum_u w_u$ with $w_u$ = impressions or clicks. Practical issues: users with only positives or only negatives have undefined AUC and are dropped, biasing toward active users; heavy users dominate under impression weighting; and the per-user estimates are noisy when users have few impressions. Some teams compute per-request AUC (sessions) to align even more closely with a serving decision.

GAUC still ignores calibration and position, so it is a ranking diagnostic, not an ads launch metric.

</details>

**Follow-ups:**

- Would you weight by impressions or uniformly? Impressions align to traffic; uniform aligns to per-user experience. Report both if they disagree.
- How does GAUC relate to NDCG on sessions? Both within-group; NDCG is top-weighted.

**Red flags:**

- Cannot construct an example
- Thinks GAUC fixes position bias

#### Q21.4 — Metrics per pipeline stage
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** You own a four-stage pipeline: retrieval, pre-rank, heavy rank, re-rank. What is the primary offline metric for each, and why does reporting NDCG@10 for the retriever mislead?

**Listen for:**

- Recall at the true handoff size for retrieval
- Pre-rank measured by agreement with heavy ranker
- Heavy ranker on GAUC/NE plus session NDCG
- Re-rank on set properties and constraints

<details markdown="1">
<summary>Model answer</summary>

- **Retrieval**: Recall@K where K is the actual number of candidates passed on (e.g., 1,000 across sources, or per-source quota). Also measure *incremental* recall per source: the fraction of final-ranker top items that only this source produced. A source with high standalone recall but zero incremental recall is redundant.
- **Pre-rank**: Recall of the heavy ranker's top-N within pre-rank top-M (e.g., what fraction of heavy-rank top-50 survive pre-rank's cut to 500). Its job is consistency with the downstream model, so distillation from the heavy ranker is natural.
- **Heavy ranking**: per-task NE and calibration, GAUC, and NDCG over logged sessions with engagement-derived grades.
- **Re-rank**: slate value under the blend, diversity (ILD on a fixed taxonomy), coverage, policy constraint violations, creator-exposure fairness.

NDCG@10 for a retriever is misleading because the retriever's top-10 is never shown; the heavy ranker reorders everything. A retriever optimised for NDCG@10 learns to be a weak ranker and may sacrifice recall at 1,000 for precision at 10, which is the opposite of its job. It also over-penalises diverse candidates that a ranker would happily promote.

</details>

**Follow-ups:**

- How do you evaluate retrieval when labels are only for shown items? Use heavy-ranker scores as soft labels on unseen items, or exploration traffic.

**Red flags:**

- Same metric for every stage

#### Q21.5 — Confidence intervals on an offline metric
`Level: Foundations` · `Type: Numbers` · `Time: ~8 min`

**Ask:** Your new ranker improves offline NDCG@10 from 0.412 to 0.418 on a 5,000-query evaluation set. The per-query NDCG has a standard deviation of about 0.30. Is that a real improvement? How would you put an error bar on it, and what would you change about the evaluation if it is not?

**Listen for:**

- Recognises the query, not the document or impression, as the unit of resampling
- Uses a paired comparison: per-query differences between the two models on the same queries
- Back-of-envelope standard error and the observation that pairing shrinks it dramatically
- Bootstrap over queries (or a paired t-test / sign test) as the practical tool
- Knows what to do when underpowered: more queries, stratification, or a more sensitive metric

<details markdown="1">
<summary>Model answer</summary>

The unit of analysis is the query. Documents within a query are highly correlated, so treating 50,000 judged documents as independent samples produces absurdly tight intervals.

**Naive unpaired estimate.** If you treated the two runs as independent samples, each mean has standard error $0.30/\sqrt{5000} \approx 0.0042$, and the difference has standard error $\sqrt{2} \times 0.0042 \approx 0.006$. The observed gain of 0.006 would be about one standard error: not significant.

**Paired estimate, which is the correct one.** Both models are scored on the same queries, so look at $d_q = \text{NDCG}_B(q) - \text{NDCG}_A(q)$. Two rankers from the same family typically have per-query NDCG correlated at $\rho \approx 0.8$ to $0.9$. Then

$$
\sigma_d = \sqrt{\sigma_A^2 + \sigma_B^2 - 2\rho\,\sigma_A\sigma_B} \approx 0.30\sqrt{2(1-\rho)}
$$

With $\rho = 0.85$, $\sigma_d \approx 0.16$, so the standard error of the mean difference is $0.16/\sqrt{5000} \approx 0.0023$. Now the 0.006 gain is about 2.6 standard errors: likely real. This is the single most important point: pairing is free variance reduction and most people forget it.

**How to compute it in practice.** A paired bootstrap: resample queries with replacement (say 1,000 to 10,000 times), recompute the mean difference each time, and report the 2.5th and 97.5th percentiles. It makes no normality assumption and works for any metric, including ones like MRR that have spiky distributions. A paired t-test on $d_q$ gives almost the same answer for 5,000 queries. A sign test (fraction of queries that improved, excluding ties) is a useful robustness check because it ignores magnitude.

**Things that break the interval.**

- *Query frequency weighting.* If the evaluation set is frequency-weighted, head queries appear many times; resample unique queries with their weights or the interval is too tight.
- *Multiple comparisons.* If you tried 20 variants and report the best, the best one's gain is biased upward. Hold out a second evaluation set for the final comparison.
- *Judgement noise.* Labels themselves have rater disagreement; the bootstrap over queries does not capture that.

**If it is underpowered.** Options in order of cost: stratify by query segment (head, torso, tail) and compute a stratified estimate, which removes between-segment variance; enlarge the set, remembering that error shrinks only as $1/\sqrt{n}$, so halving it needs 4x the queries; or use a more sensitive metric aligned to where the model changes things (for example NDCG on queries where the top 10 actually differs between models, since unchanged queries contribute zero difference and only dilute the signal).

A useful sanity habit: run the same model twice with different seeds and measure the gap. If seed-to-seed noise is 0.004, a 0.006 gain is much less impressive than the bootstrap alone suggests, because training variance is a second noise source the query bootstrap does not see.

</details>

**Follow-ups:**

- How does seed variance interact with query-level variance? They add; to claim a model-class improvement you need several seeds per arm.
- Why restrict to queries where rankings differ? Identical rankings give $d_q = 0$ exactly, so they add sample size without signal and are better removed for sensitivity, though the overall-mean effect must then be rescaled.
- What is the minimum detectable effect at 5,000 queries with $\sigma_d = 0.16$? About $2.8 \times 0.0023 \approx 0.0064$ for 80% power at 5% significance.

**Red flags:**

- Bootstraps over documents or impressions instead of queries
- Uses an unpaired test on paired data
- Reports a third decimal of NDCG with no notion of noise

#### Q21.6 — ROC-AUC versus PR-AUC under extreme imbalance
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** A conversion model has a positive rate of 0.2%. Two candidates have ROC-AUC 0.90 and 0.91, and PR-AUC 0.031 and 0.045. A colleague says "the PR-AUC gain is huge, the ROC gain is tiny, so ROC-AUC is hiding the improvement." Explain what each metric measures, what their baselines are, and which you would use for this model.

**Listen for:**

- ROC-AUC is invariant to class prevalence; PR-AUC depends on it
- Baseline of a random classifier: 0.5 for ROC-AUC, the prevalence (0.002) for PR-AUC
- PR-AUC concentrates on the top of the ranking, where false positives among few positives matter
- Neither metric measures calibration, which a conversion model used for bidding needs
- PR-AUC values are not comparable across datasets or days with different base rates

<details markdown="1">
<summary>Model answer</summary>

**What they measure.** ROC-AUC is the probability that a random positive scores above a random negative. It integrates true positive rate against false positive rate, and both rates are normalised within their own class, so prevalence cancels out. PR-AUC (average precision) integrates precision against recall; precision is $TP/(TP+FP)$, which mixes classes and therefore depends heavily on how many negatives there are.

**Baselines.** A random scorer has ROC-AUC 0.5 and PR-AUC equal to the prevalence, here 0.002. So a PR-AUC of 0.031 is already about 15x random, and 0.045 is about 22x. Quoting the relative PR-AUC gain (45%) next to the absolute ROC gain (one point) compares two different scales; it is not evidence that ROC-AUC "hides" anything.

**Why they can move differently.** With 0.2% positives, a false positive rate of 1% means roughly 5 false positives for every positive in the data. ROC-AUC barely notices a model that pushes a few hundred extra negatives below the top positives, because each negative is a tiny fraction of the negative class. PR-AUC notices a lot, because those negatives were displacing positives at the very top, where precision is computed over a small denominator. So PR-AUC is effectively a "how good is the head of the ranking" metric under imbalance. If the business acts only on the top of the score distribution (e.g., a fraud queue of fixed size), PR-AUC or precision at a fixed recall is closer to the decision.

**Caveats on PR-AUC.**

- It is prevalence-dependent, so it is not comparable across days, countries or after a change in negative sampling. If you downsample negatives 10x for evaluation, PR-AUC jumps without the model changing. Always evaluate on the natural distribution, or report lift over prevalence.
- The common trapezoidal interpolation of the PR curve is optimistic; use the step-wise average-precision estimator.
- It is noisier: it is dominated by a small number of positives at the top. With 0.2% positives on 1 million rows you have 2,000 positives, and the standard error of PR-AUC can be comparable to the difference you are measuring. Bootstrap it.

**What I would use for this model.** A conversion model in ads feeds into a bid or an expected-value score, so it must be calibrated. Neither AUC captures calibration. My primary offline metric is normalised entropy (log loss divided by the entropy of the base rate) plus the calibration ratio $\sum \hat p / \sum y$ overall and by segment. ROC-AUC (or GAUC per advertiser or per user) is a ranking diagnostic; PR-AUC is useful if the model drives a thresholded decision such as a review queue. If I had to pick one ranking metric for an imbalanced detection problem with a fixed operating budget, it would be precision or recall at that operating point, not either AUC.

</details>

**Follow-ups:**

- How does negative downsampling affect each metric? ROC-AUC is unchanged in expectation; PR-AUC rises because precision rises.
- Can ROC-AUC go up while PR-AUC goes down? Yes, if the model improves ordering in the middle of the distribution and slightly worsens the very top.
- What is the relationship between average precision and the ranking metric MAP? AP per query averaged over queries is MAP; the classification PR-AUC is AP over one global ranking.

**Red flags:**

- Believes PR-AUC of 0.045 means a bad model without comparing to prevalence
- Compares PR-AUC across datasets with different base rates
- Picks a ranking metric for a model whose output is used as a probability

### Depth

#### Q21.7 — Calibration in a multi-objective ranker
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Your feed ranks by $w_1 p_{click} + w_2 p_{like} + w_3 p_{share} - w_4 p_{hide}$. After a model update, $p_{share}$ is over-predicted by 30% on new users. What breaks, how do you detect it, and how do you fix it durably?

**Listen for:**

- Blend weights implicitly assume calibrated heads; miscalibration silently reweights objectives
- Segment-level calibration monitoring, not just global
- Fixes: per-head calibration layers, segment-aware calibration, calibration as launch criterion
- Thinks about why new users (sparse features, prior heads)

<details markdown="1">
<summary>Model answer</summary>

**What breaks.** The weights $w_k$ were tuned (often via online experiments or Bayesian optimisation) assuming each head outputs a true probability. Over-predicting $p_{share}$ by 30% on new users effectively raises $w_3$ by 30% for that segment. New users get feeds skewed toward shareable content (memes, outrage, giveaways), which may raise shares and hurt retention for exactly the users most sensitive to first-session quality. Global calibration may look fine because new users are a small share of impressions.

**Detection.** Monitor per-head calibration ratio $\sum p / \sum y$ by segment (tenure buckets, country, platform, content type) daily, with alert bands (e.g., outside [0.9, 1.1]). Use equal-mass ECE per segment. Include these as a launch gate: a model cannot ship if any major segment's per-head calibration shifts by more than X relative to production.

**Why new users.** Sparse ID features fall back to default embeddings; the shared bottom learns a prior dominated by heavy users; a new feature or architecture change can shift the intercept for low-feature-density users.

**Fixes.**

1. Immediate: post-hoc calibration per head with segment features, e.g., isotonic regression keyed by tenure bucket, or a small calibration layer $\sigma(a_s \cdot \text{logit}(p) + b_s)$ with per-segment $a_s, b_s$ trained on recent data.
2. Durable: train calibration jointly (a calibration tower taking segment features with a stop-gradient on the main logit), and make calibration-by-segment an automatic gate in the model release pipeline.
3. Structural: tune blend weights on calibrated outputs and re-tune when calibration layers change; or move to a value model where weights have an interpretable exchange rate (e.g., each objective converted to expected seconds of satisfied time).

</details>

**Follow-ups:**

- Is ECE the right gate? Use segment calibration ratio and log loss; ECE is binning-sensitive.
- How do you keep calibration under continuous training? Recompute calibration on a trailing window each publish; monitor drift.

**Red flags:**

- "Rankings are rank-invariant so calibration doesn't matter"

#### Q21.8 — Off-policy evaluation with IPS and DR
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Derive why IPS is unbiased, explain why its variance explodes for a ranking policy, and describe how you would actually build a counterfactual evaluator for a feed ranker.

**Listen for:**

- Correct derivation with support assumption
- Variance driven by weights; slate action space makes propensities tiny
- SNIPS, clipping, DR, factorised slate estimators
- Production requirements: exploration bucket, logged propensities, randomisation design

<details markdown="1">
<summary>Model answer</summary>

**Unbiasedness.** For context $x$, logging policy $\mu$, target $\pi$, reward $r(x,a)$:

$$
\mathbb{E}_{a\sim\mu}\left[\frac{\pi(a \mid x)}{\mu(a \mid x)} r(x,a)\right] = \sum_a \mu(a \mid x)\frac{\pi(a \mid x)}{\mu(a \mid x)} r(x,a) = \sum_a \pi(a \mid x) r(x,a) = V(\pi \mid x)
$$

This needs $\mu(a \mid x) > 0$ whenever $\pi(a \mid x) > 0$ (support/overlap) and the logged $\mu$ to be exactly what was used.

**Variance.** $\text{Var} \propto \mathbb{E}_\mu[w^2 r^2] - V^2$ with $w = \pi/\mu$. If a slate of 10 from 500 candidates is the action, $\mu$ of any particular slate is astronomically small, and a deterministic production ranker gives $\mu \in \{0,1\}$, violating overlap entirely. Effective sample size $n_{\text{eff}} = (\sum w)^2 / \sum w^2$ collapses to a handful.

**Making it work.**

1. **Introduce controlled randomness.** A 1% exploration bucket that applies, e.g., a Plackett-Luce sample from the production scores with a temperature, or random swaps of adjacent positions in the top 10. Log the full propensity of what was shown.
2. **Factorise.** Assume reward is additive over positions with a position-based examination model; then per-position propensities $\mu(a_k \text{ at } k \mid x)$ are tractable. The pseudo-inverse estimator handles additive slot rewards without a click model.
3. **Variance control.** SNIPS (normalise by $\sum w$), weight clipping at, e.g., the 99th percentile, and DR with a reward model $\hat r$ trained on the same logs. DR's variance is driven by the residual $r - \hat r$ rather than $r$.
4. **Validate the evaluator.** Back-test: for past A/B tests where you have online results, run the evaluator on pre-launch logs and measure sign agreement and correlation. An evaluator with 70%+ sign agreement is valuable; below 60% it is noise.

Limits: IPS evaluates the immediate reward of a policy on the logged context distribution. It cannot capture changes in user behaviour induced by the new policy over time (feedback), nor interference.

</details>

**Follow-ups:**

- What is the bias of SNIPS? $O(1/n)$, consistent.
- How do you estimate propensities if not logged? Fit a model of the logging policy; but now unbiasedness depends on that model.
- Why can DR be worse than DM? If propensities are wrong and $\hat r$ is good, IPS correction adds variance and bias.

**Red flags:**

- Treats a deterministic production ranker's logs as usable for IPS without exploration

#### Q21.9 — Position bias in offline evaluation
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** Your offline NDCG computed on click labels says the new ranker is 4% better. How much of that could be position bias, and how would you measure and remove it?

**Listen for:**

- Examination hypothesis; clicks are biased relevance labels
- Propensity estimation via randomisation or intervention harvesting
- Debiased offline metrics (IPS-weighted clicks)
- Training-side remedies vs evaluation-side remedies

<details markdown="1">
<summary>Model answer</summary>

Under the position-based model, $P(c=1 \mid q,d,k) = \theta_k \cdot \gamma_{q,d}$ where $\theta_k$ is examination probability at rank $k$ and $\gamma$ is relevance. Click labels therefore over-represent items the old ranker placed high. A new ranker that learns to reproduce the old ranker's order gets high NDCG on clicks without being more relevant. Conversely, a ranker that promotes items shown at rank 8 historically (examined rarely, few clicks) is penalised.

Measuring $\theta_k$:

- **Randomisation**: in a small bucket, swap pairs (RandPair) or shuffle top-k; click ratios across positions for the same items give $\theta_k / \theta_j$.
- **Intervention harvesting** (Agarwal et al., 2019): use natural variation from multiple historical rankers that placed the same query-document pair at different positions; no explicit randomisation needed.
- **EM on a click model** jointly estimates $\theta$ and $\gamma$ but is weakly identified without variation.

Debiased evaluation: weight each click by $1/\theta_k$ at its logged position:

$$
\widehat{\text{DCG}}_{\text{IPS}} = \sum_{\text{clicked } d} \frac{1}{\theta_{k_{\log}(d)}} \cdot \frac{1}{\log_2(1+\text{rank}_{\text{new}}(d))}
$$

This is unbiased for relevance-based DCG under the PBM, with variance increasing for items clicked at deep positions.

How much could be bias? In practice, $\theta_{10}/\theta_1$ on a search result page is often 0.1-0.3. If the new ranker's top-10 overlaps the old one by 80% and its order is highly correlated, a few percent of NDCG gain is fully explainable by imitation. Check by computing NDCG of the *logging ranker itself* on the same labels; if it scores near the new model, your metric is measuring imitation.

Training-side: position as a feature during training set to a default at inference, or a shallow position tower added to the logit (as in some production recommenders); both reduce but do not eliminate bias, and the former can leak if position correlates with other features.

</details>

**Follow-ups:**

- Does PBM hold on grids or feeds? Not well; use context-dependent examination (e.g., cascade or grid models).
- What about trust bias? Users click top results even when less relevant; affine correction models handle it.

**Red flags:**

- "Use human labels instead" without addressing cost and coverage

#### Q21.10 — Sampled metrics
`Level: Senior` · `Type: Math` · `Time: ~10 min`

**Ask:** To save compute, your team evaluates recommenders by ranking each held-out positive against 100 random negatives and reporting HR@10. Is that fine?

**Listen for:**

- Sampled metrics are inconsistent with full-catalogue metrics; can reverse model order
- Explains why: easy random negatives, rank compression
- Remedies: full ranking with ANN, larger samples with correction, hard negatives
- Knows the literature (Krichene and Rendle, 2020)

<details markdown="1">
<summary>Model answer</summary>

No, not as a model-selection metric. Krichene and Rendle (2020, *On Sampled Metrics for Item Recommendation*) showed that sampled HR/NDCG are not consistent with their full-catalogue versions: they can rank two models in the opposite order of the exact metric.

Intuition: with a 10M-item catalogue, a held-out positive at true rank $r$ among all items has expected rank roughly $1 + 100 \cdot (r-1)/(N-1)$ among 100 random negatives. Every item with true rank below about 100,000 lands in sampled top-1 or top-2. HR@10 on 100 samples therefore measures something close to "is the positive in the top 10% of the catalogue", i.e., an AUC-like coarse discrimination, not top-10 precision. A model that is excellent at pushing positives from rank 500 to rank 5 shows no gain; a model that moves the long tail from rank 5M to rank 50K looks great.

Random negatives are also easy: mostly unpopular items. A model that just learns popularity scores well.

What to do:

- Compute exact metrics with brute-force on GPU or exact search over the full catalogue for a sample of users (10K users x 10M items is cheap on a GPU with matrix multiplication).
- If sampling is unavoidable, use corrected estimators that map sampled ranks back to expected full ranks, or report AUC-style metrics honestly.
- Evaluate with the same candidate-generation path as production: if production uses ANN, evaluate recall through ANN too, since ANN recall loss is part of the system.

</details>

**Follow-ups:**

- Can popularity-sampled negatives fix it? Partly; still inconsistent, but harder.

**Red flags:**

- Defends sampled metrics as "standard in papers"

#### Q21.11 — A suspiciously good model
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A new CVR model shows offline AUC jumping from 0.74 to 0.86 after adding a batch of features. Online it is neutral. Walk me through finding the leak.

**Listen for:**

- Prior that such jumps are leaks until proven otherwise
- Feature ablation and per-feature importance
- Point-in-time correctness, label-derived features, post-event counters
- Split strategy: temporal not random; user/session-level leakage

<details markdown="1">
<summary>Model answer</summary>

A 12-point AUC jump from features on a mature model is almost always leakage. Real feature wins on mature CVR models are in the 0.1-1 point range.

1. **Ablate.** Add features one at a time (or remove one at a time) and find which produce the jump. Usually one or two features explain nearly all of it.
2. **Inspect the culprits for time travel.** Common forms:
   - Aggregates computed over a window that includes the label event (e.g., "user conversions in last 7 days" computed at training-data generation time, not at impression time).
   - Features joined from a snapshot table taken after the event (e.g., "item purchase count" from today's snapshot joined to last week's impressions).
   - Features that are effects of the label: "time on landing page", "number of page views in session", "cart value".
   - Status fields: "order status = shipped", "user segment = buyer" updated after conversion.
3. **Check the split.** Random row splits put the same user-session in train and test; with user ID features, the model memorises. Use a temporal split (train on days 1-N, test on N+1) and ideally exclude users-sessions straddling the boundary.
4. **Check serving availability.** For each feature, does the online feature service return the same value at request time? Log online feature values and compare distributions to offline (see [Production ML systems](./22_production_ml_systems.md)). A feature that is 95% null online and populated offline is a classic skew/leak.
5. **Confirm by replay.** Recompute the suspicious features strictly point-in-time from event logs, retrain, and see if the gain vanishes.

The guardrail going forward: a feature registry that records each feature's "as of" semantics, point-in-time joins enforced by the feature store, and an automated alarm when a feature delivers more than X AUC gain alone.

</details>

**Follow-ups:**

- What if the leak is legitimate-looking, e.g., "seconds since last visit"? Check whether it's computed relative to impression time or log write time.

**Red flags:**

- Celebrates the gain and tunes for online power

#### Q21.12 — Implementing team-draft interleaving
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Implement team-draft interleaving for two rankers A and B, plus the credit-assignment function that turns clicks into a per-impression preference. Then explain why interleaving is often 10x to 100x more sensitive than an A/B test, and what it cannot tell you.

**Listen for:**

- Coin flip each round to decide which team picks first; each team adds its highest-ranked item not already shown
- Track which team contributed each displayed item; clicks credit the contributing team
- Handles duplicates and exhaustion of one list
- Sensitivity comes from within-user, within-query comparison, which removes between-user variance
- Limitations: measures relative preference on clicks only, not absolute lift, revenue, long-term effects or whole-page effects

<details markdown="1">
<summary>Model answer</summary>

Team-draft interleaving (Radlinski et al., 2008) works like picking teams in a playground. In each round a coin decides which ranker picks first; each ranker then contributes its highest-ranked document not yet in the merged list. Every displayed slot remembers its team. A click is credited to the team that contributed the clicked slot. Per impression, the ranker with more credited clicks wins; ties count as ties.

```python
import random
from typing import Hashable, List, Sequence, Tuple

def team_draft(a: Sequence[Hashable], b: Sequence[Hashable], k: int,
               rng: random.Random) -> Tuple[List[Hashable], List[str]]:
    merged, teams, seen = [], [], set()
    ia = ib = 0
    count_a = count_b = 0
    while len(merged) < k:
        while ia < len(a) and a[ia] in seen:
            ia += 1
        while ib < len(b) and b[ib] in seen:
            ib += 1
        a_left, b_left = ia < len(a), ib < len(b)
        if not a_left and not b_left:
            break
        a_turn = (count_a < count_b) or (count_a == count_b and rng.random() < 0.5)
        if (a_turn and a_left) or not b_left:
            doc, team, ia, count_a = a[ia], "A", ia + 1, count_a + 1
        else:
            doc, team, ib, count_b = b[ib], "B", ib + 1, count_b + 1
        merged.append(doc)
        teams.append(team)
        seen.add(doc)
    return merged, teams

def credit(teams: List[str], clicked_positions: List[int]) -> int:
    """Return +1 if A wins, -1 if B wins, 0 for a tie or no clicks."""
    a = sum(1 for p in clicked_positions if teams[p] == "A")
    b = sum(1 for p in clicked_positions if teams[p] == "B")
    return (a > b) - (a < b)
```

The "fewer picks goes first, else coin flip" rule is the standard formulation: it keeps the two teams balanced in size, and the coin removes the systematic advantage of always picking first, which matters because position bias is large.

**Aggregation.** Over $N$ impressions with at least one click, compute $\Delta = (\text{wins}_A - \text{wins}_B)/(\text{wins}_A + \text{wins}_B + \text{ties})$ and test against zero with a binomial or bootstrap over users (not impressions, since one user's impressions are correlated).

**Why it is so sensitive.** In an A/B test, the treatment effect is compared across two disjoint user populations, so the variance includes all between-user heterogeneity: heavy users, intent, time of day. Interleaving shows both rankers to the same user on the same query at the same moment, so all that variance cancels. The comparison is also targeted: on queries where A and B return identical top results, the interleaved list is identical too and contributes nothing, so the signal concentrates where the rankers differ. Published industrial reports (for example from large streaming and search companies) describe needing one to two orders of magnitude less traffic than an A/B test to reach the same preference decision; treat the exact factor as context-dependent.

**What it cannot tell you.**

- *Magnitude and business metrics.* It gives a direction of preference on clicks, not "revenue +0.4%". Use it as a fast filter, then confirm winners in an A/B test.
- *Whole-page and set effects.* The user never sees pure A or pure B, so diversity, page layout, and complementarity effects are lost.
- *Long-term and learning effects.* No retention, no feedback loop on training data.
- *Non-click objectives.* Dwell, purchases or watch time can be credited the same way, but sparse conversion events drastically reduce its power advantage.
- *Bias in credit.* If one ranker systematically places items that are more attractive in snippet but less satisfying, clicks reward it. Pair with a dwell or satisfaction filter on clicks.

</details>

**Follow-ups:**

- How does balanced interleaving differ, and why was team-draft preferred? Balanced interleaving can be biased when lists are near-identical but shifted; team-draft's explicit team assignment avoids that particular bias.
- What is multileaving? Extending the same idea to compare more than two rankers in one impression.
- How would you validate interleaving against A/B? Run both on a set of past launches and check the sign agreement rate.

**Red flags:**

- Always lets A pick first
- Credits clicks to the ranker whose original list contained the item, ignoring which team contributed it
- Claims interleaving replaces the A/B test for launch decisions

#### Q21.13 — Evaluating a candidate generator in isolation
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** You own one retrieval source among six that feed a ranker. You measure Recall@500 against logged clicks and your new two-tower model gains 4 points. Online, the A/B test is flat. Explain why logged-click recall is a biased yardstick for a retrieval source, and propose a better offline evaluation for this stage.

**Listen for:**

- Logged clicks exist only for items the old system retrieved and ranked highly: exposure bias favours models that imitate production
- Retrieval is judged by what the downstream ranker does with it, not by recall in isolation
- Marginal contribution: recall of items no other source already supplies
- Ranker-as-teacher or "downstream recall": does the source supply items the full ranker would place in the final top-k?
- Awareness of the fixed final-slot budget and the merge/quota layer

<details markdown="1">
<summary>Model answer</summary>

**Why logged-click recall misleads.** The click log is generated by the current production pipeline. An item can only be clicked if some existing source retrieved it and the ranker placed it high. So the "ground truth" is a subset of what the old system already surfaces. A new model that learns to imitate existing sources scores well; a model that finds genuinely new good items scores poorly because those items were never shown and therefore never clicked. Logged recall rewards conservatism and penalises discovery, which is backwards for a retrieval team.

**Why flat online despite a real recall gain.** Three common reasons, all checkable:

1. *Redundancy.* The 4 extra points of recall are items another source already contributes. After the union and dedup, the ranker sees the same candidate set.
2. *The ranker does not promote them.* Recall@500 counts items at depth 500, but only the top 10 to 50 after ranking reach the user. If the ranker scores your new items low (possibly because they lack features the ranker relies on, like historical CTR), they never surface.
3. *Quota and merge.* A merge layer that takes a fixed number per source or truncates by source score can drop your additions before ranking.

**A better evaluation.**

- *Marginal recall.* Compute recall of the union of all sources with and without your source, against held-out positives. Report only the increment. This answers "what does this source add" rather than "what does it find".
- *Downstream (ranker-teacher) recall.* Run the full production ranker over a very large candidate set (for example 10,000 items from a broad sweep, offline, so latency does not matter), take its top-k as pseudo-labels, and measure what fraction your source retrieves. This aligns the retrieval objective with what the ranker will actually promote. It inherits the ranker's biases, which is acceptable because the ranker is the consumer, but it cannot reward items the ranker undervalues.
- *Replay through the full stack.* Feed the new candidate union into the offline ranker and measure final-list metrics (NDCG@10 on held-out engagements, plus coverage and novelty of the final list). This is the closest offline proxy for the A/B test.
- *Debias the labels.* Where you have randomised exploration traffic (a small slice where some candidates are injected at random positions), evaluate recall on those positives only, or apply inverse propensity weights. Even 1% exploration traffic is worth more for retrieval evaluation than 100% of logged traffic.

**Reporting.** I would report three numbers per change: marginal recall at the ranker's input depth, overlap with existing sources, and final-list metrics after replay. A retrieval change with high marginal recall but zero change after replay tells you the bottleneck is the ranker, which is a different project.

</details>

**Follow-ups:**

- How do you evaluate a source meant to improve diversity or cold-start? Measure final-list coverage and the share of impressions from new items in replay, then verify with a holdback.
- How big should the "broad sweep" be for ranker-teacher labels? Large enough that the ranker's top-k is stable when the sweep grows; check by doubling it.
- Why is the source's own score not a good merge key? Scores from different sources are not on a common scale.

**Red flags:**

- Treats Recall@K on logged clicks as unbiased
- Evaluates the source without considering overlap with other sources
- Concludes "online is noisy" without checking whether the new items reach the final list

### Staff

#### Q21.14 — The neutral A/B test
`Level: Staff` · `Type: Debugging` · `Time: ~20 min`

**Ask:** Your new ranker improved offline session NDCG by 3% and NE by 0.8%. After two weeks at 5% traffic, the decision metric (time spent per user) is +0.05% with a confidence interval of plus or minus 0.3%. Leadership asks whether to ship, extend, or kill. Walk me through what you do.

**Listen for:**

- Structured tree, cheapest checks first
- Verifies exposure and prediction parity before blaming metrics
- Power analysis: what MDE was this test designed for
- Considers dilution, downstream stages, cancelling segments, metric mismatch
- Makes a decision with a cost-aware rationale

<details markdown="1">
<summary>Model answer</summary>

First, frame the result: the CI of $\pm 0.3\%$ means the test can't distinguish +0.25% (which would be a great launch) from -0.25%. The test is under-powered for the effects we expect from ranking changes (typically 0.1-0.5%). "Neutral" here means "uninformative", not "no effect".

**Step 1: did the treatment run as intended?**

- Trigger rate: fraction of treatment users' requests served by the new model. Fallback paths on timeouts often route to the old model. If p99 latency of the new model exceeds the budget on 8% of requests, those served the fallback.
- Exposure logging: are users assigned to treatment actually exposed? Is there assignment-exposure mismatch from caching (precomputed feeds served for hours)?

**Step 2: do online predictions match offline?**

- Log treatment scores online; replay the same requests offline with the same model; compare per-request. Discrepancies point to training-serving skew: missing features, stale embeddings, different defaults for nulls, version mismatch between user and item towers.

**Step 3: did rankings change?**

- Kendall tau or top-10 overlap between treatment and counterfactual control for the same requests. If the re-ranker, business rules, or diversity constraints override most changes, the ranker's gain is absorbed downstream. Measure the share of impressions in which the final slate differs.

**Step 4: power and dilution.**

- If only 30% of slates change, the effect on users is diluted roughly 3x. Compute the MDE: with CUPED, how much traffic and time to detect +0.2%? Often it means 20% traffic for 3 weeks.
- Use a more sensitive metric for the ranking change itself: interleaving, or a ranking-specific engagement metric, as a supporting signal.

**Step 5: was the offline gain real and relevant?**

- Offline NE gain on clicks; online decision metric on time. Did the model improve click prediction on short, clicky items that do not add time? Check per-objective offline metrics on the objectives that drive time.
- Leakage and selection bias checks (see Q21.11, Q21.9).

**Step 6: heterogeneity.**

- Segment by tenure, platform, content type. Gains for heavy users and losses for new users can cancel. Be disciplined about multiple comparisons: pre-register a few segments.

**Decision.** If steps 1-3 reveal an engineering issue, fix and rerun. If the test is merely underpowered and secondary metrics (session NDCG online, interleaving win rate, per-objective engagement) agree positively and guardrails are clean, extend with more traffic and CUPED. Kill if: the model costs significantly more to serve and the upper CI bound on value is below the cost exchange rate. Shipping a model with a neutral result is acceptable only if it is cheaper, simpler, or unblocks future work, and that should be stated explicitly.

</details>

**Follow-ups:**

- The CI is now $\pm 0.1\%$ and still neutral. What next? Investigate metric mismatch; consider that the offline metric is not directional for this surface; check offline-online correlation history.
- The new model is 2x more expensive. Exchange rate? Express cost in the same units as the gain, e.g., dollars per 0.1% time spent, set by leadership.

**Red flags:**

- Jumps to "offline metrics don't work" without checking exposure and skew
- Ships based on offline gains alone

#### Q21.15 — Designing a metric system for a feed
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** You are the tech lead for a short-video feed. Design the metric system: north star, decision metric, guardrails, and diagnostics. Defend how you avoid Goodhart.

**Listen for:**

- Four-layer structure with distinct purposes
- Decision metric that encodes quality, not raw time or clicks
- Guardrails covering users, creators, platform health, revenue, system
- Validation of sensitivity and directionality
- Governance: who can change metrics, how trade-offs are adjudicated

<details markdown="1">
<summary>Model answer</summary>

**North star**: 28-day retained daily active users, or weekly active days per user. Slow, robust to gaming, rarely moved by one experiment.

**Decision metric**: "satisfied time per user": watch seconds weighted by a satisfaction model, with explicit penalties for negative signals. Concretely, sum over views of $\min(\text{watch}, \text{cap}) \cdot s(\text{view})$ where $s$ is a learned probability that the view would be rated satisfying, trained on survey responses (a few hundred thousand per week is enough), minus penalties for hides, "not interested", and reports. Per-user, so each user counts once.

Why not raw watch time: it rewards autoplay loops, long low-quality content and late-night compulsive sessions, and is highly gameable by creators.

**Guardrails** (each with a threshold that blocks launch):

- User: negative feedback rate, report rate, session-ending rate after first video, new-user day-1 retention.
- Creator/ecosystem: impression Gini across creators, share of impressions to new creators, fraction of creators with at least one view.
- Integrity: impressions on borderline or policy-flagged content.
- Business: ad impressions and revenue per user (if feed carries ads).
- System: latency p99, error rate, serving cost.

**Diagnostics**: CTR, completion rate, likes, shares, follows, coverage, ILD, per-source recall, cold-start item reach. Explain movements; never decide on them alone.

**Validating the system**: for each candidate decision metric, back-test over the last 50-100 experiments: sensitivity (fraction significant) and directionality (sign agreement with 28-day retention on experiments run long enough or with long-term holdbacks). Prefer a metric with 70%+ directional agreement even if somewhat less sensitive.

**Avoiding Goodhart**:

- Quality-weighted decision metric with survey grounding that is refreshed regularly.
- Counter-metrics paired with every diagnostic people optimise (CTR paired with hide rate; watch time paired with satisfaction).
- Long-term holdback to measure the cumulative effect of all launches.
- Metric review twice a year: re-validate directionality; retire metrics that have become targets.
- Governance: a small metrics council owns definitions; teams can't redefine metrics locally.

</details>

**Follow-ups:**

- A launch improves satisfied time +0.4% but creator Gini worsens 2%. Ship? Depends on pre-agreed exchange rate; usually no without a mitigation, because creator supply is a long-term input.
- How many surveys do you need? Compute from desired precision of the satisfaction model's calibration per segment.

**Red flags:**

- North star equals decision metric
- No creator-side or long-term guardrails

#### Q21.16 — Long-term holdbacks and surrogate metrics
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Your org ships 40 ranking launches a year, each with a +0.2-0.5% readout on time spent. Annual time spent is up 2%, not 12%. Explain the gap and design the measurement that would have caught it.

**Listen for:**

- Sources: winner's curse, novelty decay, non-additivity/overlap, metric gaming, external trends
- Long-term holdback design and its costs
- Surrogate index methodology and assumptions
- Shrinkage of reported effects

<details markdown="1">
<summary>Model answer</summary>

**Why readouts don't add up:**

1. **Winner's curse.** We ship tests that were significant, selecting on noise. With effects near the MDE, published estimates are inflated by a large factor. Shrink with an empirical Bayes prior fitted to the distribution of past experiment effects.
2. **Novelty decay.** Two-week effects include novelty; true long-run effect is smaller.
3. **Non-additivity.** Launches overlap (two teams both improving cold-start for new users capture the same headroom).
4. **Gaming and substitution.** Time on the feed up, time elsewhere in the app down; or engagement up but satisfaction down, which catches up in retention later.
5. **Baseline drift.** Market and seasonality; but the gap between sum of readouts and actual is still informative.

**Measurement design:**

- **Universal holdback**: 1-2% of users stay on the experience as of the start of the half (all launches reverted for them, or a frozen model stack). Compare monthly. This gives the cumulative causal effect of the org's launches. Costs: engineering to keep old paths alive (frozen models must still be retrained on fresh data or they decay, which conflates staleness with launch value; the cleanest design retrains the old architecture on new data), and opportunity cost of the held-back users.
- **Per-launch long-term holdbacks** for big launches: keep 5% at control for 2-3 months; read out retention.
- **Surrogate index**: train a model $\hat Y = f(S)$ predicting 6-month retention from the first two weeks of user behaviour metrics $S$. Assumption: treatment affects $Y$ only through $S$ (surrogacy) and the relationship is stable across treatments (comparability). Validate on past long-term holdbacks. Use $\hat Y$'s treatment effect as the decision metric.
- **Shrinkage reporting**: report each launch's effect with empirical-Bayes shrinkage; plan roadmaps on shrunk numbers.

</details>

**Follow-ups:**

- How big must the holdback be to detect a 1% cumulative effect on retention? Do the power calculation; with 500M users, 1% is 5M users, ample.
- Ethical or business concerns with holdbacks? Users get a worse product; keep it small and rotate.

**Red flags:**

- Treats the sum of readouts as the expected total

#### Q21.17 — Sensitivity and proxy metrics
`Level: Staff` · `Type: Strategy` · `Time: ~12 min`

**Ask:** Your decision metric is 7-day retention, but only 8% of experiments reach significance. Engineers are frustrated. How would you increase sensitivity without losing directionality?

**Listen for:**

- Variance reduction (CUPED, stratification, trimming)
- Proxy selection validated against the north star
- Triggered analysis, better randomisation unit, longer tests
- Interleaving for rankers

<details markdown="1">
<summary>Model answer</summary>

Options in increasing intrusiveness:

1. **Variance reduction on the same metric.** CUPED using pre-period retention and activity typically reduces variance 30-50% for retention-like metrics. Stratify by tenure. Use triggered analysis: only users whose experience actually changed (e.g., users who had a request where control and treatment slates differed, computed counterfactually for both arms).
2. **Continuous version of the metric.** Days active in 7 days (0-7) instead of binary retention carries more information and is still directional.
3. **Proxy or surrogate.** Find metrics observable in the test window that predict 7-day retention. Validate: on 100+ historical experiments, regress the retention effect on the proxy effect; require high sign agreement and a stable slope. Combine several proxies into a surrogate index.
4. **Interleaving** for ranker comparisons: far more sensitive, use as a pre-filter.
5. **More power**: larger allocations, longer tests, or run many experiments in parallel using layering.

Directionality guardrail: never adopt a proxy that has not been validated on historical experiments, and re-validate periodically, because once a proxy becomes the target its correlation with the outcome degrades.

</details>

**Follow-ups:**

- How do you estimate triggered effects without bias? Compute the counterfactual trigger in both arms (shadow-score control requests with the treatment model).

**Red flags:**

- Suggests lowering the significance threshold as the main fix

#### Q21.18 — Evaluating diversity and exploration
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Product wants "more diverse recommendations". How do you define, measure and evaluate a diversity change so that you can tell if it helped users rather than just the metric?

**Listen for:**

- Defines diversity on an independent representation
- Distinguishes intra-list, temporal, and aggregate diversity
- Knows short-term A/B will often show a small loss
- Uses long-term holdbacks and satisfaction surveys
- Considers creator-side outcomes

<details markdown="1">
<summary>Model answer</summary>

Define three kinds:

- **Intra-list diversity**: within a slate, on a fixed taxonomy (topic, creator, format) or a frozen embedding not trained by the ranker being evaluated.
- **Temporal diversity**: across sessions over a week, e.g., entropy of topic distribution in a user's impressions.
- **Aggregate diversity**: catalogue coverage and impression Gini across items and creators.

Evaluation:

- Offline: measure the diversity-relevance frontier; for each method (MMR, DPP, calibrated recommendations), plot ILD vs NDCG. Choose operating points, not single numbers.
- Online short-term: expect a small engagement dip or neutral; diversity's benefits (reduced fatigue, discovery of new interests) accumulate over weeks.
- Online long-term: 4-8 week test or holdback on retention and on "interest breadth" (number of topics with positive engagement). Satisfaction surveys ("this feed feels repetitive").
- Creator side: share of creators getting first impressions, new-creator retention.

The trap: diversity that the user doesn't want (random insertions) increases the metric and hurts satisfaction. The test of genuine value is whether users *engage* with the diversified items at reasonable rates and whether their engaged-interest breadth increases.

</details>

**Follow-ups:**

- How does exploration relate? Exploration buys information; measure its value by the later engagement on items or interests discovered.

**Red flags:**

- Measures diversity with the ranker's own embeddings

#### Q21.19 — Replacing human raters with an LLM judge
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Your search relevance team spends heavily on human raters for graded relevance labels. Leadership wants to replace them with an LLM judge to cut cost by 90% and increase label volume 20x. Design how you would validate, deploy and govern an LLM judge for offline evaluation, and say where you would keep humans.

**Listen for:**

- Validate the judge against a gold human set: agreement (Cohen's kappa or Krippendorff's alpha), and crucially system-level ranking agreement between models
- Known judge biases: position, verbosity, self-preference, leniency, sensitivity to prompt wording
- Circularity risk when the judge and the ranker share a model family or training data
- Versioning and pinning the judge; recalibrating when it changes
- Humans retained for gold sets, disagreement audits, new domains and policy-sensitive content

<details markdown="1">
<summary>Model answer</summary>

The question is not "is the LLM as good as a rater on each label" but "does evaluating with the LLM lead to the same launch decisions". Design around that.

**Validation in three layers.**

1. *Label agreement.* Build a stratified gold set, say 3,000 query-document pairs, each labelled by three trained raters. Measure inter-human agreement first: on a 4-point relevance scale, weighted kappa between humans is often only 0.5 to 0.7. The judge cannot be held to a higher bar than humans agree with each other; the target is "judge-human agreement within the human-human band".
2. *Per-slice agreement.* Break down by language, query class (navigational, long-tail, local, medical), and document type. Judges are typically strong on head English queries and weak on local intent, freshness, and anything requiring knowledge they lack (product availability, prices, recent events).
3. *System-level agreement.* The decisive test: take 20 to 40 past ranker comparisons with known human-judged outcomes and check whether NDCG under judge labels orders the systems the same way. Report Kendall's tau over systems and the sign agreement on pairwise launch decisions. A judge with mediocre item-level kappa can still rank systems correctly, and the reverse also happens.

**Known biases and mitigations.**

- *Position and order bias* in pairwise prompts: evaluate both orders and average or discard inconsistent pairs.
- *Verbosity and surface-quality bias*: long, fluent documents are over-rated. Include length-matched calibration examples.
- *Self-preference and circularity*: if the ranker is distilled from the same LLM family, the judge will prefer it. This is the most dangerous failure because it is invisible in aggregate agreement. Use a different model family as judge than any used in training, and keep human labels as the referee for any model trained on LLM labels.
- *Leniency drift*: judges tend to compress the scale toward the middle-high grades. Calibrate the mapping from judge output to grades on the gold set, for example by isotonic regression on judge log-probabilities over grades rather than taking the argmax.
- *Prompt sensitivity*: small prompt edits move labels. Treat the prompt plus model plus decoding settings as one versioned artefact.

**Deployment and governance.**

- Pin the judge version. A provider upgrade silently changes every metric. When the judge must change, re-label a fixed benchmark with both versions and publish a conversion between them, exactly like a metric definition change.
- Keep a rolling human audit: about 2% to 5% of judge labels re-rated by humans each week, stratified to over-sample disagreements and high-impact queries. Track judge-human agreement as a monitored metric with an alert.
- Use the extra volume where it is most valuable: tail queries and new markets, where human coverage was always thin. Volume is the real win, more than cost.

**Where humans stay.** Gold-set creation and guideline ownership; policy-sensitive and safety categories; new domains before the judge is validated there; and adjudicating any launch where judge-based and human-based results disagree in sign. Humans move from labelling at scale to defining and auditing the standard.

**Cost check.** If a human label costs on the order of tens of cents and an LLM judgement with a mid-size model costs a fraction of a cent, 90% savings is realistic even with 5% human audit. The hidden cost is the engineering to run validation continuously; budget a small team for it.

</details>

**Follow-ups:**

- Should you fine-tune the judge on your human labels? Often yes, a smaller fine-tuned judge can beat a large prompted one on in-domain agreement, but it then shares your raters' biases and must be revalidated.
- How do you use judge confidence? Route low-confidence or high-disagreement items to humans.
- What if judge-based NDCG and the A/B test disagree? Same diagnosis as any offline-online gap; the judge is one more proxy that needs its correlation tracked.

**Red flags:**

- Validates only item-level accuracy and never checks system-level decisions
- Uses the same LLM family as judge and as training teacher without addressing circularity
- Lets the judge model float to whatever the provider serves today

#### Q21.20 — When CTR drops because the product got better
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** You launch an AI-generated answer panel at the top of search results. In the A/B test, result CTR drops 9%, queries per user drop 3%, and sessions per user are flat to slightly up. The product lead calls it a failure; the team that built it calls it a success. How do you decide who is right, and what metrics should the organisation have had in place before the launch?

**Listen for:**

- Recognises good abandonment: the user's need was satisfied on the page, so no click and no reformulation
- Separates "no click because satisfied" from "no click because gave up" with behavioural signals
- Uses return-visit and long-term holdback metrics rather than per-query engagement
- Checks downstream consequences: publisher or advertiser traffic, ads revenue, and answer accuracy
- Proposes a success metric defined at the task or session level, not the click level

<details markdown="1">
<summary>Model answer</summary>

Click-through rate assumes that a click is how value is delivered. An answer panel breaks that assumption: the best outcome is often zero clicks. So the existing metric is not merely noisy here, it is measuring the wrong thing, and both camps are arguing from a metric that cannot settle the question.

**Distinguish good from bad abandonment.** For queries with no click in treatment, look at what happens next:

- *Reformulation within a short window* (say 60 seconds) on the same intent: the need was not met. Bad abandonment.
- *Switching to another surface or vertical for the same intent*: not met.
- *Dwell on the results page in a range consistent with reading the panel, then a new unrelated query or session end*: likely satisfied. Good abandonment.
- *Explicit signals*: thumbs up or down, copy events, expanding the panel, clicking a citation.

Build a session-level "task success" label from these heuristics, validate it against a small set of human-annotated sessions or a post-session survey, and compare its rate between arms. Queries per user dropping 3% is consistent with either fewer reformulations (good) or users giving up (bad); the reformulation rate disambiguates.

**Look at retention, the arbiter.** Flat-to-up sessions per user is the most important signal in the prompt. If users were frustrated, return visits would decline over weeks. Keep a long-running holdback (1% to 5% without the panel for at least two to three months) and track visit frequency and query volume per user. Early novelty effects can inflate engagement with a new UI, so watch the trend, not the first week.

**Check what the panel costs elsewhere.**

- *Answer quality.* Sample panels for factual accuracy and attribution using raters or a validated judge. A panel that satisfies users with wrong answers can look like good abandonment while eroding trust; this shows up late.
- *Ads and partners.* Fewer clicks on organic and paid results directly reduces ads revenue and traffic to publishers. That is a real cost even if users are happier, and it needs an explicit exchange rate agreed by leadership, not a debate per launch.
- *Query mix.* Are users asking more complex questions over time? That is a positive long-term sign a click metric will never show.

**Who is right.** Probably neither fully. If reformulation is down, session success is up, and retention is flat or up, the product works for users, and the 9% CTR drop is a metric artefact. Whether to ship depends on the revenue and ecosystem cost, which is a business trade-off.

**What should have existed beforehand.** A metric hierarchy in which the north star is session or task success plus long-term visits, with CTR demoted to a diagnostic. Pre-registered success criteria for the launch, agreed before results were seen, so the debate is about evidence, not framing. And a standing long-term holdback for generative features, because their effects on habits take months.

</details>

**Follow-ups:**

- How would you validate the task-success heuristic? Compare to explicit survey responses on a sample; check that it moves in the expected direction on known-good and known-bad historical launches.
- How do you price the publisher-traffic effect? It is an ecosystem health guardrail; set a floor, not an exchange rate, if the relationship is strategic.
- What if retention is up but revenue is down 2%? That is a leadership trade-off; present it with confidence intervals and the long-term trend, not a recommendation dressed as a fact.

**Red flags:**

- Accepts CTR as the success metric for a feature designed to reduce clicks
- Declares success on "users like it" without checking reformulation or answer accuracy
- Ignores the revenue and ecosystem effect

### Principal

#### Q21.21 — Owning offline-online correlation as an org asset
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** You join as Principal for a 150-engineer search and recommendations org. Offline metrics and A/B outcomes agree in sign about half the time. Teams waste quarters. What is your two-year plan?

**Listen for:**

- Treats agreement rate as a measured KPI with a target
- Builds infrastructure: experiment registry, back-testing, counterfactual platform, exploration traffic
- Fixes data foundations: propensity logging, point-in-time features
- Organisational levers: launch criteria, metrics council, incentives
- Prioritises; doesn't propose to boil the ocean

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis (first 2 months).** Build an experiment registry joining every A/B of the last two years with its offline metrics. Compute sign agreement and correlation per surface, stage and metric. In my experience the picture is heterogeneous: e.g., ads NE predicts revenue well (70-80% agreement), retrieval recall barely predicts anything, feed NDCG on clicks is anticorrelated with retention for some content types. This tells you where to invest.

**Year 1: fix foundations.**

1. **Logging contract**: every served request logs candidate set, scores per stage, model versions, position, randomisation propensities. Without this nothing downstream works.
2. **Exploration traffic**: a 1% organisation-wide randomised bucket with controlled perturbation; budgeted, monitored for user harm.
3. **Point-in-time feature store** and a leakage linter in the training pipeline.
4. **Counterfactual evaluator** (SNIPS/DR on exploration logs), validated against historical A/Bs, reported alongside offline metrics.
5. **Interleaving** infrastructure for rankers, as a fast stage between offline and A/B.

**Year 1: process.**

- Launch policy: offline gains must be reported with the historical offline-online correlation for that metric; new metrics must be back-tested before use.
- A metrics council owns north star, decision metrics and guardrails; publishes exchange rates (e.g., latency ms vs engagement, cost vs revenue).
- Universal long-term holdback to measure cumulative impact.

**Year 2: raise the ceiling.**

- Surrogate index for long-term retention used as decision metric.
- Simulation for feedback-loop studies of major policy changes.
- Debiased training (IPS, position towers) aligned to debiased evaluation.

**Success metric for the plan itself**: offline-to-online sign agreement from 50% to 70%+, median time from idea to launch decision down 30%, and launches' summed readouts within 1.5x of holdback-measured impact.

**Trade-offs I'd name**: exploration costs engagement (budget it, often 0.1-0.3% on the bucket); holdbacks cost political capital; infra investment pauses some modelling work. I would sell it as: we are currently spending half our experimentation budget on noise.

</details>

**Follow-ups:**

- A VP asks to cut the holdback because it costs revenue. Response? Quantify cost vs the value of knowing; shrink it, don't kill it.
- Which team owns the counterfactual platform? Central, with embedded liaisons; otherwise every team builds a broken one.

**Red flags:**

- Purely technical answer with no process or adoption plan
- "Just run more A/B tests"

#### Q21.22 — Cross-surface trade-offs and exchange rates
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** The ads team ships a launch that adds +1.2% revenue and -0.3% organic engagement. The feed team is furious. How do you design the decision framework so this is resolved by policy rather than escalation every time?

**Listen for:**

- Exchange rates between metrics, derived from long-term value
- Long-term effects of ad load on retention
- Pre-agreed guardrails with thresholds
- Shared holdbacks to measure cross-surface effects

<details markdown="1">
<summary>Model answer</summary>

Engagement and revenue are not independent: lower engagement reduces future ad inventory and retention. The decision framework:

1. **Common currency.** Estimate long-term value of engagement in revenue terms: e.g., from historical ad-load experiments run for months, how much 6-month revenue is lost per 1% of engagement lost. Typical findings: short-term revenue gains from ad load are partially (sometimes fully) offset by long-term engagement losses, which manifest slowly (users learn to ignore ads, reduce sessions).
2. **Exchange rate.** Publish: "1% organic engagement is worth X% revenue" with uncertainty. Revise yearly from new long-term studies.
3. **Decision rule.** Launch if $\Delta \text{rev} - X \cdot \Delta \text{eng} > 0$ with confidence, and no guardrail breached. Guardrails include hard limits on certain user-experience metrics regardless of exchange rate.
4. **Measurement.** Ad-load launches need long-term holdbacks by policy since their costs are delayed.
5. **Governance.** A cross-org forum with a named decider; exchange rates set annually, not per launch.

For this case: if X is, say, 3 (1% engagement worth 3% revenue long term), then $1.2 - 3 \times 0.3 = 0.3 > 0$ marginal; with uncertainty, likely "ship with long-term holdback and re-evaluate at 8 weeks".

</details>

**Follow-ups:**

- How do you estimate X credibly? Long-running ad-load experiments; difference-in-differences across markets; surrogate models.

**Red flags:**

- Treats it as a negotiation between teams rather than a measurable trade-off

#### Q21.23 — Post-mortem of a metric that lied
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Tell me about, or construct, a case where an organisation optimised a metric for a year and later found it had damaged the product. How would you have detected it earlier, and what structural changes would you make?

**Listen for:**

- Concrete mechanism of divergence (Goodhart)
- Leading indicators that were available
- Structural, not individual, fixes
- Honest about trade-offs and residual risk

<details markdown="1">
<summary>Model answer</summary>

A representative composite: a news feed optimised for "meaningful interactions" (comments, reshares). Each launch was positive in two-week tests. Over a year, comment volume rose, but the content mix shifted toward divisive posts because they generate comments; survey-measured satisfaction fell; publishers whose content was informative but not discussable lost reach; eventually DAU growth slowed in the most engaged cohorts.

Earlier detection:

- **Directionality checks**: correlation between decision metric movement and survey satisfaction across launches had turned negative within two quarters; nobody was tracking it.
- **Content mix diagnostics**: share of impressions on content classified as divisive or low-quality, by launch.
- **Long-term holdback**: would have shown flat or negative cumulative satisfaction despite positive summed readouts.
- **Creator-side signals**: publisher reach concentration.

Structural changes:

1. Decision metric includes a satisfaction component calibrated to surveys and re-validated quarterly.
2. Every decision metric has a named counter-metric and a directional-agreement monitor.
3. Long-term holdbacks are mandatory and reviewed in planning.
4. Metric changes are themselves launches, reviewed by a council with external-facing teams (integrity, policy).
5. Incentives: teams judged on holdback-measured impact, not summed readouts.

Residual risk: surveys are themselves gameable and noisy; satisfaction models drift. Accept that metric systems decay and schedule their maintenance like any other system.

</details>

**Follow-ups:**

- How do you get leadership to accept a decision metric that is less sensitive? Show the historical cost of false wins.

**Red flags:**

- Blames individual teams; proposes no structural change

#### Q21.24 — Why the sum of launched wins never shows up in the topline
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your ranking organisation ran 400 experiments last year and shipped 48 "significant wins" whose measured effects sum to +7% on the north-star metric. The year-over-year topline moved +2%, and seasonality explains little. The CFO asks what happened. Explain the gap quantitatively, and describe the changes to the launch process you would make at the organisation level.

**Listen for:**

- Winner's curse: selecting on significance inflates measured effects, especially for underpowered tests
- False discoveries: back-of-envelope count from base rate of true effects, alpha and power
- Non-additivity: interactions and overlapping wins, decay of novelty effects, ecosystem adaptation
- Fixes: empirical-Bayes shrinkage of reported effects, a cumulative holdback that measures the year's launches together, replication of borderline wins, power requirements
- Frames the change as an incentive and reporting problem, not just statistics

<details markdown="1">
<summary>Model answer</summary>

There are four separate leaks between "sum of wins" and "topline". I would quantify each.

**1. False discoveries.** Suppose 20% of experiments have a real positive effect and the rest are near zero. With two-sided $\alpha = 0.05$, about 2.5% of the 320 null experiments show a significant positive result by chance: 8 false wins. If typical power for the real effects is 50%, the 80 real ones yield about 40 true wins. So roughly 8 of 48 wins, about 17%, are noise. Those contribute their measured effect to the sum and nothing to the topline.

**2. Winner's curse on the true ones.** Among real effects, the ones that crossed the significance bar are disproportionately those whose noise happened to be positive. Model the true effects as drawn from a prior $\delta \sim \mathcal{N}(\mu, \tau^2)$ and the measurement as $\hat\delta \sim \mathcal{N}(\delta, s^2)$. The posterior mean is

$$
\mathbb{E}[\delta \mid \hat\delta] = \mu + \frac{\tau^2}{\tau^2 + s^2}\,(\hat\delta - \mu)
$$

When the standard error $s$ is comparable to the spread of true effects $\tau$, which is typical for ranking experiments chasing 0.1% to 0.3% effects, the shrinkage factor is about 0.5. Selected wins are overstated by roughly 2x. That alone takes +7% toward +3.5%.

**3. Non-additivity.** Many wins target the same headroom: three teams each improving the same users' relevance cannot each claim the full effect. Novelty effects measured in two-week tests decay. Marketplaces adapt: advertisers re-optimise bids, creators change behaviour. Interactions are usually sub-additive.

**4. Measurement scope.** Some wins were measured on a surface or segment metric and converted to topline by an optimistic dilution factor.

Together these comfortably explain +7% measured versus +2% realised. Nothing was fraudulent; the process reports a biased statistic.

**Organisational changes.**

- *Report shrunken effects.* Fit the prior from the organisation's own experiment history (empirical Bayes) and publish posterior means alongside raw estimates. Use shrunken values in roadmaps, team goals and promotion packets. This one change removes most of the inflation in reporting.
- *Measure the year directly.* Maintain a cumulative "launch holdback": a small, stable user slice (1% to 2%) that receives none of the year's launches, refreshed annually. The difference between holdback and main population is the honest aggregate, including interactions and decay. It is the number to give the CFO.
- *Raise power, not just thresholds.* Require a pre-registered MDE and minimum runtime. Underpowered tests produce the worst winner's curse. Prefer fewer, better-powered experiments; use variance reduction (CUPED-style covariate adjustment) and interleaving for early filtering.
- *Replicate borderline wins.* Any win with a p-value between 0.01 and 0.05 reruns on a fresh population before launch credit is granted. Cheap, and it removes most false discoveries.
- *Fix the incentives.* If teams are rewarded on summed measured wins, they will run many small tests and ship whatever crosses the line. Reward on shrunken or holdback-validated impact, and make the methodology owned by a central experimentation group, not by each team.

The message to the CFO: the reported number was systematically optimistic by design of the process; here is the corrected estimate, here is the holdback that will measure next year's impact directly, and here is how planning will use shrunken numbers from now on.

</details>

**Follow-ups:**

- How do you estimate $\tau$? From the distribution of measured effects across many experiments: observed variance minus average sampling variance, or a full hierarchical model.
- Does a stricter $\alpha$ fix it? It reduces false wins but increases winner's curse among survivors unless power also increases.
- What does the launch holdback cost? Forgone gains on 1% to 2% of users; usually a small price for truth, but needs product sign-off and exceptions for legal or safety launches.

**Red flags:**

- Blames seasonality or "the market" without quantifying selection effects
- Proposes only Bonferroni correction
- Does not address incentives and how impact numbers are used in planning

#### Q21.25 — Betting on LLM-based user simulators
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** A team proposes a three-year investment to build LLM-driven user simulators: agents conditioned on real user histories that browse your recommendation and search surfaces, so that ranking changes can be evaluated in simulation before touching live traffic. Experiment traffic is your scarcest resource. Would you fund it? What would you require it to prove, in what order, and how would you prevent it from becoming a self-referential benchmark?

**Listen for:**

- Clear statement of what simulation is good for (multi-turn, conversational, long-horizon, safety, cold-start) and where it is weak (fine-grained preference, calibrated magnitudes)
- Staged validation gated on correlation with past A/B outcomes, not on realism demos
- Fidelity tests: behavioural statistics, sensitivity to known-good and known-bad changes
- Risk of overfitting the ranker to the simulator, and of circularity when models share a backbone
- Portfolio framing: funding size, milestones, kill criteria, and where the value lands even if the full vision fails

<details markdown="1">
<summary>Model answer</summary>

I would fund it, scoped as a staged bet with explicit kill criteria, because the payoff is asymmetric: online traffic is the binding constraint on how many ideas the organisation can test, and offline metrics are weakest exactly where the product is heading, toward conversational, multi-turn and agentic experiences in which single-query labels say little.

**Where simulation is plausibly strong.**

- Multi-turn and conversational flows, where offline replay is impossible because the next turn depends on the system's response.
- Long-horizon dynamics: filter bubbles, fatigue, diversity over a session, which logged data cannot counterfactually replay.
- Safety and policy red-teaming at volume.
- Cold-start and new-surface designs with no logs at all.

**Where it is weak.** Fine-grained preference between two good rankers, calibrated effect sizes, and anything depending on real-world constraints the LLM does not know (price sensitivity, local availability, social context). Expect the simulator to be a filter and a design tool, not a launch oracle.

**Staged validation, each stage gating the next.**

1. *Year 1, fidelity.* Simulated users, conditioned on real histories, must reproduce marginal behaviour statistics: click-position curves, dwell distributions, reformulation rates, session lengths, per segment. And they must be sensitive in the right direction to obviously good and bad perturbations (random shuffle, removing personalisation, injecting irrelevant items). This is cheap to test and kills the project early if it fails.
2. *Year 1 to 2, decision agreement.* Replay 50 to 100 historical A/B tests in simulation. The metric that matters is sign agreement and rank correlation with the real outcomes, especially on launches where existing offline metrics were wrong. If the simulator does not beat current offline metrics on those cases, it adds nothing. A target such as "correct sign on 75% of past tests where offline NDCG was wrong" is a concrete milestone.
3. *Year 2 to 3, operational use.* Use it to triage ideas before they consume traffic, and measure the hit rate of simulator-approved ideas in real A/B tests versus the historical base rate. Value is measured in experiments saved and win-rate improvement.

**Preventing self-reference.**

- *Never optimise directly against it.* Once rankers are tuned on simulator reward, they will exploit its quirks, a Goodhart problem with a very capable adversary. Keep the simulator for evaluation and triage; if it is ever used for training, keep a separate, frozen simulator and real traffic as referees.
- *Model-family separation.* If the ranker and the simulator share an LLM backbone, the simulator may prefer outputs that resemble its own. Use different families or at least different fine-tunes, and track agreement on cases where they differ.
- *Continuous recalibration.* Every real A/B result becomes a new validation point; track rolling agreement as a published metric, with an alert when it degrades after a simulator or product change.
- *Privacy.* Conditioning on real histories needs the same governance as training data: retention limits, deletion propagation, and no memorised personal data in generated transcripts.

**Funding shape.** A small team for year one with fidelity milestones; expand only on passing decision agreement. Even if the full vision fails, the by-products have value: a historical A/B replay benchmark, better behavioural statistics tooling, and an evaluation harness for conversational features. That residual value is why I would take the bet rather than wait for the field to settle.

</details>

**Follow-ups:**

- How do you handle simulator drift when the underlying LLM is upgraded? Version it like any metric, re-run the historical benchmark, publish a conversion.
- How does this relate to classical RL simulators for recommendation? Same validation problem, but LLM agents add semantic understanding of content; they do not remove the need for behavioural calibration.
- What is a sufficient result to replace an A/B test? For launch decisions, I would not; for killing ideas early, a validated simulator is enough.

**Red flags:**

- Funds it on the strength of realistic-looking transcripts
- Proposes training rankers directly against simulator reward without guardrails
- No milestones or kill criteria on a multi-year bet

## Case study / design exercise

**Prompt.** You are launching a generative-retrieval candidate source (semantic ID decoding) alongside an existing two-tower retriever for a marketplace recommendations surface with 80M DAU, 50M items, 5-stage pipeline. Design the full evaluation plan from offline to long-term: what you measure, how you avoid fooling yourself, and what the launch criteria are.

**Constraints and numbers.**

- Current retrieval: two-tower plus 6 other sources, union 1,500 candidates; heavy ranker picks top 50.
- Generative retriever produces 200 candidates via beam search at an extra 15 ms p50, 25 ms p99.
- Experiment capacity: 20% of traffic free for this quarter.
- Decision metric: purchases per user; guardrails: GMV, latency p99, seller exposure Gini, returns rate.

**Expected phases (30-45 minutes).**

1. Offline retrieval metrics: incremental recall, not standalone recall (5 min).
2. Handling selection bias: new source retrieves unseen items (10 min).
3. Online plan: A/B design, triggering, power, guardrails (10 min).
4. Long-term and ecosystem effects; launch criteria (10 min).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Offline metrics | Incremental recall at handoff; heavy-ranker survival rate | Counterfactual estimate using exploration bucket; validates evaluator against past launches |
| Bias awareness | Notes unseen items lack labels | Designs exploration slots to measure value of novel candidates; uses heavy-ranker soft labels with caveats |
| Online design | Power, CUPED, triggered analysis, guardrails | Seller-side interference analysis; ramp plan with latency budget trade-off and exchange rate |
| Long term | Mentions holdback | Plans for semantic-ID staleness and catalogue churn effects; ecosystem and cold-start item reach metrics |
| Decision | Clear criteria | Criteria include cost, operability and reversibility; pre-registered |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Offline.** The relevant question is not "how good is the generative retriever" but "what does it add". Metrics:

- *Incremental recall*: fraction of heavy-ranker top-50 (computed on the union with the new source) that only the new source supplied. Run the heavy ranker offline over union candidates for a sample of logged requests.
- *Survival rate*: of the 200 new candidates, how many make the final top-50.
- Standalone Recall@200 on held-out purchases, with exact full-catalogue evaluation, not sampled.
- Cold-start reach: fraction of items under 7 days old in its candidates.

**Selection bias.** Items the new source surfaces but production never showed have no labels. The heavy ranker's scores are a biased label (trained on the same logged distribution) but better than nothing. Run a 1% exploration bucket where 2 of 50 slots are filled from new-source-only candidates at controlled positions with logged propensities. This gives an unbiased estimate of engagement on novel candidates and calibrates how optimistic the heavy ranker is on them.

**Online.** User-level A/B at 10% vs 10%. Triggered analysis on requests where the new source contributed at least one candidate to the final slate (compute counterfactually in control by shadow-running the source). CUPED on pre-period purchases. MDE: purchases are sparse; expect to need 3-4 weeks. Latency: watch p99; if timeouts trigger fallback, measure fallback rate as a guardrail. Seller-side: purchases shift between sellers; check seller-level exposure Gini and new-seller first-sale rate. Marketplace interference is mild for recommendations (no shared budgets) but inventory depletion for limited-stock items can bias; monitor out-of-stock rates.

**Long term.** Semantic IDs depend on a codebook trained on the item embedding at a point in time; as the catalogue churns, new items are assigned IDs that the decoder has not learned. Measure weekly decay of incremental recall; plan a retrain cadence. Keep a 2% holdback for 8 weeks.

**Launch criteria (pre-registered).** Purchases per user non-negative with lower CI bound above -0.1% and point estimate positive; triggered purchases positive and significant; GMV and returns within guardrails; latency p99 increase under 10 ms after optimisation; seller Gini not worse by more than 1%; serving cost within the agreed exchange rate; documented rollback (disable source by flag).

</details>

## Rapid-fire round

1. What does NE of 0.98 mean?
2. Why does AUC not care about calibration?
3. Name two reasons GAUC can differ in sign from AUC.
4. What is the overlap (support) assumption in IPS?
5. Why does SNIPS have lower variance than IPS?
6. What is team-draft interleaving good and bad at?
7. Why plot treatment effect by days-since-exposure?
8. What is a guardrail metric?
9. Give one way ECE can be misleading at 1% base rate.
10. What is the winner's curse in experimentation?
11. What does "directionality" of a metric mean?
12. Why compute Recall@K at the actual handoff size?
13. What is the surrogacy assumption?

<details markdown="1">
<summary>Answers</summary>

1. The model's log loss is 2% lower than predicting the base rate for every example; a weak but non-trivial predictor.
2. It depends only on the ordering of scores; any monotone transform preserves it.
3. A model can improve between-user separation (raising AUC) while degrading within-user ordering (lowering GAUC); and GAUC drops single-class users and reweights by activity.
4. The logging policy must assign non-zero probability to every action the target policy might take.
5. Normalising by the sum of weights cancels much of the weight variance; it is slightly biased but consistent.
6. Very sensitive to ranking preference with small traffic; cannot measure slate-level, long-term, or business metrics.
7. To separate novelty and primacy effects from the stable treatment effect.
8. A metric that must not regress beyond a threshold, regardless of the primary metric's gain.
9. With equal-width bins nearly all predictions fall in the lowest bin, hiding miscalibration in the tail; use equal-mass bins.
10. Selecting launches by significance inflates their estimated effects; shrink toward a prior.
11. Whether its movements agree in sign with the long-term north star across experiments.
12. Because items beyond K never reach the next stage, and ordering within K is not the retriever's job.
13. The treatment affects the long-term outcome only through the measured short-term surrogates.

</details>

## Preparation notes for candidates

- Derive NDCG, IPS and DR by hand until they are automatic; interviewers will push on assumptions, not formulas.
- Build a small simulator: a logging policy with position bias, a new policy, and compare naive offline metrics, IPS and the "true" value. Watching naive metrics prefer the imitating policy is worth more than any reading.
- Prepare one real story of a neutral or misleading A/B test you debugged, with the tree you followed and what you found. Staff interviewers listen for whether you checked exposure and skew before blaming the metric.
- Practice designing a metric system for an unfamiliar surface in 15 minutes: north star, decision metric, guardrails, diagnostics, and how you would validate directionality.
- Common traps: equating AUC gains with business gains; using sampled metrics; random splits; forgetting downsampling correction; summing launch readouts.
- Cross-reference [Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md) for power and CUPED, [Learning to rank](./10_learning_to_rank.md) for unbiased LTR, and [Production ML systems](./22_production_ml_systems.md) for skew and leakage.

## Further reading

- Järvelin and Kekäläinen, 2002, *Cumulated Gain-Based Evaluation of IR Techniques*: the origin of DCG/NDCG.
- He et al., 2014, *Practical Lessons from Predicting Clicks on Ads at Facebook*: NE, calibration and the production view of CTR metrics.
- Zhou et al., 2018, *Deep Interest Network for Click-Through Rate Prediction*: popularised GAUC for recommendation evaluation.
- Li et al., 2011, *Unbiased Offline Evaluation of Contextual-Bandit-Based News Article Recommendation Algorithms*: replay evaluation.
- Dudík, Langford and Li, 2011, *Doubly Robust Policy Evaluation and Learning*: the DR estimator.
- Swaminathan et al., 2017, *Off-Policy Evaluation for Slate Recommendation*: the pseudo-inverse estimator for slates.
- Joachims, Swaminathan and Schnabel, 2017, *Unbiased Learning-to-Rank with Biased Feedback*: propensity-weighted LTR and evaluation.
- Agarwal et al., 2019, *Estimating Position Bias without Intrusive Interventions*: intervention harvesting.
- Krichene and Rendle, 2020, *On Sampled Metrics for Item Recommendation*: why sampled metrics mislead.
- Chapelle et al., 2012, *Large-Scale Validation and Analysis of Interleaved Search Evaluation*: interleaving sensitivity.
- Deng et al., 2013, *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data*: CUPED.
- Kohavi, Tang and Xu, 2020, *Trustworthy Online Controlled Experiments*: the practitioner's book on A/B testing, guardrails and pitfalls.
- Athey, Chetty, Imbens and Kang, 2019, *The Surrogate Index*: combining short-term outcomes to estimate long-term effects.
- Hohnhold, O'Brien and Tang, 2015, *Focusing on the Long-term: It's Good for Users and Business*: long-term effects of ad load measured with holdbacks.
