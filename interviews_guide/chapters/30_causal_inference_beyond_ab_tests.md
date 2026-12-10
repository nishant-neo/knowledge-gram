---
title: "30 - Causal Inference Beyond A/B Tests"
tags: [interviews, causal-inference, uplift, propensity, double-ml, instrumental-variables, quasi-experiments, recommendation, ads]
---

# 30. Causal inference beyond A/B tests

[Contents](../README.md) | [Previous: LLM agents, tool use and reasoning](./29_llm_agents_tool_use_and_reasoning.md) | [Next: Uncertainty, robustness and continual learning](./31_uncertainty_robustness_and_continual_learning.md)

> *Every log is an experiment someone ran without writing down the protocol.*

## Why this matters at Staff and Principal level

A/B tests answer one question well: what happens to the average user if we ship this change now, measured over two weeks. Almost every expensive decision a search, recommendation or ads organisation makes falls outside that envelope. Which users should get the coupon? How much of the engagement on the home feed would have happened anyway? Did the price change in one country cause the churn, or was it the competitor launch the same week? Will a ranking change that lifts clicks this fortnight cost retention next year? Should we train our ranker on logs produced by our previous ranker? None of these is answered by "run an experiment", either because you cannot randomise (pricing, legal, marketplace-level changes), because the effect you care about is heterogeneous or long-term, or because the data you train on is itself the output of a policy.

Chapter 01 ([Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md)) covers the experimental toolkit: A/B test design, variance reduction with CUPED, interleaving and off-policy evaluation with IPS and doubly robust estimators. This chapter picks up where randomisation ends. It is the toolkit for observational data, partially randomised data and heterogeneous effects: potential outcomes and graphs, adjustment and weighting, double machine learning, meta-learners and uplift, instrumental variables, difference-in-differences, synthetic control, regression discontinuity, surrogate indices and sensitivity analysis, all applied to the systems the hiring team builds.

At Staff level the bar is mechanism plus identification discipline. A candidate should state the estimand before the estimator, name the assumption that buys identification, derive why AIPW is doubly robust and why DML's orthogonal score tolerates slow nuisance estimates, and pick the right quasi-experimental design for a messy product question with numbers. At Principal level the bar is judgement about which causal questions the organisation should be able to answer, what infrastructure and randomisation budget that requires, and how to communicate a causal claim honestly to executives who want a single number.

Where senior candidates plateau: they treat causal inference as a bag of estimators ("use propensity matching") rather than a discipline of assumptions. They adjust for every available feature, including colliders and mediators, and are surprised when the estimate gets worse. They report uplift models evaluated with AUC. They cannot say what a parallel-trends violation looks like in the data, or why an instrumental-variable estimate applies only to compliers. And they rarely ask the most valuable question in the room: can we just randomise something?

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Identification | Knows "confounding" and "randomise if possible" | States estimand, assumptions and a DAG before choosing a method; spots colliders and mediators | Designs randomisation budgets and data collection so key questions become identifiable |
| Estimation | Propensity matching, regression adjustment | AIPW, DML with cross-fitting, meta-learners, IV, DiD, RD, synthetic control with correct inference | Chooses methods portfolio for the org; knows when an estimator family is over-sold |
| Heterogeneity and uplift | Trains a response model and calls it uplift | Meta-learners, causal forests, Qini evaluation, policy value under budget | Ties targeting policies to unit economics, fairness and long-term effects |
| Recsys specifics | Aware of position and popularity bias | Exposure as collider, incremental engagement, deconfounded training, ranking cutoffs as RD | Owns the question "how much of our engagement is caused by us" across surfaces |
| Communication | Reports point estimates | Reports intervals, sensitivity analysis, falsification tests | Frames causal claims for executives with explicit confidence tiers and decision thresholds |

## Primer: what you must own

A/B tests answer causal questions cleanly, but much of the time you cannot run one: the change already shipped, the experiment would be too slow or unethical, or you want to learn from years of logged data. This primer gives you the toolkit for those cases. It starts with the language of causality (potential outcomes, causal graphs and the do-operator), then moves to estimators that adjust for observed confounders (propensity scores, doubly robust methods, double machine learning), then to heterogeneous effects and uplift, then to quasi-experimental designs that work even with unobserved confounders (instruments, difference-in-differences, synthetic control, regression discontinuity). It closes with recommender-specific problems, long-term effects, sensitivity analysis and a guide to choosing a design.

Each section starts with the idea in one sentence, builds intuition with a small example, and only then introduces formulas, with every symbol defined where it appears. Causal graphs are drawn as flowcharts: an arrow from A to B means "A directly causes B".

### 1. Potential outcomes, estimands and SUTVA

**The idea in one sentence.** Every unit has two possible futures, one with the treatment and one without, and a causal effect is the difference between them, but we only ever see one of the two.

**Building intuition.** Imagine a coupon campaign. For each customer there is the amount they would spend if they got a coupon and the amount they would spend if they did not. These are called **potential outcomes**. Only one of them ever happens, so the other is a "counterfactual": what would have happened in the world we did not observe.

Suppose we could see both futures for four customers (we never can, which is the point):

| Customer | Spend without coupon $Y(0)$ | Spend with coupon $Y(1)$ | Individual effect | Got coupon? | What we observe |
|---|---|---|---|---|---|
| A | 10 | 12 | +2 | No | 10 |
| B | 20 | 21 | +1 | No | 20 |
| C | 50 | 60 | +10 | Yes | 60 |
| D | 40 | 42 | +2 | Yes | 42 |

- The average effect over everyone (ATE) is $(2+1+10+2)/4 = 3.75$.
- The average effect over the customers who actually got coupons (ATT) is $(10+2)/2 = 6$.
- The naive comparison of observed means is $(60+42)/2 - (10+20)/2 = 51 - 15 = 36$.

The naive number is ten times too large. The reason: the marketing team gave coupons to big spenders, so the treated group would have spent 45 on average even without coupons, against 15 for the untreated group. That gap of $45 - 15 = 30$ is **selection bias**, and indeed $36 = 6 + 30$: the naive difference equals the ATT plus the selection bias. All of causal inference is about removing that second term.

**The notation.** For unit $i$ and binary treatment $T_i \in \{0,1\}$, write potential outcomes $Y_i(1)$ and $Y_i(0)$. Here $T_i = 1$ means unit $i$ was treated, $Y_i(1)$ is its outcome under treatment and $Y_i(0)$ its outcome without. The individual effect $Y_i(1) - Y_i(0)$ is never observed: this is the **fundamental problem of causal inference**. We observe

$$
Y_i = T_i Y_i(1) + (1-T_i) Y_i(0).
$$

This just says: if $T_i = 1$ we see $Y_i(1)$, otherwise we see $Y_i(0)$.

**The estimands that matter.** An estimand is the exact quantity you are trying to estimate. Choosing it is the first decision in any causal analysis.

- **ATE** (average treatment effect) $\tau = \mathbb{E}[Y(1) - Y(0)]$: the effect of treating everyone.
- **ATT** (average treatment effect on the treated) $\mathbb{E}[Y(1) - Y(0) \mid T=1]$: the effect on those who were treated, the right question for "was our past coupon campaign worth it".
- **CATE** (conditional average treatment effect) $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$: the heterogeneous effect for units with features $X = x$, the input to targeting.
- **LATE** (local average treatment effect): the effect on compliers, what instrumental variables identify (Section 9).

**The three identifying assumptions.** "Identification" means the estimand can be written in terms of quantities you can observe. From observational data it requires three assumptions:

1. **Consistency / SUTVA** (stable unit treatment value assumption). $Y_i = Y_i(T_i)$: there is one version of treatment, and unit $i$'s outcome does not depend on other units' treatments (no interference).
2. **Unconfoundedness (ignorability).** $\{Y(0), Y(1)\} \perp T \mid X$: given observed covariates $X$, treatment is as good as random. The symbol $\perp$ means "is independent of".
3. **Overlap (positivity).** $0 < e(x) = P(T=1 \mid X=x) < 1$ for all $x$ in the support. Here $e(x)$ is the probability of treatment for a unit with features $x$; every kind of unit must have some chance of landing in either group.

Under these,

$$
\tau(x) = \mathbb{E}[Y \mid T=1, X=x] - \mathbb{E}[Y \mid T=0, X=x],
$$

and the ATE is its average over $X$. In words: within a group of identical-looking units, compare treated and untreated averages, then average those comparisons. Randomisation buys assumption 2 by design; everything in this chapter is about buying it some other way, or replacing it with a different assumption.

The diagram shows how the assumptions chain together to turn an unobservable quantity into an observable one.

```mermaid
flowchart LR
    A[Causal question] --> B[Pick estimand: ATE, ATT, CATE, LATE]
    B --> C[Consistency and SUTVA]
    B --> D[Unconfoundedness given X]
    B --> E[Overlap]
    C --> F[Effect written with observed data]
    D --> F
    E --> F
    F --> G[Estimator and confidence interval]
```

**SUTVA in our systems is violated more often than not.** Interference means one unit's treatment leaks into another unit's outcome.

- In two-sided marketplaces, treating buyers with a discount moves inventory away from control buyers.
- In ads, a bidding change in treatment spends budget control would have won in the same auction.
- In social products, a notification to user A changes what user B sees.
- In recommendation, a model trained on pooled logs from treatment and control leaks treatment behaviour into control (the feedback-loop interference covered in [Recommender systems end to end](./14_recommender_systems_end_to_end.md)).

"Multiple versions of treatment" also bites: "received a recommendation" bundles position, surface, creative and timing. Name the version you mean.

### 2. Graphs: DAGs, d-separation and the three junctions

**The idea in one sentence.** A causal graph writes your assumptions down as arrows, and three simple patterns of arrows tell you which variables you must adjust for and which you must leave alone.

**Building intuition.** A causal DAG (directed acyclic graph: arrows, no loops) encodes assumptions as arrows: $A \to B$ means $A$ is a direct cause of $B$. Association can flow along any path between two variables, whichever way the arrows point. Some paths carry causal effect, some carry only spurious correlation. Your job is to block the spurious paths and keep the causal ones open. Three junctions determine everything:

- **Fork (confounder)** $T \leftarrow C \to Y$: $C$ causes both treatment and outcome, which opens a non-causal path; conditioning on $C$ blocks it.
- **Chain (mediator)** $T \to M \to Y$: $M$ carries part of the causal effect; conditioning on $M$ blocks it, which is wrong if you want the total effect.
- **Collider** $T \to S \leftarrow Y$: two arrows collide at $S$. The path is blocked by default; conditioning on $S$ (or a descendant of $S$) opens it and creates spurious association.

The diagram shows the three junctions side by side.

```mermaid
flowchart LR
    subgraph Fork
        C1[Confounder C] --> T1[Treatment T]
        C1 --> Y1[Outcome Y]
    end
    subgraph Chain
        T2[Treatment T] --> M2[Mediator M] --> Y2[Outcome Y]
    end
    subgraph Collider
        T3[Treatment T] --> S3[Collider S]
        Y3[Outcome Y] --> S3
    end
```

**A worked collider example.** Take a population of user-item pairs split into four equal groups: item popular or not, and user interest high or low. Popularity and interest are independent, so in the population half of all pairs have high interest, for popular and unpopular items alike. Now suppose an item is exposed if it is popular *or* the user has high interest (they searched for it). Exposure is a collider. Among exposed pairs:

| Group | Share of population | Exposed? |
|---|---|---|
| Popular, high interest | 25% | Yes |
| Popular, low interest | 25% | Yes |
| Unpopular, high interest | 25% | Yes |
| Unpopular, low interest | 25% | No |

Within the exposed data, popular items have high interest 50% of the time, but unpopular items have high interest 100% of the time. Conditioning on exposure created a negative association between popularity and interest that does not exist in the population. A model trained on these logs would conclude that niche items are loved, and over-predict their CTR if shown broadly.

**d-separation.** Two variables are **d-separated** given a set $Z$ if every path between them is blocked by $Z$. A path is blocked if it contains a fork or chain whose middle node is in $Z$, or a collider whose middle node (and all its descendants) is not in $Z$. A DAG implies conditional independences testable in data; most of its content (the missing arrows) is not testable and must be defended with domain knowledge.

**The recsys graph.** The diagram below is the canonical recommender causal graph: popularity confounds recommendation and click, user interest drives both exposure and click, and only exposed interactions are logged.

```mermaid
flowchart LR
  P[Item popularity] --> R[Recommended]
  P --> C[Click]
  R --> E[Exposure]
  U[User interest] --> E
  U --> C
  E --> C
  E --> L[Logged in training data]
  C --> L
```

The recsys examples every candidate should be fluent in:

- **Popularity as confounder.** Popular items are recommended more (the ranker learned popularity) and clicked more (they are good, and socially proven). The naive comparison "recommended items get 3x the clicks of non-recommended items" mixes the effect of the recommendation with the effect of popularity. Adjust for popularity, or find variation in recommendation that is independent of it.
- **Exposure as collider.** Logged interaction data only exists for exposed items, and exposure is caused both by the recommender (driven by predicted relevance) and by the user's own behaviour (browsing depth, search). Training on "items the user saw" conditions on exposure, which opens paths between item attributes and user preference that do not exist in the population. The classic symptom: in logged data, niche items look like they have higher CTR than they would if shown broadly, because they were only shown to users who sought them out (exactly the worked example above). This is the causal reading of missing-not-at-random feedback.
- **Clicks as mediator.** Recommendation $\to$ click $\to$ purchase. If you want the total effect of the recommendation on purchases, do not condition on clicks. If you condition on "users who clicked", you also open a collider path when click is caused by both the recommendation and unobserved intent.
- **M-bias.** A pre-treatment variable can be a collider: $T \leftarrow A \to Z \leftarrow B \to Y$. Adjusting for $Z$ opens a path that was closed. "Adjust for all pre-treatment covariates" is usually fine in practice, but it is a heuristic, not a theorem.

**A common confusion.** "Control for everything you have" is not a safe default. Controlling for a confounder removes bias; controlling for a mediator removes part of the effect you want; controlling for a collider adds bias. The graph, not the data, tells you which is which.

### 3. Interventions, the backdoor criterion and do-calculus

**The idea in one sentence.** Seeing that $T = t$ and making $T = t$ are different things, and the backdoor criterion tells you which variables to adjust for so that the observational data answers the "making" question.

**Building intuition.** Observing that users who saw a recommendation clicked more is "seeing". Forcing the recommendation on a random set of users is "doing". The two give different answers whenever something (like popularity) influences both whether a recommendation is shown and whether it is clicked. Pearl's $do(T=t)$ operator denotes setting $T$ by intervention, which in the graph means deleting all arrows into $T$: nothing else decides $T$ any more. $P(Y \mid do(T=t))$ differs from $P(Y \mid T=t)$ exactly when there are open **backdoor paths** (paths between $T$ and $Y$ that start with an arrow into $T$).

The diagram shows this "graph surgery": the intervention cuts the arrow from the confounder into the treatment, leaving only the causal path.

```mermaid
flowchart LR
    subgraph Observational
        Z1[Popularity Z] --> T1[Boosted T]
        Z1 --> Y1[CTR Y]
        T1 --> Y1
    end
    subgraph AfterDo
        Z2[Popularity Z] --> Y2[CTR Y]
        D2[Intervention sets T] --> T2[Boosted T]
        T2 --> Y2
    end
```

**Backdoor criterion.** A set $Z$ satisfies the backdoor criterion relative to $(T, Y)$ if no element of $Z$ is a descendant of $T$, and $Z$ blocks every path between $T$ and $Y$ that contains an arrow into $T$. Then

$$
P(Y \mid do(T=t)) = \sum_z P(Y \mid T=t, Z=z)\, P(Z=z).
$$

Here $z$ ranges over the values of the adjustment set, $P(Y \mid T=t, Z=z)$ is the outcome distribution within stratum $z$ among units with treatment $t$, and $P(Z=z)$ is the share of stratum $z$ in the whole population. This is adjustment (standardisation): stratify, compute effects within strata, reweight by the population distribution of $Z$, not the treated distribution. It is the graphical counterpart of unconfoundedness given $Z$.

**A worked Simpson's paradox with popularity.** A team compares a new "boost" treatment that was applied by an editor to some items:

| Popularity stratum | Boosted CTR (n) | Not boosted CTR (n) |
|---|---|---|
| Head | 5.0% (8,000) | 4.5% (2,000) |
| Tail | 1.2% (2,000) | 1.0% (8,000) |
| Pooled | 4.24% | 1.70% |

Step by step:

1. **Pooled rates.** Boosted: $(8{,}000 \times 5.0\% + 2{,}000 \times 1.2\%)/10{,}000 = (400 + 24)/10{,}000 = 4.24\%$. Not boosted: $(2{,}000 \times 4.5\% + 8{,}000 \times 1.0\%)/10{,}000 = (90 + 80)/10{,}000 = 1.70\%$. Pooled, boosting looks like it multiplies CTR by 2.5x, a naive lift of +2.54 points.
2. **Why that is wrong.** Editors boosted head items: 80% of boosted items are head, but only 20% of non-boosted items are. Head items have higher CTR anyway. Popularity is a confounder.
3. **Within strata.** The lifts are +0.5 points (head) and +0.2 points (tail).
4. **Backdoor adjustment** with the population mix (50% head, 50% tail by item count here) gives boosted $0.5 \times 5.0 + 0.5 \times 1.2 = 3.1\%$ vs not boosted $0.5 \times 4.5 + 0.5 \times 1.0 = 2.75\%$: an ATE of +0.35 points, about a sevenfold smaller lift than the naive +2.54.
5. **Which weights?** That depends on the estimand: ATT would use the boosted items' mix (80% head), giving $0.8 \times 0.5 + 0.2 \times 0.2 = 0.44$ points.

**Front-door criterion.** Sometimes the confounder is unobserved, so backdoor adjustment is impossible. If $T \to M \to Y$ is the only causal route, $M$ is unconfounded with $T$, and all backdoor paths from $M$ to $Y$ are blocked by $T$, then even with an unobserved confounder between $T$ and $Y$:

$$
P(Y \mid do(t)) = \sum_m P(m \mid t) \sum_{t'} P(Y \mid m, t')\, P(t').
$$

Here $m$ ranges over mediator values and $t'$ over treatment values. Read it in two steps: the first factor $P(m \mid t)$ is the (unconfounded) effect of $T$ on $M$; the inner sum is the effect of $M$ on $Y$, computed by backdoor-adjusting for $T$. Chaining the two gives the effect of $T$ on $Y$. Rarely usable in practice but a good test of whether a candidate understands that identification is about graph structure, not about having a big model.

```mermaid
flowchart LR
    U[Unobserved confounder] --> T[Treatment T]
    U --> Y[Outcome Y]
    T --> M[Mediator M]
    M --> Y
```

The diagram above is the front-door setting: the confounder $U$ blocks backdoor adjustment, but the fully mediated route through $M$ still identifies the effect.

**Do-calculus** consists of three rules that let you insert or delete observations, exchange actions and observations, and insert or delete actions under d-separation conditions in mutilated graphs (graphs with some arrows removed by intervention). It is complete: if an effect is identifiable from a DAG, repeated application of the rules finds the formula (Shpitser and Pearl; Huang and Valtorta, 2006). In interviews, know what the rules achieve and be able to apply backdoor and front-door by hand; nobody expects you to recite the rules' exact conditions.

### 4. Propensity scores, matching and inverse propensity weighting

**The idea in one sentence.** Instead of adjusting for every confounder separately, adjust for one number, the probability that a unit was treated given its features, and use it to match or reweight units so treated and control groups look alike.

**Building intuition.** Imagine a marketing team sent a coupon mostly to heavy users. Comparing coupon receivers with non-receivers mixes the coupon effect with the "heavy user" effect. If you knew, for each user, how likely they were to get the coupon, you could compare users who had the same likelihood but ended up on different sides. Among users with a 30% chance of receiving it, who got it is as good as a coin flip, given the features you used. That probability is the propensity score.

The **propensity score** is

$$
e(x) = P(T=1 \mid X=x).
$$

Here $T$ is the binary treatment, $X$ the observed covariates and $e(x)$ the chance of treatment for a unit with covariates $x$. It is a **balancing score** (Rosenbaum and Rubin, 1983): if unconfoundedness holds given $X$, it holds given $e(X)$. That collapses a high-dimensional adjustment problem into one dimension, which is what makes matching and stratification feasible.

The diagram below shows the standard workflow for propensity-based estimation.

```mermaid
flowchart LR
    A[Covariates X and treatment T] --> B[Fit propensity model]
    B --> C[Check overlap of scores]
    C --> D[Match or weight units]
    D --> E[Check covariate balance]
    E -->|balanced| F[Estimate effect]
    E -->|not balanced| B
```

**Matching.** Pair each treated unit with one or more controls of similar $e(x)$ (or similar $X$ under a Mahalanobis metric, a distance that rescales covariates by their covariance), then estimate ATT as the mean difference. Check balance after matching with standardised mean differences, the difference in a covariate's mean between groups divided by its pooled standard deviation (rule of thumb: below 0.1 for every covariate). Matching on the propensity score is intuitive for stakeholders but statistically inefficient, and its bootstrap inference is unreliable (Abadie and Imbens, 2008). In production prefer weighting or AIPW.

**Inverse propensity weighting (IPW).** Weight each treated unit by $1/\hat e$ and each control by $1/(1-\hat e)$. A treated unit that was unlikely to be treated stands in for many similar units that were not, so it gets a large weight.

$$
\hat\tau_{\text{IPW}} = \frac{1}{n}\sum_{i=1}^{n}\left[\frac{T_i Y_i}{\hat e(X_i)} - \frac{(1-T_i) Y_i}{1-\hat e(X_i)}\right].
$$

Here $n$ is the number of units, $Y_i$ the observed outcome of unit $i$, $T_i \in \{0,1\}$ its treatment and $\hat e(X_i)$ its estimated propensity. The estimator is unbiased when $e$ is known (as in a logged randomised policy) and consistent when $\hat e$ is consistent. The normalised (Hajek) version divides each of the two sums by its own sum of weights instead of $n$, and is almost always preferable: slightly biased, much lower variance.

**A small worked example.** Four users: two treated with $\hat e = 0.8$ and outcomes 10 and 12, two controls with $\hat e = 0.8$ and $\hat e = 0.2$, outcomes 8 and 4. Treated terms: $10/0.8 + 12/0.8 = 27.5$. Control terms: $8/0.2 + 4/0.8 = 40 + 5 = 45$. IPW gives $(27.5 - 45)/4 = -4.375$. Hajek normalises: treated weights sum to $2.5$, so the treated mean is $27.5/2.5 = 11$; control weights sum to $5 + 1.25 = 6.25$, so the control mean is $45/6.25 = 7.2$; the estimate is $11 - 7.2 = 3.8$. The raw version is pulled around by the weight total, which is exactly the variance the Hajek version removes.

**The overlap problem in numbers.** If 2% of units have $\hat e = 0.01$, their treated observations carry weight 100. The effective sample size

$$
\text{ESS} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}
$$

(here $w_i$ is unit $i$'s weight) collapses. One hundred units with weight 100 among ten thousand with weight 1 give $\sum w = 20{,}000$ and $\sum w^2 \approx 1.01 \times 10^6$, so ESS is about 400 out of 10,100 units, a 25x loss. Remedies:

- **Trimming** to $e \in [0.05, 0.95]$. This changes the estimand to the overlap population; say so.
- **Overlap weights** $w = 1-e$ for treated and $w = e$ for control (Li, Morgan and Zaslavsky, 2018), which target the population with the most clinical equipoise (units for whom treatment was most uncertain).
- **Stabilised weights**, which multiply by the marginal treatment probability to shrink the spread.

Extreme propensities are also a diagnostic: if a model can predict treatment with AUC 0.98, there is no comparable control group for most treated units and no estimator will save you.

**A common confusion: propensity models are classifiers optimised for the wrong thing.** A propensity model needs calibration and balance, not AUC. Adding features that predict treatment but not outcome (instruments) inflates variance and can amplify bias from residual confounding. Include confounders and outcome predictors; exclude pure treatment predictors.

| Method | Estimand it naturally targets | Strength | Weakness |
|---|---|---|---|
| Matching | ATT | Easy to explain | Inefficient, unreliable bootstrap |
| IPW (Horvitz-Thompson) | ATE | Unbiased with known $e$ | High variance |
| Hajek IPW | ATE | Much lower variance | Slight bias |
| Overlap weights | Overlap population | Bounded weights | Different estimand |

### 5. Doubly robust estimation: AIPW

**The idea in one sentence.** Predict each unit's outcome under both arms with a model, then use propensity weights to correct that model's mistakes, so you get a good answer if either the outcome model or the propensity model is right.

**Building intuition.** Think of two independent witnesses to the same event. The outcome model guesses what each user would have done with and without treatment. The propensity model knows who was likely to be treated. AIPW starts from the outcome model's answer, then looks at the residuals (actual minus predicted) on the units we did observe and reweights them by inverse propensity to fix any systematic error. If the outcome model is perfect, residuals average to zero and the correction does nothing. If the propensity model is perfect, the weighted residuals exactly undo the outcome model's bias.

The augmented IPW (AIPW) estimator combines an outcome model $\hat\mu_t(x) \approx \mathbb{E}[Y \mid T=t, X=x]$ with a propensity model:

$$
\hat\tau_{\text{AIPW}} = \frac{1}{n}\sum_{i=1}^{n}\left[\hat\mu_1(X_i) - \hat\mu_0(X_i) + \frac{T_i\,(Y_i - \hat\mu_1(X_i))}{\hat e(X_i)} - \frac{(1-T_i)\,(Y_i - \hat\mu_0(X_i))}{1-\hat e(X_i)}\right].
$$

Here $\hat\mu_1(X_i)$ and $\hat\mu_0(X_i)$ are the predicted outcomes for unit $i$ under treatment and control, $\hat e(X_i)$ is its estimated propensity, and $Y_i$, $T_i$ are its observed outcome and treatment. Read it as: regression estimate plus an IPW-weighted correction for the regression's residuals.

**A small worked example.** A treated user with $\hat e = 0.5$, $\hat\mu_1 = 10$, $\hat\mu_0 = 7$, observed $Y = 12$. The regression part is $10 - 7 = 3$. The residual is $12 - 10 = 2$, weighted by $1/0.5$ gives $4$. This user's contribution is $3 + 4 = 7$. If the outcome model had predicted $\hat\mu_1 = 12$ exactly, the correction would be $0$ and the contribution $12 - 7 = 5$. Averaged over many users, the corrections cancel the outcome model's bias when the propensities are right.

```mermaid
flowchart LR
    A[Outcome model predicts both arms] --> C[Regression estimate]
    B[Propensity model] --> D[Weights 1 over e]
    A --> E[Residuals on observed arm]
    E --> F[Weighted correction]
    D --> F
    C --> G[AIPW estimate]
    F --> G
```

The diagram shows how the two models feed one estimate: the outcome model supplies both the baseline and the residuals, and the propensity model supplies the weights for the correction.

**Why it matters.** AIPW is **doubly robust**: consistent if either the outcome model or the propensity model is correct (derivation in Q30.7). More importantly, it is the efficient influence function of the ATE, so it attains the semiparametric efficiency bound (the lowest variance any regular estimator can achieve under these assumptions) when both are correct, and its bias is a product of the two models' errors. That product structure is the bridge to double machine learning in the next section.

**Connection to other chapters.** [Chapter 01](./01_probability_statistics_and_experimentation.md) covers the same estimator in its off-policy evaluation form for logged bandit data. Here the policy is "treat everyone" vs "treat no one", and the propensity usually has to be estimated rather than read from logs.

### 6. Double/debiased machine learning

**The idea in one sentence.** You can use any flexible ML model to adjust for high-dimensional confounders and still get a valid confidence interval for the treatment effect, as long as you residualise both outcome and treatment and fit the nuisance models on held-out folds.

**Building intuition.** Suppose you want the effect of watch-time promotions on retention, and confounders include a 256-dimensional user embedding. Linear regression cannot adjust for that well; a gradient-boosted model can, but its regularisation biases things. The DML trick is the old economics idea of "partialling out" (Frisch-Waugh-Lovell): remove from the outcome everything $X$ predicts, remove from the treatment everything $X$ predicts, and regress what is left on what is left. Whatever variation in treatment survives is unexplained by $X$, so it behaves like an experiment.

**The model.** Consider the partially linear model

$$
Y = \theta T + g(X) + \varepsilon, \qquad T = m(X) + v, \qquad \mathbb{E}[\varepsilon \mid X, T] = 0,\ \mathbb{E}[v \mid X] = 0.
$$

Here $\theta$ is the constant treatment effect we want, $X$ is high-dimensional (user history, embeddings), $g$ is an arbitrary function of $X$ that drives the outcome, $m$ is an arbitrary function that drives treatment, and $\varepsilon$, $v$ are noise terms. We want $\theta$ with valid confidence intervals while using flexible ML for $g$ and $m$.

**Why naive plug-in fails.** Fit $\hat g$ with a regularised learner and set $\hat\theta = \sum_i T_i (Y_i - \hat g(X_i)) / \sum_i T_i^2$. Then

$$
\sqrt{n}(\hat\theta - \theta) = \underbrace{\frac{n^{-1/2}\sum_i T_i \varepsilon_i}{n^{-1}\sum_i T_i^2}}_{\text{well behaved}} + \underbrace{\frac{n^{-1/2}\sum_i m(X_i)\,(g(X_i) - \hat g(X_i))}{n^{-1}\sum_i T_i^2}}_{\text{regularisation bias}} + \dots
$$

The first term is ordinary noise and converges to a normal distribution. The second is the problem. ML estimators converge slower than $n^{-1/2}$ (say $\lVert \hat g - g \rVert \sim n^{-\varphi}$ with $\varphi < 1/2$), so the second term is of order $n^{1/2 - \varphi} \to \infty$. In words: regularisation shrinks $\hat g$ toward something that correlates with $m(X)$, that is, with treatment, and that bias leaks into $\hat\theta$.

**Orthogonalisation (Frisch-Waugh-Lovell with ML).** Partial $X$ out of both sides. Let $\ell(X) = \mathbb{E}[Y \mid X] = \theta m(X) + g(X)$. Estimate $\hat\ell$ and $\hat m$ with any ML, form residuals $\tilde Y = Y - \hat\ell(X)$ and $\tilde T = T - \hat m(X)$, and regress:

$$
\hat\theta = \frac{\sum_i \tilde T_i \tilde Y_i}{\sum_i \tilde T_i^2}.
$$

Here $\tilde Y_i$ is the part of unit $i$'s outcome not predicted by $X$, and $\tilde T_i$ is the part of its treatment not predicted by $X$.

**A small worked example.** Three users with residuals $(\tilde T, \tilde Y) = (0.5, 1.0), (-0.5, -0.8), (0.2, 0.3)$. Then $\sum \tilde T \tilde Y = 0.5 + 0.4 + 0.06 = 0.96$ and $\sum \tilde T^2 = 0.25 + 0.25 + 0.04 = 0.54$, so $\hat\theta = 0.96/0.54 \approx 1.78$. It is just a slope through the origin on residuals.

**Neyman orthogonality, step by step.** The estimator solves the empirical moment of the score

$$
\psi(W;\theta,\eta) = \big(Y - \ell(X) - \theta(T - m(X))\big)\big(T - m(X)\big)
$$

with data $W = (Y, T, X)$ and nuisance $\eta = (\ell, m)$ (functions we must estimate but do not care about). The score is **Neyman orthogonal**: its Gateaux derivative (directional derivative) with respect to the nuisances vanishes at the truth,

$$
\partial_r\, \mathbb{E}\big[\psi(W; \theta_0, \eta_0 + r(\eta - \eta_0))\big]\Big|_{r=0} = 0.
$$

Here $\theta_0$, $\eta_0$ are the true values and $r$ scales a perturbation of the nuisances. Check it directly:

1. Perturbing $\ell$ by $\delta_\ell$ gives $-\mathbb{E}[\delta_\ell(X)\, v] = 0$ because $\mathbb{E}[v \mid X] = 0$.
2. Perturbing $m$ by $\delta_m$ gives $\mathbb{E}[\theta\delta_m(X) v] - \mathbb{E}[\varepsilon\, \delta_m(X)] = 0$.
3. So first-order errors in the nuisances do not move the estimate. The remaining bias is second order, of size roughly $\sqrt{n}\, \lVert \hat m - m \rVert\, \lVert \hat \ell - \ell \rVert$.
4. That vanishes if each nuisance converges faster than $n^{-1/4}$, a rate that random forests, boosted trees and neural nets plausibly achieve on structured data.

**Cross-fitting.** If the same data fit $\hat\eta$ and evaluate the score, overfitting creates a correlation between $\hat\eta$ errors and the noise. Split into $K$ folds, fit nuisances on $K-1$ folds, compute residuals on the held-out fold, pool. This removes the need for Donsker conditions (technical limits on model complexity) and lets you use arbitrary learners (Chernozhukov et al., 2018, *Double/debiased machine learning for treatment and structural parameters*). Use 5 folds; repeat with multiple splits and take the median estimate to reduce split sensitivity.

The diagram shows one round of cross-fitted DML.

```mermaid
flowchart TD
    A[Split data into K folds] --> B[Fit outcome model l on K-1 folds]
    A --> C[Fit treatment model m on K-1 folds]
    B --> D[Outcome residuals on held-out fold]
    C --> E[Treatment residuals on held-out fold]
    D --> F[Pool residuals over all folds]
    E --> F
    F --> G[Regress outcome residual on treatment residual]
    G --> H[Theta with confidence interval]
```

**Production notes.**

- DML gives you a valid interval only if unconfoundedness holds given $X$. It does not fix confounding; it fixes the statistical problem of using ML for adjustment.
- The interactive (binary-treatment) version of DML uses exactly the AIPW score with cross-fitted nuisances. For binary treatments prefer it over the partially linear model, which estimates a variance-weighted average effect rather than the ATE when effects are heterogeneous.

### 7. Heterogeneous treatment effects: meta-learners and causal forests

**The idea in one sentence.** Targeting decisions need the effect for each kind of user, the conditional average treatment effect $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$, not just one average $\tau$.

**Building intuition.** A discount might lift purchases by 4 points for price-sensitive new users and by 0 for loyal subscribers. The average of 1 point hides that you should send it to one group only. Meta-learners turn this into ordinary supervised learning by choosing what to regress on what. The meta-learners (Künzel et al., 2019; Nie and Wager, 2021; Kennedy, 2023) reduce CATE estimation to supervised learning:

- **S-learner.** One model $\hat\mu(x, t)$ with treatment as a feature; $\hat\tau(x) = \hat\mu(x,1) - \hat\mu(x,0)$. With regularised trees, treatment is often never split on and the CATE shrinks to zero. Fine when effects are large and simple.
- **T-learner.** Separate models $\hat\mu_1$, $\hat\mu_0$ per arm; subtract. Each model's errors add, and when arms are imbalanced (2% treated) the treated model is noisy, producing spurious heterogeneity.
- **X-learner.** Fit T-learner models, impute individual effects $D^1_i = Y_i - \hat\mu_0(X_i)$ for treated and $D^0_i = \hat\mu_1(X_i) - Y_i$ for control, regress each on $X$ to get $\hat\tau_1, \hat\tau_0$, and combine $\hat\tau(x) = e(x)\hat\tau_0(x) + (1-e(x))\hat\tau_1(x)$. Strong when one arm is small, because the weight shifts toward the model trained on the larger arm's imputations.
- **R-learner.** Minimise the Robinson-residual loss below, the heterogeneous generalisation of DML's orthogonal regression.
- **DR-learner.** Regress the cross-fitted AIPW pseudo-outcome on $X$.

The R-learner objective is

$$
\hat\tau = \arg\min_\tau \sum_i \Big[(Y_i - \hat\ell(X_i)) - (T_i - \hat e(X_i))\,\tau(X_i)\Big]^2 + \Lambda(\tau).
$$

Here $\hat\ell(X_i)$ predicts the outcome from covariates only, $\hat e(X_i)$ is the propensity, $\tau(\cdot)$ is the CATE function being learned and $\Lambda(\tau)$ a regulariser. It is equivalent to a weighted regression of $\tilde Y / \tilde T$ on $X$ with weights $\tilde T^2$.

The DR-learner pseudo-outcome is

$$
\phi_i = \hat\mu_1 - \hat\mu_0 + \frac{T_i(Y_i - \hat\mu_1)}{\hat e} - \frac{(1-T_i)(Y_i - \hat\mu_0)}{1-\hat e},
$$

with all nuisances evaluated at $X_i$ and cross-fitted. Since $\mathbb{E}[\phi \mid X] = \tau(X)$ under correct nuisances, and errors are again second order, it has oracle-type guarantees (it does nearly as well as if the nuisances were known).

**Worked X-learner combination.** With $e(x) = 0.02$ (2% treated), suppose $\hat\tau_1(x) = 0.9$ and $\hat\tau_0(x) = 0.5$. The X-learner gives $0.02 \times 0.5 + 0.98 \times 0.9 = 0.892$, almost entirely $\hat\tau_1$. That is the design. $\hat\tau_1$ is fitted on imputations $D^1 = Y - \hat\mu_0(X)$, and $\hat\mu_0$ was trained on the large control arm, so those imputations are accurate. $\hat\tau_0$ relies on $\hat\mu_1$, trained on the tiny treated arm, so it is noisy and gets weight 0.02.

| Learner | Core move | Best when | Watch out for |
|---|---|---|---|
| S | One model, toggle treatment | Large, simple effects | Shrinks CATE to zero |
| T | One model per arm | Balanced arms | Spurious heterogeneity |
| X | Impute effects, cross-weight | One small arm | More moving parts |
| R | Residual-on-residual loss | Need orthogonality | Unstable when $\tilde T$ small |
| DR | Regress AIPW pseudo-outcome | General default | Extreme propensities |

**Causal forests** (Wager and Athey, 2018; Athey, Tibshirani and Wager, 2019, generalised random forests) grow trees that split to maximise heterogeneity in effects rather than in outcomes, use **honesty** (one subsample chooses splits, another estimates leaf effects), and solve a local orthogonalised moment equation, which yields asymptotically normal pointwise estimates with confidence intervals. In practice they are the strongest default for tabular CATE with up to a few hundred features; for embeddings-heavy settings use DR or R-learners with neural nets.

**The uncomfortable truth.** CATE models are hard to validate because there is no ground truth per unit: you never see both $Y(1)$ and $Y(0)$ for one user. You validate them through:

- policy value on held-out randomised data (Qini, next section);
- calibration by bucket: does the top decile's predicted uplift match its measured uplift;
- tests of heterogeneity such as the best linear predictor test of Chernozhukov et al.

Training data for CATE should come from a randomised experiment whenever possible; CATE from observational data stacks confounding risk on top of high variance.

### 8. Uplift modelling and Qini curves

**The idea in one sentence.** Uplift modelling is CATE estimation for targeting (coupons, notifications, retargeting ads, retention offers): send the treatment to the users it changes, not to the users who would respond anyway.

**Building intuition.** The population divides into four types by response with and without treatment:

| Type | Responds if treated | Responds if not treated | Should you treat |
|---|---|---|---|
| Persuadables | Yes | No | Yes |
| Sure things | Yes | Yes | No, you pay for nothing |
| Lost causes | No | No | No |
| Sleeping dogs | No | Yes | Never, you cause harm |

Sleeping dogs are real: users who churn when a reminder tells them they are paying. A response model, which predicts $P(\text{respond} \mid \text{treated})$, targets sure things and persuadables indiscriminately and pays for sure things. An uplift model targets persuadables and avoids sleeping dogs.

The diagram contrasts what the two kinds of model rank users by.

```mermaid
flowchart LR
    U[All users] --> R[Response model]
    U --> M[Uplift model]
    R -->|ranks by response if treated| R1[Sure things and persuadables]
    M -->|ranks by change in response| M1[Persuadables only]
    M -->|lowest scores| M2[Sleeping dogs excluded]
```

**Evaluation on a held-out randomised set.** Rank users by predicted uplift, and for the top fraction $\phi$ compute

$$
Q(\phi) = Y_T(\phi) - Y_C(\phi)\,\frac{N_T(\phi)}{N_C(\phi)}.
$$

Here $Y_T(\phi)$ and $Y_C(\phi)$ are the counts of responders, and $N_T(\phi)$ and $N_C(\phi)$ the counts of users, among treated and control users in the top $\phi$. The ratio rescales control responders to the treated group's size. This is the **Qini curve**: incremental responders if you treated the top $\phi$. The uplift curve variant uses $\big(Y_T/N_T - Y_C/N_C\big)(N_T + N_C)$. The area between the curve and the random-targeting diagonal is the Qini coefficient (or AUUC, area under the uplift curve). Report the curve, not just the area: the decision is where to cut, and that depends on cost.

**Worked example.** In the top 10% by predicted uplift there are 1,000 treated users with 120 responders and 800 control users with 48 responders. Then $Q = 120 - 48 \times 1{,}000/800 = 120 - 60 = 60$ incremental responders. The uplift-curve version gives $(0.12 - 0.06) \times 1{,}800 = 108$, because it scales to all 1,800 users in the slice rather than to the treated ones.

**Decision rule with costs.** Treat user $x$ if

$$
\tau(x) \cdot v > c,
$$

where $\tau(x)$ is the predicted uplift in response probability, $v$ is the value of a response and $c$ the cost of treating (coupon face value redeemed by sure things counts as cost too). For example, with $v = 50$ dollars and $c = 2$ dollars, treat only users with uplift above $2/50 = 4$ points. With a budget, sort by $\tau(x) v - c$ and treat until the budget runs out or the marginal value hits zero. Treat negative-uplift users never.

### 9. Instrumental variables

**The idea in one sentence.** When you cannot randomise the treatment itself, find something random that nudges people toward it, and scale the nudge's effect on the outcome by its effect on the treatment.

**Building intuition.** The treatment $D$ (say, podcast consumption) is confounded by unobserved intent: people who love audio both listen to podcasts and stay longer. You cannot measure intent, so adjustment fails. But if a coin flip changes how often podcasts are shown, the coin is unrelated to intent, and any retention difference between coin outcomes must flow through the extra listening it caused. The coin is an **instrument** $Z$.

```mermaid
flowchart LR
    Z[Instrument Z: randomised nudge] --> D[Treatment D: podcast listening]
    U[Unobserved intent] --> D
    U --> Y[Outcome Y: retention]
    D --> Y
```

The diagram shows the IV graph: $Z$ reaches $Y$ only through $D$, and $Z$ has no arrow from the unobserved confounder $U$. An instrument rescues identification if it satisfies:

1. **Relevance:** $Z$ moves $D$ (testable; first-stage F-statistic).
2. **Exclusion:** $Z$ affects $Y$ only through $D$ (untestable; argue it).
3. **Independence:** $Z$ is as good as random (true by design for a randomised $Z$).
4. **Monotonicity:** $Z$ never pushes anyone away from $D$ (no defiers).

The **Wald estimator** for binary $Z$:

$$
\hat\tau_{\text{IV}} = \frac{\mathbb{E}[Y \mid Z=1] - \mathbb{E}[Y \mid Z=0]}{\mathbb{E}[D \mid Z=1] - \mathbb{E}[D \mid Z=0]}.
$$

The numerator is the intent-to-treat effect (the effect of the nudge on the outcome); the denominator is the first-stage effect (the effect of the nudge on the treatment). Under the four assumptions it identifies the **LATE** (local average treatment effect), the effect on compliers: units whose $D$ is changed by $Z$ (Imbens and Angrist, 1994). With covariates or continuous $D$, use two-stage least squares: regress $D$ on $Z$, then regress $Y$ on the fitted $D$.

**The single most useful IV pattern in our industry: an A/B test as an instrument for a behaviour you cannot randomise.** You cannot force users to listen to podcasts, but you can randomise a ranking change that promotes podcasts. If treatment raises the share of users who listen from 20% to 26% and 90-day retention from 70.0% to 70.3%, the Wald estimate is $0.3 / 6 = 0.05$, that is, five retention points per listener among the users nudged into listening. This is how teams estimate the downstream value of "recommender-induced consumption" of a category.

**Where it breaks.**

- **Exclusion is the fight.** The ranking change also removed other content from the feed, which can affect retention directly. Then part of the 0.3 points is not due to listening, and the estimate is wrong.
- **Weak instruments.** First-stage F well below 10 (the old Stock-Yogo rule; recent work argues for considerably higher thresholds for valid t-tests) produces estimates biased toward OLS and intervals that are too narrow. Use Anderson-Rubin intervals when F is marginal.
- **LATE is not ATE.** Compliers nudged by a ranking tweak are marginal listeners; the effect on die-hard listeners may differ.

### 10. Difference-in-differences

**The idea in one sentence.** When a change hits one group at a known time and not another, compare changes, not levels.

**Building intuition.** A new checkout flow launches in Spain in March but not in Italy. Spain's conversion rose from 3.0% to 3.6%; Italy's rose from 2.5% to 2.8% over the same period, perhaps due to seasonality. Spain started higher, so comparing levels is meaningless, and Spain's raw +0.6 points includes the seasonal rise. Subtracting Italy's change removes it: $(3.6 - 3.0) - (2.8 - 2.5) = 0.6 - 0.3 = 0.3$ points.

$$
\hat\tau_{\text{DiD}} = \big(\bar Y_{\text{treat,post}} - \bar Y_{\text{treat,pre}}\big) - \big(\bar Y_{\text{ctrl,post}} - \bar Y_{\text{ctrl,pre}}\big).
$$

Here each $\bar Y$ is the mean outcome of the treated or control group in the pre- or post-period.

**The key assumption.** Identification rests on **parallel trends**: absent treatment, the treated group's outcome would have moved like the control's. It allows fixed level differences but not differential trends. Evidence comes from pre-period event-study plots (estimated "effects" in periods before treatment, called leads, should be near zero) and placebo tests on fake treatment dates and on outcomes that should not move. It does not come from a p-value on pre-trends alone, which is underpowered and induces pre-testing bias.

**Staggered adoption.** When markets launch at different times, the two-way fixed effects (TWFE) regression

$$
Y_{it} = \alpha_i + \lambda_t + \tau D_{it} + \varepsilon_{it}
$$

(with $\alpha_i$ a unit effect, $\lambda_t$ a time effect, $D_{it}$ an indicator that unit $i$ is treated at time $t$) implicitly uses already-treated units as controls for later-treated ones. With time-varying effects the weights on some comparisons go negative, and the TWFE coefficient can even have the wrong sign (Goodman-Bacon, 2021; de Chaisemartin and D'Haultfoeuille, 2020). Use estimators that only compare to not-yet-treated or never-treated units (Callaway and Sant'Anna, 2021; Sun and Abraham, 2021) and report effects by cohort and time since adoption.

The diagram shows why staggered TWFE goes wrong and what the fix compares instead.

```mermaid
flowchart TD
    A[Market A launches in March] --> C[TWFE comparison]
    B[Market B launches in June] --> C
    C -->|uses A as control for B after March| D[A still changing from its own launch]
    D --> E[Negative weights, possibly wrong sign]
    F[Modern estimators] -->|compare only to| G[Not-yet-treated or never-treated units]
```

**Inference.** Cluster standard errors at the level treatment was assigned (market, not user). With five treated markets, clustered errors are unreliable; use randomisation inference or wild cluster bootstrap and be honest that the interval is wide.

### 11. Synthetic control

**The idea in one sentence.** When only one unit (a country, a city, a large advertiser) is treated, build its counterfactual as a weighted blend of untreated donor units that tracked it closely before the change (Abadie, Diamond and Hainmueller, 2010).

**Building intuition.** A pricing change launches only in Brazil. No single country looks like Brazil, but 0.5 Mexico + 0.3 Colombia + 0.2 Argentina might match Brazil's weekly bookings for the past two years. After launch, that blend is "Brazil without the change". If the blend predicts 100,000 weekly bookings and Brazil records 104,000, the estimated effect is 4,000 bookings a week.

$$
\hat Y_{1t}(0) = \sum_{j=2}^{J+1} w_j Y_{jt}, \qquad w_j \ge 0,\ \sum_j w_j = 1.
$$

Here unit 1 is the treated unit, units $2$ to $J+1$ are the $J$ donors, $Y_{jt}$ is donor $j$'s outcome at time $t$, and $w_j$ its weight. Weights are chosen to minimise pre-period discrepancy on outcomes and predictors. The effect is $Y_{1t} - \hat Y_{1t}(0)$ post-treatment.

**Caveats and inference.**

- The convex-hull constraint (non-negative weights summing to one) prevents extrapolation. But if the treated unit is the largest market, no convex combination can match it; match on normalised or log outcomes or use augmented synthetic control.
- Inference is by **placebo**: run the procedure pretending each donor was treated and see where the real effect ranks in the distribution of post/pre RMSPE ratios (root mean squared prediction error after vs before treatment). With 20 donors the smallest achievable p-value is about 1/21.
- Synthetic difference-in-differences (Arkhangelsky et al., 2021) blends unit and time weights and is often more robust.

**Production use.** Market-level pricing changes, regulatory changes (a law that forces a feed to become non-personalised in one jurisdiction), brand campaigns, and marketplace launches where user-level randomisation would violate SUTVA.

### 12. Regression discontinuity

**The idea in one sentence.** When treatment is assigned by a threshold on a running variable $R$ (a score that decides eligibility), units just above and just below the cutoff $c$ are comparable, so the jump in outcomes at the cutoff is the causal effect there.

**Building intuition.** A seller with rating above 4.5 gets a badge. Sellers rated 4.49 and 4.51 are essentially identical, yet only one has the badge. If sales jump from 100 to 112 orders a month right at 4.5, while the curve is smooth everywhere else, the badge is worth about 12 orders a month for sellers near 4.5.

$$
\tau_{\text{RD}} = \lim_{r \downarrow c} \mathbb{E}[Y \mid R = r] - \lim_{r \uparrow c} \mathbb{E}[Y \mid R = r].
$$

Here the first limit is the expected outcome approaching the cutoff from above, and the second from below.

**Estimation.** Use local linear regression on each side within a bandwidth $h$ chosen by a data-driven MSE-optimal rule, with bias-corrected robust intervals (Calonico, Cattaneo and Titiunik, 2014). **Fuzzy RD**, where crossing the cutoff raises the probability of treatment rather than determining it, is an IV with the indicator $\mathbb{1}[R \ge c]$ as instrument.

**Threats.**

- Manipulation of the running variable: units nudge themselves over the line. Test with a density test at the cutoff, McCrary-style (a pile-up just above $c$ is a red flag).
- Other things changing at the same cutoff.
- The estimate is local to units near $c$.

**Why it matters in practice: our systems are full of cutoffs.** A ranker scores items and the top $K$ enter a carousel; an ads auction has a reserve price; a quality classifier above 0.8 makes an item eligible for the home feed; a fraud score above a threshold triggers friction; a seller with rating above 4.5 gets a badge. Each is a free quasi-experiment if you log the score and the threshold. The item ranked $K$ vs the item ranked $K+1$ has nearly identical score but very different exposure; the jump in downstream outcomes estimates the causal effect of the slot, cleaner than any position-bias model trained on observational clicks. Caveat: rank is a discrete running variable and neighbours compete for the same attention, so compare score-based cutoffs when possible.

```mermaid
flowchart LR
    A[Log score and threshold] --> B[Keep units within bandwidth h]
    B --> C[Density test at cutoff]
    C -->|no pile-up| D[Local linear fit each side]
    C -->|pile-up| X[Manipulation: design invalid]
    D --> E[Jump at cutoff with robust interval]
```

The diagram is the practical RD checklist: log, restrict to the bandwidth, rule out manipulation, then fit and read the jump.

### 13. The causal effect of recommendations

**The idea in one sentence.** Much of the engagement attributed to a recommender would have happened anyway through search, direct navigation or another surface, so attributed clicks overstate incremental value.

**Building intuition.** A user about to buy a phone case sees one in "customers also bought" and clicks it. The log credits the recommender, but the user would likely have searched for a case a minute later. Recommendations are shown for items the user was likely to engage with anyway; the confounding is through user intent. Observational click-through rates therefore overstate the effect.

**The classic natural experiment.** Sharma, Hofman and Watts (2015, *Estimating the causal impact of recommendation systems from observational data*) used Amazon logs. They found focal products that received an exogenous traffic shock (for example from external media coverage) while direct traffic to the recommended product stayed flat. Then the increase in click-throughs to the recommended product is attributable to the recommendation. Their estimate: roughly three-quarters of observed recommendation click-throughs would likely have occurred without the recommendation. The exact share varies by category and is debated, but the order of magnitude has been replicated often enough that you should assume a large fraction of recommendation-attributed engagement is not incremental until shown otherwise. In numbers: if logs attribute 1,000,000 weekly purchases to recommendations, plan on something like 250,000 being incremental.

**The cleaner modern answers.**

- Holdouts: a small percentage of users or sessions with recommendations replaced by a popularity baseline or removed (see [Chapter 01](./01_probability_statistics_and_experimentation.md) for long-running holdouts).
- Surface-level switchback or geo experiments.
- RD on slot cutoffs (previous section).

Any of these produces numbers that are smaller than attributed engagement and far more useful for investment decisions.

### 14. Training on logged data: deconfounded recommenders

**The idea in one sentence.** A recommender trained on logged interactions learns $P(\text{click} \mid \text{exposed}, u, i)$ under the old policy's exposure distribution, confounded by whatever drove exposure, so you must correct for how items were chosen to be shown.

**Building intuition.** If the old policy showed horror films mostly to horror fans, the logs say horror films get clicked a lot, but only among people pre-selected to like them. A new model trained naively learns "horror is popular" and over-recommends it. This feedback loop is the cause-and-effect chain below.

```mermaid
flowchart LR
    A[Old policy picks exposures] --> B[Logged clicks on exposed items only]
    B --> C[New model trained on logs]
    C --> D[New policy repeats old exposure bias]
    D --> A
    E[Fix: propensity weights, exposure model, or random slice] -.-> C
```

Families of fixes:

- **Propensity-weighted training.** Weight each logged interaction by $1/P(\text{exposure} \mid u, i)$, where $u$ is the user and $i$ the item (Schnabel et al., 2016, *Recommendations as treatments*). An item shown to a user with probability 0.05 counts 20 times; one shown with probability 0.5 counts twice. This needs exposure propensities: logged by the serving policy if it is stochastic, otherwise estimated, with the usual overlap problems. Doubly robust variants combine an imputation model of missing ratings with propensity weighting.
- **Exposure modelling / substitute confounders.** Wang, Liang, Charlin and Blei (2020, *Causal inference for recommender systems*) proposed the deconfounded recommender: fit a model of which items each user is exposed to (for example Poisson factorisation of the exposure matrix), use its fitted exposure as a substitute for unobserved confounders, and condition the outcome model on it. It inherits the logic of the deconfounder for multiple causes. That framework is debated in the literature on whether a substitute confounder can be identified without further assumptions, so treat it as a useful regulariser against exposure bias rather than a guarantee of causal identification.
- **Randomised exploration data.** A small uniformly random or epsilon-greedy slice gives unbiased data for evaluation and debiasing (for example as a teacher or as a correction set). The most robust fix, and the one most often vetoed for its short-term cost.

See [Reinforcement learning for recommendation](./26_reinforcement_learning_for_recommendation.md) and [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md) for the sample-selection-bias version in conversion modelling.

### 15. Long-term effects via surrogates

**The idea in one sentence.** Experiments run two weeks, but the outcome that matters (12-month retention, lifetime value) arrives after the decision, so predict the long-term outcome from many short-term signals and measure the experiment's effect on that prediction.

**Building intuition.** From years of history you know how week-two sessions, saves, consumption diversity and subscriptions relate to 12-month retention. Fit that relationship once. In a new two-week experiment, feed each user's short-term signals into it; the difference in predicted retention between arms is your estimate of the long-term effect.

The **surrogate index** (Athey, Chetty, Imbens and Kang, 2019, *The surrogate index: combining short-term proxies to estimate long-term treatment effects more rapidly and precisely*) learns, from historical observational data,

$$
h(S) = \mathbb{E}[Y_{\text{long}} \mid S, X],
$$

where $S$ is a vector of short-term outcomes (sessions, diversity of consumption, subscriptions, saves), $X$ are pre-treatment covariates and $Y_{\text{long}}$ is the long-term outcome. In a new experiment, the effect on $h(S)$ estimates the long-term effect.

**Worked example.** Suppose the fitted index is $h = 0.40 + 0.02 \times \text{weekly sessions} + 0.05 \times \text{saves}$ (retention probability). Control averages 5 sessions and 1 save: $h = 0.40 + 0.10 + 0.05 = 0.55$. Treatment averages 5.5 sessions and 1.2 saves: $h = 0.40 + 0.11 + 0.06 = 0.57$. The predicted long-term effect is +2 retention points, available in two weeks rather than twelve months.

```mermaid
flowchart LR
    subgraph Historical
        H1[Short-term surrogates S] --> H2[Fit index h of S and X]
        H3[Observed long-term outcome] --> H2
    end
    subgraph NewExperiment
        E1[Treatment vs control] --> E2[Surrogates S after two weeks]
        E2 --> E3[Apply h]
        E3 --> E4[Estimated long-term effect]
    end
    H2 --> E3
```

The diagram shows the two phases: learn the index on history, then apply it to a fresh experiment. It works under two assumptions:

1. **Surrogacy:** treatment is independent of the long-term outcome given the surrogates (all of the treatment's effect flows through $S$).
2. **Comparability:** the relation between $S$ and $Y_{\text{long}}$ is the same in the historical data and in the experiment.

**Where it breaks.** Surrogacy is more plausible with many surrogates than with one, which is the point of the index. It fails when the treatment changes a pathway the surrogates do not measure: a notification change that lifts week-two sessions but erodes trust, or a clickbait ranking that lifts clicks but not satisfaction. Validate on past experiments that ran long enough: does the surrogate-predicted effect match the realised 6-month effect across, say, 30 historical launches? Chapter 21 ([Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md)) covers the metric-design side.

### 16. Sensitivity analysis and E-values

**The idea in one sentence.** Every observational estimate rests on "no unmeasured confounding", so report how strong a hidden confounder would have to be to explain the effect away.

**Building intuition.** You find that users who enable notifications are 1.3 times as likely to be retained, after adjusting for observed covariates. A sceptic says "engaged users enable notifications". Rather than argue, you compute the confounder strength needed to erase the 1.3 and ask whether anything plausible is that strong.

The **E-value** (VanderWeele and Ding, 2017) for an observed risk ratio $RR > 1$:

$$
E = RR + \sqrt{RR\,(RR - 1)}.
$$

Here $RR$ is the adjusted risk ratio of the outcome between treated and untreated. $E$ is the minimum strength of association, on the risk-ratio scale, that an unmeasured confounder would need with both treatment and outcome, conditional on measured covariates, to fully explain away the estimate.

**Worked numbers.**

- For $RR = 1.3$: $E = 1.3 + \sqrt{1.3 \times 0.3} = 1.3 + \sqrt{0.39} \approx 1.92$.
- For $RR = 2$: $E = 2 + \sqrt{2} \approx 3.41$.
- Compute it for the confidence limit closest to 1 too. If the interval for $RR = 1.3$ has lower limit 1.1, its E-value is $1.1 + \sqrt{0.11} \approx 1.43$, a much weaker defence.

**Benchmark against measured covariates.** If the strongest observed confounder (say, prior-month activity) has a risk ratio of 3 with both treatment and outcome, an E-value of 1.9 is not reassuring: an unmeasured confounder only two-thirds as strong as one you already know about would erase the effect.

**For continuous outcomes and regression**, use the omitted-variable-bias framework of Cinelli and Hazlett (2020), which expresses robustness as the partial $R^2$ a confounder would need (the share of residual variance in treatment and outcome it would have to explain).

### 17. Choosing a design

**The idea in one sentence.** Pick the design that leans on the most defensible assumption available, preferring randomisation and natural experiments over statistical adjustment.

**Building intuition.** Each question below asks whether the world handed you something close to a coin flip. If it did, use it; only when every door is closed do you fall back on adjusting for observed covariates and then stress-testing that adjustment. The decision tree below walks through the questions in order.

```mermaid
flowchart TD
  Q[Causal question] --> A{Can you randomise the treatment}
  A -->|yes| X[A/B test - Chapter 01]
  A -->|no| B{Can you randomise something that moves it}
  B -->|yes| IV[Encouragement design - IV]
  B -->|no| C{Assignment by a threshold}
  C -->|yes| RD[Regression discontinuity]
  C -->|no| D{Change at a known time for some units}
  D -->|many units| DID[Difference in differences]
  D -->|one or few units| SC[Synthetic control]
  D -->|no| E[Adjustment - AIPW or DML plus sensitivity analysis]
```

The order is deliberate: each step down trades a design-based assumption for a modelling assumption. Selection-on-observables is last because it is the easiest to run and the hardest to defend.

| Design | Key assumption | Estimand | Section |
|---|---|---|---|
| A/B test | Randomisation, SUTVA | ATE | [Chapter 01](./01_probability_statistics_and_experimentation.md) |
| IV / encouragement | Exclusion, monotonicity | LATE on compliers | 9 |
| Regression discontinuity | No manipulation, continuity at cutoff | Effect at the cutoff | 12 |
| Difference-in-differences | Parallel trends | ATT | 10 |
| Synthetic control | Pre-period fit carries over | Effect on the treated unit | 11 |
| AIPW / DML | Unconfoundedness, overlap | ATE or ATT | 5, 6, 16 |

### Key takeaways

- Start with the estimand (ATE, ATT, LATE, CATE) and the identifying assumption; the estimator comes last, and no model size fixes a confounding problem.
- Draw the DAG: adjust for confounders on backdoor paths, never for colliders or mediators, and use backdoor or front-door formulas by hand.
- Propensity methods need overlap, calibration and balance, not AUC; check effective sample size and say when trimming changes the estimand.
- AIPW and cross-fitted DML let you use flexible ML for nuisances with valid intervals, because their bias is a product of two model errors.
- For targeting, estimate CATE or uplift (DR-learner, R-learner, causal forests), validate on randomised holdouts with Qini curves, and treat only where $\tau(x) \cdot v > c$.
- Prefer design-based quasi-experiments: an A/B test as an instrument, cutoffs for RD, staggered launches for modern DiD, synthetic control for single markets.
- Assume much recommendation-attributed engagement is not incremental, debias training on logged data, and use validated surrogate indices for long-term effects.
- Always finish observational claims with sensitivity analysis: E-values or partial $R^2$, benchmarked against the strongest measured confounder.

## Question bank

Eighteen questions, ordered from identification fundamentals to organisation-level strategy. Interviewers: always ask for the estimand and the identifying assumption before letting a candidate name an estimator.

### Foundations

#### Q30.1 — Potential outcomes and SUTVA in a marketplace
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Define the average treatment effect in potential-outcomes notation. Then tell me which identifying assumption is most likely to fail if we randomise a 20% discount across buyers in a two-sided marketplace, and what you would do about it.

**Listen for:**

- Correct notation: $Y(1)$, $Y(0)$, observed outcome as a switch, ATE vs ATT
- The three assumptions: SUTVA/consistency, unconfoundedness, overlap
- Interference via shared supply identified as the SUTVA failure, with direction of bias
- Cluster, geo or switchback designs, or two-sided randomisation, as remedies

<details markdown="1">
<summary>Model answer</summary>

Each buyer $i$ has potential outcomes $Y_i(1)$ (purchases with discount) and $Y_i(0)$ (without). We observe $Y_i = T_i Y_i(1) + (1 - T_i) Y_i(0)$. The ATE is $\mathbb{E}[Y(1) - Y(0)]$, the effect of moving everyone from no discount to discount. Identification needs consistency/SUTVA (one version of treatment, no interference), unconfoundedness (true by randomisation) and overlap (true at 20/80).

The failure is SUTVA. Treated buyers compete with control buyers for the same finite inventory (rooms, drivers, limited stock). Discounted buyers book the scarce units, so control buyers find less supply and book less. The A/B difference then combines the true effect with cannibalisation: treated purchases rise partly at control's expense, so the measured lift overstates the global effect. In the extreme where supply is fixed, the global effect on total bookings is near zero while the A/B test shows a healthy lift. The estimand you actually care about, the effect of discounting everyone versus no one, is not $\mathbb{E}[Y \mid T=1] - \mathbb{E}[Y \mid T=0]$ in this design.

Remedies, in order of preference: randomise at a level where interference is mostly contained (city or market clusters; accept fewer units and wider intervals), switchback designs that alternate treatment over time within a market with washout periods, or two-sided randomisation that varies both buyer and supply treatment to measure the bias. When only a handful of markets can be treated, synthetic control or DiD at market level. A practical diagnostic: run the user-level test at two different treatment fractions (say 5% and 50%); if the measured per-user lift shrinks as the fraction grows, interference is material.

</details>

**Follow-ups:**

- What other forms of SUTVA violation exist in a recommender A/B test? (Shared model training on pooled logs; ads budget pacing; social spillover; multiple versions of treatment.)
- How would you size a geo experiment with 40 markets? (Market-level variance dominates; use pre-period CUPED-style adjustment and power on the market count.)

**Red flags:**

- Says randomisation solves everything.
- Cannot state the direction of the bias.

#### Q30.2 — Confounders, colliders and mediators in recommendation
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Draw a causal graph for "does being recommended cause a user to click an item". Give me one confounder, one collider and one mediator from a real recommender, and say what goes wrong if you adjust for each.

**Listen for:**

- Popularity (or predicted relevance, user intent) as confounder of recommendation and click
- Exposure or "appears in training logs" as a collider
- Click or dwell as mediator toward purchase or retention
- Precise statement of what adjustment does at each junction

<details markdown="1">
<summary>Model answer</summary>

A minimal graph: item popularity $P$ and user interest $U$ cause both recommendation $R$ and click $C$; $R$ causes exposure $E$; $E$ and $U$ cause $C$; click causes downstream purchase or retention.

**Confounder: popularity.** The ranker learned that popular items get clicks, so it recommends them; popular items are also clicked more for reasons that have nothing to do with being recommended. $R \leftarrow P \to C$ is an open backdoor path. Not adjusting for $P$ overstates the effect of recommendation. Adjusting (stratifying by popularity decile, or including it in a propensity model) blocks the path. The bigger confounder is user intent, which is largely unobserved: users recommended an item they were already about to search for. That is why observational estimates of recommendation effects remain biased even after adjusting for popularity.

**Collider: exposure in the logs.** The dataset only contains impressions. Exposure is caused by the ranker (driven by predicted relevance) and by user behaviour (users who scroll deep see tail items). Conditioning on exposure, i.e. training only on impressed items, makes tail items look better than they are: the tail items in the logs were mostly seen by heavy, exploratory users with high base CTR. Adjusting for a collider manufactures association; here it is built into the data, and the fix is propensity weighting of logged exposures or randomised exposure data, not more features.

**Mediator: the click.** For the effect of recommendation on purchase, $R \to C \to \text{purchase}$ is part of the effect. Conditioning on click ("among users who clicked, did recommended items convert better?") removes the mediated part and, because click is also caused by unobserved intent, opens a collider path $R \to C \leftarrow U \to \text{purchase}$. The resulting estimate can have either sign. This is the causal reading of the sample selection bias in CVR modelling discussed in [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md).

</details>

**Follow-ups:**

- Give an example of M-bias in this setting. (A pre-treatment variable like "user followed the creator" caused by two independent latent factors, one driving recommendation and one driving clicks.)
- Can you test your DAG? (Only its implied conditional independences; missing arrows are assumptions.)

**Red flags:**

- "Add all features to the model and the bias goes away."
- Confuses collider with confounder.

#### Q30.3 — Backdoor adjustment by hand
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Editors manually boosted some items. Head items: boosted CTR 5.0% on 8,000 items, unboosted 4.5% on 2,000. Tail items: boosted 1.2% on 2,000, unboosted 1.0% on 8,000. What is the naive effect of boosting, what is the adjusted ATE and ATT, and what assumption makes the adjusted number causal?

**Listen for:**

- Naive pooled comparison computed correctly (4.24% vs 1.70%)
- Recognises Simpson's-paradox style confounding by popularity
- Backdoor formula applied with the right weights for ATE vs ATT
- States conditional ignorability given popularity tier, and its weakness with only two strata

<details markdown="1">
<summary>Model answer</summary>

Naive: boosted CTR $= (0.05 \cdot 8000 + 0.012 \cdot 2000)/10000 = 4.24\%$; unboosted $= (0.045 \cdot 2000 + 0.01 \cdot 8000)/10000 = 1.70\%$. Naive lift $+2.54$ points, a 2.5x ratio.

Editors chose head items, which have higher CTR regardless. Popularity tier $Z$ satisfies the backdoor criterion if it is the only common cause. Then

$$
\mathbb{E}[Y \mid do(T=t)] = \sum_z \mathbb{E}[Y \mid T=t, Z=z]\, P(Z=z).
$$

Population mix: 10,000 head and 10,000 tail items, so 50/50. Adjusted boosted CTR $= 0.5 \cdot 5.0 + 0.5 \cdot 1.2 = 3.10\%$, unboosted $= 0.5 \cdot 4.5 + 0.5 \cdot 1.0 = 2.75\%$, ATE $= +0.35$ points. ATT uses the boosted mix (80% head): $0.8 \cdot 0.5 + 0.2 \cdot 0.2 = +0.44$ points. The ATT is larger because boosting helps head items more and editors boosted head items. Roughly 85% of the naive effect was confounding.

Causal reading requires conditional ignorability: within a popularity tier, editors' choice is unrelated to potential CTR. Two coarse tiers almost certainly do not achieve that: editors pick items they believe are good, and their judgement is correlated with CTR within tiers. Next steps: finer adjustment (continuous prior CTR, age, category) via AIPW; a sensitivity analysis; and the real fix, randomising boosting among editor-eligible items for a week.

</details>

**Follow-ups:**

- Which weights would you use if the decision is "should we boost all tail items"? (The tail-stratum effect, +0.2 points: the estimand follows the decision.)
- How would the answer change if boosting also increased the item's popularity tier over the period? (Tier becomes a mediator; adjust only for pre-treatment popularity.)

**Red flags:**

- Averages the two stratum lifts without thinking about which population.
- Adjusts for post-treatment popularity.

#### Q30.4 — Propensity scores, IPW and overlap
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Write the IPW estimator of the ATE and explain why it works. Your propensity model for "user received a retention offer" has AUC 0.97 and some propensities below 0.005. What do you do?

**Listen for:**

- IPW formula and the one-line unbiasedness argument
- Recognises near-violation of overlap, not a model-quality win
- Quantifies variance via effective sample size
- Trimming or overlap weights with explicit change of estimand; Hajek normalisation; AIPW

<details markdown="1">
<summary>Model answer</summary>

$\hat\tau_{\text{IPW}} = \frac1n \sum_i \big[T_i Y_i / e(X_i) - (1-T_i) Y_i / (1 - e(X_i))\big]$. Why it works: by iterated expectations and unconfoundedness,

$$
\mathbb{E}\!\left[\frac{T Y}{e(X)}\right] = \mathbb{E}\!\left[\frac{\mathbb{E}[T \mid X]\,\mathbb{E}[Y(1) \mid X]}{e(X)}\right] = \mathbb{E}[Y(1)],
$$

and symmetrically for control. Weighting by $1/e$ recreates a pseudo-population in which treatment is independent of $X$.

AUC 0.97 means treatment is nearly deterministic in $X$: the retention team targeted offers by a rule (e.g. predicted churn above a threshold). For many treated users there is no comparable untreated user, which is a positivity problem, not a modelling success. A treated unit with $e = 0.005$ gets weight 200; a handful of them dominate the estimate, and ESS $= (\sum w)^2/\sum w^2$ can drop to a few percent of $n$. The estimate will be unstable across bootstrap resamples and sensitive to tiny propensity miscalibration.

Actions: (1) inspect the propensity distributions by arm and describe the region of common support; (2) restrict to overlap, e.g. $e \in [0.05, 0.95]$, or use overlap weights, and state that the estimand is now the effect in the overlap population (users where targeting was ambiguous); (3) use normalised IPW or, better, cross-fitted AIPW; (4) check covariate balance after weighting; (5) if assignment was a threshold rule, switch design to regression discontinuity around the threshold, which is exactly where overlap lives; (6) propose randomising offers among users near the threshold going forward. Also drop features that predict treatment but not retention (e.g. which campaign manager owned the segment) from the propensity model: they inflate weights without reducing bias.

</details>

**Follow-ups:**

- Why is propensity matching often worse than weighting in practice? (Inefficient, discards data, discrete matching complicates inference.)
- How do you check calibration of $\hat e$ and why does it matter more than AUC? (Reliability curves by decile; weights depend on absolute values.)

**Red flags:**

- Celebrates the high AUC.
- Clips weights silently without mentioning the estimand changes.

#### Q30.5 — Simpson's paradox on the ranking dashboard
`Level: Foundations` · `Type: Math` · `Time: ~6 min`

**Ask:** A new ranker shows higher CTR than the old one on both mobile and desktop, yet the dashboard reports lower overall CTR for the new ranker. The data: old ranker, mobile 2,000 clicks / 100,000 impressions, desktop 4,000 / 50,000; new ranker, mobile 3,300 / 150,000, desktop 900 / 10,000. Explain what is happening, which number you trust, and what this has to do with causal inference.

**Listen for:**

- Computes the per-segment and pooled rates correctly and identifies the traffic-mix shift.
- Names the platform as a confounder of the ranker-to-CTR comparison (it drives both exposure share and baseline CTR).
- Asks whether the mix shift is caused by the treatment (then platform may be a mediator, and stratifying is wrong).
- Knows that in a properly randomised test the mix should be balanced, so an imbalance is itself a bug signal (SRM by segment).

<details markdown="1">
<summary>Model answer</summary>

Per segment: old mobile $2{,}000/100{,}000 = 2.0\%$, new mobile $3{,}300/150{,}000 = 2.2\%$; old desktop $4{,}000/50{,}000 = 8.0\%$, new desktop $900/10{,}000 = 9.0\%$. The new ranker wins in both strata by about 10% relative.

Pooled: old $6{,}000/150{,}000 = 4.0\%$, new $4{,}200/160{,}000 = 2.6\%$. The new ranker "loses" because 94% of its impressions are on mobile, where baseline CTR is four times lower, versus 67% for the old ranker. The pooled rate is a weighted average of segment rates with *different weights* per arm, so it compares mixes, not rankers.

Which number to trust depends on the causal graph, not on arithmetic:

- If platform is a **confounder** (for example the new ranker was shipped to mobile first, or the comparison is a before/after where desktop traffic fell for seasonal reasons), then platform affects both "which ranker served" and CTR. Adjust by standardising to a common mix:

$$
\text{CTR}_{\text{std}}(r) = \sum_{s} w_s \,\text{CTR}(r, s)
$$

  with the same weights $w_s$ for both arms. Using the old mix ($2/3, 1/3$): old $= 4.0\%$, new $= 2/3 \cdot 2.2 + 1/3 \cdot 9.0 = 4.47\%$. The new ranker is about 12% better.

- If the ranker **caused** the mix shift (say it made the mobile experience so much better that mobile sessions grew), platform is a mediator. Stratifying then blocks part of the effect you care about, and the pooled number plus a decomposition is the honest view.

In a genuine randomised A/B test, assignment is independent of platform, so per-arm mix should match up to noise. A 94% versus 67% split is a sample-ratio mismatch within a segment and the first action is to debug the assignment or logging (bot filtering applied to one arm, a client that only fetches the new ranker), not to argue about weighting.

The thing nobody tells you is that every "global" ratio metric on a dashboard is a mix-weighted average, and mix moves constantly — launches, seasonality, app-store featuring. Mature teams publish mix-standardised versions of headline ratios and show the mix itself alongside.

</details>

**Follow-ups:**

- Draw the DAG for the confounder case and the mediator case; which adjustment set does the backdoor criterion give in each?
- How would you detect this automatically across thousands of dashboard metrics?
- Why does a ratio metric like CTR need the delta method for its variance in the per-segment test?

**Red flags:**

- Declares the pooled number "the truth because it has more data".
- Always stratifies without asking whether the stratifier is downstream of the treatment.
- Does not notice that a randomised test should not exhibit this mix imbalance.

#### Q30.6 — Regression to the mean in "fix the worst queries"
`Level: Foundations` · `Type: Concept` · `Time: ~6 min`

**Ask:** A relevance team picks the 1,000 queries with the worst click-through last week, ships hand-tuned rewrites for them, and reports that their CTR rose 18% this week. Is that the effect of the rewrites? Estimate how much improvement you would expect with no intervention at all, and describe a design that measures the real effect cheaply.

**Listen for:**

- Recognises selection on an extreme, noisy outcome, so regression to the mean (RTM) is guaranteed.
- Can quantify RTM using a reliability (signal-to-total-variance) ratio.
- Proposes a randomised split of the selected queries, or at minimum a selected-but-untreated comparison group.
- Mentions seasonality or global trend as a second confound, handled by the same control group.

<details markdown="1">
<summary>Model answer</summary>

No. Selecting units because their last measurement was extreme guarantees that, on average, their next measurement is less extreme, even if nothing changes. Each query's observed CTR is true CTR plus noise: $Y_{q,t} = \mu_q + \varepsilon_{q,t}$. Picking the bottom tail of $Y_{q,t}$ over-selects queries with large negative $\varepsilon$, and next week's noise is fresh.

Under a simple normal model with between-query variance $\sigma^2_\mu$ and within-query weekly noise $\sigma^2_\varepsilon$, the expected next-week value given this week's is

$$
\mathbb{E}[Y_{q,t+1} \mid Y_{q,t}] = \bar{\mu} + \rho\,(Y_{q,t} - \bar{\mu}), \qquad \rho = \frac{\sigma^2_\mu}{\sigma^2_\mu + \sigma^2_\varepsilon}.
$$

So the expected recovery, with no treatment, is a fraction $1-\rho$ of the distance to the mean. Back-of-envelope: mean CTR 30%, selected group averaged 15%. Tail queries are usually low-volume; with a few hundred impressions a week the binomial noise is large. If week-over-week correlation of query CTR is $\rho = 0.8$, the expected next-week CTR is $30 + 0.8(15-30) = 18\%$, a 20% relative rise from 15% with zero intervention. The reported 18% lift is entirely consistent with nothing.

You can estimate $\rho$ directly from history: take the bottom 1,000 queries in any past week and look at the following week. That number is the counterfactual baseline the team should have subtracted.

The cheap correct design: take the 1,000 selected queries and randomly split them, 500 get rewrites, 500 do not. Both halves regress to the mean equally and share any seasonality, so the difference in their next-week CTR is an unbiased effect estimate. If product will not leave bad queries unfixed, stagger: fix a random half this week, the rest next week, which gives one clean week of comparison. With per-query noise this large, weight queries by impressions or use a hierarchical model so tiny queries do not dominate.

The same trap appears everywhere in search and ads: "we intervened on the advertisers with the worst ROAS", "we retrained on the segments with the highest loss", "we paged the on-call for the worst-latency shards". Any post-hoc evaluation conditioned on a bad prior measurement needs an untreated control drawn from the same selection.

</details>

**Follow-ups:**

- How does the size of the RTM effect change for head versus tail queries, and why?
- If the rewrites are deterministic rules that cannot be randomised per query, what quasi-experimental design would you use?
- How would a shrinkage estimator change which queries you select in the first place?

**Red flags:**

- Accepts a before/after comparison on an extreme-selected group.
- Explains RTM as "the queries got better over time" without the noise argument.
- Proposes comparing to all other queries, whose trajectory differs by construction.

### Depth

#### Q30.7 — Derive double robustness of AIPW
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Write the AIPW estimator for $\mathbb{E}[Y(1)]$. Prove it is consistent if either the outcome model or the propensity model is correct, and then tell me why "doubly robust" is a weaker selling point than people think.

**Listen for:**

- Correct estimator with the residual correction term
- Two-case proof via iterated expectations
- The general bias as a product of errors
- Practical caveats: both models wrong in practice, extreme weights, cross-fitting

<details markdown="1">
<summary>Model answer</summary>

$$
\hat\psi_1 = \frac1n \sum_i \left[\hat\mu_1(X_i) + \frac{T_i\,(Y_i - \hat\mu_1(X_i))}{\hat e(X_i)}\right].
$$

Take expectations with fixed (limit) nuisances $\bar\mu_1$, $\bar e$, using unconfoundedness so $\mathbb{E}[TY \mid X] = e(X)\mu_1(X)$:

$$
\mathbb{E}[\hat\psi_1] = \mathbb{E}\left[\bar\mu_1(X) + \frac{e(X)\,(\mu_1(X) - \bar\mu_1(X))}{\bar e(X)}\right].
$$

Case 1, outcome model correct, $\bar\mu_1 = \mu_1$: the correction term is zero, leaving $\mathbb{E}[\mu_1(X)] = \mathbb{E}[Y(1)]$ for any $\bar e$ bounded away from zero.

Case 2, propensity correct, $\bar e = e$: the ratio is one, so the expression is $\mathbb{E}[\bar\mu_1 + \mu_1 - \bar\mu_1] = \mathbb{E}[\mu_1(X)]$ for any $\bar\mu_1$.

In general, the bias is

$$
\mathbb{E}[\hat\psi_1] - \mathbb{E}[Y(1)] = \mathbb{E}\left[\frac{(\mu_1(X) - \bar\mu_1(X))\,(e(X) - \bar e(X))}{\bar e(X)}\right],
$$

a product of the two errors. This is the deeper property: if each model has error $n^{-1/4}$ the bias is $n^{-1/2}$, negligible relative to sampling error. That is why AIPW with flexible, cross-fitted nuisances gives valid $\sqrt{n}$ inference, and why AIPW is the efficient influence function based estimator for the ATE.

Why the label is oversold: (1) in practice neither model is exactly correct, so what matters is the product rate, not the "either" clause; (2) when both are mildly wrong, AIPW can be worse than either alone, famously shown in simulations by Kang and Schafer (2007) where small propensities amplify outcome-model error; (3) it does nothing about unmeasured confounding, which is usually the dominant bias; (4) without cross-fitting, flexible nuisance models overfit and the residuals are too small, biasing the correction. Use cross-fitting, inspect weight distributions, trim or use overlap weights, and report sensitivity analysis alongside.

</details>

**Follow-ups:**

- Where else in this book does the same estimator appear? (Doubly robust off-policy evaluation in Chapter 01: same structure, known logging propensities.)
- How do you get a confidence interval? (Variance of the per-unit influence-function values divided by $n$.)

**Red flags:**

- Thinks double robustness covers unmeasured confounding.
- Cannot write the correction term.

#### Q30.8 — Double machine learning: why orthogonalise
`Level: Senior` · `Type: Math | Coding` · `Time: ~15 min`

**Ask:** We want the effect of a continuous treatment (number of push notifications per week) on weekly sessions, controlling for 500 user features with gradient boosting. Explain why plugging a boosted-tree outcome model into a regression gives biased inference, derive the orthogonalised estimator, and sketch the code with cross-fitting.

**Listen for:**

- Regularisation bias term that scales as $n^{1/2-\varphi}$
- Residual-on-residual (Frisch-Waugh-Lovell) intuition
- Neyman orthogonality stated and checked
- Cross-fitting to remove overfitting bias
- Caveats: unconfoundedness still required; partially linear model's estimand under heterogeneity

<details markdown="1">
<summary>Model answer</summary>

Model: $Y = \theta T + g(X) + \varepsilon$, $T = m(X) + v$. Naive approach: learn $\hat g$, then $\hat\theta = \sum T_i (Y_i - \hat g(X_i)) / \sum T_i^2$. Expanding, $\sqrt n (\hat\theta - \theta)$ contains $n^{-1/2} \sum_i m(X_i)(g(X_i) - \hat g(X_i))$ divided by a constant. Regularised learners converge at $n^{-\varphi}$ with $\varphi < 1/2$, so this term grows like $n^{1/2 - \varphi}$: the estimate is not $\sqrt n$-consistent and intervals have poor coverage. Intuitively, shrinkage in $\hat g$ leaves part of $g$ in the residual, and because heavy users both get more notifications ($m$) and have more sessions ($g$), that leftover correlates with $T$.

Orthogonalised: estimate $\ell(X) = \mathbb{E}[Y \mid X]$ and $m(X) = \mathbb{E}[T \mid X]$, regress $Y - \hat\ell$ on $T - \hat m$. The score $\psi = (Y - \ell - \theta(T - m))(T - m)$ has zero derivative with respect to $\ell$ and $m$ at the truth (perturbing $\ell$ gives $-\mathbb{E}[\delta_\ell(X) v] = 0$; perturbing $m$ gives terms proportional to $\mathbb{E}[v \mid X] = 0$ and $\mathbb{E}[\varepsilon \mid X] = 0$). The remaining bias is $\approx \sqrt n \lVert \hat m - m \rVert \lVert \hat\ell - \ell \rVert$, which vanishes when both rates beat $n^{-1/4}$. Cross-fitting ensures each residual uses nuisances fitted on other data.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold


def dml_plr(y, t, X, n_folds=5, seed=0):
    """Partially linear DML: residual-on-residual regression with cross-fitting."""
    y_res = np.zeros(len(y))
    t_res = np.zeros(len(t))
    for train, test in KFold(n_folds, shuffle=True, random_state=seed).split(X):
        l_hat = GradientBoostingRegressor().fit(X[train], y[train])
        m_hat = GradientBoostingRegressor().fit(X[train], t[train])
        y_res[test] = y[test] - l_hat.predict(X[test])
        t_res[test] = t[test] - m_hat.predict(X[test])
    theta = np.sum(t_res * y_res) / np.sum(t_res ** 2)
    eps = y_res - theta * t_res
    J = np.mean(t_res ** 2)
    se = np.sqrt(np.mean((eps * t_res) ** 2) / J ** 2 / len(y))
    return theta, se


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, d = 5000, 10
    X = rng.normal(size=(n, d))
    activity = np.sin(X[:, 0]) + X[:, 1] ** 2
    t = rng.poisson(np.exp(0.3 * activity))          # heavier users get more pushes
    y = 0.5 * t + 2.0 * activity + rng.normal(size=n)
    naive = np.polyfit(t, y, 1)[0]
    theta, se = dml_plr(y, t.astype(float), X)
    print(f"naive slope={naive:.3f}  dml={theta:.3f} +/- {1.96 * se:.3f}  truth=0.5")
```

The naive slope absorbs the activity confounding and comes out well above 0.5; DML recovers approximately 0.5 with a valid interval. In production, repeat over several random splits and report the median, and check residual variance of $T$: if $m(X)$ explains 99% of treatment variance (notifications assigned by deterministic rules), $\tilde T$ is tiny and the estimate is driven by noise, the continuous-treatment version of an overlap failure.

Caveats: DML handles the statistics of high-dimensional adjustment, not identification; unmeasured confounding (a user's intent this week) still biases $\theta$. And if effects are heterogeneous, the partially linear $\theta$ is a variance-of-treatment-weighted average of local effects, not the ATE; for binary treatment use the interactive model (AIPW score) or estimate CATE with an R-learner.

</details>

**Follow-ups:**

- Why does an $n^{-1/4}$ rate suffice? (Bias is the product of two errors.)
- What is the analogue for IV? (Partially linear IV model, orthogonal score with residualised instrument.)
- How would you extend to heterogeneous effects? (R-learner: same residuals, regress with $\tau(X)$.)

**Red flags:**

- "DML removes confounding."
- Fits nuisances and evaluates residuals on the same data.

#### Q30.9 — Meta-learners and causal forests
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** You have a randomised test of a free-shipping offer, 5% treated, 95% control, 4 million users, and want per-user effects. Compare S, T, X, R and DR learners and causal forests. Which would you use and how would you know it worked?

**Listen for:**

- S-learner shrinkage to zero; T-learner variance with small treated arm
- X-learner designed for imbalanced arms; R and DR learners' orthogonality
- Honest splitting and confidence intervals in causal forests
- Validation via Qini on held-out randomised data and calibration by bucket

<details markdown="1">
<summary>Model answer</summary>

- **S-learner**: one model with treatment as a feature. Boosted trees may barely split on treatment, especially when the effect is small relative to baseline variance (free shipping lifts conversion by tenths of a point on a base of a few percent), so heterogeneity shrinks toward zero. Low variance, high bias.
- **T-learner**: separate models. The treated model trains on 200k users, the control on 3.8M. Their errors differ in structure and do not cancel; the difference shows spurious heterogeneity wherever the small model overfits. Fine when arms are balanced and large.
- **X-learner**: uses the big control model to impute counterfactuals for treated users ($D^1 = Y - \hat\mu_0$), the treated model for control users, regresses imputed effects on $X$, and blends with weights $e(x)$. With 5% treated, it leans on $\hat\tau_1$, which was built from the accurate control model. Designed for exactly this imbalance.
- **R-learner**: minimises $\sum[(Y - \hat\ell) - (T - \hat e)\tau(X)]^2$. With known $e = 0.05$ from randomisation, only $\ell$ needs estimating. Orthogonal, so errors in $\hat\ell$ enter second order. Flexible: any learner that accepts sample weights.
- **DR-learner**: regress the cross-fitted AIPW pseudo-outcome on $X$. With known propensity the pseudo-outcome is unbiased for $\tau(X)$ by construction; its variance is high for treated units ($1/0.05 = 20$x weight), so smooth the second stage.
- **Causal forest**: splits on effect heterogeneity, honest estimation, local orthogonalised moments, pointwise intervals. Strong default for tabular features.

Choice: causal forest or R/DR-learner with gradient boosting as primary, X-learner as a comparison; S and T as baselines. With 4M users, start with a few hundred well-understood features.

Validation: hold out 20% of the randomised data. Plot the Qini curve of each model; compare AUUC with bootstrap intervals; compute calibration: bucket users by predicted uplift decile and compare the predicted mean uplift with the measured difference-in-means in that decile (the measured values are unbiased because of randomisation). Run the best linear predictor test for whether predicted heterogeneity is real. Finally, the decision test: what is the expected profit of the targeting policy versus "treat all" and "treat none", with intervals? If the best model's policy cannot beat "treat all" outside the noise, report that heterogeneity is not actionable.

</details>

**Follow-ups:**

- Why can't you use per-user MSE of $\hat\tau$? (No ground truth individual effect; only aggregate validation.)
- What changes if the data are observational? (Propensity must be estimated; overlap issues; sensitivity analysis.)

**Red flags:**

- Evaluates an uplift model with AUC of response.
- Treats T-learner differences as reliable individual effects.

#### Q30.10 — Uplift modelling for coupons
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Marketing sends a 5-unit coupon to the top 10% of users ranked by a purchase-propensity model. Average order margin is 20 units. Explain why this may lose money, design an uplift-based alternative, and tell me how you would evaluate it before and after launch.

**Listen for:**

- Four response types; propensity targets sure things
- Profit formula that charges coupon cost on all redemptions, not just incremental ones
- Randomised training data, meta-learner or causal forest, Qini evaluation
- Budget-constrained policy, negative uplift handling, ongoing holdout

<details markdown="1">
<summary>Model answer</summary>

A propensity model ranks by $P(\text{buy} \mid \text{treated})$ or worse $P(\text{buy})$, which is dominated by sure things: loyal users who would have bought anyway and now redeem a coupon. Per targeted user, expected profit is

$$
\pi(x) = v\,\tau(x) - c\,p_T(x),
$$

with $v = 20$ the margin, $\tau(x)$ the uplift in purchase probability, $c = 5$ the coupon value and $p_T(x)$ the redemption probability when treated. Suppose the propensity top decile buys at 30% with coupon and 28% without: $\pi = 20 \cdot 0.02 - 5 \cdot 0.30 = -1.10$ per user. An uplift-ranked decile with 12% vs 6%: $\pi = 20 \cdot 0.06 - 5 \cdot 0.12 = +0.60$. Same budget, opposite sign.

Design:

1. **Data.** Run a randomised campaign: e.g. 50% of eligible users get the coupon, stratified by the old propensity score so all segments have both arms. Without randomisation, past campaigns targeted high-propensity users and you have no overlap there.
2. **Model.** Estimate $\tau(x)$ and $p_T(x)$; a causal forest or DR-learner for $\tau$, a classifier for $p_T$. Rank by $\hat\pi(x)$, not by $\hat\tau(x)$, because coupon cost depends on redemption.
3. **Evaluation offline.** On a held-out randomised split, Qini and uplift curves for $\hat\tau$, plus a profit curve: cumulative $\sum \hat\pi$ realised via difference in means within the top $k$ fraction. Choose the cutoff where marginal profit crosses zero or the budget binds. Check calibration by decile.
4. **Negative uplift.** Sleeping dogs exist for some offers (users who think "why are they discounting, is it worse?" or subscription users reminded of an expense). Never treat them; report their share.
5. **Launch.** Policy A/B: uplift policy vs propensity policy vs no coupons, measuring incremental margin per user. Keep a permanent 5 to 10% random-treatment slice to refresh training data, because once you target by uplift, future data lose overlap.

Production traps: coupon effects decay and users learn to wait for coupons (a long-term effect the two-week test misses; measure with a long-running holdout); cross-campaign interference when users receive several offers; and Qini curves with wide intervals at small $k$, so do not overfit the cutoff.

</details>

**Follow-ups:**

- How do you handle multiple treatments (5, 10, 15 unit coupons)? (Multi-arm CATE, choose arm maximising $\hat\pi$; needs randomisation over arms.)
- What if the outcome is 90-day spend, not purchase? (Heavy tails; trimmed or log outcomes, more data, surrogate outcomes.)

**Red flags:**

- Treats response-model AUC as evidence of targeting quality.
- Computes profit using only incremental redemptions.

#### Q30.11 — A/B test as an instrument
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** A ranking experiment promoting podcasts raised the share of users who listened to a podcast from 20% to 26%, and 90-day retention from 70.0% to 70.3%, with 1M users per arm. Leadership asks: "what is the retention value of getting a user to listen to podcasts?" Estimate it, give an interval, and tell me why the number might be wrong.

**Listen for:**

- Wald estimator: ITT over first stage
- LATE for compliers, not ATE for all listeners
- Standard error scaling through the first stage
- Exclusion restriction threats specific to ranking changes; monotonicity

<details markdown="1">
<summary>Model answer</summary>

Instrument $Z$ = experiment arm, treatment $D$ = listened to a podcast, outcome $Y$ = retained at 90 days. Randomisation gives independence; relevance is a 6-point first stage.

$$
\hat\tau_{\text{IV}} = \frac{0.703 - 0.700}{0.26 - 0.20} = \frac{0.003}{0.06} = 0.05.
$$

Users induced to listen by the ranking change are about 5 points more likely to be retained.

Interval: the ITT standard error is $\sqrt{2 \cdot 0.21 / 10^6} \approx 0.00065$ (0.065 points), so the ITT is $0.30 \pm 0.13$ points. The first stage is very precisely estimated (F-statistic in the thousands), so the IV standard error is approximately $0.00065 / 0.06 \approx 0.011$: an estimate of $5 \pm 2.1$ points. Dividing by a small first stage magnifies noise; with a 1-point first stage the same ITT would give an interval of about $\pm 13$ points.

What it means: a LATE for compliers, users who listen only when podcasts are promoted. Not the effect for always-takers (podcast fans) or never-takers. Compliers are marginal users, so the number is the right one for "should we push more podcasts to marginal users" and the wrong one for "what are podcast fans worth".

Why it might be wrong:

- **Exclusion.** The ranking change also displaced music or other content, and changed the feed's freshness and diversity. Those affect retention directly, not through listening. The IV attributes everything to podcasts. Mitigation: design the experiment so the displaced content is neutral, or check that other consumption did not change materially.
- **Treatment definition.** "Listened" bundles one 30-second play with habitual listening; the IV attributes the effect to the binary first stage. Use dose (hours) with 2SLS, with the same caveats.
- **Monotonicity.** Could promotion make some users less likely to listen (annoyance)? Usually plausible to assume away, but check subgroups with negative first stages.
- **SUTVA.** Shared model retraining on pooled logs.

Present it as: "for users at the margin of listening, inducing a listen is associated with about 5 retention points, plausible range 3 to 7, assuming the promotion affected retention only through listening."

</details>

**Follow-ups:**

- How do you characterise compliers if you cannot identify them individually? (Complier covariate means via the Abadie kappa weighting; compare to always-takers.)
- What if you have 30 past ranking experiments that each moved podcast listening differently? (Many-instrument IV or meta-analysis across experiments; watch for weak-instrument bias and heterogeneous exclusion violations.)

**Red flags:**

- Compares retention of listeners vs non-listeners within the treatment arm.
- Reports the IV number as the effect for all listeners.

#### Q30.12 — Difference-in-differences with staggered rollout
`Level: Senior` · `Type: Math | Debugging` · `Time: ~12 min`

**Ask:** A new search ranker rolled out to 12 countries over 6 months for legal reasons, no holdout. The analyst ran a two-way fixed effects regression and got a negative effect on conversions, while each country's own before/after looks positive. What is going on and how would you redo the analysis?

**Listen for:**

- Parallel trends assumption, scale dependence
- TWFE with staggered timing and dynamic effects: forbidden comparisons and negative weights
- Modern estimators comparing to not-yet-treated or never-treated units; event-study plots
- Inference with few clusters; confounding launch-time events

<details markdown="1">
<summary>Model answer</summary>

DiD identifies the effect under parallel trends: absent treatment, treated and comparison units would have moved together. With two groups and two periods, $\hat\tau = \Delta_{\text{treat}} - \Delta_{\text{ctrl}}$.

With staggered adoption, the TWFE coefficient is a weighted average of all two-by-two DiDs, including ones that use already-treated countries as controls for later-treated ones (Goodman-Bacon, 2021). If the effect grows over time (ranker adapts, users learn), the early country's outcome is rising because of treatment; using it as a control for a later country subtracts that growth, and the comparison can turn negative. Some weights are negative, so a uniformly positive effect can yield a negative TWFE coefficient. That matches the symptom exactly.

Redo:

1. **Event-study by cohort.** For each adoption cohort, estimate effects at each relative time $k = -6, \dots, +6$ months against never-treated or not-yet-treated countries (Callaway and Sant'Anna, 2021; Sun and Abraham, 2021). Leads should be near zero; lags show dynamics.
2. **Aggregate** cohort-time effects with explicit, positive weights (e.g. by country traffic).
3. **Parallel trends on the right scale.** Country sizes differ by 10x; parallel trends in levels and in logs are different assumptions. Example: country A goes 100 to 110 while controls go 80 to 84. Additive DiD is $+6$; under multiplicative trends (controls grew 5%), the counterfactual is 105 and the effect is $+5$. Choose the scale where pre-trends look parallel, usually logs for conversion counts.
4. **Concurrent shocks.** Legal launch dates often coincide with other compliance changes (consent banners, which depress tracked conversions). Check placebo outcomes that the ranker should not affect but the banner would (e.g. conversions from non-search traffic).
5. **Inference.** 12 clusters: clustered standard errors are too small; use wild cluster bootstrap or randomisation inference over adoption dates. Expect a wide interval and say so.
6. **Also** use within-country variation if any exists, such as query segments the new ranker does not touch, as a within-country control (triple differences).

</details>

**Follow-ups:**

- What would a violated pre-trend look like and what then? (Non-zero leads; consider synthetic control per country or a trend-adjusted design with honest sensitivity bounds.)
- When is TWFE fine? (Single adoption date, or homogeneous, constant effects.)

**Red flags:**

- Trusts TWFE with staggered timing without question.
- Tests pre-trends with one p-value and declares victory.

#### Q30.13 — Switchback experiments for a marketplace ranking change
`Level: Senior` · `Type: Design | Math` · `Time: ~12 min`

**Ask:** You own ranking for a food-delivery marketplace. A new ranker shifts orders towards faster-prep restaurants, which changes courier supply and wait times for everyone in the city. A user-level A/B test is contaminated. Design a switchback experiment: choose the randomisation unit, the window length, how you handle carryover, and how you compute the variance. Give rough numbers for how many city-hours you need.

**Listen for:**

- Explains why user randomisation is biased here (shared courier supply, interference through the market).
- Randomises city-by-time-window, with window length tied to the carryover timescale.
- Drops or down-weights burn-in periods after each switch.
- Variance at the cluster (city-window) level, not the order level; aware of autocorrelation between adjacent windows.
- Does a power calculation in terms of number of windows, not number of orders.

<details markdown="1">
<summary>Model answer</summary>

**Why not user-level.** Treated users get orders routed to fast-prep restaurants; this frees couriers who then serve control users faster. Control outcomes are affected by treatment, so SUTVA fails and the naive difference typically overstates the effect (treatment "borrows" capacity from control). At 50/50 the market is half-treated, which is neither the all-treatment nor the all-control world you want to compare.

**Unit.** Randomise (city, time window). Within a window the whole city is in one arm, so the market equilibrates under one policy. Global effects are then measured as a contrast between all-treated and all-control market states.

**Window length.** Must exceed the carryover timescale: an order placed under arm A is delivered 30-45 minutes later, and courier positions reflect the previous policy for roughly one delivery cycle. Windows of 30 minutes are too short; 1-2 hours is typical. Shorter windows give more units (more power) but more carryover; longer windows give clean equilibria but fewer units and confounding with time-of-day.

**Carryover.** Discard a burn-in at the start of every window (say the first 20-30 minutes of a 2-hour window), or include the previous window's arm as a covariate. Use a randomisation scheme balanced over hour-of-day and day-of-week, e.g. stratify so each city gets each arm equally often per hour slot across the test.

**Estimator and variance.** Treat each city-window $j$ as one observation with outcome $\bar{Y}_j$ (e.g. mean delivery time, orders per active user). Estimate

$$
\hat{\tau} = \frac{1}{n_1}\sum_{j \in T}\bar{Y}_j - \frac{1}{n_0}\sum_{j \in C}\bar{Y}_j,
$$

better with a regression including city and hour-of-week fixed effects, which removes most of the variance. Standard errors should be clustered by city, or computed by randomisation inference (re-draw the assignment schedule thousands of times and recompute $\hat{\tau}$), because adjacent windows are autocorrelated.

**Back-of-envelope power.** Suppose after fixed effects the residual standard deviation of window-level mean delivery time is 3 minutes, and you want to detect a 0.5-minute change at 80% power and 5% two-sided. Required windows per arm:

$$
n \approx \frac{2(z_{0.975}+z_{0.8})^2\sigma^2}{\delta^2} = \frac{2 \cdot 7.85 \cdot 9}{0.25} \approx 565.
$$

So about 1,130 city-windows. With 10 cities, 2-hour windows and 8 active hours a day that is 40 windows a day, so roughly four weeks. Ten times as many orders would barely help; the unit count is what matters.

**What you lose.** Switchbacks measure short-run equilibrium effects. Effects that need days to emerge, such as restaurants adjusting prep or couriers changing shift choices, are invisible. Complement with a geo-level or synthetic-control rollout for long-run effects.

</details>

**Follow-ups:**

- How would you detect that your window is too short from the data itself?
- When would you prefer a two-sided randomisation (randomise both buyers and sellers) instead?
- How do you combine switchback results with the user-level A/B to estimate the interference bias?

**Red flags:**

- Computes standard errors at the order level.
- Picks window length without reference to the delivery cycle.
- Does not account for time-of-day confounding in the schedule.

#### Q30.14 — Compute and interpret an E-value
`Level: Senior` · `Type: Math` · `Time: ~10 min`

**Ask:** An observational study finds that users who adopt saved searches are 1.5 times as likely to be retained at 90 days, with a 95% interval of 1.3 to 1.7, after adjusting for tenure, activity and platform. Product wants to push saved searches to everyone. Compute the E-value for the point estimate and the interval bound, explain what it means, and say how you would decide whether 1.5 is robust enough to act on.

**Listen for:**

- Correct formula $\text{RR} + \sqrt{\text{RR}(\text{RR}-1)}$ and the distinction between point and bound.
- Correct interpretation: the minimum strength of association an unmeasured confounder needs with both treatment and outcome to explain away the effect.
- Benchmarks against the strength of observed covariates.
- Knows the newer partial-$R^2$ approach (omitted-variable-bias bounds) for regression estimates.
- Distinguishes "effect of adopting" from "effect of pushing" (compliance, selection into adoption).

<details markdown="1">
<summary>Model answer</summary>

For a risk ratio $\text{RR} > 1$, the E-value is

$$
E = \text{RR} + \sqrt{\text{RR}\,(\text{RR}-1)}.
$$

Point estimate: $1.5 + \sqrt{1.5 \times 0.5} = 1.5 + 0.87 = 2.37$. Lower bound: $1.3 + \sqrt{1.3 \times 0.3} = 1.3 + 0.62 = 1.92$.

**Interpretation.** To fully explain away the observed 1.5, an unmeasured confounder $U$ would need to be associated with both saved-search adoption and 90-day retention by a risk ratio of at least 2.37 each, conditional on the measured covariates. To move the interval to include 1 it needs 1.92 each. Weaker confounding can still shrink the effect; the E-value is about full nullification.

**Is that a lot?** Benchmark against measured covariates. If "weekly active days in month one" has a risk ratio of 3 with retention and users in the top activity quartile are 2.5 times as likely to adopt saved searches, then a confounder as strong as a single observed engagement covariate already clears 1.92. In consumer products, latent intent ("this user is actively house-hunting") is exactly that kind of variable, poorly captured by logged features and strongly tied to both adoption and retention. So an E-value of about 2 is weak protection here. In medicine an E-value of 2 against smoking-style confounders might be reassuring; in product analytics, where self-selection is the dominant mechanism, it usually is not.

**Regression analogue.** For linear models, the omitted-variable-bias framework expresses sensitivity as the partial $R^2$ a confounder needs with treatment and outcome, and reports a "robustness value": the share of residual variance it must explain in both to drive the estimate to zero. It supports the same benchmarking, e.g. "a confounder three times as strong as tenure would be needed".

**What to do.** The decision is not "act or not" but "how much evidence to buy". Pushing saved searches is cheap to randomise: run an encouragement design (randomly prompt half of eligible users to create a saved search). This measures the effect of the prompt (the actual policy) and, via IV, the effect of adoption among compliers. If the observational 1.5 is mostly selection, the encouragement test will show it within weeks.

Also note the estimand gap: even an unconfounded 1.5 is the effect of adoption among natural adopters. Users who need a nudge are different, and the effect of pushing is almost always smaller.

</details>

**Follow-ups:**

- How do you compute an E-value when the outcome is continuous or the effect is a hazard ratio?
- Why is the E-value conservative, and what assumption about $U$ makes it so?
- How would you present this to a PM who just wants a yes or no?

**Red flags:**

- Reads a large E-value as proof of causality.
- Ignores the difference between the effect of adoption and the effect of the intervention that drives adoption.
- Cannot produce any benchmark for what "strong" confounding means in this domain.

### Staff

#### Q30.15 — Ranking cutoffs as regression discontinuity
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Our home page shows a "Top picks" carousel containing items whose ranker score exceeds 0.72. We have never run a holdout. How would you estimate the causal effect of carousel placement on an item's sales, and what would make you distrust the estimate?

**Listen for:**

- Sharp vs fuzzy RD framing; running variable is the logged score
- Local linear estimation, bandwidth choice, robust intervals
- Manipulation and density checks; covariate balance at the cutoff
- Interference between neighbouring items; locality of the estimate; score drift

<details markdown="1">
<summary>Model answer</summary>

Treatment: placement in the carousel. Running variable: ranker score $R$ for the (user, item) impression opportunity. Cutoff $c = 0.72$. If placement is deterministic given $R \ge c$, it is a sharp RD; if other rules intervene (diversity caps, capacity limits, business overrides), placement probability jumps at $c$ but not from 0 to 1, so it is a fuzzy RD and the estimate is

$$
\tau_{\text{FRD}} = \frac{\lim_{r \downarrow c}\mathbb{E}[Y \mid r] - \lim_{r \uparrow c}\mathbb{E}[Y \mid r]}{\lim_{r \downarrow c}\mathbb{E}[D \mid r] - \lim_{r \uparrow c}\mathbb{E}[D \mid r]}.
$$

Requires logging the score for every candidate, including those that did not make the cut. Many systems only log the served items; fixing that logging is often the actual project.

Estimation: local linear regression of sales (or clicks, add-to-carts in the next session) on $R - c$ on each side, triangular kernel, MSE-optimal bandwidth with bias-corrected robust intervals (rdrobust-style). Plot binned means; if the jump is not visible in the plot, do not trust the regression. Report results at half and double the bandwidth.

Validity checks:

- **Manipulation.** Can anyone move items across the cutoff? Sellers optimising listings can shift the score distribution; a hand-tuned override for promoted items creates bunching. Test for a density discontinuity at 0.72.
- **Covariate balance.** Pre-treatment characteristics (item price, prior sales, user activity) should be continuous through the cutoff.
- **Other things at 0.72.** If the same threshold also gates email recommendations, the jump bundles both.
- **Interference.** An item just above the cutoff displaces one just below it in the user's attention; part of the "effect" is diversion from other items, not net new sales. For the incremental platform effect, measure aggregate sales per user, not per item.
- **Locality.** The estimate applies to items with scores near 0.72, mid-relevance items. The effect for top-scored items may be smaller (they sell anyway) or larger.
- **Score drift.** The ranker is retrained daily; the same item's score changes. Use the score at decision time, per impression opportunity.

This is the cleanest observational evidence most recommenders have about slot value, and it is free once logging is fixed. It complements, not replaces, randomised position experiments (see [Learning to rank](./10_learning_to_rank.md) for position-bias estimation via result randomisation).

</details>

**Follow-ups:**

- Rank 10 vs rank 11 in a fixed-size carousel: is rank a valid running variable? (Discrete, determined by competitors; use score gaps, or treat as a local randomisation design with a narrow window.)
- How would you turn this into a policy recommendation about carousel size? (Effects at the cutoff tell you the marginal value of one more slot.)

**Red flags:**

- Compares items in and out of the carousel globally.
- Ignores that only served items are logged.

#### Q30.16 — How much of our engagement is incremental?
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** The recommendation team claims "recommendations drive 35% of all purchases", based on purchases attributed to clicks on recommended items. The CFO asks whether that is real. How would you answer with existing data this month and with a clean design next quarter?

**Listen for:**

- Attribution is not causation; user intent confounds
- Knowledge of natural-experiment evidence (Sharma et al., 2015) and the order of magnitude of non-incremental clicks
- Quasi-experimental options from logs: exogenous traffic shocks, RD at cutoffs, outages
- Holdout design with substitution baseline, measured at user and platform level

<details markdown="1">
<summary>Model answer</summary>

Attribution counts purchases that passed through a recommendation click. Many would have happened anyway via search, direct navigation or another surface: users click recommended items they were already looking for. Attribution therefore measures the share of purchase journeys the recommender touched, an upper bound on its causal contribution, and an inflated one because recommenders are optimised to show what users will buy.

Evidence: Sharma, Hofman and Watts (2015) used natural experiments on Amazon: focal products experiencing exogenous traffic shocks while the recommended product's direct traffic stayed flat. The increase in click-throughs to the recommended product is then caused by the recommendation. They concluded that about three-quarters of observed recommendation click-throughs would likely have happened anyway. Applied naively to our claim: perhaps 9 of the 35 points are causal. That is a prior, not an answer.

This month, from logs:

- **Shock-based estimator** like Sharma et al.: find items whose views spike exogenously (external links, press) and measure the spillover purchases to their recommended neighbours relative to neighbours' baseline.
- **RD at slot cutoffs** (Q30.15): the marginal effect of being recommended for mid-relevance items.
- **Natural outages**: periods when the recommendation service degraded to a fallback in some regions. A DiD across regions and outage windows. Beware that outages co-occur with other failures.

Next quarter, the clean design: a long-running **holdout** of 1 to 2% of users for whom recommendations are replaced by a non-personalised popularity baseline (not removed: removing changes the page layout and conflates layout with personalisation). Measure total purchases per user, not attributed purchases. The difference is the incremental value of personalisation versus a sensible default. Optionally a second holdout arm with the module removed, measuring the value of the surface itself. Run for at least 8 weeks to capture habituation. Check interference: holdout users still benefit from models trained on everyone's data, so the estimate is conservative in that direction.

Report as a range with tiers: "attributed 35%; quasi-experimental estimate 6 to 12%; holdout result due in Q2". In my experience, incremental is typically a fraction of attributed, and the gap is largest for repeat purchases and smallest for discovery of new categories, which is where to steer the roadmap.

</details>

**Follow-ups:**

- Why might the holdout under-estimate the long-run value? (Discovery effects compound; habit formation; supply-side effects like sellers listing more.)
- How would you decompose incremental value by surface? (Per-surface holdouts with factorial design, or sequential removal; watch for substitution between surfaces.)

**Red flags:**

- Defends the 35% because the attribution model is "multi-touch".
- Proposes a holdout that removes the module entirely without noting the layout confound.

#### Q30.17 — Training a recommender on its own logs
`Level: Staff` · `Type: Concept` · `Time: ~12 min`

**Ask:** Our CTR model is trained on impressions served by the previous model. Explain the causal problem, then compare three remedies: propensity weighting, the deconfounded recommender of Wang et al. (2020), and randomised exploration traffic. Which would you fund?

**Listen for:**

- Exposure as a collider / selection mechanism; feedback loops
- IPS training needs exposure propensities and overlap
- Substitute-confounder idea and its identification debate
- Randomised data as the most reliable fix and its cost; hybrid strategies

<details markdown="1">
<summary>Model answer</summary>

The model learns $P(\text{click} \mid \text{exposed}, u, i)$ where exposure was decided by the old model. Items rarely shown have little data and their observed CTR reflects the unusual users who saw them; confounders that drove exposure (popularity, the old model's beliefs, user intent) are baked into the labels. The new model inherits the old one's biases, and with daily retraining the loop amplifies popularity: head items get more exposure, more data, higher scores. Offline metrics on logged data cannot detect this, because they are computed on the same biased exposure.

**Propensity weighting.** Weight each impression by $1/\pi(i \mid u)$, the probability the serving policy exposed it (Schnabel et al., 2016). Unbiased for the full-exposure risk if propensities are correct and positive. Problems: deterministic top-$K$ ranking gives propensity near 0 or 1 for most items; weights explode; you need a stochastic serving policy or estimated propensities, which then need calibration. Self-normalised and clipped IPS trade variance for bias. Doubly robust training (imputation model plus IPS correction) is more stable.

**Deconfounded recommender (Wang, Liang, Charlin and Blei, 2020).** Model the exposure matrix (which items each user was exposed to) with a factor model; its reconstruction serves as a substitute for unobserved confounders that drove both exposure and ratings; include it in the outcome model. Appealing because it uses no propensities and no randomised data. Caveat: it relies on the multiple-causes deconfounder argument, and whether a substitute confounder identifies causal effects without further assumptions has been disputed in the literature. Treat it as a principled feature for exposure bias whose benefit must be shown on randomised evaluation data.

**Randomised exploration.** Serve a small slice (0.5 to 2% of impressions) with randomised items or randomised re-ranking within a candidate pool. Gives unbiased evaluation data and known propensities for IPS. Costs short-term engagement, typically measurable but small if the randomisation is restricted to plausible candidates (top 50 rather than the whole catalogue).

Funding: randomised exploration first, because it makes every other method verifiable; without unbiased evaluation data you cannot tell whether IPS or deconfounding helped. Then train with DR or IPS using the known propensities from a softly stochastic serving policy. Deconfounding-style exposure features are a cheap experiment once the evaluation set exists. See [Reinforcement learning for recommendation](./26_reinforcement_learning_for_recommendation.md) for the bandit framing of the same trade-off.

</details>

**Follow-ups:**

- How big must the random slice be to evaluate a CTR model at AUC precision of 0.002? (Work out from positives count; usually millions of impressions over days.)
- How does this relate to position bias? (Same structure, with position as the exposure mechanism; see Chapter 10.)

**Red flags:**

- "Just add more features" to fix selection bias.
- Claims the deconfounder is guaranteed to identify causal effects.

#### Q30.18 — Quasi-experiments when you cannot randomise
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A regulation forces us to offer a non-personalised feed by default in one country of 30 we operate in, starting next month. Legal will not let us randomise. Product wants to know the effect on engagement and ad revenue within a quarter. Design the analysis.

**Listen for:**

- Synthetic control (or synthetic DiD) with pre-period fit and donor selection
- Placebo inference and its resolution limit
- Spillovers and anticipation; concurrent shocks
- Within-country designs that complement the country-level one

<details markdown="1">
<summary>Model answer</summary>

One treated unit, 29 potential donors, a known date: synthetic control territory.

1. **Outcome and data.** Daily engagement minutes per active user and ad revenue per user, at country level, 12 to 24 months of pre-period. Use per-user normalised outcomes so a convex combination of smaller countries can match.
2. **Donor pool.** Exclude countries with their own regulatory changes or major launches in the window, and countries likely to experience spillovers (shared language markets where creators adapt content). Keep perhaps 20.
3. **Fit.** Weights $w_j \ge 0$, $\sum w_j = 1$, minimising pre-period discrepancy on the outcome trajectory and key predictors (device mix, ad load, seasonality). Inspect: pre-period RMSPE should be small relative to the expected effect. If the treated country is outside the donors' convex hull, use augmented synthetic control or synthetic DiD, which allows a level shift.
4. **Effect.** $Y_{1t} - \sum_j w_j Y_{jt}$ for each post day, cumulated over the quarter.
5. **Inference.** In-space placebos: pretend each donor was treated; compute the post/pre RMSPE ratio; the treated country's rank gives a permutation p-value, at best $1/21 \approx 0.048$ with 20 donors. In-time placebos: fake treatment dates in the pre-period should show nothing.
6. **Threats.** Anticipation (users and press hear about it before the date; check for movement in the weeks before), concurrent national events (holidays, elections), and the fact that "default non-personalised" has two parts: the share of users who opt back into personalisation, and the effect on those who do not.
7. **Complementary within-country design.** Users who opt back in vs those who do not is confounded, but the default itself is an encouragement: the fraction who end up non-personalised jumps at the date. A fuzzy RD-in-time or IV using the default change gives the effect of non-personalisation on compliers (users who would have stayed personalised under the old default). Also compare surfaces the regulation does not touch (search) as a within-country control.

Deliverable: a cumulative effect with placebo-based uncertainty, a decomposition into opt-back-in rate and per-user effect, and a statement that the estimate applies to this country's users and regulatory form. This is also a forecasting input for other jurisdictions, with explicit caveats about transportability.

</details>

**Follow-ups:**

- When would you prefer DiD over synthetic control? (Many treated units, plausible parallel trends.)
- Could you pre-register the analysis? (Yes; fix donors, outcomes and windows before launch to avoid specification search.)

**Red flags:**

- Before/after comparison in one country.
- Treats a 20-donor placebo p-value as precise.

#### Q30.19 — Long-term effects with a surrogate index
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** Ranking experiments run two weeks, but the business goal is 6-month retention. Design a surrogate index for ranking launches, and tell me how you would know when it is lying.

**Listen for:**

- Surrogate index definition and the two assumptions (surrogacy, comparability)
- Rich multi-dimensional surrogates rather than one proxy
- Validation against long-running experiments and holdouts
- Known failure modes: treatments acting through unmeasured pathways, clickbait

<details markdown="1">
<summary>Model answer</summary>

Following Athey, Chetty, Imbens and Kang (2019): from historical data, fit $h(S, X) = \mathbb{E}[Y_{\text{6m}} \mid S, X]$ where $S$ are 14-day outcomes: active days, sessions, satisfaction-weighted consumption, saves and follows, diversity of categories, negative feedback, notification opt-outs, subscriptions. In each new experiment, compute $h(S_i, X_i)$ per user and estimate the treatment effect on it with the usual A/B machinery (Chapter 01, including CUPED). The effect on the index estimates the effect on 6-month retention if:

1. **Surrogacy**: $Y_{\text{6m}} \perp T \mid S, X$. All of the treatment's effect on retention runs through the measured surrogates.
2. **Comparability**: the $S \to Y$ relation in the historical data holds in the experimental population.

Many surrogates make surrogacy more plausible. A single proxy (clicks) fails it routinely.

Lying detectors:

- **Back-testing.** Gather past experiments that ran (or kept holdouts) for 6 months; compare surrogate-predicted vs realised long-term effects. With 30 such experiments, look at sign agreement and the calibration slope. A slope well below 1 or sign flips on a class of launches is evidence of violation for that class.
- **Treatment classes.** Surrogacy fails differently by mechanism: notification volume, clickbait-prone ranking, and pricing changes act through trust, fatigue and expectations that short-term metrics do not capture. Maintain a validated-class list and require long-running holdouts for new classes.
- **Fitting the index.** $h$ is fit on observational data; if trained on data where surrogates are themselves confounded with long-run user type, it predicts well but is not causal for changes in $S$. Fitting $h$ on variation induced by past experiments (experiment arms as instruments) is more defensible.
- **Goodhart.** Once teams optimise the index, they find ways to move $S$ that do not move $Y$. Refresh and re-validate the index each half, and keep a permanent long-term holdout of shipped launches.

</details>

**Follow-ups:**

- How does this connect to choosing a north-star metric? (Chapter 21: proxy metrics validated by their causal link to long-term outcomes.)
- What if surrogates are measured with noise? (Attenuation; more surrogates and longer windows help.)

**Red flags:**

- Uses one short-term metric as a surrogate without validation.
- Cannot state the surrogacy assumption.

#### Q30.20 — Debugging an implausible synthetic-control result
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Marketing launched a new search experience in one country (Canada) and an analyst used synthetic control over 30 donor countries to estimate a 14% lift in searches per user, against an A/B estimate of 3% from an earlier pilot. Leadership wants to know which number is real. Walk me through how you would debug the synthetic control.

**Listen for:**

- Checks pre-period fit quality and its length relative to the post period.
- Inspects donor weights for implausible or extrapolated donors.
- Looks for spillover or contamination into donors, and for concurrent shocks in the treated unit.
- Runs in-space and in-time placebos and reports a permutation p-value.
- Considers whether the estimands differ (pilot ITT on a subset versus full-country rollout with marketing).

<details markdown="1">
<summary>Model answer</summary>

Synthetic control builds a weighted average of donor units, weights $w_j \ge 0$, $\sum_j w_j = 1$, chosen to match the treated unit's pre-period trajectory, and reads the post-period gap as the effect. It fails in recognisable ways. I would go through them in order of likelihood.

**1. Pre-period fit.** Plot treated versus synthetic for the whole pre-period. Compute pre-period RMSPE and compare it to the size of the claimed effect. If the pre-fit wobbles by 5-8% week to week, a 14% gap is within a few noise multiples. Also check how many pre-period points there were: with 8 weeks of pre-data and 30 donors, the optimiser overfits noise and the post-period gap is partly that overfit unwinding.

**2. Donor weights.** Print them. Red flags: one donor with weight 0.9 (you are really doing a two-country diff-in-diff), or donors that make no product sense (a country with a different language mix, or one where the product is a different app). The convex-hull constraint means if Canada's level or growth is outside all donors, the fit is achieved by matching a few noisy features rather than the outcome path. Re-fit with demeaned outcomes or an augmented synthetic control that adds a bias-correcting outcome model.

**3. Contamination and spillover.** Did the US also get part of the experience through a shared app version, or did marketing campaigns run cross-border? If donors were partially treated the gap shrinks, not grows, so it does not explain 14%. The reverse problem matters more: **concurrent shocks in the treated unit**. A national TV campaign, a holiday or a competitor outage in Canada during the launch window inflates the gap. Check the launch calendar and outcomes not plausibly affected by search UX (for example, app installs from organic store search, or traffic to unrelated surfaces). If those also jumped 10%, the effect is mostly marketing.

**4. Placebos.** In-space: re-run treating each donor as if it were treated; compute the ratio of post-period to pre-period RMSPE for each, and rank Canada. With 30 donors, the smallest achievable p-value is $1/31 \approx 0.03$. If Canada ranks 6th, $p \approx 0.2$ and the result is not distinguishable from noise. In-time: pretend the launch happened 8 weeks earlier on pre-data only; a large "effect" there signals a poor model.

**5. Estimand mismatch.** The pilot A/B measured an ITT on a random 5% of users with no marketing. The rollout is full-country with marketing, network effects (shared saved searches, social features) and novelty. Some gap is legitimate. A reasonable reconciliation: the A/B gives the product effect; the synthetic control gives product plus launch plus market-level effects, and the difference is attributable to the campaign and interference only if steps 1-4 pass.

**Typical outcome.** In practice the commonest finding is a concurrent promotion plus a short, noisy pre-period. Re-fitting with 52 weeks of pre-data, excluding the promotion weeks and using a placebo-calibrated interval tends to bring such estimates into the 3-6% range with wide intervals. Report that range, not a point.

</details>

**Follow-ups:**

- When would you prefer synthetic diff-in-diff over classic synthetic control?
- How would you design the next country launch so that this debate cannot happen again?
- Why is synthetic control fragile when the treated country is the largest or fastest-growing unit in the donor pool?

**Red flags:**

- Accepts the result because "synthetic control is the gold standard for one treated unit".
- Never looks at donor weights or pre-period fit.
- Cannot explain how to get a p-value with a single treated unit.

#### Q30.21 — Measuring ad incrementality with ghost ads
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A large advertiser says your platform's attributed conversions are mostly people who would have bought anyway. Design a conversion-lift study that measures true incrementality for their campaign inside a second-price or first-price auction. Compare PSA (public service ad) control, intent-to-treat holdout and ghost ads, and size the study.

**Listen for:**

- Randomises users, not impressions; explains the auction-selection problem in the control group.
- Knows the PSA approach is biased because PSAs win different auctions and reach different users.
- Explains ghost ads: simulate the auction for control users and log where the ad would have won.
- Understands ITT dilution and how to rescale to the effect on the treated.
- Sizes the study on conversion rate, not impressions; notes the cost of withheld impressions.

<details markdown="1">
<summary>Model answer</summary>

**The estimand.** Incremental conversions per exposed user: $\tau = \mathbb{E}[Y(1) - Y(0) \mid \text{would be exposed}]$. Attribution counts conversions after exposure, which includes $\mathbb{E}[Y(0)]$ for people already in market, often the majority for retargeting.

**Randomisation.** Randomise users (hashed ID) into treatment and control before any auction. Control users are eligible to have the campaign's ads withheld.

**Option 1, ITT holdout.** Control users never see the campaign. Compare conversions across all users in each arm. Unbiased, but diluted: if only 20% of targeted users would ever win an auction, the per-exposed effect is $\text{ITT}/0.2$, and the noise from the 80% never-exposed swamps the signal. You need roughly $1/p_{\text{exposed}}^2$ times more users for the same precision on the exposed effect.

**Option 2, PSA control.** Serve a charity ad to control users in the campaign's place. Problem: the PSA has its own bid and the ad server's pacing and targeting optimise *it* differently, so the PSA reaches different users than the campaign would have. Treated-exposed versus PSA-exposed is a comparison of different populations. Also the advertiser pays for PSA impressions.

**Option 3, ghost ads.** For control users, run the auction as normal, determine whether the campaign's ad *would have won*, log a "ghost impression", then serve the next-best ad. Now you can identify the counterfactual exposed group in control. The comparison is treated users with a real impression versus control users with a ghost impression, same selection mechanism by construction. No PSA cost; the publisher sells the slot to the runner-up. Implementation detail: the predicted-win flag must be computed identically in both arms, *before* the outcome of the real serve, otherwise you reintroduce bias; in practice, log a "would-win" bit in both arms and condition on it.

If ghost logging is imperfect, treat assignment as an instrument for exposure and use the IV (Wald) estimator, which still recovers the effect on compliers.

**Sizing.** Suppose baseline conversion among would-be-exposed users is 1% over the campaign, and you want to detect a 10% relative lift (0.1 percentage points). Per arm:

$$
n \approx \frac{2(1.96+0.84)^2 \cdot 0.01 \cdot 0.99}{0.001^2} \approx 155{,}000
$$

exposed-or-ghost-exposed users per arm. With a 90/10 split (to limit lost revenue), the control arm needs 155k ghost-exposed users, so the total is around 1.5 million exposed users. Under ITT with 20% exposure you would need about 25 times that, which is why ghost ads matter.

**Cost.** A 10% holdout withholds 10% of the advertiser's delivery. Present it as buying measurement; most advertisers accept 5-10% for a quarter, then use the measured incrementality factor to calibrate attribution and, ideally, bid on incremental value rather than attributed conversions.

**Pitfalls.** Cross-device identity (control users exposed on an unlinked device), other campaigns from the same advertiser cannibalising the measured one, and post-period carryover. Report incrementality with an interval, segmented by new versus returning customers, where the difference is often tenfold.

</details>

**Follow-ups:**

- How would you use the measured lift to change the bidding objective?
- With first-price auctions and bid shading, does ghost-ad prediction get harder? Why?
- How do you measure incrementality for a channel where you cannot randomise users, such as TV or search brand keywords?

**Red flags:**

- Randomises at the impression level after the auction.
- Thinks PSA control is unbiased.
- Ignores ITT dilution when sizing.

### Principal

#### Q30.22 — A causal measurement programme for the organisation
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You join as Principal across search, recommendations and ads. Every team reports wins in attributed engagement, the sum of claimed wins exceeds total growth, and finance no longer trusts ML numbers. Lay out a two-year programme to fix causal measurement.

**Listen for:**

- Diagnosis: attribution double-counting, non-incremental metrics, short-term bias, interference between teams' tests
- Randomisation infrastructure as the backbone: holdouts, exploration slices, logging of scores and propensities
- A tiered evidence standard and a small set of trusted methods, not a zoo
- Org design: who owns the numbers, review processes, incentives
- Concrete milestones and costs

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis.** The sum of wins exceeds growth for structural reasons: (1) attribution metrics credit every touched conversion; (2) each team's A/B test measures a local effect, but surfaces substitute for one another, so the same purchase is "won" by the search and the feed teams; (3) two-week tests miss novelty decay and long-term costs; (4) winner's curse: teams ship the experiments that crossed significance, whose estimates are biased upward; (5) observational analyses with uncheckable assumptions are presented with the same confidence as experiments.

**Year one: infrastructure and standards.**

- **Global holdouts.** A 1 to 2% user holdout per major surface (personalised ranking replaced by a defined baseline) and a cumulative launch holdout that receives none of the half's launches. These measure realised incremental value and the shrinkage from claimed to real.
- **Logging for causal work.** Log ranker scores for all candidates at thresholds, serving propensities, eligibility flags and experiment exposure. This makes RD, IPS and IV possible without new experiments, and it is cheap relative to its value.
- **Exploration slice.** A small randomised slice per surface for unbiased training and evaluation data.
- **Evidence tiers.** Tier 1: randomised experiment with pre-registered metric. Tier 2: design-based quasi-experiment (RD, IV from experiments, DiD or synthetic control with passed falsification tests). Tier 3: adjustment-based observational estimates with sensitivity analysis. Tier 4: attribution. Financial planning uses tiers 1 and 2 only.
- **Shrinkage.** Apply empirical Bayes shrinkage to launch estimates using the distribution of past effects; report shrunk numbers in roll-ups.

**Year two: long-term and portfolio.**

- **Surrogate index** for long-term outcomes, validated on the launch holdout.
- **Cross-surface accounting.** Measure total incremental value per user from the holdouts, then allocate across teams via factorial or sequential holdout designs; stop summing team claims.
- **A causal methods platform**: standard, reviewed implementations of AIPW, DML, causal forests, synthetic control, RD and staggered DiD, with built-in diagnostics (overlap plots, pre-trends, placebo tests, E-values). The goal is fewer, better-understood methods, not more.
- **Review.** A causal review board, rotating Staff scientists, for any number that goes to finance or exec reviews; lightweight and time-boxed.

**Costs and trade-offs.** Holdouts forgo perhaps 1 to 2% of the personalisation lift on 1 to 2% of users, a tiny fraction of revenue, in exchange for trusted numbers. Exploration slices cost similar amounts. The real cost is political: teams' reported wins will shrink, typically by half or more. Pre-negotiate with leadership that the new numbers reset baselines without penalising teams, and that incentive goals move to holdout-measured value.

**Milestones.** Quarter 1: logging and holdouts live. Quarter 2: first holdout readout and calibration of claimed vs realised. Quarter 4: evidence tiers mandatory in planning. Quarter 6 to 8: surrogate index validated, cross-surface allocation in place.

</details>

**Follow-ups:**

- How do you handle a VP who insists their team's attributed number goes in the board deck? (Show both with tiers; make the trade-off explicit; escalate the standard, not the person.)
- Build or buy the platform? (Buy experimentation infrastructure if mature options fit; build the causal layer close to your logging and metric definitions.)

**Red flags:**

- Proposes a new attribution model as the solution.
- No plan for incentives or politics.

#### Q30.23 — Communicating an observational causal claim to executives
`Level: Principal` · `Type: Strategy` · `Time: ~15 min`

**Ask:** An observational analysis with DML finds users who adopt our new "saved collections" feature have 30% lower churn (risk ratio 0.7), and product wants to make collections the centre of the onboarding redesign, a large investment. Present this to the CEO. How confident are you, what do you recommend, and how do you quantify robustness?

**Listen for:**

- Honest framing of selection into feature adoption
- E-value computed correctly, including for the confidence limit, and benchmarked against observed confounders
- Recommendation that pairs a decision with a test, sized to the stakes
- Communication structure: decision, number, confidence, what would change the mind

<details markdown="1">
<summary>Model answer</summary>

First the substance. Feature adopters are self-selected: engaged users adopt features and churn less. DML adjusts for measured features but not for unmeasured engagement intent. The number is a Tier 3 estimate.

**E-value.** For a protective risk ratio, invert: $RR^* = 1/0.7 \approx 1.43$. Then

$$
E = 1.43 + \sqrt{1.43 \times 0.43} \approx 1.43 + 0.78 = 2.21.
$$

An unmeasured confounder associated with both adoption and churn by a risk ratio of about 2.2 each, beyond measured covariates, could explain the whole effect. If the upper confidence limit is 0.8, its E-value is $1.25 + \sqrt{1.25 \times 0.25} \approx 1.81$. Benchmark: in our data, the measured covariate "active days last month" alone has a risk ratio near 3 with churn and with adoption. An unmeasured cousin of engagement with strength 2.2 is entirely plausible. So the robustness is weak.

**What I would tell the CEO**, in this order:

1. **Decision framing.** "Should we rebuild onboarding around collections? The evidence is promising but not decisive, and we can make it decisive in six weeks for a fraction of the build cost."
2. **The number with its tier.** "Adopters churn 30% less than similar non-adopters. That is a correlation adjusted for what we can measure. A modest unmeasured difference in user motivation could explain all of it."
3. **What we will do.** An encouragement experiment: randomise a prominent collections prompt in onboarding for 50% of new users. It raises adoption by, say, 10 points; the IV estimate gives the effect for users who adopt because we nudged them, exactly the population the redesign targets. Also measure the intent-to-treat effect on churn, which is the redesign's actual value.
4. **Decision thresholds.** "If the ITT reduction in 60-day churn is at least X, which is what the investment needs to pay back, we proceed; otherwise we reallocate." Pre-commit to it.
5. **What would change my mind.** State it now, before data arrive.

Communication principles: never present an observational point estimate without its tier; use natural frequencies ("out of 1,000 new users, about 12 fewer would churn") rather than relative risks; give a range; and separate "is it real" from "is it big enough to matter", because executives mainly need the second.

</details>

**Follow-ups:**

- The CEO says "just give me one number". (Give the decision-relevant number: expected value under the range, with the plan to resolve.)
- Encouragement shows a small ITT and a large, noisy IV estimate. What now? (Weak first stage; the redesign's value is the ITT; build only if ITT clears the bar.)

**Red flags:**

- Presents 30% as the causal effect.
- Miscomputes or cannot interpret the E-value.

#### Q30.24 — Post-mortem: the notification uplift model that backfired
`Level: Principal` · `Type: Strategy | Debugging` · `Time: ~20 min`

**Ask:** Last year a team shipped an uplift model to target push notifications. Qini on held-out data was excellent, and the launch A/B showed +1.5% sessions. Six months later, notification opt-outs had doubled and the cumulative launch holdout showed retention 0.4% lower than users without the targeting. Lead the post-mortem: what likely went wrong causally, and what do you change in process and systems?

**Listen for:**

- Short-term outcome as uplift target; surrogate failure on fatigue and opt-outs
- Interference and dynamics: treatment changes future responsiveness and the targeting data distribution
- Evaluation gaps: Qini on the wrong objective, no long-term holdout gating, no negative-uplift monitoring
- Systemic fixes: multi-outcome objectives, guardrails, holdouts, refresh with exploration

<details markdown="1">
<summary>Model answer</summary>

**What went wrong causally.**

1. **Wrong estimand.** The model estimated the effect of one notification on same-day sessions. The decision affects a stream of notifications over months. Effects are not additive: each notification depletes attention and trust, so the marginal effect of the 10th notification this week is lower and possibly negative for retention. Per-notification CATE optimised a myopic objective, a classic surrogate failure: sessions were not a valid surrogate for retention for this treatment class.
2. **Selection of the most responsive users.** Persuadables for same-day sessions are disproportionately users at risk of fatigue: they respond now and opt out later. The model concentrated volume on them.
3. **Dynamic feedback.** Once targeting changed who got notifications, the training data for refreshes came from the targeted policy: no overlap for users the model stopped notifying, and responses from heavily notified users reflected fatigue. Without an exploration slice, the model could not learn its own damage.
4. **Evaluation scope.** Qini on held-out data was computed on the same short-term outcome; it validated the model, not the decision. The two-week A/B captured the novelty upside and none of the opt-out cost, whose effect on retention appears with a lag, since an opt-out removes the channel permanently.

**What I change.**

- **Objective.** Uplift on a long-term value proxy: a surrogate index including opt-out probability, uninstall and next-30-day active days, validated on past notification experiments. Opt-out is an absorbing state; price it explicitly as the lost future value of the channel.
- **Policy, not per-message, evaluation.** Evaluate frequency caps and targeting policies as wholes, with experiments that run at least 6 to 8 weeks and guardrails on opt-outs with pre-agreed stop thresholds.
- **Holdouts.** Notification launches go into a cumulative holdout; the holdout result, not the two-week test, gates the next expansion.
- **Exploration.** A permanent randomised slice of notification decisions for training and evaluation.
- **Monitoring.** Track realised uplift by predicted decile monthly using the randomised slice; alert on decay.
- **Process.** Any targeting model on a channel with absorbing negative states requires a long-term review. Write it into the launch checklist.

The meta-lesson for the organisation: uplift modelling is policy learning, and policies change the system they are learned from. Treat it with the evaluation discipline of reinforcement learning (see [Reinforcement learning for recommendation](./26_reinforcement_learning_for_recommendation.md)), not of supervised classification.

</details>

**Follow-ups:**

- How would you estimate the value of an opt-out in currency terms? (IV or RD using random variation in notification volume; LTV difference of opted-out vs comparable users from a randomised volume experiment.)
- Who should have caught this? (Process owner for channel health; a guardrail metric review; not only the modelling team.)

**Red flags:**

- Blames the model architecture.
- Proposes a better Qini score as the fix.

#### Q30.25 — Should we keep a long-running global holdout?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your recommendation org ships about 120 launches a year, each A/B tested for two weeks and summed into an annual "impact" number of +25% engagement. Finance notices that topline engagement grew 6%. You propose a long-running global holdout: a fraction of users who receive none of the year's launches. Make the case, size it, estimate what it costs, and describe the governance that makes it survive the first quarter when someone wants their launch exempted.

**Listen for:**

- Explains why summed A/B wins overstate cumulative impact (winner's curse, novelty, interaction, cannibalisation, metric gaming).
- Sizes the holdout from the precision needed on the cumulative effect, not on individual launches.
- Quantifies the revenue cost and compares it to the value of the information.
- Addresses technical debt: maintaining old code paths, holdout users' experience, ethical issues.
- Proposes governance: who owns it, refresh cadence, exemption policy, how results feed back into launch bars.

<details markdown="1">
<summary>Model answer</summary>

**Why the sum lies.** Four mechanisms, roughly in order of size:

1. *Winner's curse.* Teams ship the launches that crossed significance. With many underpowered tests, the estimate conditional on shipping is biased upward; for tests powered at 50%, shipped effects are commonly overstated by 1.5 to 2 times.
2. *Novelty and decay.* A two-week test captures a novelty bump that fades.
3. *Non-additivity.* Launches compete for the same attention: two ranking changes that each move a user's top slot both claim the same session. Total time is bounded.
4. *Proxy drift.* Launches optimise the test metric in ways that do not compound, e.g. shifting clicks between surfaces.

A global holdout measures the thing you actually want: the cumulative, interacted, long-run effect of the year's work on the full metric tree.

**Sizing.** The cumulative effect is plausibly 3-8%. Per-user annual engagement has a coefficient of variation around 1.5. To get a ±1% (relative) 95% interval on the difference with a large treated arm, the holdout needs

$$
n_h \approx \left(\frac{1.96 \cdot 1.5}{0.01}\right)^2 \approx 86{,}000
$$

users, more after accounting for churn and with variance reduction (pre-period covariates often cut the variance in half). For a 100-million-user product, 0.5% to 1% is ample and gives segment-level reads as well. Bigger is not better: cost scales linearly with the fraction.

**Cost.** If the year's true cumulative lift is 5% and revenue tracks engagement, a 1% holdout forgoes $0.01 \times 0.05 = 0.05\%$ of revenue, averaged over the year (less, as launches arrive over time). Against that, the information re-prices the whole 120-launch portfolio: if the org learns that summed wins are inflated fourfold, it can raise launch bars, kill metric-gaming practices and redirect headcount. Small cost, large decision value.

**Engineering cost, the part people underestimate.** Holdout users need the old model, the old features and the old UI for a year. Practical design: holdout is defined at the launch-gate level (each launch checks a holdout flag and falls back), plus a frozen copy of core models. Some launches cannot be held back (security fixes, legal changes, infrastructure migrations); those are exempt by policy and listed publicly. Refresh the holdout annually with fresh users so no one is stuck on a stale product for years; consider a smaller "staggered" holdout per half-year to separate decay from accumulation.

**Governance.**

- Owned by the experimentation platform and central analytics, not by any product team, with a VP-level sponsor.
- Exemptions require written justification and are reviewed quarterly; the default answer is no.
- Results are reported at quarterly business reviews next to the summed A/B number, with the ratio ("realisation rate") tracked as a health metric of the experimentation culture.
- The realisation rate feeds back: shrink individual test estimates (empirical Bayes using the distribution of past effects), lengthen tests for surfaces with high novelty, and require holdback periods for big launches.

**Ethics and trust.** Holdout users get a worse product. That is acceptable for engagement features but not for safety, accessibility or fraud protection, which must be exempt.

The thing nobody tells you: the first year's holdout result is often embarrassing, and the political risk is to the leaders who reported the summed number. Frame it in advance as calibrating the measurement system, not auditing teams.

</details>

**Follow-ups:**

- How would you use the holdout to estimate the shrinkage factor to apply to individual launches?
- What if the holdout shows a negative cumulative effect on a guardrail like complaints?
- How do you handle network effects when holdout users interact with treated users?

**Red flags:**

- Sizes the holdout to detect individual launch effects.
- Ignores the engineering cost of maintaining old code paths.
- Treats the summed A/B number as reliable once tests are "statistically significant".

#### Q30.26 — Where LLMs help and hurt causal measurement
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Several teams want to use LLMs in the causal-measurement stack: an LLM that proposes causal graphs from metric definitions, LLM-simulated users as a "synthetic control" for experiments, LLM judges as the primary outcome in search-quality A/B tests, and an analyst copilot that writes the causal analysis. You have budget for two of these over the next two years. Which, why, and what guardrails do you insist on?

**Listen for:**

- Separates tasks where the LLM supplies *domain knowledge or labour* (useful) from tasks where it supplies *counterfactual data* (dangerous).
- Understands that LLM judges are surrogates that need validation against human or behavioural outcomes, and that they introduce their own bias that can correlate with treatment.
- Rejects simulated users as a replacement for randomisation, but may allow them for pre-screening.
- Proposes concrete guardrails: prediction-powered inference style debiasing, judge calibration sets, pre-registration.
- Frames the decision in terms of the org's measurement bottleneck.

<details markdown="1">
<summary>Model answer</summary>

Start from the bottleneck. In most search and recommendation orgs, the binding constraint on causal measurement is not estimation technique; it is (a) the cost and latency of outcome labels for quality, and (b) the scarcity of analysts who can set up a design correctly. The LLM ideas map onto these differently.

**Fund 1: LLM judges as outcome measures, with a debiasing layer.** Search-quality experiments need relevance labels on the queries each arm serves. Human raters cost money per label and take days; an LLM judge labels everything in hours. This directly increases the number of experiments you can evaluate. The risk is that the judge's error is *correlated with treatment*: if the treatment ranker was trained or tuned with a similar model, or produces longer, more fluent snippets, the judge's bias differs between arms and the difference estimate is biased. Guardrails:

- Keep a randomly sampled human-labelled subset from both arms in every experiment and estimate the effect with a prediction-powered estimator: use judge labels on everything, then correct with the mean judge-minus-human residual from the labelled subset, per arm:

$$
\hat{\theta} = \frac{1}{N}\sum_{i=1}^{N} \hat{y}_i - \frac{1}{n}\sum_{j=1}^{n}(\hat{y}_j - y_j).
$$

  This is unbiased whatever the judge's quality; a good judge just makes it more precise.
- Track judge-human agreement per slice and per experiment; alarm when it diverges between arms.
- Never use the same model family as both the judge and a component of the treatment without the human subset.

**Fund 2: analyst copilot for design and code, not conclusions.** It drafts the analysis plan (estimand, unit, design choice, power), writes the estimation code using vetted library calls (AIPW, DML, diff-in-diff with modern estimators), and runs standard diagnostics (balance, overlap, SRM, placebo tests). This attacks the analyst bottleneck. Guardrails: the copilot can only call the approved estimator library; every analysis has a pre-registered plan stored before outcome data is opened; a human signs off; the copilot must surface its diagnostics, not just a point estimate. The failure mode to prevent is a fast, fluent garden of forking paths.

**Do not fund (yet): LLM-simulated users as controls.** Simulated users encode the model's prior about behaviour, not your users' counterfactual behaviour. Their errors are systematic, unknowable without a real experiment, and correlated with exactly the novelty you are testing. Acceptable uses: pre-screening ideas or UI copy before spending real traffic, and stress-testing for safety. Never as the control arm of a decision.

**Low priority: LLM-proposed causal graphs.** Helpful as a brainstorming aid for confounder lists and to draft DAGs for analysts, and cheap enough to include in the copilot. But graph structure in product systems is mostly known from engineering (what feeds what); the hard part is unmeasured confounders, which the LLM cannot measure either. Fold it into Fund 2 rather than funding separately.

**Two-year bet.** By the end, every search-quality experiment carries LLM-judge metrics with a human calibration subset, cost per evaluated experiment is down several-fold, and the copilot handles the routine 70% of observational questions with a standard template. Success metric: experiments evaluated per quarter and the share of analyses that pass an external audit, not the number of LLM calls.

</details>

**Follow-ups:**

- How large should the human-labelled subset be relative to the judge-labelled set?
- How do you detect that the treatment has learned to please the judge?
- What would change your mind about simulated users?

**Red flags:**

- Treats LLM-simulated users as a valid counterfactual.
- Uses an LLM judge as ground truth with no human calibration.
- Chooses on novelty or demo value rather than the measurement bottleneck.

## Case study / design exercise

**Prompt.** You lead ML for an ads platform. Advertisers increasingly ask "how many of the conversions you report would have happened without my ads?", and a large retail advertiser threatens to cut spend by 40% unless you prove incrementality. You must (a) give this advertiser a credible incrementality estimate within six weeks, (b) design a product that gives every advertiser incrementality estimates continuously, and (c) decide whether the ranker should optimise predicted incremental conversions rather than predicted conversions.

**Constraints and numbers.**

- The advertiser spends heavily: 50M impressions per week to 8M users; reported (attributed) conversions 120k per week; baseline weekly conversion rate among targeted users about 1.2%.
- Auctions are second-price-like with pacing; the advertiser's budget is fixed per day.
- You can modify serving for this advertiser, including withholding ads, but you must not let competitors win the withheld slots in a way that biases the comparison.
- Conversions are measured via advertiser-side events with a 7-day attribution window; some conversions are offline.

**Expected phases (30 to 45 minutes).**

1. **Estimand** (5 min): ATT of being eligible to see this advertiser's ads on conversions, over a campaign period; distinguish from attributed conversions and from the effect of an impression.
2. **Design for the six-week answer** (10 min): user-level randomised holdout with ghost ads or a predicted-ghost-ad approach: for control users, run the auction as if the ad were eligible and log where it would have won, but serve the next ad. Compare conversions of treated users who were shown the ad with control users who would have been shown it (the ghost exposures), eliminating the dilution from users who would never see the ad. Power calculation.
3. **Product design** (10 min): continuous incrementality for all advertisers: always-on small holdouts with opt-in, geo experiments for advertisers whose conversions are offline, and modelled estimates (meta-learner across advertisers' experiments) for small advertisers, clearly tiered.
4. **Ranking for incrementality** (10 min): uplift-based bidding or ranking; data requirements; incentive compatibility with advertisers; interaction with auction pricing.
5. **Risks** (5 min): interference via budget pacing, cross-advertiser cannibalisation, measurement windows, communication.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Estimand and design | User-level holdout with correct estimand; recognises intent-to-treat dilution | Ghost-ad or predicted-ghost-ad design with exposure-matched comparison; handles pacing and auction interference |
| Statistics | Power calculation with realistic base rates and lift | Variance reduction with pre-period conversions; sequential monitoring; cross-advertiser shrinkage |
| Product | Always-on holdouts for large advertisers | Tiered evidence product across advertiser sizes including geo experiments and modelled estimates |
| Ranking for uplift | Understands CATE-based targeting | Analyses auction incentive effects and advertiser value alignment; plans a staged rollout with guardrails |
| Communication | Explains incrementality vs attribution | Prepares the advertiser-facing narrative and internal revenue impact scenarios |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Estimand.** For users in the advertiser's target audience, the effect of being eligible for the advertiser's ads during the campaign on conversions in the campaign plus 7 days. The ATT over the users who would be exposed is what the advertiser wants: "of the users you showed my ads to, how many converted because of it".

**Design.** Randomise users (hash of user id plus campaign salt) into 90% eligible, 10% holdout. In the holdout, the ad server runs the auction including the advertiser, records a ghost impression if it would have won, then removes the advertiser and reruns or serves the runner-up. The comparison is exposed treated users vs ghost-exposed holdout users; both groups are defined by the same auction outcome, so the comparison is randomised conditional on would-be exposure (Johnson, Lewis and Nubbemeyer, 2017, *Ghost ads*). If exact ghost logging is infeasible, predicted ghost ads use a model of would-be exposure applied symmetrically to both arms. The intent-to-treat difference over all randomised users is the fallback and is always valid but diluted.

**Power.** About 8M would-be-exposed users per week split 90/10 gives about 7.2M exposed and 0.8M ghost-exposed holdout users. Baseline conversion 1.2%; standard error of the difference $\approx \sqrt{0.012 \cdot 0.988 \cdot (1/7.2\text{M} + 1/0.8\text{M})} \approx 0.00013$, i.e. 0.013 points. A true incremental lift of 0.1 points (a relative lift of about 8%) is detected easily within a week; over six weeks you can estimate lift with a precision useful for the advertiser's ROI decision and cut it by segment. CUPED on pre-period conversions reduces variance further.

**Interference.** The holdout's withheld slots go to competitors, which is the realistic counterfactual. Budget pacing: the advertiser's daily budget is spent on fewer users (only the 90%), slightly increasing their frequency; small at 10% holdout, note it. Cross-advertiser effects are out of scope for this estimate.

**Expected result.** Incremental conversions are typically a fraction of attributed ones, often much less than half for retargeting and branded-search-like campaigns, larger for prospecting. Present: attributed 120k, incremental X with interval, implied incremental cost per conversion, and segment breakdown showing where spend is most incremental. The honest answer may reduce the advertiser's spend on retargeting but retain spend on prospecting, a better long-term relationship than an inflated attribution number.

**Product.** Tiered: large advertisers get always-on holdouts with ghost ads; offline-conversion advertisers get geo experiments with synthetic control across regions; small advertisers get modelled incrementality from a model trained on the corpus of past advertiser experiments (a meta-analytic CATE across campaigns), labelled as modelled.

**Ranking for incrementality.** Replace predicted conversion $p(\text{conv} \mid \text{shown})$ with predicted uplift $p(\text{conv} \mid \text{shown}) - p(\text{conv} \mid \text{not shown})$ in the value estimate. Data: the always-on holdouts provide randomised training data for uplift models. Risks: advertisers pay per attributed conversion in some products, so optimising incrementality lowers their attributed counts while raising true value; requires bidding products that price incrementality and advertiser education. Stage it: offer incrementality-optimised bidding as an opt-in objective for advertisers who use holdouts, measure their retention and spend, then expand. See [Computational advertising](./15_computational_advertising.md) for the auction mechanics.

</details>

## Rapid-fire round

1. What does SUTVA rule out?
2. Conditioning on a collider does what?
3. Is the propensity score a balancing score, and why does that help?
4. What estimand does trimming propensities to [0.05, 0.95] target?
5. What does Neyman orthogonality buy you in DML?
6. Why cross-fit?
7. When does an S-learner fail?
8. What does an IV estimate identify under monotonicity?
9. Rule-of-thumb first-stage F threshold, and why it is contested?
10. Why can TWFE with staggered adoption have the wrong sign?
11. Smallest attainable placebo p-value for synthetic control with 19 donors?
12. What test checks manipulation in RD?
13. What is the E-value for a risk ratio of 2?
14. Two assumptions of the surrogate index?
15. Roughly what fraction of recommendation click-throughs did Sharma et al. find would have happened anyway?

<details markdown="1">
<summary>Answers</summary>

1. Interference between units and multiple hidden versions of treatment: each unit's outcome depends only on its own, well-defined treatment.
2. Opens a non-causal path between its causes, creating spurious association (selection bias).
3. Yes; conditional on $e(X)$ treatment is independent of $X$, so adjustment reduces to one dimension.
4. The effect in the overlap population with non-extreme propensities, not the full ATE.
5. First-order insensitivity to nuisance errors; bias becomes a product of errors, permitting $n^{-1/4}$ nuisance rates.
6. To avoid overfitting bias from estimating nuisances and the score on the same data, without Donsker conditions.
7. When regularisation ignores the treatment feature, shrinking estimated effects toward zero.
8. The local average treatment effect for compliers.
9. F above 10 (Stock-Yogo); recent work shows valid t-test inference can require much larger F, so use weak-instrument-robust intervals.
10. Already-treated units act as controls; with dynamic effects some comparison weights are negative.
11. 1/20 = 0.05.
12. A density discontinuity test of the running variable at the cutoff (McCrary-style).
13. $2 + \sqrt{2} \approx 3.41$.
14. Surrogacy (treatment independent of long-term outcome given surrogates) and comparability (same surrogate-outcome relation across samples).
15. About three-quarters.

</details>

## Preparation notes for candidates

- Always state the estimand and the identifying assumption before the method. Interviewers at this level mark down estimator-first answers more than any other failure.
- Practise drawing DAGs for recsys and ads situations until confounders, colliders and mediators are reflexive: popularity, exposure, clicks, intent, budget pacing.
- Derive by hand: backdoor adjustment, IPW unbiasedness, AIPW double robustness and its product-of-errors bias, the DML orthogonality check, the Wald estimator, the E-value. Each takes five minutes once practised.
- Build something: simulate confounded data and compare naive, IPW, AIPW and DML; train S, T, X and DR learners on a public uplift dataset and plot Qini curves; run a staggered DiD simulation where TWFE flips sign.
- Know the design ladder: randomise, randomise an encouragement, find a threshold, find a timed change, adjust plus sensitivity. Most good answers end with "and here is the small experiment that would settle it".
- Common traps: adjusting for post-treatment variables; reporting uplift models with response AUC; treating IV estimates as population effects; trusting TWFE with staggered timing; presenting observational numbers without tiers.

## Further reading

- Imbens and Rubin, 2015, *Causal Inference for Statistics, Social, and Biomedical Sciences*: the potential-outcomes reference.
- Pearl, Glymour and Jewell, 2016, *Causal Inference in Statistics: A Primer*: concise DAGs, backdoor, front-door and do-calculus.
- Hernán and Robins, 2020, *Causal Inference: What If*: the clearest treatment of target trials, time-varying treatments and practical identification.
- Rosenbaum and Rubin, 1983, *The central role of the propensity score in observational studies for causal effects*: balancing scores.
- Chernozhukov et al., 2018, *Double/debiased machine learning for treatment and structural parameters*: orthogonal scores and cross-fitting.
- Künzel, Sekhon, Bickel and Yu, 2019, *Metalearners for estimating heterogeneous treatment effects using machine learning*: S, T and X-learners.
- Nie and Wager, 2021, *Quasi-oracle estimation of heterogeneous treatment effects*: the R-learner.
- Wager and Athey, 2018, *Estimation and inference of heterogeneous treatment effects using random forests*; Athey, Tibshirani and Wager, 2019, *Generalized random forests*: causal forests with inference.
- Imbens and Angrist, 1994, *Identification and estimation of local average treatment effects*: LATE.
- Callaway and Sant'Anna, 2021, *Difference-in-differences with multiple time periods*; Goodman-Bacon, 2021, *Difference-in-differences with variation in treatment timing*: modern staggered DiD.
- Abadie, Diamond and Hainmueller, 2010, *Synthetic control methods for comparative case studies*; Arkhangelsky et al., 2021, *Synthetic difference-in-differences*.
- Cattaneo, Idrobo and Titiunik, 2019, *A Practical Introduction to Regression Discontinuity Designs*: modern RD practice.
- Sharma, Hofman and Watts, 2015, *Estimating the causal impact of recommendation systems from observational data*: natural experiments for incremental recommendation effects.
- Schnabel et al., 2016, *Recommendations as treatments: debiasing learning and evaluation*: IPS for recommender training.
- Wang, Liang, Charlin and Blei, 2020, *Causal inference for recommender systems*: the deconfounded recommender.
- Athey, Chetty, Imbens and Kang, 2019, *The surrogate index*: long-term effects from short-term proxies.
- VanderWeele and Ding, 2017, *Sensitivity analysis in observational research: introducing the E-value*; Cinelli and Hazlett, 2020, *Making sense of sensitivity*: robustness to unmeasured confounding.
- Johnson, Lewis and Nubbemeyer, 2017, *Ghost ads: improving the economics of measuring online ad effectiveness*: incrementality measurement in ads.
