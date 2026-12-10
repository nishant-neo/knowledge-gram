---
title: "36 - ML Product Sense and Metric Trees"
tags: [interviews, product-sense, metrics, metric-trees, prioritisation, experimentation, strategy, recommendation, ads, search]
---

# 36. ML product sense and metric trees

[Contents](../README.md) | [Previous: Recsys training infrastructure](./35_recsys_training_infrastructure.md) | [Next: Interview formats](./37_interview_formats.md)

> *A model is a bet on a lever; if you cannot name the lever, you have only bought a very expensive random number.*

## Why this matters at Staff and Principal level

Every other chapter in this book asks whether you can build the model right. This one asks whether you are building the right model. At Senior level a strong engineer is handed a well-posed problem ("improve CTR AUC on the home feed ranker") and solves it. At Staff level the engineer is handed a business goal ("grow marketplace GMV 8% this year") and is expected to come back with a portfolio: which surface, which lever, which model, which label, which metric, how much it is worth, how we will know, and what we will not do. At Principal level the engineer is the person in the room who tells leadership that half the roadmap is attacking a lever with no headroom, and that the cheapest 2% of GMV is a UX fix that needs no model at all.

ML product sense is the discipline of connecting a model's loss function to a company's income statement through a chain of explicit, checkable links. It is not taste and it is not charisma. It is metric decomposition, opportunity sizing with error bars, honest priors on success, and the judgement to choose the label that actually encodes what the business wants. The thing nobody tells you is that most ML projects that "fail" do not fail on modelling: they fail because the target was a proxy that the product could not convert into value, because the headroom was never there, or because the launch moved a metric that a different team owned in the opposite direction.

Where senior candidates plateau: they jump straight to architecture ("I'd use a two-tower model with a DCN ranker") before establishing what decision the model makes and what changes for the user. They treat the metric as given. They cannot estimate, even to an order of magnitude, what a perfect model would be worth. They describe trade-offs (engagement vs satisfaction) as values statements rather than as measurable exchange rates. And when a metric moves unexpectedly they start retraining before checking for mix shift, logging changes or a calendar effect.

This chapter assumes the experimentation statistics of [Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md) and the metric mechanics of [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md); it does not repeat them. Influence, roadmapping and stakeholder management at the org level are in [Staff and principal leadership](./24_staff_and_principal_leadership.md). Here the focus is the analytical spine: from goal, to tree, to lever, to model, to launch.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Problem framing | Accepts the stated ML task; picks a reasonable model | Derives the ML task from a business goal; chooses label, unit of decision and surface deliberately | Questions whether the goal is the right one; reframes the portfolio across surfaces and teams |
| Metric design | Knows standard metrics (CTR, NDCG, AUC) | Builds a driver tree; separates north star, input and guardrail metrics; defines exchange rates between them | Designs the company's metric system so that local team optima sum to the global optimum |
| Sizing | Reports offline lift | Sizes headroom with oracle and funnel-loss analysis; gives ranges, not points | Allocates headcount across bets by expected value with explicit priors and portfolio risk |
| Diagnosis | Checks the model when metrics move | Decomposes movements into mix vs rate; checks instrumentation and calendar first | Builds the monitoring and decomposition tooling so the org diagnoses in hours not weeks |
| Trade-offs | Names the tension | Quantifies it with long-term holdouts and surrogate metrics | Sets policy for multi-stakeholder trade-offs (users, advertisers, creators) with leadership |
| Cost awareness | Knows serving latency | Prices infra plus people against expected value; knows when not to use ML | Decides build, buy, stop; retires models whose marginal value no longer pays for their upkeep |

## Primer: what you must own

This primer covers ML product sense: the skill of connecting a model to a business outcome with numbers at every step. It starts with the five questions that structure any product answer, then builds the core tools (the goal-to-objective ladder, metric trees, metric roles, sizing and prioritisation). The middle sections cover framing, research, launch and trade-offs, and the last sections cover debugging metric movements, costing ML and working with partners. Each section opens with the idea in one sentence, builds intuition with a small worked example, and only then introduces formulas.

### 1. What ML product sense actually is

**The idea in one sentence.** Product sense for ML is the ability to trace, with numbers, how a model changes a decision, how that decision changes behaviour, and what that change is worth compared with everything else the team could do.

**Building intuition.** Imagine a team proposes "a better click model for the home feed". A product-minded engineer does not ask "which architecture?" first. They ask: which items will now be shown differently? Will users click, buy or return more because of it? Which number on the company dashboard moves, and by how much? Is that worth three engineers for six months, or would those engineers create more value elsewhere?

Product sense means answering five questions, in order, with numbers:

1. **What decision changes?** A model is only valuable through a decision: which items to show, in which order, at which price, to whom to send a notification, which ad wins the auction. No decision change, no value.
2. **Whose behaviour changes, and how?** The decision alters a user's (or advertiser's, or creator's) behaviour. Name the behaviour: clicks more, buys more, returns more often, churns less, bids higher.
3. **Which metric captures that behaviour, and how does it roll up to the business?** This is the metric tree (Section 3).
4. **How much is the change worth at the limit?** Headroom: the value of a perfect model on this lever, discounted by what is realistically achievable (Section 5).
5. **What does it cost, and what else could we do with the same people?** Opportunity cost, which is the one everybody forgets.

The diagram below shows the chain and, under each link, the evidence that can confirm or refute it.

```mermaid
flowchart LR
    A[Decision changes] --> B[Behaviour changes]
    B --> C[Metric rolls up to business]
    C --> D[Value vs sizing]
    D --> E[Worth it vs alternatives]
    A -.->|check with| L[Logging]
    B -.->|check with| X[Experiment]
    C -.->|check with| T[Metric tree]
    D -.->|check with| P[Post-launch review]
```

**A tiny worked example.** A new ranker changes the top-3 items on 40% of home-feed requests (decision). In an experiment, users exposed to changed slates buy 2% more often (behaviour). If the home feed drives 25% of GMV (gross merchandise value, the total value of goods sold), and only the 40% of changed requests can be affected, the expected GMV lift is roughly $0.25 \times 0.40 \times 0.02 = 0.2\%$ (roll-up). Whether 0.2% is "big" depends on the size of the business and on what else the team could build (cost and opportunity cost).

**Why it matters in practice.** A Principal-level answer to any product question walks this chain explicitly, and the chain is falsifiable at every link: you can check whether decisions actually changed (logging), whether behaviour changed (experiment), whether the metric rolled up (tree), and whether value matched the sizing (post-launch review). If a link fails, you know exactly where the story broke.

### 2. From business goal to ML objective: the ladder

**The idea in one sentence.** Between "grow the business" and "train a model" sit several distinct choices (driver, surface, lever, decision, target, label, metrics), and each one must be made explicitly.

**Building intuition.** The canonical failure is to jump from "grow GMV" to "train a better CTR model". That skips every interesting question: is GMV limited by traffic, conversion or basket size? Which surface leaks the most value? Is ranking even the right lever? The ladder below forces the intermediate steps. Read it top to bottom: each rung narrows the one above it.

```mermaid
flowchart TD
    A[Business goal - grow marketplace GMV] --> B[Driver tree - traffic x conversion x basket size]
    B --> C[Surface - search, home feed, notifications, ads]
    C --> D[Lever - ranking, retrieval, pricing, targeting, UX]
    D --> E[Decision - which items in which order for whom]
    E --> F[Model target - P purchase given impression, expected GMV]
    F --> G[Label and training data - purchase within 7 days attributed to impression]
    G --> H[Offline metric - GMV-weighted NDCG on held-out sessions]
    H --> I[Online metric - GMV per visitor, guardrails]
```

**Worked example: a marketplace wants GMV up.** First decompose GMV per period into a product of drivers:

$$
\text{GMV} = \text{Visitors} \times \frac{\text{Sessions}}{\text{Visitor}} \times P(\text{purchase} \mid \text{session}) \times \frac{\text{Orders}}{\text{purchasing session}} \times \text{AOV}.
$$

Here Visitors is the number of distinct users, Sessions/Visitor is how often each visits, $P(\text{purchase} \mid \text{session})$ is the share of sessions with a purchase, Orders per purchasing session counts multiple orders, and AOV is average order value. For example, 1,000,000 visitors $\times$ 3 sessions each $\times$ 0.05 purchase rate $\times$ 1.2 orders $\times$ 40 dollars AOV gives 7.2 million dollars of GMV.

Next, look at where value comes from. Funnel data say 60% of purchases start from search, 25% from the home feed, 15% from notifications and email. Search has a 20% null-or-poor-results rate on long-tail queries; the home feed is dominated by repeat purchasers. The lever candidates are then: search retrieval recall on the long tail (a bi-encoder plus query rewriting, see [Search: query understanding and relevance](./16_search_query_understanding_and_relevance.md)), home feed ranking for new users (cold start), and notification targeting (uplift modelling). Each implies a different model target and label:

| Lever | Model target | Label | Online metric |
| --- | --- | --- | --- |
| Search recall | Relevant item retrieved in top-$K$ | Purchases and add-to-carts on reformulated queries | Purchases per search and null-rate |
| Feed ranking | Expected GMV per impression, $P(\text{click}) \cdot P(\text{buy} \mid \text{click}) \cdot \text{price}$ | Clicks, purchases, price | GMV per visitor with a diversity guardrail |
| Notifications | Incremental purchase probability (uplift), $P(y\mid \text{send}) - P(y \mid \text{no send})$, not raw purchase probability | Purchases in treated and untreated groups | Incremental GMV minus unsubscribe cost |

**The notification case is the most instructive.** Training on $P(\text{buy} \mid \text{send})$ targets users who would have bought anyway. Consider two user groups. Group A buys 30% of the time if notified and 28% if not. Group B buys 5% if notified and 1% if not. A raw purchase model ranks group A first (30% beats 5%). But the notification only adds 2 percentage points for A and 4 for B, so B is twice as valuable to notify. The raw model looks fantastic in attributed metrics (lots of "purchases after notification") and produces close to zero incremental value.

**Why it matters in practice.** Choosing the target is the product decision. For interventions, uplift estimators (two-model, transformed outcome, causal forests) are the right tool, and the causal inference chapter later in this book treats them in depth.

### 3. Metric trees (driver trees): the two shapes

**The idea in one sentence.** A metric tree decomposes an outcome metric into drivers connected by arithmetic (product or sum) so that every leaf is something a team can move and measure.

**Building intuition.** Think of a company dashboard as the trunk of a tree. "Revenue fell" is not actionable. "Revenue fell because conversion rate on mobile search fell" is. A metric tree is the map that lets you walk from the trunk to the leaf that actually moved. Two shapes recur.

**Shape 1: multiplicative funnels.** E-commerce revenue:

$$
R = T \times \text{CTR} \times \text{CVR} \times \text{AOV},
$$

Here $T$ is traffic (impressions or sessions), CTR is clicks per impression, CVR is orders per click, and AOV is revenue per order. Example: 1,000,000 impressions $\times$ 2% CTR $\times$ 5% CVR $\times$ 50 dollars AOV $= 20{,}000$ clicks, $1{,}000$ orders and 50,000 dollars of revenue.

Cost-per-click ads revenue has the same shape:

$$
R_{\text{ads}} = I \times \text{CTR} \times \text{CPC} = I \times \text{CTR} \times \text{CVR}_{\text{ad}} \times \text{CPA}_{\text{implied}},
$$

Here $I$ is ad impressions, CPC is cost per click, $\text{CVR}_{\text{ad}}$ is the advertiser's conversions per click, and $\text{CPA}_{\text{implied}}$ is the cost per acquisition the advertiser is effectively paying (so $\text{CPC} = \text{CVR}_{\text{ad}} \times \text{CPA}_{\text{implied}}$). In an eCPM view (effective cost per thousand impressions), $R_{\text{ads}} = I \cdot \text{eCPM}/1000$ with $\text{eCPM} = 1000 \cdot \text{CTR} \cdot \text{CPC}$. With CTR of 1% and CPC of 0.50 dollars, eCPM is $1000 \times 0.01 \times 0.5 = 5$ dollars.

**A common confusion.** CPC looks like a free leaf, but it is not. Under a second-price-like auction, CPC is set by the runner-up's bid times the ratio of predicted CTRs, so better calibrated pCTR changes allocation and price simultaneously (see [Computational advertising](./15_computational_advertising.md)).

**Shape 2: additive segment trees.** DAU (daily active users):

$$
\text{DAU}_t = \text{retained}_t + \text{resurrected}_t + \text{new}_t,
$$

Here retained users are yesterday's (or last week's) actives who returned, resurrected users are dormant users who came back, and new users are on their first day. Each term has its own drivers (retention rate, notification reach, acquisition volume). The diagram shows one example: 800,000 retained plus 50,000 resurrected plus 150,000 new gives 1,000,000 DAU.

```mermaid
flowchart TD
    D[DAU 1,000,000] --> R[Retained 800,000]
    D --> S[Resurrected 50,000]
    D --> N[New 150,000]
    R --> R1[Prior actives x retention rate]
    S --> S1[Dormant pool x reactivation rate]
    S1 --> S2[Notification reach]
    N --> N1[Acquisition volume x activation rate]
```

### 4. Attributing change and the hidden coupling

**The idea in one sentence.** Taking logs turns a product of drivers into a sum, which gives an order-independent answer to "which driver moved the metric", but drivers are coupled, so you must never optimise one leaf alone.

**Building intuition.** Use the revenue example from Section 3. Next week CTR rises from 2.0% to 2.1% (+5%) while AOV falls from 50 to 46 dollars (−8%). Revenue becomes $1{,}000{,}000 \times 0.021 \times 0.05 \times 46 = 48{,}300$ dollars, a 3.4% drop. How much of the drop is "due to" each driver?

Naive **sequential substitution** gives different answers depending on order:

| Order | CTR contribution | AOV contribution |
| --- | --- | --- |
| CTR first, then AOV | +2,500 (50,000 to 52,500) | −4,200 (52,500 to 48,300) |
| AOV first, then CTR | +2,300 (46,000 to 48,300) | −4,000 (50,000 to 46,000) |

**Log-linear attribution** fixes this. For a product of drivers, take logs:

$$
\ln R = \ln T + \ln \text{CTR} + \ln \text{CVR} + \ln \text{AOV}
\quad\Rightarrow\quad
\frac{\Delta R}{R} \approx \frac{\Delta T}{T} + \frac{\Delta \text{CTR}}{\text{CTR}} + \frac{\Delta \text{CVR}}{\text{CVR}} + \frac{\Delta \text{AOV}}{\text{AOV}}.
$$

Here $\Delta$ means the change between two periods, so each term on the right is a relative change. The approximation holds for small changes; exactly, $\ln(R_1/R_0) = \sum_i \ln(x_{i,1}/x_{i,0})$, where $x_i$ are the drivers and subscripts 0 and 1 are the before and after periods. That is an exact additive attribution in log space. In the example, $\ln(1.05) = +0.0488$ and $\ln(0.92) = -0.0834$, which sum to $-0.0346$, and $e^{-0.0346} = 0.966$, exactly the 3.4% drop. So CTR contributed +4.9 log-points and AOV −8.3, regardless of order. That is the right tool for "revenue fell 4%, which driver did it" because it does not depend on the order in which drivers are attributed (unlike naive sequential substitution).

**The hidden coupling.** The example above is not a coincidence. Drivers in a tree are not independent. A ranker that raises CTR by surfacing cheaper, clickier items can lower AOV; raising CTR by promoting curiosity clicks can lower CVR. This is why you never optimise a single leaf in isolation, and why the online metric for a ranking change must be at or above the level of the tree where coupling closes (revenue per visitor rather than CTR). A good tree is annotated with known couplings as dashed edges, as below: ranking quality is wired to CTR, but dashed edges show it also leaks into price mix and item quality.

```mermaid
flowchart LR
    R[Revenue] --> T[Traffic]
    R --> C[CTR]
    R --> V[CVR]
    R --> A[AOV]
    T --> T1[New users]
    T --> T2[Returning users]
    C --> C1[Ranking quality]
    C --> C2[Retrieval coverage]
    V --> V1[Price competitiveness]
    V --> V2[Item quality and trust]
    A --> A1[Basket size]
    A --> A2[Price mix]
    C1 -.-> A2
    C1 -.-> V2
```

**Rules for a useful tree.**

- **Every edge is arithmetic, not narrative.** If you cannot write the formula, it is a mind map, not a driver tree.
- **Leaves are owned.** Each leaf has a team and a dashboard.
- **Leaves are sensitive.** A leaf that moves 0.01% per quarter is not a useful input metric; pick something that responds within an experiment window.
- **Denominators are explicit.** CTR per impression or per session? Per-impression CTR rises when you show fewer, better items even if total clicks fall. For instance, 10 impressions with 1 click is 10% CTR; cutting to 4 impressions with 0.8 clicks is 20% CTR, yet clicks fell 20%.

### 5. North star, input, guardrail and counter-metrics

**The idea in one sentence.** Metrics play different roles: one north star to aim at, input metrics to move week to week, guardrails that must not break, and counter-metrics that catch gaming.

**Building intuition.** On a road trip, the north star is the destination, input metrics are the speedometer and next turn, guardrails are the fuel and temperature lights (stop if they cross a line), and counter-metrics are a passenger checking you are not running red lights.

| Role | What it is | Examples | How it is used |
| --- | --- | --- | --- |
| North star | A single metric that best captures long-term value delivered to users and captured by the business | Weekly active purchasers; time spent with satisfied sessions | Moves slowly and is hard to experiment on directly |
| Input metrics | Leaves of the tree that teams can move in a two-week experiment and that are causally upstream of the north star | Purchases per search; D1 retention of new users; add-to-cart rate | Primary metric for experiments |
| Guardrails | Metrics that must not degrade beyond a threshold | Latency p99; crash rate; unsubscribe rate; advertiser ROI; policy violation rate | A constraint, not an objective |
| Counter-metrics | Metrics specifically chosen to detect gaming of the input metric | CTR paired with dwell time or bounce rate; notifications sent paired with disable rate | Read next to the input metric |

```mermaid
flowchart TD
    NS[North star - weekly active purchasers] --> I1[Input - purchases per search]
    NS --> I2[Input - D1 retention of new users]
    I1 --> CM1[Counter - bounce rate]
    I2 --> CM2[Counter - notification disable rate]
    G[Guardrails - latency p99, crash rate, unsubscribes] -.->|constrain| I1
    G -.->|constrain| I2
```

**Input metrics must be validated surrogates.** The relationship between input metrics and the north star is an empirical claim that must be validated. The input metric should be a **surrogate** in the statistical sense, meaning there is an experiment-level correlation between the short-term effect on the input and the long-term effect on the north star.

To check this, build a dataset with one row per past experiment: (short-term input effect, long-term north-star effect from holdout). Then fit a line. Suppose 40 past ranking experiments show that each +1% in purchases per search goes with about +0.3% in weekly active purchasers, with a tight fit. That input is safe for ranking changes. If the slope is weak or the sign flips for some class of changes (for example notification volume, where more sends raise short-term sessions but lower long-term reach), that input metric is unsafe for that class. Detailed surrogate-index methodology is covered in [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).

### 6. Sizing opportunities: funnel loss and oracle headroom

**The idea in one sentence.** Sizing answers "how much is a perfect solution worth, and how much will we realistically get?", and the cheapest tools look at where value leaks and at what a perfect model would achieve on logged data.

**Building intuition.** Before building a dam, an engineer measures how much water flows and where it leaks. Sizing does the same for an ML project. There are four tools, from cheapest to most expensive; this section covers the first two and Section 7 the other two.

```mermaid
flowchart LR
    A[1. Funnel loss analysis] --> B[2. Oracle headroom]
    B --> C[3. Counterfactual estimates]
    C --> D[4. Painted-door and Wizard-of-Oz tests]
    D --> E[Expected impact range]
```

**Tool 1: funnel loss analysis.** Walk the funnel and count where value leaks. For search: of 100 searches, 12 return zero results, 18 return results but get no click, 70 get a click; of those, 20 add to cart, 8 purchase.

```mermaid
flowchart TD
    S[100 searches] --> Z[12 zero results - retrieval or catalogue problem]
    S --> NC[18 no click - poor results or satisfied by page]
    S --> CL[70 clicked]
    CL --> AC[20 add to cart]
    AC --> P[8 purchase]
    AC --> AB[12 abandon - often price or shipping]
```

Read the leaks one by one. The 12 null searches are a retrieval or catalogue problem. The 18 no-click searches split into "poor results" and "satisfied by the result page" (price checks), so not all of them are failures. Add-to-cart abandonment is often price or shipping, not ranking. Funnel loss tells you where the leakage is, not whether ML can recover it.

**Tool 2: headroom via oracle experiments.** Replace the model with an oracle that knows the answer, using logged data. For a ranker, the "perfect ranker" upper bound is computed like this: for each logged session, re-rank the shown items so the eventually-clicked or purchased items are at the top, and compute the expected engagement under a position-bias model. With examination probabilities $\theta_k$ by position,

$$
\mathbb{E}[\text{clicks}] = \sum_{k=1}^{K} \theta_k \, r_{\pi(k)},
$$

Here $K$ is the number of slots, $\theta_k$ is the probability that a user looks at position $k$, $r_i$ is the probability item $i$ is clicked if examined, and $\pi$ is the ranking, so $\pi(k)$ is the item placed in position $k$. The oracle sorts by $r_i$; the current system achieves some fraction of it.

*Worked example.* Three slots with $\theta = (1.0, 0.6, 0.4)$. The current ranker shows items with $r = (0.1, 0.3, 0.2)$ in that order: expected clicks $= 1.0 \times 0.1 + 0.6 \times 0.3 + 0.4 \times 0.2 = 0.36$. The oracle orders them $(0.3, 0.2, 0.1)$: $0.3 + 0.12 + 0.04 = 0.46$. The current ranker achieves $0.36 / 0.46 = 78\%$ of the oracle, so ranking headroom on this slate is $0.46/0.36 - 1 = 28\%$ relative.

In a mature system the numbers are usually much tighter. If the current ranker already achieves 92% of the oracle on the shown slate, ranking headroom on that slate is at most 8.7% relative ($1/0.92 - 1$), and realistically a third to a half of that is reachable.

**The caveat.** The oracle only re-orders what was retrieved, so it bounds ranking, not retrieval. A separate oracle for retrieval asks "if the purchased item had been retrieved for every session where the user later bought it via another path, what fraction of sessions would gain?"

### 7. Sizing opportunities: counterfactual estimates, demand tests and expected impact

**The idea in one sentence.** When logs contain randomness you can estimate a new policy's value without launching it, when the product does not exist yet you can fake it to measure demand, and in every case you multiply a chain of fractions to get an expected impact range.

**Tool 3: counterfactual estimates with logged propensities.** If logging has exploration (randomised top slots, or known propensities, meaning the recorded probability that the old system chose each action), inverse propensity scoring (IPS) estimates the value of a new policy without launching it:

$$
\hat{V}(\pi_{\text{new}}) = \frac{1}{n} \sum_{i=1}^{n} \frac{\pi_{\text{new}}(a_i \mid x_i)}{\pi_0(a_i \mid x_i)} \, r_i.
$$

Here $n$ is the number of logged events, $x_i$ is the context (user, query), $a_i$ is the action the logging policy took, $r_i$ is the observed reward (for example a click), $\pi_0$ is the logging policy and $\pi_{\text{new}}$ is the policy we want to evaluate. The ratio reweights each logged event by how much more (or less) often the new policy would have taken the same action.

*Worked example.* The old policy shows item A with probability 0.8 and item B with 0.2. Over 1,000 impressions, A is shown 800 times and clicked 16 times (2%); B is shown 200 times and clicked 10 times (5%). The new policy would show A with probability 0.1 and B with 0.9. A-events get weight $0.1/0.8 = 0.125$; B-events get weight $0.9/0.2 = 4.5$. So $\hat{V} = (16 \times 0.125 + 10 \times 4.5)/1000 = 47/1000 = 4.7\%$, which matches the true value $0.1 \times 2\% + 0.9 \times 5\% = 4.7\%$. Notice the weight of 4.5 on B: when policies diverge, a few events carry huge weight. IPS has high variance when policies diverge; use self-normalised or doubly robust variants (see [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md)).

**Tool 4: painted-door and Wizard-of-Oz tests.** For a new product, fake the feature to measure demand before building: a button that leads to "coming soon" (painted door), or humans behind an assistant (Wizard of Oz). Cheap, fast, and a check against the most expensive error: building something nobody uses.

| Tool | Cost | What it tells you | Main limitation |
| --- | --- | --- | --- |
| Funnel loss | Very low | Where value leaks | Not whether ML can recover it |
| Oracle headroom | Low | Upper bound for a lever | Bounds ranking, not retrieval, unless built separately |
| Counterfactual IPS | Medium, needs exploration logging | Estimated value of a specific new policy | High variance when policies diverge |
| Painted door, Wizard of Oz | Medium | Real demand for something new | Measures interest, not model quality |

**From headroom to expected impact.** Multiply through:

$$
\text{Impact} = \text{affected traffic share} \times \text{headroom on that traffic} \times \text{realisable fraction} \times \text{translation to the north star}.
$$

Each factor is a fraction between 0 and 1 (or a relative lift). Example: long-tail search is 30% of searches; oracle retrieval would raise purchases on those by 15%; a realistic model captures 30% of that; search is 60% of GMV. GMV impact $\approx 0.6 \times 0.3 \times 0.15 \times 0.3 = 0.81\%$.

**Why it matters in practice.** Every factor is uncertain, so a point estimate is false precision. Report as a range (0.4% to 1.2%) and state which factor is most uncertain. Here the realisable fraction (30%) is usually the softest number; doubling or halving it moves the answer between roughly 0.4% and 1.6%.

### 8. Prioritisation: expected value, not RICE scores

**The idea in one sentence.** Rank projects by probability-weighted, durability-adjusted impact per unit of cost, and manage the set of projects as a portfolio rather than scoring each in isolation.

**Building intuition.** A defensible prioritisation is

$$
\text{Priority} = \frac{P(\text{success}) \times \text{Impact} \times \text{Durability}}{\text{Cost}},
$$

Here:

- **Impact** is sized as in Sections 6 and 7.
- **$P(\text{success})$** is an honest prior. Base rates: in mature ranking systems, roughly 10-30% of experiments ship a significant win; a first ML model replacing a heuristic often succeeds far more often.
- **Durability** is the expected lifetime of the gain (one-off vs compounding). A gain that a competitor or a data drift erodes in a quarter is worth less.
- **Cost** is engineer-months plus infra plus opportunity cost.

*Worked example.*

| Project | P(success) | Impact per year | Durability | Cost | Priority |
| --- | --- | --- | --- | --- | --- |
| New retrieval model | 0.3 | 10 million dollars | 2 years | 6 engineer-months | 1.0 million per engineer-month |
| Feature tweak to ranker | 0.8 | 1 million dollars | 1 year | 2 engineer-months | 0.4 million per engineer-month |

The risky project wins despite a 30% success chance because its impact and durability are much larger. Without the explicit formula, teams tend to favour the "safe" tweak.

**Why RICE fails for ML.** RICE (Reach, Impact, Confidence, Effort) has the same shape but in practice fails in ML contexts because:

- **Impact is ordinal.** It is scored on a 0.25-3 scale that cannot express a 100x difference between a 0.05% and a 5% opportunity.
- **Confidence is a fudge factor** without a base rate.
- **It ignores dependencies.** A feature store that unblocks five projects has small direct reach and enormous option value.
- **It ignores variance and portfolio construction.** Ten independent 20% bets beat one 80% bet of the same expected value if the org needs at least one win per half: the chance that at least one of ten 20% bets succeeds is $1 - 0.8^{10} \approx 89\%$, versus 80% for the single bet.
- **It scores items independently** when ML gains are often sub-additive: two ranking improvements targeting the same headroom do not stack.

**Portfolio rule of thumb.** Many mature orgs use roughly 60-70% of capacity on high-confidence incremental wins, 20-30% on medium-risk step changes, and around 10% on long-shot bets with option value. The precise split is less important than making it explicit.

### 9. When not to use ML

**The idea in one sentence.** A heuristic is the baseline every ML project must beat by enough to pay the model's permanent running cost, and sometimes the heuristic simply wins.

**Building intuition.** A heuristic such as "sort by popularity within category" needs no pipeline, monitoring or on-call; a model needs all three, forever. Use rules, heuristics or UX changes when:

- **The decision space is small and stable.** Ten categories with clear business rules; a sorted-by-price default that users explicitly asked for.
- **The data does not exist yet** and a sensible prior (popularity, recency, editorial) gets most of the value. Ship the heuristic, log well, learn later.
- **The cost of errors is asymmetric and explainability is required**, for example legal or policy constraints where a deterministic rule is auditable.
- **The bottleneck is not prediction.** If 40% of checkout abandonment is a confusing shipping-cost reveal, no ranker fixes it.
- **The headroom is small relative to maintenance.** An ML model carries permanent costs: pipelines, monitoring, retraining, on-call, feature drift. If the expected lift is 0.1% and the heuristic is within noise, the heuristic wins.

The decision flow below summarises these checks.

```mermaid
flowchart TD
    A[Product problem] --> B[Is prediction the bottleneck]
    B -->|no| U[Fix UX, pricing or process]
    B -->|yes| C[Is there enough data]
    C -->|no| H[Ship heuristic, log well, learn later]
    C -->|yes| D[Is a deterministic auditable rule required]
    D -->|yes| R[Rules]
    D -->|no| E[Lift exceeds running cost]
    E -->|no| H
    E -->|yes| M[Build ML model]
```

**Why it matters in practice.** The mature stance is not "ML is overused" but "heuristics are the baseline every ML project must beat by enough to pay its running cost". Shipping a strong heuristic first also creates the logged data and the evaluation harness the model will need.

### 10. Problem framing: task, label and unit of decision

**The idea in one sentence.** The same product need admits several ML framings, and the choice of task, label and unit of decision dominates the outcome more than architecture does.

**Building intuition.** "Help users find good videos" could be a classifier (is this video good?), a ranker (which order?), a regressor (expected watch time?), a generator (write a playlist) or an uplift model (does recommending this change what they watch?). Each framing optimises something different, and therefore builds a different product.

**Five framings.**

| Framing | What it predicts | Right when | Notes |
| --- | --- | --- | --- |
| Classification | A binary or categorical outcome per item (will this listing be fraudulent, will this user churn) | The decision is per-item and thresholded | |
| Ranking | An order over a candidate set per request | The decision is relative and slots are scarce | Pointwise models with calibrated outputs are still the norm in ads because the auction needs absolute probabilities; pure pairwise or listwise objectives fit organic search (see [Learning to rank](./10_learning_to_rank.md)) |
| Regression or value prediction | Expected GMV, watch time, LTV | The decision trades off heterogeneous outcomes on a common currency | |
| Generation | Text, a query rewrite, a summary, a bundle, or an item identifier | The output space is open or compositional | Wrong when a ranked list of existing items would do (see [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md)) |
| Uplift / causal | The effect of an action, not the outcome | Notifications, coupons, sales outreach, any intervention with a cost | See the notification example in Section 2 |

**The label is the product spec in disguise.** Whatever you choose as the label, the model will learn to produce more of it:

- **Clicks** reward curiosity and clickbait.
- **Long dwell** rewards absorbing content and penalises quick answers.
- **Purchases** are sparse and delayed.
- **Explicit ratings** are biased toward extremes and volunteered by a small minority.
- **Surveys** are sparse but closest to satisfaction.

**Multi-objective value models.** Most mature systems therefore use a weighted combination of predicted events:

$$
V = \sum_j w_j \hat{p}_j
$$

Here $\hat{p}_j$ is the predicted probability of event $j$ (click, like, share, long-view, purchase, hide, report) and $w_j$ is its weight. The weights are set as exchange rates validated against long-term outcomes (see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)).

*Worked example.* Take weights click 1, like 5, share 20, hide $-50$. Item X has $\hat{p} = (0.10, 0.02, 0.005, 0.01)$: $V = 0.10 + 0.10 + 0.10 - 0.50 = -0.20$. Item Y has $\hat{p} = (0.05, 0.03, 0.004, 0.001)$: $V = 0.05 + 0.15 + 0.08 - 0.05 = 0.23$. Item X has twice the click probability but loses because users who see it often hide it. Changing the hide weight from $-50$ to $-10$ gives $V_X = 0.20$ and $V_Y = 0.27$: Y still wins, but the gap shrinks from 0.43 to 0.07, and raising the click weight from 1 to 3 would then flip the order ($V_X = 0.40$, $V_Y = 0.37$). The weights are a product decision expressed in maths; whoever owns them owns the product's behaviour.

**The unit of decision.** Decisions can be made per item, per slate, per session or per user-week. A notification system that scores each candidate notification independently will happily send five in an hour; the right unit is the user-day with a budget.

### 11. User research and qualitative signals

**The idea in one sentence.** Metrics tell you what changed; qualitative research tells you why.

**Building intuition.** Time spent rising 3% after a launch looks good until session replays show users hunting for a filter that moved. Principal engineers read session replays, sit in on user interviews and review rater feedback, because:

- **Logs only see what the product offers.** A missing feature leaves no trace in clickstream. Null-result queries and reformulations are the closest proxy; interviews are the direct one.
- **Proxies drift from intent.** A spike in "time spent" can be confusion. Search satisfaction surveys ("did you find what you were looking for?") and side-by-side human ratings anchor the proxy.
- **Edge cases are where trust is lost.** A single offensive recommendation, surfaced in a screenshot on social media, can cost more than a quarter of CTR gains.

**Practical instruments.**

| Instrument | What it gives you |
| --- | --- |
| In-product micro-surveys on a random 0.1-1% sample | Sparse but unbiased signal, usable as a label or as a calibration target for the value model |
| Human relevance rating programmes with guidelines (see [Search: query understanding and relevance](./16_search_query_understanding_and_relevance.md)) | Consistent judgements of quality, independent of clicks |
| Diary studies | Context and needs for new products |
| Qualitative review of the top 50 "biggest loser" queries or users from every experiment | The concrete failures behind an average |

### 12. Launch strategy

**The idea in one sentence.** A model launch is a sequence of decreasing-risk, increasing-evidence steps, ending with a long-term holdback that measures what short experiments cannot.

**Building intuition.** Like opening a bridge (lab tests, a load test with no traffic, one lane, then all lanes, years of inspection), each step buys evidence before more risk. The diagram shows the seven steps.

```mermaid
flowchart LR
    A[1. MVP baseline] --> B[2. Offline gate]
    B --> C[3. Shadow launch]
    C --> D[4. Small A/B 1-5 percent]
    D --> E[5. Powered A/B]
    E --> F[6. Ramp with long-term holdback]
    F --> G[7. Post-launch review]
    G -.->|update priors| A
```

1. **MVP baseline.** Heuristic or simplest viable model (logistic regression, popularity by segment, a single tower). Establishes logging, the evaluation harness and a floor.
2. **Offline gate.** Beat the baseline on offline metrics that are known to correlate with online outcomes for this surface, plus slice checks (new users, long tail, locales).
3. **Shadow / dark launch.** Run in production on live traffic without affecting users; check latency, feature parity between training and serving, score distribution and calibration.
4. **Small A/B (1-5%).** Look for guardrail breaks and catastrophic slices, not significance on the primary.
5. **Powered A/B.** Sized for the minimum detectable effect you care about (see [Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md)); pre-registered primary metric, guardrails and decision rule.
6. **Ramp with long-term holdback.** Ship to 95-99% while holding back 1-5% for weeks to months to measure novelty decay, ecosystem effects and long-term north-star impact.
7. **Post-launch review.** Compare realised impact with the sizing; update the org's priors.

**Why holdbacks matter.** Short experiments overstate novelty-driven gains and understate learning effects (users adapting to better recommendations; creators adapting to new incentives). A cumulative holdback across all launches in a half (the "global holdout") measures whether the sum of a dozen 0.5% wins is actually 6% or nearer 2%, which it often is because of sub-additivity and novelty decay.

*Worked example.* Twelve launches each read +0.5% in their two-week A/B tests. Naively that adds to +6%. Suppose each win decays by a third as novelty wears off (to about +0.33%), and launches targeting the same headroom overlap so only about half of the remaining gains stack. The global holdout then reads roughly $12 \times 0.33\% \times 0.5 \approx 2\%$. Without the holdout, the org would believe it had delivered three times more than it did.

### 13. Product trade-offs as exchange rates

**The idea in one sentence.** Every surface serves multiple objectives that conflict at the margin, and the Principal move is to turn value statements ("we care about users") into measured exchange rates ("1% more revenue is worth at most 0.2% fewer sessions").

**Building intuition.** The recurring conflicts are:

- **Engagement vs satisfaction:** clickbait raises CTR and lowers satisfaction and long-run retention.
- **Short vs long term:** aggressive notifications raise today's DAU and raise disable rates, eroding the channel.
- **User vs advertiser vs platform:** more ad load raises revenue now and reduces user engagement, which reduces future inventory.
- **Consumer vs creator or seller:** concentrating exposure on head items maximises immediate conversion and starves the supply side of the feedback it needs to grow.

The ad load case shows the cause-and-effect loop that makes these trade-offs hard: the cost arrives later, through a channel the short experiment does not see.

```mermaid
flowchart LR
    A[More ad load] -->|now| B[More revenue per session]
    A -->|weeks later| C[Fewer sessions]
    C --> D[Fewer ad impressions]
    D --> E[Less future revenue]
    C --> F[Fewer retained users next quarter]
    F --> C
```

**Worked example.** Suppose a long-term holdout shows that each 1% of ad load increase raises revenue 0.9% immediately and lowers sessions 0.15% after 12 weeks (compounding into revenue through inventory). The decision then becomes arithmetic. Since revenue is sessions times ad load times revenue per ad, the 12-week elasticity of revenue to ad load is roughly $0.9 - 0.15 = 0.75$. (An elasticity is the percentage change in one quantity per 1% change in another.) That is still positive, but the session loss compounds (fewer sessions this quarter means fewer retained users next quarter), so the debate moves to the discount rate, the compounding rate and the uncertainty in the 0.15.

**Constrained formulation.** A constrained formulation often works better than a weighted sum:

$$
\max \; \text{Revenue} \quad \text{subject to} \quad \text{SatisfactionLoss} \le B,
$$

which is solved through the Lagrangian

$$
\mathcal{L} = \text{Revenue} - \lambda \, (\text{SatisfactionLoss} - B).
$$

Here $B$ is the satisfaction-loss budget leadership agrees to, and $\lambda \ge 0$ is the Lagrange multiplier. At the optimum, $\lambda$ is the implied exchange rate: how much revenue the last unit of allowed satisfaction loss buys. The multiplier tells leadership the price they are paying.

**Trade-offs.** A weighted sum asks leadership to pick a weight they cannot interpret. A constraint asks them to pick a budget they can (for example "no more than 0.5% satisfaction loss"), and the maths reports the price back.

### 14. Cold start of a product

**The idea in one sentence.** A new product (not a new item or user) has no logs, no labels and no traffic, so the first job is to borrow priors, ship simple rules, and instrument everything so the system can learn fast.

**Building intuition.** A new "local services" tab inside a shopping app knows its users from the main app but not what they want here. The sequence:

1. **Borrow priors.** Transfer from adjacent surfaces: user embeddings from the main app (see [User modeling and embeddings](./13_user_modeling_and_embeddings.md)), item embeddings from content, popularity from a related catalogue.
2. **Rules and editorial first.** Curated collections and simple heuristics are a fine v0. They also produce interpretable failure modes.
3. **Instrument for learning from day one.** Log impressions, positions, candidate sets and propensities; inject a small amount of randomisation (for example 5% of slots) so counterfactual evaluation (Section 7) is possible later.
4. **Use LLMs or zero-shot models as bootstrapping labellers or rankers**, then distil into cheap models once real interaction data exists.
5. **Bandits for the explore phase.** With few items and fast feedback, Thompson sampling or UCB (upper confidence bound) over arms (or contextual bandits over features) beats a supervised model trained on nothing.
6. **Define success as learning velocity, not metric level.** Early milestones: logging coverage, label volume, first model beating the heuristic offline, then online.

```mermaid
flowchart TD
    A[Borrow priors from adjacent surfaces] --> B[Rules and editorial v0]
    B --> C[Instrument: impressions, positions, propensities, 5 percent randomisation]
    C --> D[LLM or zero-shot bootstrapping]
    C --> E[Bandits for exploration]
    D --> F[Distil into cheap model on real data]
    E --> F
    F --> G[First model beats heuristic offline, then online]
```

**Why it matters in practice.** The 5% randomisation looks like a cost: those slots are less optimised. But without it, every later model is trained and evaluated only on what the v0 rules chose to show, and the team cannot run the IPS estimate from Section 7. A few percent of short-term value buys the ability to learn at all.

### 15. Interpreting surprising metric movements

**The idea in one sentence.** When a metric moves unexpectedly, rule out the boring causes first, then check whether the change is in the segment mix rather than in any segment's behaviour.

**Building intuition.** Most "the model broke" alarms are not the model. Before touching the model, rule out the boring causes, in this order:

```mermaid
flowchart TD
    A[Metric moved unexpectedly] --> B[Instrumentation or logging change]
    B --> C[Data pipeline delay]
    C --> D[Calendar effects: holidays, paydays, day-of-week, sports events]
    D --> E[Outages and incidents]
    E --> F[Launches by other teams]
    F --> G[Traffic-source mix: campaign, app-store feature, bot]
    G --> H[Only then: model or ranking regression]
```

Each box is a check; move down only when the current one is ruled out.

**Mix shift decomposition.** A ratio metric aggregated over segments $s$ with weights $w_s$ (share of impressions) and rates $c_s$ can be split into three parts:

$$
\text{CTR} = \sum_s w_s c_s, \qquad
\Delta \text{CTR} = \underbrace{\sum_s \Delta w_s \, c_s^{0}}_{\text{mix}} + \underbrace{\sum_s w_s^{0} \, \Delta c_s}_{\text{rate}} + \underbrace{\sum_s \Delta w_s \, \Delta c_s}_{\text{interaction}}.
$$

Here superscript 0 marks the before period, and $\Delta$ is the change from before to after. The **mix** term is the change you would see if only the traffic shares moved; the **rate** term is the change if only each segment's CTR moved; the **interaction** term is the small remainder when both move.

**Simpson's paradox** is the extreme case: every segment's rate rises and the aggregate falls because weight moves toward low-rate segments. Example: CTR on iOS rises 5.0% to 5.2% and on Android rises 2.0% to 2.1%, while a marketing campaign shifts traffic from 60/40 iOS/Android to 40/60. Aggregate CTR moves from $0.6 \times 5.0 + 0.4 \times 2.0 = 3.80\%$ to $0.4 \times 5.2 + 0.6 \times 2.1 = 3.34\%$: a 12% drop in the aggregate while both segments improved.

The decomposition makes the cause visible (all numbers in percentage points of CTR):

| Term | Calculation | Value |
| --- | --- | --- |
| Mix | $(-0.2)(5.0) + (0.2)(2.0)$ | $-0.60$ |
| Rate | $(0.6)(0.2) + (0.4)(0.1)$ | $+0.16$ |
| Interaction | $(-0.2)(0.2) + (0.2)(0.1)$ | $-0.02$ |
| Total | | $-0.46$ |

The rate term is positive: both platforms improved. The whole drop comes from the mix. The product did not get worse; the denominator changed. The correct experiment readout is within-segment or randomised, never aggregate pre/post.

### 16. Pricing the cost of ML

**The idea in one sentence.** An ML model has a yearly running cost dominated by people, so the same percentage lift can be a great or a terrible investment depending on how much money flows through the surface.

**Building intuition.** A model's annual cost is

$$
C = C_{\text{train}} + C_{\text{serve}} + C_{\text{data}} + C_{\text{people}} + C_{\text{risk}},
$$

Here $C_{\text{train}}$ is training compute, $C_{\text{serve}}$ is inference compute, $C_{\text{data}}$ covers data collection, storage and labelling, $C_{\text{people}}$ covers building plus maintaining (on-call, retraining, feature drift, migrations), and $C_{\text{risk}}$ is the expected cost of failures such as incidents or policy problems. People usually dominate for anything but the largest models.

**Rough numbers.**

- A fully loaded senior ML engineer costs in the range of a few hundred thousand dollars per year in large tech markets.
- A ranking model serving 50,000 QPS (queries per second) with a modest GPU footprint might cost a low single-digit millions per year in compute.
- Maintenance for a mature model is commonly 20-40% of one engineer, more with many features.

**Worked example: the same lift on two surfaces.**

| Surface | Annual GMV | Revenue at 10% take rate | Value of a 0.5% revenue lift |
| --- | --- | --- | --- |
| Small | 2 billion dollars | 200 million dollars | 1 million dollars per year |
| Large | 20 billion dollars | 2 billion dollars | 10 million dollars per year |

On the small surface, 1 million dollars a year barely pays for a three-person team plus serving. A 0.5% lift on a 20 billion dollar GMV surface is a different conversation. **The same lift has wildly different value on different surfaces, which is the main reason to size before building.**

**Marginal reasoning.** The right question for a mature model is not "is the model worth it" (compare to the heuristic) but "is the next increment of complexity worth it". Compare the 1,000-feature model with the 200-feature model that captures 95% of the lift at a third of the maintenance. If the full model lifts revenue 1.0% on the small surface above (2 million dollars a year), the simpler model gets 1.9 million; the extra 100,000 dollars a year rarely pays for three times the maintenance.

### 17. The ML product spec (PRD) with success criteria

**The idea in one sentence.** A one-page ML spec that a PM, a designer, a data scientist and an engineer can all sign turns everything in this primer into commitments made before the results are known.

**Building intuition.** A PRD (product requirements document) for ML differs from a normal one because the outcome is uncertain. So it must say not only what to build but how to decide, in advance, whether it worked and when to stop. The ten parts:

1. **Problem and user:** who, what pain, evidence (funnel loss numbers, research quotes).
2. **Decision and lever:** what the system will decide differently.
3. **Metric tree excerpt:** the path from the lever to the north star, with the primary input metric, guardrails and counter-metrics.
4. **Sizing:** headroom, realisable fraction, expected impact range, confidence and the most uncertain assumption.
5. **Framing:** task, label, unit of decision, training data, known biases (position, selection, delayed feedback).
6. **Baseline and alternatives considered:** including the non-ML option.
7. **Success criteria and decision rule:** pre-registered, for example "ship if GMV per visitor $\ge +0.3\%$ with 95% CI excluding zero, no guardrail regression beyond thresholds, and no top-10 market losing more than 0.5%".
8. **Launch plan:** phases, holdback size and duration, rollback triggers.
9. **Costs:** people, infra, ongoing maintenance; kill criteria ("if offline gate is not passed by week 8, stop").
10. **Risks:** fairness, policy, abuse, ecosystem effects, dependencies on other teams.

**Why it matters in practice.** The kill criteria are the item most often missing and the one interviewers most respect. They show you have priced the opportunity cost from Section 1 and are willing to stop.

### 18. Collaborating with PM, design and data science

**The idea in one sentence.** Each partner owns a different part of an ML product, and most conflicts disappear if the decision rule is agreed before the results arrive.

**Building intuition.** If an experiment reads +0.4% on GMV per visitor but −0.2% on a guardrail, a pre-agreed rule ("no guardrail regression beyond 0.1%") settles it in minutes; without one, it becomes a negotiation.

| Partner | Owns | How ML works with them |
| --- | --- | --- |
| PM | The problem and the "why now" | The ML lead owns feasibility, sizing of the ML lever and the honest P(success). The healthiest pattern is that the ML lead co-writes the sizing and the PM co-writes the label choice. |
| Design | How model output appears: a recommendation with an explanation, a confidence-aware UI, graceful empty states | Many ML wins are unlocked by UI (more slots, better thumbnails, a "because you watched" row) and many are destroyed by it. |
| Data science | Metric definitions, experiment design and causal readouts | ML engineers who argue with the metric definition after seeing results lose credibility; argue before. |

Disagreements are resolved by agreeing the decision rule in advance. Leadership skills for this are expanded in [Staff and principal leadership](./24_staff_and_principal_leadership.md).

### Key takeaways

- Walk the chain explicitly: decision, behaviour, metric roll-up, headroom, cost and opportunity cost. Each link is checkable by logging, experiments, the metric tree and post-launch review.
- Climb the ladder from business goal to driver, surface, lever, decision, target, label and metrics; choosing the target (for example uplift rather than raw purchase probability) is the product decision.
- Build metric trees with arithmetic edges, owned and sensitive leaves and explicit denominators; attribute changes in log space, and evaluate at the level where driver coupling closes (revenue per visitor, not CTR).
- Separate the north star, input metrics, guardrails and counter-metrics, and validate input metrics as surrogates using past experiments.
- Size before building: funnel loss, oracle headroom, counterfactual IPS and painted-door tests, multiplied into an impact range with the most uncertain factor named.
- Prioritise by P(success) times impact times durability over cost, manage a portfolio, and treat a strong heuristic as the baseline ML must beat by more than its running cost.
- Launch in steps with a long-term and global holdback, because novelty decay and sub-additivity shrink stacked wins; express trade-offs as exchange rates or constraints with a priced multiplier.
- When metrics surprise you, rule out boring causes and mix shift (Simpson's paradox) before blaming the model, and write PRDs with pre-registered decision rules and kill criteria.

## Question bank

Seventeen questions, ordered from mechanics of metric decomposition to org-level strategy. Many are deliberately open; the model answers show one strong path, not the only one.

### Foundations

#### Q36.1 — From business goal to ML objective
`Level: Foundations` · `Type: Strategy` · `Time: ~12 min`

**Ask:** The CEO says the company goal this year is to grow marketplace GMV by 10%. You lead ML for discovery. Walk me from that sentence to a concrete model, label and online metric.

**Listen for:**

- Decomposes GMV into drivers before mentioning any model
- Identifies surfaces and their share of GMV from funnel data
- Names the decision that changes and the behaviour it influences
- Chooses a label deliberately and explains what it rewards and what it misses
- Distinguishes offline metric, online primary metric and guardrails

<details markdown="1">
<summary>Model answer</summary>

First, decompose. GMV $=$ visitors $\times$ purchasing-session rate $\times$ orders per purchasing session $\times$ AOV. Ask for the funnel: where purchases originate (say search 60%, home feed 25%, notifications 15%), conversion by surface, and loss points. Ten per cent of GMV is large; it will not come from one model, so I am building a portfolio and the first job is to find where the headroom is.

Second, pick surfaces by size times headroom. Suppose search has a 12% null-result rate and a 30% long-tail share where purchases per search are half the head rate; the home feed shows strong engagement for repeat buyers but new users convert at a third of the rate of returning users. Candidate levers: long-tail retrieval in search, new-user ranking on the feed, and notification targeting.

Third, for the top lever, name the decision. Search long-tail: "which items are retrieved and in what order for queries with weak lexical match". The behaviour change: users find a buyable item rather than reformulating or leaving.

Fourth, model and label. A bi-encoder retrieval stage trained on (query, purchased or added-to-cart item) pairs, with hard negatives from impressions without engagement, plus a ranking model whose target is expected GMV per impression, $\hat{p}_{\text{click}} \cdot \hat{p}_{\text{buy}\mid\text{click}} \cdot \text{price}$. Label risks: purchases are sparse on the tail, so I would use add-to-cart as an auxiliary task; purchase labels carry position bias and delayed attribution (use a 7-day window and correct for delay).

Fifth, metrics. Offline: recall@100 of purchased items on held-out long-tail queries, GMV-weighted NDCG. Online primary: GMV per search session (or per visitor if search changes cross-surface behaviour). Guardrails: null-rate, latency p99, return rate (to catch ranking that sells things people regret), seller concentration. Decision rule written before launch.

Finally, size it: if long-tail is 30% of searches, an oracle would lift tail purchases 20%, and we realise a third, that is $0.6 \times 0.3 \times 0.2 \times 0.33 \approx 1.2\%$ GMV. Good, but a tenth of the goal, which tells the CEO and me that we need several such bets plus non-ML levers (supply growth, pricing, shipping speed).

</details>

**Follow-ups:**

- Your online primary is GMV per search session. What if search sessions per user change? (Use per-visitor or per-user metric to avoid denominator effects; check session count as secondary.)
- Why expected GMV rather than purchase probability? (Purchase probability favours cheap items; GMV weighting aligns with the goal but needs a guardrail against pushing expensive items users don't want.)
- What would you deprioritise and why?

**Red flags:**

- Names an architecture in the first minute.
- Uses CTR as the online success metric for a GMV goal.

#### Q36.2 — Build and use a revenue driver tree
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Week over week, ads revenue fell from 10.0 million to 9.5 million dollars. Impressions fell 2%, CTR rose 1%, and CPC fell 4%. Attribute the drop to drivers, and tell me what you'd investigate.

**Listen for:**

- Writes revenue $= I \times \text{CTR} \times \text{CPC}$
- Uses log decomposition for exact, order-independent attribution
- Checks that the drivers reconcile with the total
- Recognises CPC is set by the auction, not directly by the ranker
- Proposes next-level decomposition of the largest driver

<details markdown="1">
<summary>Model answer</summary>

Revenue $R = I \cdot \text{CTR} \cdot \text{CPC}$. Ratios: $I$: 0.98, CTR: 1.01, CPC: 0.96. Product: $0.98 \times 1.01 \times 0.96 = 0.9502$, which matches the 5% drop to 9.5 million. Good, the tree reconciles; if it did not, there would be a logging or definitional problem to fix first.

Log attribution: $\ln 0.9502 = -0.0511$. Contributions: $\ln 0.98 = -0.0202$ (40%), $\ln 1.01 = +0.0100$ (offsetting, $-20\%$ of the drop), $\ln 0.96 = -0.0408$ (80%). Shares of the total drop: impressions about 40%, CTR $-20\%$, CPC about 80%. So CPC is the main driver.

Investigate CPC next. In a generalised second-price auction, the winner pays roughly the runner-up's $\text{bid} \times \text{pCTR}$ divided by the winner's pCTR. CPC can fall because: advertiser bids fell (budget cuts, end of a quarter, a big advertiser paused); auction density fell (fewer competing ads per query, often correlated with the impression drop); pCTR calibration shifted (if pCTR over-predicts for winners, their CPC falls; a model launch that raised CTR by 1% might also have changed calibration); reserve price changes; or mix shift toward cheaper inventory (more mobile, more low-CPC countries).

The CTR rise plus CPC fall plus impression fall is a pattern worth a specific hypothesis: a ranking or pCTR change that favours high-CTR, low-bid ads would raise CTR and lower CPC. Check the experiment log for launches that week. Also decompose CPC by advertiser vertical and country to separate mix from rate (Q36.10).

</details>

**Follow-ups:**

- Why is sequential substitution attribution problematic? (Order-dependent: attributing impressions first then CTR gives different shares than the reverse; logs are symmetric.)
- If the drop is mainly in impressions, what's the next level of the tree? (Sessions $\times$ ad slots per session $\times$ fill rate.)

**Red flags:**

- Adds percentages without noticing the interaction term is ignored or that they reconcile.
- Treats CPC as a quantity the ranking model sets directly.

#### Q36.3 — North star, input metrics and guardrails for a feed
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** You're defining the metric system for a short-video feed. Propose a north star, three input metrics, and guardrails. Then tell me how you'd know your input metrics are any good.

**Listen for:**

- North star reflects long-term value, not raw volume
- Input metrics are movable in an experiment window and causally upstream
- Guardrails include user-harm and ecosystem signals, not only latency
- Validation via experiment-level surrogate analysis, not intuition
- Awareness of gaming and counter-metrics

<details markdown="1">
<summary>Model answer</summary>

North star: weekly active users with at least one "satisfied" session, or daily time spent by retained users, with satisfaction defined by a survey-calibrated model. Raw time spent is tempting but rewards compulsive scrolling and is vulnerable to regret; a satisfaction-adjusted north star is defensible to leadership and to regulators.

Input metrics: (1) per-user meaningful interactions per day (likes, shares, follows, completions over a length threshold), (2) D1 and D7 retention of new users, (3) creator-side: share of new uploads receiving at least $N$ views in 48 hours (supply health).

Guardrails: hides and "not interested" rate, reports per thousand impressions, survey-based satisfaction on a random 0.5% sample, latency and crash rate, policy-violating exposure, and diversity of creators consumed per user.

Counter-metrics: if completion rate is an input, pair it with average video length shown (to catch a ranker that wins completions by pushing shorter clips).

Validating input metrics: assemble all past experiments with both short-term input effects (two weeks) and long-term north-star effects from holdbacks (8-12 weeks). Regress long-term effect on short-term effects across experiments; a good surrogate has a stable slope with the correct sign across change types. Treatment-level correlation (across experiments) is what matters, not user-level correlation: users who like a lot also retain more, but an intervention that raises likes may not raise retention. Re-validate annually because the relationship drifts as the product changes.

</details>

**Follow-ups:**

- An experiment raises interactions 2% and lowers survey satisfaction 1%. Ship? (Depends on the validated exchange rate; default no without long-term holdout evidence.)
- How many past experiments do you need for surrogate validation? (Dozens at least; use meta-analytic shrinkage.)

**Red flags:**

- Picks DAU as north star with no notion of quality.
- Validates surrogates with user-level correlations.

#### Q36.4 — When not to use ML
`Level: Foundations` · `Type: Strategy` · `Time: ~8 min`

**Ask:** A PM asks for an ML model to decide which of five shipping options to show first at checkout. What do you do?

**Listen for:**

- Asks what the decision affects and what the current default is
- Recognises small decision space and likely strong heuristic
- Proposes an experiment between simple policies or a bandit before a model
- Considers user expectation, trust and explainability
- Prices maintenance cost against likely lift

<details markdown="1">
<summary>Model answer</summary>

First, what is the goal: conversion, margin, delivery promise accuracy? Five options and one slot is a tiny decision space. Most of the value is likely captured by a rule ("cheapest that meets the user's past-preferred speed", or "the default the user selected last time") and the remainder is personalisation over a handful of features (basket value, past choices, address region).

Plan: (1) look at logs for how often users change the default; if 90% accept the cheapest, there is little headroom. (2) Run an A/B or a small multi-armed bandit over 3-4 simple policies; that directly measures the conversion and margin effects. (3) If the bandit shows strong heterogeneity across segments, a contextual bandit with a dozen features is the natural next step, not a deep model.

Arguments against a complex model here: low headroom, user expectation of a predictable checkout (a model that changes the default between visits feels manipulative), regulatory risk in some markets around default choices, and permanent maintenance cost. A rule that is within 0.1% of a model and costs nothing to run is the right answer until data says otherwise.

</details>

**Follow-ups:**

- How would you quantify headroom from logs? (Rate of overriding the default; oracle that picks each user's eventual choice as default and simulates the conversion effect.)
- What if legal asks you to explain why a user saw a given default?

**Red flags:**

- Jumps to a neural model with embeddings.
- Never asks what fraction of users change the default.

#### Q36.5 — A metric tree for a small feature: spell correction
`Level: Foundations` · `Type: Design` · `Time: ~8 min`

**Ask:** The team wants to ship a new "did you mean" spell-correction model in search. Before anyone trains anything, sketch the metric tree: what is the success metric, what are the driver metrics under it, and what are the guardrails? Then give a rough estimate of the most this feature could move search conversion.

**Listen for:**

- Starts from the user problem (misspelled queries that fail) rather than from model accuracy.
- Splits the effect into *how often it fires*, *how often it is right when it fires*, and *what a correct fix is worth*.
- Has a guardrail for harm on queries that were not misspelled (brand names, rare words, slang).
- Produces a ceiling estimate with numbers, and notices it is small at top line but large on the affected slice.

<details markdown="1">
<summary>Model answer</summary>

**Success metric.** The feature exists to rescue failing queries, so the primary metric is **conversion (or success rate) on misspelled queries**, with site-wide search conversion as the top-line it rolls up into. Do not use "correction accuracy" as the success metric; it is a driver.

**Driver tree.** The incremental conversions the feature adds can be written as a product:

$$
\Delta \text{conv} = Q \cdot p_{\text{miss}} \cdot r \cdot a \cdot (c_{\text{fixed}} - c_{\text{broken}}) - Q \cdot p_{\text{ok}} \cdot f \cdot h
$$

- $Q$: searches per day.
- $p_{\text{miss}}$: share of queries that are genuinely misspelled.
- $r$: trigger recall, the share of misspelled queries where we offer or apply a correction.
- $a$: precision of the correction when we trigger on a misspelled query (the right fix).
- $c_{\text{fixed}} - c_{\text{broken}}$: conversion lift when a broken query is fixed.
- Second term: harm. $p_{\text{ok}}$ is the share of correct queries, $f$ the false-trigger rate on them, $h$ the conversion lost when we "correct" something that was right (rewriting "Nikon Z" to "Nikon" or a slang term to a dictionary word).

Each leaf maps to a team lever: $r$ and $f$ are the trigger classifier, $a$ is the candidate generator and ranker, $h$ depends on UX (a suggestion link costs much less than a silent rewrite).

**Ceiling estimate.** Assume 100M searches/day, 8% misspelled, perfect $r$ and $a$, misspelled queries convert at 2% today and correctly spelled ones at 6%. Ceiling:

$$
100\text{M} \times 0.08 \times (0.06 - 0.02) = 320\text{k extra conversions/day}
$$

Against a base of roughly $100\text{M} \times (0.92 \times 0.06 + 0.08 \times 0.02) \approx 5.68\text{M}$, that is about **5.6% top-line** at the ceiling. A realistic model with $r = 0.6$, $a = 0.85$ captures $0.6 \times 0.85 \approx 0.51$ of that ceiling, roughly 2.9%, before subtracting harm. Many search engines already have some correction, so the true headroom is the gap over the current system, which is often much smaller. Size against the incumbent, not against nothing.

**Guardrails and counter-metrics.**

- Conversion on queries that were *not* misspelled (catches false triggers).
- Rate of users clicking "search instead for [original]" — a direct, cheap harm signal.
- Zero-result rate and reformulation rate (should fall on corrected queries).
- Latency, since correction adds a step before retrieval.
- Slices: brand and product names, non-English and transliterated queries, new product launches whose names are not yet in the dictionary.

**Measurement note.** The treatment only touches misspelled queries, so a site-wide A/B test dilutes the effect by about 12x. Analyse the triggered population (queries where either arm *would* have triggered, which needs counterfactual logging in control) for power, and report the diluted top-line for the business.

</details>

**Follow-ups:**

- Silent auto-rewrite or a "did you mean" link? How does that change $h$ and $r$?
- How do you label $p_{\text{miss}}$ cheaply? (Reformulation pairs in logs: a query followed within seconds by a near-edit-distance query that converts.)
- Why do you need counterfactual triggering in control, and what bias appears without it?

**Red flags:**

- Success metric is offline correction accuracy with no link to conversion.
- No harm term; assumes corrections can only help.
- Sizes the win against zero instead of against the existing correction system.

#### Q36.6 — Is "saves" a good proxy for retention?
`Level: Foundations` · `Type: Concept` · `Time: ~6 min`

**Ask:** A recommendations team optimises and A/B tests on "items saved per user", because 30-day retention is too slow and too noisy to read in a two-week test. Leadership asks whether saves is a trustworthy stand-in. What evidence would convince you, and what would make you stop trusting it?

**Listen for:**

- Distinguishes correlation across users from correlation across *experiments* (treatment effects).
- Wants historical A/B tests where both the proxy and the long-term metric were measured.
- Checks directional agreement and sign errors, not just a correlation coefficient.
- Knows proxies decay once teams optimise them (Goodhart) and plans to re-validate.

<details markdown="1">
<summary>Model answer</summary>

**The wrong evidence.** "Users who save more retain better" is a cross-sectional correlation. It mostly says engaged users do many things. It does not say that a *change* that increases saves will increase retention. A ranker that pushes cheap, saveable listicles could raise saves and leave retention flat.

**The right evidence: treatment-effect agreement.** Collect past experiments where both metrics were measured long enough. For each experiment $i$ you have $\Delta_{\text{save},i}$ (2 weeks) and $\Delta_{\text{ret},i}$ (30-day retention, maybe from a long-running holdback). Then check:

1. **Sign agreement.** What fraction of experiments with a significant save lift also moved retention in the same direction? Count the opposite-sign cases explicitly; those are the dangerous ones.
2. **Slope.** Regress $\Delta_{\text{ret}}$ on $\Delta_{\text{save}}$ across experiments. A stable positive slope gives an exchange rate: "+1% saves is worth about +0.1pp retention".
3. **Noise correction.** Each $\Delta$ is estimated with error, so raw correlation across experiments is biased toward zero, and small noisy experiments can create fake agreement too. Weight by precision, or use only well-powered tests.
4. **Coverage.** Were the past experiments similar to what you will run next? A proxy validated on UI tests may not hold for ranking changes.

With 20-40 experiments this is a rough check, not proof. That is normal; the goal is to catch a proxy that is plainly broken.

**What makes you stop trusting it.**

- A launch that wins on saves and then shows a flat or negative long-term holdback.
- The save rate rising faster than any other engagement signal (sign of a gaming path, e.g. a more prominent save button).
- The mechanism of the change bypasses the user value saves was supposed to capture (UI nudges, notifications asking users to save).

**Practical setup.**

- Keep a small long-running holdback (1-5% of users) on the old system so the long-term metric can be checked quarterly.
- Treat saves as an *input* metric with retention as the north star, and record the exchange rate in the metric spec.
- Re-validate when the product or model changes a lot, because the more a team optimises a proxy, the weaker it gets.
- If several short-term signals are available, combine them into a surrogate index trained to predict the long-term metric, which tends to be more robust than any single proxy (see [causal inference](./30_causal_inference_beyond_ab_tests.md)).

**One-line answer:** trust a proxy because past *treatment effects* on it agreed with treatment effects on the goal, not because engaged users have more of it.

</details>

**Follow-ups:**

- Two past experiments raised saves and hurt retention. What do they have in common, and what do you change?
- How large does a holdback need to be to detect a 0.2pp retention change?
- When would you prefer a composite surrogate index over one proxy?

**Red flags:**

- Cites a user-level correlation as proof.
- No plan to ever measure the long-term metric again.
- Treats a validated proxy as permanently valid.

### Depth

#### Q36.7 — Sizing ranking headroom with a perfect-ranker oracle
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Your team wants two quarters to build a new feed ranker. Before approving, estimate the maximum possible click gain from better ranking using only logged data. Show the computation and its biases.

**Listen for:**

- Position-bias model for expected clicks
- Oracle re-ranks the shown slate by true relevance
- Distinguishes ranking headroom from retrieval headroom
- Identifies the biases (only clicked items have known relevance; oracle uses hindsight)
- Converts headroom into a realistic expected lift range

<details markdown="1">
<summary>Model answer</summary>

Use a position-based click model: $P(\text{click at } k) = \theta_k \, r_{i}$ with $\theta_k$ the examination probability (estimated from randomised swaps or result randomisation) and $r_i$ the item's attractiveness. Expected clicks for ranking $\pi$: $\sum_k \theta_k r_{\pi(k)}$.

Estimate $r_i$ for shown items: for clicked items, inverse-propensity estimates $\hat{r}_i \approx \text{click}_i / \theta_{k_i}$ averaged over many impressions of the same item to the same context; for a per-session oracle, the simplest bound is to move every clicked item to the top positions (in order of $\hat{r}$) and recompute expected clicks under $\theta$.

Numbers: $\theta = (1.0, 0.7, 0.5, 0.35, 0.25, \ldots)$ for 10 slots, with the last five summing to about 0.9 so that $\sum_k \theta_k = 3.7$. A typical session has one click at position 4 with $\hat{r} = 0.3$ and other items at $\hat{r} \approx 0.05$. Current expected clicks $\approx 0.35 \times 0.3 + \sum_{\text{others}} \theta_k \times 0.05$. With $\sum \theta = 3.7$ over 10 slots, others contribute $(3.7 - 0.35) \times 0.05 = 0.168$, so current $\approx 0.273$. Oracle puts the 0.3 item at slot 1: $1.0 \times 0.3 + (3.7 - 1.0) \times 0.05 = 0.435$. Upper bound $\approx +59\%$ on this session. Averaged over sessions, including those already well-ranked, mature systems typically land in the range of a 10-30% oracle gap on clicks.

Biases: (1) **Hindsight optimism**: the oracle uses realised clicks, which include noise; a model can at best learn $E[r \mid x]$, not the realised outcome. Correct by using item-context averages rather than per-session realisations, which shrinks the bound substantially. (2) **Only the shown slate**: the oracle cannot surface unretrieved items, so this bounds ranking, not retrieval. (3) **Unclicked items have unknown relevance**: assuming them low biases the bound up for sessions where the user left satisfied. (4) **Behavioural feedback**: better ranking changes session length and future visits, not captured.

From bound to plan: a realistic model captures a third to a half of a de-noised gap. If the de-noised gap is 12% clicks and clicks translate to the north star with elasticity 0.3, a two-quarter ranker yields roughly $12\% \times 0.4 \times 0.3 \approx 1.4\%$ on the north star. Compare with alternatives before approving.

</details>

**Follow-ups:**

- How would you bound retrieval headroom? (Fraction of eventual purchases or clicks, found via other paths, that were absent from the candidate set; replay with a larger candidate set offline.)
- What if your position bias estimate is wrong? (Sensitivity analysis: bound under several $\theta$ curves.)

**Red flags:**

- Treats offline AUC gain as the headroom estimate.
- Ignores that the oracle uses realised rather than expected relevance.

#### Q36.8 — Funnel loss analysis for search
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** Here's a search funnel per 100 searches: 12 zero-result, 18 results with no click, 70 with a click, 20 add-to-cart, 8 purchases. Where would you invest, and what further cuts of the data do you need before deciding?

**Listen for:**

- Treats each loss stage as a different hypothesis with a different owner
- Separates "no click because satisfied" from "no click because bad"
- Uses reformulation and abandonment as signals of failure
- Recognises non-ML causes (price, shipping, stock)
- Proposes sizing per stage, not just percentage drop

<details markdown="1">
<summary>Model answer</summary>

Stages and hypotheses:

- **Zero-result (12%)**: catalogue gaps (we don't sell it), vocabulary mismatch (we sell it under other words), spelling, over-strict filters. Cut by: query frequency band, whether a reformulation within 60 seconds found results, whether the user later bought a matching item. If half of zero-result queries have a later successful reformulation, semantic retrieval and query rewriting can recover them; if most are true catalogue gaps, it's a supply problem for the business team.
- **No click (18%)**: some is good abandonment (price check, the snippet answered it); some is poor relevance. Cut by reformulation rate, time-to-abandon and whether the user returned to purchase from another path. A side-by-side human rating of a sample of no-click result pages separates relevance failure from good abandonment.
- **Click to add-to-cart (70 to 20)**: product detail page quality, price, reviews, delivery date. Ranking can help by surfacing items with better conversion propensity, but much of this is non-ML (price competitiveness, shipping promise).
- **Cart to purchase (20 to 8)**: checkout friction, shipping cost reveal, payment failures. Almost entirely non-ranking; huge drop but mostly owned by checkout.

Sizing: the value per recovered search differs by stage. Recovering a zero-result search into the average funnel is worth roughly the average purchase rate per search with results, $8/88 \approx 9\%$ purchases. Recovering 4 of the 12 zero-result searches yields $4 \times 0.09 \approx 0.36$ purchases per 100 searches, about $+4.5\%$ purchases. Improving click-to-cart from 20/70 to 21/70 via ranking yields $+5\%$ carts and roughly $+5\%$ purchases if downstream rates hold. Both are similar in size; the zero-result fix is usually cheaper and more certain (query rewriting, semantic retrieval fallback), so it goes first.

</details>

**Follow-ups:**

- The cart-to-purchase drop is the biggest. Why not attack it? (It probably is the largest absolute opportunity, but owned by checkout and not an ML lever; flag it to leadership with the number.)
- How would you detect good abandonment automatically?

**Red flags:**

- Treats all no-click searches as failures.
- Proposes a single model to fix the whole funnel.

#### Q36.9 — Choosing the label
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** You're building recommendations for a jobs marketplace. Candidates for the training label: click on job, apply, recruiter views application, interview, hire. Which do you use and why?

**Listen for:**

- Trades off label density against alignment with value
- Recognises two-sided marketplace: candidate and employer value
- Considers delay, sparsity and attribution
- Proposes multi-task or chained modelling rather than one label
- Mentions congestion: popular jobs get flooded

<details markdown="1">
<summary>Model answer</summary>

Value to the business and to both sides comes from hires (and, for employers, qualified applications). But label density falls steeply: per 1,000 impressions perhaps 50 clicks, 8 applies, 3 recruiter views, 0.5 interviews, 0.05 hires. Hires are delayed weeks to months and poorly attributed.

Choosing click alone optimises curiosity and title attractiveness; choosing apply optimises volume of applications, which floods popular jobs and harms employers (they receive hundreds of unqualified applications) and candidates (low response rates, discouragement). Choosing hire is too sparse to train on directly.

Approach: a chained multi-task model, $P(\text{apply}\mid\text{imp}) \cdot P(\text{recruiter positive}\mid\text{apply})$, where the second factor models two-sided fit using recruiter actions (view, message, advance) which are denser than hires and available within days. Rank by expected "qualified application" value. Add a congestion term: the marginal value of one more application to a job that already has 300 is lower than to a job with 5, so down-weight by a concave function of current applicant count. Use hires as a long-horizon validation metric and as a calibration target via a small delayed-feedback head.

Online: primary is "applications receiving a positive recruiter response per active job seeker"; guardrails on applies per job (concentration), employer satisfaction and job seeker response rate.

</details>

**Follow-ups:**

- How would you handle the fact that recruiter actions are biased by your own ranking? (Recruiters see ranked applicant lists too; position bias on the employer side.)
- What changes if the business charges employers per application?

**Red flags:**

- Picks "apply" without considering the employer side.
- Picks "hire" without addressing sparsity and delay.

#### Q36.10 — Every segment up, aggregate down
`Level: Senior` · `Type: Math` · `Time: ~10 min`

**Ask:** After a launch, CTR is up in every country, yet global CTR fell 3%. The VP asks whether we should roll back. Explain and quantify.

**Listen for:**

- Names Simpson's paradox and mix shift
- Writes the mix/rate decomposition
- Checks whether the mix shift was caused by the launch
- Points to the randomised experiment readout, not pre/post aggregates
- Chooses a better aggregate metric

<details markdown="1">
<summary>Model answer</summary>

Global CTR $= \sum_s w_s c_s$. If every $c_s$ rose but $\sum_s w_s c_s$ fell, the weights shifted toward low-CTR countries. Decompose:

$$
\Delta \text{CTR} = \sum_s \Delta w_s \, c_s^{0} + \sum_s w_s^{0} \, \Delta c_s + \sum_s \Delta w_s \, \Delta c_s.
$$

Illustration with two groups (numbers exaggerated for clarity): high-CTR market A at 5.0% and low-CTR market B at 2.0%, weights 0.6/0.4, global 3.8%. After: A 5.1%, B 2.1%, weights 0.45/0.55, global $0.45 \times 5.1 + 0.55 \times 2.1 = 3.45\%$. Mix term $= (-0.15)(5.0) + (0.15)(2.0) = -0.45$ pp; rate term $= 0.6 \times 0.1 + 0.4 \times 0.1 = +0.10$ pp; interaction $= -0.015 + 0.015 = 0$. Net $-0.35$ pp ($-9\%$). The rate effect, which is what the launch controls, is positive.

Two questions follow. (1) Was the mix shift caused by the launch? If the launch was a growth feature that brought many new users from market B, the shift is a success that dilutes a ratio. If it is a coincident marketing campaign, it is unrelated. (2) What does the A/B test say? In a properly randomised experiment, treatment and control have the same mix, so the treatment effect on CTR is clean. Pre/post global numbers should never drive a rollback decision.

Better aggregates: report a mix-adjusted CTR (fixed weights from a reference period) alongside the raw one, and prefer per-user totals (clicks per user) over ratios when the user population is changing.

</details>

**Follow-ups:**

- What if the treatment itself changes the mix within the experiment (for example, more sessions from casual users)? (Then per-impression CTR is a biased comparison; use per-user metrics, which are randomised.)
- How would you build tooling so this is caught automatically?

**Red flags:**

- Recommends rollback based on the aggregate.
- Cannot write the decomposition.

#### Q36.11 — "Engagement dropped 3% on Tuesday — go"
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Daily engagement on the main feed dropped 3% on Tuesday versus the previous Tuesday. Nothing obvious launched. You're on point. Go.

**Listen for:**

- Clarifies metric definition and checks data validity first
- Structured triage: data, calendar, external, internal changes, segments
- Segments along dimensions that separate hypotheses (platform, app version, country, new vs returning, surface)
- Distinguishes numerator vs denominator movement
- Knows when to stop and what to communicate

<details markdown="1">
<summary>Model answer</summary>

**Step 0: Is it real?** Confirm the metric definition (sessions, time spent, interactions per DAU?), check pipeline completeness (late-arriving partitions, a logging schema change), compare with an independent source (server-side request logs vs client events). A significant fraction of alarming drops are logging: an app release that changed when an event fires, or a partition that landed late.

**Step 1: Is it unusual?** Compare to the distribution of week-over-week changes for that day; 3% might be within two standard deviations around holidays. Check calendar (public holiday in a big market, a major sports final, an exam period, daylight saving change).

**Step 2: Numerator or denominator?** If engagement is per-DAU, did DAU rise (new low-engagement users from a campaign) or did total engagement fall? Mix shift (Q36.10) is a frequent culprit.

**Step 3: Segment.** Platform and app version (a new client release with a bug), country (outage, regulation, internet disruption), new vs returning users, surface within the app (one module broken), traffic source. A drop concentrated in one app version points to the client; concentrated in one country points to an external event or a localisation bug; uniform across segments points to a server-side change.

**Step 4: Internal changes.** Experiment platform: experiments ramped that day, especially ones with large allocations; model refresh (a daily retrain with bad data, for example a feature whose upstream table was empty, producing a degraded model); config changes; infra incidents (feature store latency causing fallback to a default ranker); supply-side changes (a big creator or seller left, content moderation sweep removed inventory).

**Step 5: Confirm and act.** If a model refresh is implicated: compare score distributions and feature null rates between Monday's and Tuesday's models; roll back to the previous model in a small slice and see if the metric recovers. Communicate early: a short status ("investigating; ruled out logging and calendar; leading hypothesis is X; next update in 2 hours").

Production note: the most common root causes in large feed systems are, roughly, logging and client changes, upstream data issues feeding daily retrains, and experiment ramps; genuine organic behaviour change is rarer than people assume, but it happens (a competitor launch, news events).

</details>

**Follow-ups:**

- It's concentrated in Android, latest app version, only in the video module. What next? (Client bug or event logging change; check crash rates and event firing; engage the client team.)
- How would you prevent the bad-retrain scenario? (Model validation gates on feature null rates, score distribution drift and offline metrics against a golden set before promotion; see [Production ML systems](./22_production_ml_systems.md).)

**Red flags:**

- Starts by retraining or looking at model architecture.
- No segmentation strategy; random walk through dashboards.

#### Q36.12 — CTR fell after we launched AI answers. Did we fail?
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** You launched an LLM-generated answer block at the top of search results. In the A/B test, result CTR dropped 9% and queries per user rose 2%. Half the room says the launch hurt users; the other half says the answers are solving tasks without a click. Rebuild the metric tree so you can tell which story is true.

**Listen for:**

- Recognises that CTR assumes value flows through clicks, which an answer block breaks (zero-click success).
- Defines task-level success that counts both clicked and unclicked success.
- Uses concrete signals for unclicked success: no reformulation, no return to search on the same task, dwell on the answer, explicit feedback, downstream actions.
- Calls out the queries-per-user ambiguity (more engagement vs more failure and reformulation).
- Adds guardrails for answer quality (factuality) and for publisher or seller traffic.

<details markdown="1">
<summary>Model answer</summary>

**Why the old tree breaks.** The classic search tree is roughly *success = queries × CTR × post-click satisfaction*. That only works if success requires a click. An answer block can resolve the task on the page, so lower CTR is predicted by *both* stories. Queries per user is ambiguous too: it rises when users like the product and also when they reformulate because the answer was wrong.

**New root: task success rate.** Group queries into tasks (same user, short gap, semantically related queries). Then:

$$
\text{Success} = P(\text{click success}) + P(\text{no-click success})
$$

- *Click success*: a click with long dwell or a downstream conversion, no quick return.
- *No-click success*: the answer was viewed (visible for some seconds, expanded, or scrolled through), and the task ended without a reformulation or a return to search on the same task within, say, 30 minutes.
- *Failure*: abandonment after reformulations, quick back-clicks, explicit thumbs down.

No-click success is a heuristic label, so calibrate it: sample sessions for human rating, or run a short in-product survey ("Did this answer your question?") on a small share of tasks to estimate its precision.

**Diagnosing the two stories.**

| Signal | "Answers solve tasks" | "Answers hurt" |
|---|---|---|
| Reformulation rate per task | down | up |
| Tasks per user | up or flat | flat |
| Queries per task | down | up |
| Survey or rater success | up | down |
| Long clicks per task | slightly down | down sharply |

The key move is to split the +2% queries per user into **tasks per user × queries per task**. If tasks per user rose and queries per task fell, people are returning more often with new needs: good. If queries per task rose, people are struggling: bad.

**Slice by query intent.** Expect wins on factual and "how do I" queries, and losses on navigational, shopping and local queries where users want to go somewhere. A launch can be net positive while hurting a slice; the fix is a trigger model that suppresses the block where it loses, not a rollback.

**Guardrails.**

- Answer factuality and citation correctness (sampled human or LLM-judge evaluation, with judge calibrated against humans).
- Outbound traffic to publishers or sellers. If the ecosystem depends on clicks, a large drop is a long-term supply risk even when users are happy today.
- Ads revenue per query, since the answer pushes ads down.
- Latency and serving cost per query.

**Decision.** Launch if task success rises overall with no guardrail breach, ship with intent-based triggering, and keep a long-term holdback because novelty can inflate early answer engagement. See [online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md) and [LLMs for search](./19_llms_for_search_and_recommendation.md).

</details>

**Follow-ups:**

- How do you define a "task" boundary, and how sensitive are results to the 30-minute choice?
- The LLM judge says answers are 95% correct; human raters say 85%. Which do you report and how do you fix the gap?
- Publisher clicks fell 15%. Who decides if that is acceptable, and what exchange rate would you propose?

**Red flags:**

- Declares failure or success from CTR alone.
- Treats more queries per user as automatically good.
- No measure of answer correctness.

#### Q36.13 — Code it: attribute a change down a mixed sum-and-product tree
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Real driver trees mix node types: revenue is a *product* of sessions, ad CTR and CPC, while sessions is a *sum* of new and returning sessions. Write a function that takes the tree with week-0 and week-1 leaf values and returns each leaf's contribution to the absolute change in revenue, such that the contributions add up exactly to the total change and do not depend on the order of the children.

**Listen for:**

- Sum nodes split exactly by child deltas; product nodes need a log-based split.
- Knows the logarithmic mean trick (LMDI) that turns log shares into exact absolute amounts.
- Pushes a node's contribution down to its children by rescaling, and checks the result reconciles.
- Names edge cases: zero or negative values, and subtrees whose children cancel out.

<details markdown="1">
<summary>Model answer</summary>

**Math.** For a sum node $P = \sum_i x_i$, the split is exact and trivial: child $i$ contributes $\Delta x_i$.

For a product node $P = \prod_i x_i$, logs make it additive: $\ln(P_1/P_0) = \sum_i \ln(x_{i,1}/x_{i,0})$. To turn log shares into absolute amounts, multiply by the **logarithmic mean**

$$
L(P_1, P_0) = \frac{P_1 - P_0}{\ln P_1 - \ln P_0}
$$

so child $i$ contributes $L \cdot \ln(x_{i,1}/x_{i,0})$. These sum to $L \ln(P_1/P_0) = P_1 - P_0$ exactly, with no leftover interaction term and no dependence on order. This is the LMDI method from energy economics.

**Recursion.** If node $c$ is responsible for amount $C_c$ of the root change, and its own change $\Delta c$ splits into $d_g$ over its children $g$, give child $g$ the amount $C_c \cdot d_g / \Delta c$.

```python
import math
from dataclasses import dataclass, field

@dataclass
class Node:
    name: str
    op: str = "leaf"          # "leaf", "sum" or "prod"
    children: list = field(default_factory=list)
    v0: float = 0.0
    v1: float = 0.0

def evaluate(node):
    if node.op == "leaf":
        return node.v0, node.v1
    vals = [evaluate(c) for c in node.children]
    if node.op == "sum":
        node.v0, node.v1 = sum(a for a, _ in vals), sum(b for _, b in vals)
    else:
        node.v0, node.v1 = math.prod(a for a, _ in vals), math.prod(b for _, b in vals)
    return node.v0, node.v1

def log_mean(a, b):
    if a == b:
        return a
    return (a - b) / (math.log(a) - math.log(b))

def split(node):
    """Exact split of node.v1 - node.v0 across its direct children."""
    if node.op == "sum":
        return {c.name: c.v1 - c.v0 for c in node.children}
    L = log_mean(node.v1, node.v0)
    return {c.name: L * math.log(c.v1 / c.v0) for c in node.children}

def attribute(node, share=None, out=None):
    """Push node's contribution to the root down to the leaves."""
    out = {} if out is None else out
    delta = node.v1 - node.v0
    share = delta if share is None else share
    if node.op == "leaf":
        out[node.name] = out.get(node.name, 0.0) + share
        return out
    parts = split(node)
    scale = share / delta if abs(delta) > 1e-12 else 0.0
    for c in node.children:
        attribute(c, parts[c.name] * scale, out)
    return out

new = Node("new_sessions", v0=2.0e6, v1=1.6e6)
ret = Node("returning_sessions", v0=8.0e6, v1=8.2e6)
sessions = Node("sessions", "sum", [new, ret])
rev = Node("revenue", "prod", [sessions,
           Node("ad_ctr", v0=0.020, v1=0.021),
           Node("cpc", v0=0.50, v1=0.48)])
evaluate(rev)
contrib = attribute(rev)
assert abs(sum(contrib.values()) - (rev.v1 - rev.v0)) < 1e-6
```

**Result.** Revenue goes from 100,000 to 98,784 (change of -1,216). Contributions: new sessions about -4,016, returning sessions +2,008, ad CTR +4,849, CPC -4,057. They sum to -1,216. The story: a drop in new users and lower CPC were mostly offset by better CTR. The next question is why new sessions fell 20% (acquisition channel, app store, seasonality).

**Edge cases to raise.**

- **Zero or negative values** break logs. Leaves like "net revenue after refunds" can be negative; use a sum node for those, or fall back to Shapley values over the children (exact but exponential in fan-out, fine for 3-6 children).
- **Cancelling subtrees.** If new sessions fall by 400k and returning rise by 400k, the sessions node has zero change and gets zero contribution, so both children get zero too. The attribution is correct but hides a big shift. Always show each node's own change next to its attributed contribution.
- **Ratio leaves are coupled.** CTR and CPC are not independent; the attribution is accounting, not causation. It tells you where to look, not what caused it.

</details>

**Follow-ups:**

- Show that the Shapley value for a two-factor product gives the same answer as the "average of both orderings" rule. How does it compare to LMDI?
- How would you add a mix-versus-rate split for a node that is a weighted average of segment rates?
- How would you present this to a VP who wants one number per team?

**Red flags:**

- Sequential substitution, so results change with child order.
- Percentage contributions that are added up with no check that they reconcile.
- Presents the attribution as the cause of the change.

### Staff

#### Q36.14 — Prioritising a roadmap by expected value
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** You have 12 engineers for the next half and four candidate projects: (A) a new ranker architecture, (B) a feature store migration, (C) query rewriting for null searches, (D) an LLM-generated product summary module. Your PM has scored them with RICE. How would you prioritise, and what's wrong with RICE here?

**Listen for:**

- Expected value with explicit P(success), impact range and cost
- Handles enabling work (B) via option value, not direct impact
- Recognises sub-additivity and dependencies
- Portfolio thinking: risk mix and sequencing
- Concrete critique of RICE scales

<details markdown="1">
<summary>Model answer</summary>

Size each with the same template: impact on the north star (range), P(success), cost (engineer-months), durability.

- **A, new ranker:** impact 1-2% GMV if it works, P(success) around 0.4 in a mature system, cost 6 engineers for 6 months (36 EM). EV $\approx 0.4 \times 1.5\% = 0.6\%$, so about 0.017% per EM.
- **B, feature store migration:** direct impact near zero. But it reduces feature iteration time from 3 weeks to 3 days, and training-serving skew incidents that cost roughly one engineer per month. Option value: if it doubles the experiment velocity of the ranking team for two years, and their historical yield is 2% per year, the incremental value is on the order of 1-2% over two years, discounted by execution risk (P around 0.7). Cost 24 EM.
- **C, query rewriting:** sized from funnel loss at 0.5-1% GMV, P(success) 0.7 (well-trodden technique, clear data), cost 12 EM. EV $\approx 0.7 \times 0.75\% = 0.53\%$, about 0.044% per EM, the best ratio.
- **D, LLM summaries:** impact highly uncertain (-0.5% to +1.5%; could hurt via latency and hallucination), P(success) 0.3, cost 18 EM plus serving. EV low but information value high: it tests a strategic hypothesis about generative UX.

Plan for 72 EM: C first (fast, high EV, ships in the first quarter), B in parallel (it compounds), a scoped version of D as a two-person painted-door or offline-quality study (6 EM) with a go/no-go gate, and defer A until B lands, because A built on the old feature pipeline will be slower and will need rework. Total $12 + 24 + 6 = 42$ EM committed, with 30 EM reserved for A starting mid-half once B unblocks it, or for doubling down on C.

RICE problems: (1) ordinal impact scale (0.25 to 3) cannot express that C may be ten times A per EM; (2) "Confidence" is a fudge factor without base rates; (3) zero "Reach" for B because it touches no users directly, so enabling work always loses; (4) treats projects as independent when A and B are coupled and A and C partially share headroom (better retrieval and better ranking overlap); (5) no notion of variance or information value, so exploratory bets like D are either over- or under-funded arbitrarily.

</details>

**Follow-ups:**

- Leadership insists on D being fully staffed for a demo. How do you respond? (Make the trade-off explicit in EV terms; propose a gated plan; disagree and commit if overruled, see [Staff and principal leadership](./24_staff_and_principal_leadership.md).)
- How do you calibrate P(success) estimates over time? (Track predicted vs realised outcomes across halves; the post-launch review loop.)

**Red flags:**

- Ranks by gut or by excitement.
- Zero value assigned to infrastructure.

#### Q36.15 — Engagement versus satisfaction
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A new ranker lifts watch time 2.5% in a two-week test. Survey satisfaction is flat, "not interested" taps are up 4%, and the content mix shifted toward a category known for compulsive viewing. Ship or not, and how do you make this decision non-arbitrary in future?

**Listen for:**

- Treats the signals as evidence of possible proxy gaming
- Asks for long-term holdout evidence and new-user cohorts
- Converts the trade-off into an exchange rate grounded in retention data
- Proposes constrained optimisation or a value model change rather than a veto
- Considers ecosystem and reputational effects

<details markdown="1">
<summary>Model answer</summary>

The pattern (time up, satisfaction flat, explicit negative feedback up, mix toward compulsive content) is the signature of optimising a proxy past the point where it tracks value. Two weeks is too short to see the downstream effect on retention, which is where regret shows up.

Decision now: do not ship to 100%. Options: (a) ship to a 10-20% long-term cohort with a 4-8 week readout on D28 retention and survey satisfaction; (b) adjust the value model to penalise predicted "not interested" and add a satisfaction head trained on survey responses, then re-test.

Making it non-arbitrary: build the exchange rate. From past long-term holdouts, regress 8-week retention change on 2-week changes in watch time, negative feedback rate and survey satisfaction. Suppose the fit gives retention $\approx 0.15 \times \Delta \text{watch} - 0.20 \times \Delta \text{neg} + 0.8 \times \Delta \text{sat}$ (all in percent). For this launch: $0.15 \times 2.5 - 0.20 \times 4 + 0 = 0.375 - 0.8 = -0.425\%$ predicted retention. That predicts a long-term loss despite the headline win. This surrogate index becomes the launch criterion, re-estimated periodically.

Structural fix: express ranking as maximising expected engagement subject to a cap on predicted negative feedback, $\max \sum \hat{e}_i$ s.t. $\sum \hat{n}_i \le B$; the Lagrangian gives a value model $\hat{e}_i - \lambda \hat{n}_i$ whose $\lambda$ is the exchange rate, reviewed by product leadership rather than tuned silently by engineers.

</details>

**Follow-ups:**

- Survey response rate is 2% and skewed. How do you use it? (Reweight by propensity to respond; use as calibration target, not sole label.)
- What would change your mind toward shipping?

**Red flags:**

- Ships because the primary metric is significant.
- Treats satisfaction as unmeasurable.

#### Q36.16 — Launch plan with holdbacks
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** Design the launch plan for replacing a heuristic "trending" module with a personalised model on a homepage seen by 100 million daily users. Include holdbacks and rollback criteria.

**Listen for:**

- Phased progression: offline gate, shadow, small ramp, powered test, ramp with holdback
- Power analysis to size the test
- Explicit guardrails and automated rollback triggers
- Long-term holdback size and duration justified
- Ecosystem considerations (creator exposure, freshness)

<details markdown="1">
<summary>Model answer</summary>

**Offline gate:** beat trending on held-out interaction prediction and replay metrics; slice checks for new users, low-activity users, each top-10 market; diversity and freshness of recommended items not lower than trending.

**Shadow (1 week):** score live traffic, don't serve. Check p99 latency within budget (say 30 ms), feature null rates, score distribution vs offline, and what the model would have shown (human review of 200 random homepages for quality and policy).

**Canary (1%, 3 days):** watch guardrails: errors, latency, crash rate, empty modules, policy exposure. Automated rollback if any guardrail breaches its threshold.

**Powered A/B:** primary metric module engagement per user and homepage-level sessions per user. With 100M DAU, even 5% treatment is 5M users per day; for a metric with coefficient of variation 2 per user, MDE at 80% power, $\alpha = 0.05$ is roughly $2.8 \times \sqrt{2 \cdot 4 / n}$ relative; with $n = 5 \times 10^6$ per arm that is about $0.35\%$. Two weeks covers weekly seasonality and the start of novelty decay. Pre-register: ship if homepage sessions per user up with CI excluding zero and no guardrail regression; module CTR alone is insufficient because the module can cannibalise other homepage modules.

**Ramp and holdback:** ramp to 95% with a 5% holdback for 8-12 weeks. 5% gives enough power to detect a 0.5% long-term retention effect; smaller holdbacks (1%) are fine for detecting larger effects or when combined with a global holdout. Track creator-side metrics (share of creators receiving impressions, new-creator exposure) because personalisation tends to concentrate exposure.

**Rollback criteria:** pre-agreed: guardrail breach, holdback showing long-term regression, or significant harm in any top market.

</details>

**Follow-ups:**

- Novelty effect: treatment lift decays from 3% to 1% over two weeks. What's your estimate of the long-run effect? (Fit a decay curve or use only later-cohort exposure days; the holdback answers it directly.)
- Why not keep the holdback forever?

**Red flags:**

- Single A/B then 100%, no holdback.
- No thought about cannibalisation of adjacent modules.

#### Q36.17 — ML for a product with no data
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** The company is launching a new "local experiences" vertical (tours, classes) inside an existing travel app. There's no interaction data for the new inventory. Design the ML plan for the first 6 months.

**Listen for:**

- Starts with non-ML baseline and logging design
- Transfers user representations and content embeddings from the main app
- Uses exploration deliberately to create unbiased data
- Defines learning milestones as success criteria
- Plans the transition from bootstrap to learned models

<details markdown="1">
<summary>Model answer</summary>

**Month 0-1: Baseline and instrumentation.** Rank by a heuristic: distance to the user's booked destination, rating (with Bayesian shrinkage to a category prior), price band matching the user's hotel spend, editorial picks. Log impressions, positions, candidate sets, and the propensity of each ranking. Reserve 5-10% of slots for randomised exploration so later counterfactual evaluation and position-bias estimation are possible.

**Month 1-3: Transfer.** User embeddings from the core travel app (destinations, trip types, spend level, party composition) and content embeddings for experiences from text and images using a pretrained multimodal encoder. A two-tower model trained on adjacent data (hotel and flight behaviour predicting destination-level interests) plus a small amount of experience-specific data. LLM-generated relevance labels ("would a family of four on a beach holiday want this?") on a few thousand pairs bootstrap an evaluation set; human raters audit a sample to calibrate trust in those labels.

**Month 2-6: Learn.** A contextual bandit (Thompson sampling over a logistic model with embedding features) for the homepage module handles the explore-exploit trade-off while data is thin. Once tens of thousands of bookings exist, train a supervised ranker on clicks and bookings with IPS correction using logged propensities, and compare against the bandit via off-policy evaluation before an online test.

**Success criteria by phase:** month 1, logging coverage above 99% and exploration live; month 3, first learned model beats the heuristic offline on held-out bookings; month 6, online booking rate per visitor of the vertical up by a pre-agreed margin over the heuristic. Business metric (vertical GMV) is reported but not used as the ML team's gate early, because supply growth dominates it.

**Supply side:** new inventory is cold too; reserve exposure for new listings (a freshness boost with a decaying bonus) so they can accumulate signal; otherwise early winners lock in.

</details>

**Follow-ups:**

- How do you know the LLM-generated labels are good enough? (Agreement with human raters on a sample; check correlation with early bookings.)
- What could go wrong with transferring hotel-spend features? (Spurious correlations; budget travellers may still splurge on experiences.)

**Red flags:**

- Proposes training a deep model on day one.
- No logging or exploration plan.

#### Q36.18 — Write the ML spec
`Level: Staff` · `Type: Strategy` · `Time: ~12 min`

**Ask:** Your PM hands you a PRD for "smart notifications to increase re-engagement". It says "use ML to send the right notification at the right time" and the success metric is "notification CTR up 10%". Rewrite the spec's success criteria and framing.

**Listen for:**

- Rejects notification CTR as the success metric (gamed by sending fewer, safer notifications or by clickbait)
- Reframes as incremental effect on retention with a cost
- Specifies unit of decision (user-day budget) and uplift target
- Adds guardrails (disable rate, uninstalls) and kill criteria
- Proposes a holdout design to measure incrementality

<details markdown="1">
<summary>Model answer</summary>

Problems with the original: "right notification at the right time" is not a decision; notification CTR can rise by sending fewer notifications to people who would open the app anyway, and the channel's real cost (disables, uninstalls, annoyance) is absent.

Rewritten framing: **decision**: for each user-day, which (if any) notifications to send, and when, subject to a per-user budget. **Target**: incremental probability of a session within 24 hours caused by the notification, minus a cost for predicted disable probability: $\text{value} = \hat{\tau}_{\text{session}} - \lambda \cdot \hat{p}_{\text{disable}}$. Training requires randomised send/no-send data (a 5% exploration holdout per user-day) to estimate uplift.

**Success criteria (pre-registered):** primary: D7 active days per user in treatment vs a user-level holdout that receives the existing heuristic notifications, $+0.5\%$ or better with CI excluding zero. Guardrails: notification disable rate not higher than control by more than 5% relative, uninstall rate flat, notifications sent per user not more than control plus 10%. Secondary: notification CTR (diagnostic only).

**Holdout design:** user-level randomisation with a persistent 2% no-ML holdout for the quarter to measure long-term channel health.

**Kill criteria:** if uplift models do not beat the heuristic on Qini or uplift-at-k on the exploration data by week 6, stop and ship a rule-based frequency cap improvement instead.

</details>

**Follow-ups:**

- The PM argues notification CTR is what leadership reports. How do you handle it? (Keep it as a reported diagnostic; agree the decision rule with leadership up front.)
- How would you set $\lambda$? (From the long-run value of a retained notification channel per user, estimated from historical disable-to-retention effects.)

**Red flags:**

- Accepts notification CTR as the objective.
- Trains on P(open given send) with no control group.

#### Q36.19 — Twenty wins, one third of the lift
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Over the past year the ranking org shipped 20 launches, each a statistically significant A/B win on gross merchandise value (GMV), together claiming +10%. The year-long holdback (users who never received any of these launches) shows only +3% GMV versus treatment. Finance now doubts every experiment readout. Explain where the missing 7 points went, and what you would change in how the org reports wins.

**Listen for:**

- Winner's curse: selecting launches on significance inflates their measured effects, with a number.
- Non-additivity: launches compete for the same headroom, so effects do not stack.
- Novelty and decay: short tests catch early effects that fade.
- Also checks the boring causes: holdback contamination, metric definitions, dilution maths.
- Proposes concrete process fixes: shrinkage, replication, cumulative holdbacks, reporting ranges.

<details markdown="1">
<summary>Model answer</summary>

There is usually no single culprit. I would size each of these.

**1. Winner's curse (often the largest).** If you launch only when $z > 1.96$, the launched estimates are biased upward. Example: true effect 0.2%, standard error 0.2%. Only experiments whose estimate exceeds 0.392% get launched. For an estimate $\hat\delta \sim N(\mu, \sigma^2)$ cut at threshold $t$:

$$
E[\hat\delta \mid \hat\delta > t] = \mu + \sigma \frac{\phi(\alpha)}{1 - \Phi(\alpha)}, \qquad \alpha = \frac{t - \mu}{\sigma}
$$

Here $\alpha = 0.96$, so $E = 0.2 + 0.2 \times 0.2516 / 0.1685 \approx 0.50\%$. The reported win is 2.5x the true effect. Underpowered tests suffer most. Twenty such launches can easily turn a true +4% into a reported +10%.

**2. Non-additivity.** Each test is measured against the production system *at that time*, but many launches fix the same problem. Two ranking changes that both promote in-stock items each show +1% alone and +1.2% together. Summing assumes independence that does not exist. Interactions with seasonality matter too: a test run in the holiday peak may not hold in February.

**3. Novelty and decay.** Two-week tests capture curiosity effects and early-adopter behaviour. Plot the daily treatment effect; if it slopes down, the test-period average overstates the steady state.

**4. Holdback hygiene.** Check that the holdback is clean (holdback users did not get launches through shared caches, server-side features or cross-device leakage), that it is big enough (a 1% holdback has a wide interval; +3% might really be +2% to +5%), and that it has not aged into an odd population (new users never enter, or enter unevenly).

**5. Accounting errors.** Are wins measured on triggered users and then summed as if they were site-wide? A +2% on the 20% of traffic that triggers is +0.4% site-wide. Was the GMV definition the same across tests (with or without cancellations)? Wrong dilution maths alone can double a claimed total.

**What I would change.**

- **Shrink before you report.** Use an empirical Bayes prior fitted on the org's past experiments: $\hat\delta_{\text{shrunk}} = \frac{\tau^2}{\tau^2 + \sigma^2}\hat\delta + \frac{\sigma^2}{\tau^2 + \sigma^2}\mu_0$, where $\tau^2$ is the spread of true effects across experiments. Report the shrunk value in roadmaps and the raw value in the experiment record.
- **Re-test big claims.** Re-run the top few wins, or keep a short post-launch holdback, to measure the effect without selection.
- **Cumulative holdbacks as the source of truth.** One org-level holdback per half-year, sized for a useful interval, and finance reconciles against that number, not against the sum of tests.
- **Power standards.** No launch decisions from tests powered under, say, 50% for the expected effect; low power is what makes the curse large.
- **Report ranges and the attrition chain.** "Sum of raw wins 10%, shrunk 6%, holdback 3% (90% CI 1.5-4.5%)". Being open about the gap rebuilds trust faster than defending each number.

See [probability and experimentation](./01_probability_statistics_and_experimentation.md) and [causal inference](./30_causal_inference_beyond_ab_tests.md).

</details>

**Follow-ups:**

- How do you estimate $\tau^2$ from past experiments when each has its own standard error?
- A team argues their launch is "obviously additive" with the others. What test would settle it?
- Should teams' goals be set on shrunk or raw effects? What behaviour does each create?

**Red flags:**

- Blames the holdback as broken without checking selection bias.
- Thinks a lower significance threshold or more tests fixes the gap.
- Proposes to stop experiments rather than fix the reporting.

#### Q36.20 — A ranker that helps your best users and hurts your newest
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** A new marketplace ranker wins the A/B test: +1.25% GMV overall. Slicing shows heavy buyers (70% of GMV) at +2%, and users in their first 30 days (5% of GMV) at -3% GMV with 30-day retention down 1.5 points. The PM wants to ship. Annual GMV is about 2 billion units of currency, 12 million new users join each year, and a retained new user spends about 300 a year. Make the call, with the maths, and say what you would ship instead.

**Listen for:**

- Checks the slice is real: pre-registered or pre-treatment segment, enough power, not a fishing result.
- Converts the retention loss into future GMV with an explicit horizon, then compares with the short-term gain.
- Notices compounding: lost new users never become heavy users.
- Rejects the binary choice and proposes segment-aware serving plus a fix for the cold-start weakness.

<details markdown="1">
<summary>Model answer</summary>

**First, is the slice trustworthy?** "First 30 days" must be defined by tenure *at assignment*, a pre-treatment variable; if it is defined after treatment, the ranker itself changes who counts as a new user. Check it was a planned slice or that it survives a multiple-comparisons correction and a replication. A plausible mechanism also helps: a ranker trained mostly on rich histories often falls back to popular, high-price items for users with sparse histories. Assume it holds up.

**Short-term gain.** $2\text{B} \times 1.25\% = 25\text{M}$ GMV per year, mostly from heavy buyers.

**Long-term cost.** 12M new users a year × 1.5 points retention = 180k fewer retained users per yearly cohort. At 300 each, that is about 54M of GMV *per year* from each affected cohort, starting in the year after they join. Over a two-year horizon:

| | Year 1 | Year 2 |
|---|---|---|
| Heavy-buyer gain | +25M | +25M |
| Lost retained users, cohort 1 | partial, about -27M | -54M |
| Lost retained users, cohort 2 | 0 | partial, about -27M |
| Net | about -2M | about -56M |

The numbers are rough (no discounting, and retention losses may partly recover), but the sign is robust: the long-term cost grows every year while the gain stays flat. It also understates the damage, because the heavy buyers of 2028 are the new users of 2026. Sensitivity check: the decision only flips if the retained-user value is below about 140 per year or the retention drop is under about 0.7 points. Write those break-evens down; they tell you what to verify.

**What to ship instead.**

1. **Segment-aware serving.** Serve the new ranker to established users and keep the old ranker (or a blend) for users under 30 days. Capture most of the +2% on 70% of GMV, and none of the new-user harm. Run this gated version as its own A/B test to confirm, because blending can create its own effects.
2. **Fix the cause.** Add cold-start features (onboarding signals, content features, session context), or train with tenure-aware weighting so sparse-history users are not drowned by heavy users in the loss. See [user modeling](./13_user_modeling_and_embeddings.md).
3. **Change the launch rules.** Make new-user retention an explicit guardrail with a written exchange rate, such as "1 point of new-user 30-day retention is worth X GMV", so this debate does not restart with every launch.

**How to say it to the PM.** "We ship 80% of the win this week with gating, and we avoid a cost that grows to about 50M a year. The full launch waits for the cold-start fix."

</details>

**Follow-ups:**

- The 1.5-point retention drop has a 95% interval of 0.2 to 2.8 points. Does your decision change?
- Gating by tenure creates a cliff at day 30. How do you smooth the switch?
- How would you set the retention exchange rate so it is not re-argued every quarter?

**Red flags:**

- Ships on the overall +1.25% without weighing the slice.
- Kills the launch outright instead of gating it.
- Defines the new-user segment using post-treatment behaviour.

### Principal

#### Q36.21 — Should we add an AI assistant to search?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** The executive team wants to add a conversational AI assistant to our e-commerce search. You're asked for a recommendation in two weeks. How do you approach it, and what's your likely answer?

**Listen for:**

- Starts from user problems and query segments, not the technology
- Identifies where conversational UX has headroom (complex, exploratory, advice-seeking queries) and where it hurts (navigational, known-item)
- Sizes cost per interaction against value per interaction with real numbers
- Proposes de-risking experiments (painted door, Wizard-of-Oz, targeted entry points)
- Addresses risks: hallucination, cannibalisation of ads revenue, latency, trust, competitive positioning

<details markdown="1">
<summary>Model answer</summary>

**Reframe the question.** "Add an assistant" is a solution. The question is: which user needs does our search fail today that a conversational, generative interface would serve better, and is that worth its cost and risks?

**Segment queries.** Navigational and known-item queries ("iphone 15 case", a SKU) are around 50-60% of volume in many e-commerce engines and are served well by the current ranker; a chat interface adds latency and friction. Exploratory and advice queries ("gift for a 10 year old who likes science", "best tent for windy beach camping") are perhaps 10-20% of queries, convert at a fraction of the head rate, and show high reformulation. That is where the headroom is. Also post-retrieval needs: comparison ("difference between these two"), compatibility, sizing.

**Size it.** Search drives 60% of GMV. Exploratory queries are 15% of searches but convert at half the average rate, so they carry about 8% of search GMV. If an assistant closed half the conversion gap (from 0.5x to 0.75x the average, a 50% lift) for the 20% of eligible users who engage with it, GMV impact $\approx 0.6 \times 0.08 \times 0.5 \times 0.2 \approx 0.5\%$, with a plausible range of 0.2-0.8%. Cost: an LLM turn with retrieval grounding might cost on the order of a tenth of a cent to a cent at scale; at 20 million assistant turns per day that is 20 thousand to 200 thousand dollars per day, roughly 7-70 million dollars a year depending on model size and distillation, plus a team of 15-30. On a 20 billion dollar GMV marketplace with 10% take rate, 0.5% of GMV is 100 million dollars of GMV, or 10 million dollars of revenue a year: the economics do not close with a frontier model per turn; they close with a distilled smaller model, caching, and routing only exploratory intents to the assistant.

**Risks.** Hallucinated product attributes (legal exposure for claims about safety or compatibility); cannibalisation of sponsored product slots (ads revenue on search pages may be a large share of revenue; an assistant answer that displaces the results grid can reduce ad impressions, so the design must include sponsored placements or accept the trade explicitly); latency; trust from a few viral failures.

**De-risk.** (1) Painted door: an "Ask for advice" entry point on exploratory queries to measure demand. (2) Wizard-of-Oz or an offline study: LLM answers on 1,000 real exploratory queries, rated by humans for helpfulness and accuracy. (3) Targeted launch: generative features embedded in the existing search experience, such as query refinement chips, AI-generated comparisons and review summaries, which capture much of the value without a full chat UX. (4) A/B test on exploratory intents with GMV per searcher, ads revenue per searcher and accuracy guardrails.

**Likely answer.** Not a general chat assistant replacing search. Yes to generative capabilities targeted at exploratory and comparison intents, launched as embedded features first, with a staged path toward a conversational mode if engagement data justify it. Position this as building the platform (grounded generation over the catalogue, attribute extraction, safety layer) that several product bets can share.

</details>

**Follow-ups:**

- A competitor launched a chat assistant and the press loves it. Does that change your answer? (Strategic value of positioning is real; fund it explicitly as a strategic bet with its own budget and learning goals rather than disguising it as a GMV win.)
- How do you measure whether the assistant cannibalises ads revenue? (Searcher-level randomisation, total revenue per searcher including ads, not just organic GMV.)
- What's your plan for evaluation at scale? (LLM-as-judge calibrated against human raters; see [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).)

**Red flags:**

- Yes or no without segmentation or sizing.
- No consideration of cost per query or ads cannibalisation.

#### Q36.22 — Is the ML worth what it costs?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** The CFO asks you to justify the 40-person ML ranking organisation and its GPU spend of 30 million dollars a year. How do you answer, and what would you cut?

**Listen for:**

- Measures cumulative value with a global holdout or ablation, not by summing experiment wins
- Separates the value of having ML at all from the marginal value of the last increments
- Prices people, infra and maintenance per model
- Proposes concrete simplifications (model consolidation, retirement, distillation)
- Turns the answer into an ongoing ROI process

<details markdown="1">
<summary>Model answer</summary>

**Total value.** The credible evidence is a long-running global holdout: a small user fraction (say 1-2%) served by a frozen or simplified system (last year's models, or heuristics). If the holdout shows that current ranking generates 6% more revenue per user than last year's stack on a 3 billion dollar revenue base, that is 180 million dollars of incremental annual revenue for the year's work. Summing individual experiment wins usually overstates by 1.5-3x because of novelty decay, sub-additivity and winner's curse in significance-filtered estimates. If there is no global holdout, the first recommendation is to create one; meanwhile a periodic "ablation test" (replace ranking with a simple model for 1% of traffic for two weeks) bounds the total value of ML.

**Cost.** People: 40 engineers at a fully loaded few hundred thousand dollars each is on the order of 12-16 million dollars. Infra: 30 million dollars. Total roughly 45 million dollars against an incremental 180 million dollars: the organisation pays for itself several times over. But the CFO's real question is marginal.

**Marginal analysis.** Allocate cost and value per model or surface. Typical findings: (1) the main feed and search rankers carry most of the value; (2) a long tail of models (small surfaces, legacy experiments, duplicate embeddings) consume a quarter of infra and a third of on-call with negligible measured value; (3) the largest models may be past the point of diminishing returns, where a model with half the FLOPs retains 95% of the lift.

**Cuts.** Retire or consolidate tail models whose ablation shows less value than their total cost of ownership; distil the heavy rankers (see [Efficient inference and serving](./20_efficient_inference_and_serving.md)) and move a share of traffic to cheaper hardware; share one user embedding across surfaces instead of five; cut training frequency where freshness tests show no loss. Target 20-30% infra reduction with less than 0.2% revenue risk, validated by tests.

**Process.** Institute an annual model review: each model has an owner, a measured value (from ablation) and a fully loaded cost; models below threshold get a plan to improve, merge or retire. That is the answer the CFO actually wants: a machine for keeping ML spend honest.

</details>

**Follow-ups:**

- The global holdout costs revenue. How do you justify it? (1% of users times 6% gap is a 0.06% revenue cost: the price of knowing what the organisation is worth.)
- How do you attribute value when ranking and ads pricing both changed?

**Red flags:**

- Sums all A/B wins and calls it the value.
- Defends spending without identifying anything to cut.

#### Q36.23 — Multi-stakeholder objectives in a marketplace
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You own ranking for a marketplace with buyers, sellers and advertisers. The ads team wants more sponsored slots, the seller team wants more exposure for new sellers, and the buyer experience team wants fewer, more relevant results. Design the objective and the governance for the next two years.

**Listen for:**

- Writes a unified objective with explicit weights or constraints per stakeholder
- Recognises long-term feedback loops (supply growth, buyer retention, advertiser ROI)
- Proposes measurement: holdouts and elasticities per stakeholder
- Proposes governance: who sets the weights, how often, with what evidence
- Avoids a single team's metric winning by default

<details markdown="1">
<summary>Model answer</summary>

**Unified objective.** Score each candidate (organic or sponsored) on a common currency:

$$
\text{score}_i = \underbrace{\hat{p}_{\text{buy},i} \cdot \text{GMV}_i \cdot \text{take}}_{\text{platform revenue}} + \underbrace{\text{bid}_i \cdot \hat{p}_{\text{click},i}}_{\text{ads revenue}} + \alpha \, \underbrace{U_i}_{\text{buyer utility}} + \beta \, \underbrace{S_i}_{\text{seller growth}},
$$

where $U_i$ is predicted buyer satisfaction (purchase without return, positive review, survey-based relevance) and $S_i$ is the long-run value of exposure for sellers who need it (new sellers whose conversion is uncertain; an exploration bonus). Alternatively, maximise revenue subject to constraints: buyer relevance loss below a budget, new-seller exposure share above a floor, ad load below a ceiling. Constraints are easier to govern because they are interpretable; the Lagrange multipliers reveal the implied exchange rates.

**Long-term loops.** Ads load trades current revenue for buyer engagement, which reduces future impressions; seller exposure trades current conversion for future supply, which improves selection, which improves conversion. These are multi-quarter effects invisible in two-week tests. Measure them with long-term holdouts per lever: an ad-load holdback (users with fewer ads for six months), a seller-exposure holdback at the seller level (randomise new sellers into boost vs no boost; measure 6-month retention and listing growth). Seller-level randomisation has interference (boosted sellers take exposure from others), so complement it with market-level or time-split experiments where possible.

**Governance.** A quarterly marketplace council (ranking, ads, seller, buyer, finance, with data science) owns the weights $\alpha, \beta$ and the constraints. Ranking owns the machinery and the evidence: elasticity estimates from holdouts, a simulator or counterfactual estimates of the frontier ("this setting gives 1% more ads revenue at 0.4% buyer engagement and 3% less new-seller exposure"). Teams propose changes as moves along the frontier with evidence, not as standalone wins on their own metric. Every launch reports its effect on all stakeholder metrics.

**Two-year plan.** Year 1: unify scoring into one auction-plus-organic allocator (rather than ads inserted into fixed slots), build the stakeholder metric dashboard and the three long-term holdouts. Year 2: learn the exchange rates from accumulated holdouts, move from hand-set weights to a constrained optimiser, and invest in a marketplace simulator for policy exploration.

</details>

**Follow-ups:**

- The ads team says the fixed sponsored slots are contractually promised to advertisers. How does that change the design? (Treat as hard constraints; optimise within; renegotiate product formats over time with evidence.)
- How do you prevent each team from lobbying its weight upwards? (Evidence-based changes only, decision rules agreed in advance, finance as neutral arbiter of the currency.)

**Red flags:**

- Picks one team's metric as the objective.
- No mechanism for measuring long-term effects.

#### Q36.24 — Changing the north star of a 400-person org
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your company's feed has run on "time spent" as its north star for six years. Every team's goals, every experiment scorecard and part of the bonus plan hang off it. You believe it now rewards low-quality engagement, and you want to move to a "satisfied sessions" metric. Lay out how you would make this change over 12-18 months without breaking the org or the business.

**Listen for:**

- Builds the new metric to be measurable, sensitive and validated against long-term outcomes before asking anyone to adopt it.
- Runs both metrics side by side and studies where they disagree.
- Plans a governance mechanism: who owns metric definitions, how exchange rates are set, how disputes are resolved.
- Anticipates incentives: goals, bonuses, existing roadmaps, and teams that lose under the new metric.
- Defines how to know if the change itself was a mistake.

<details markdown="1">
<summary>Model answer</summary>

Changing a north star is a reorganisation disguised as a metric change. Treat it as a programme with phases.

**Phase 0: make the case with evidence (months 0-3).** Show, with data, that time spent has drifted from user value: launches that raised time spent but lowered survey satisfaction, raised "regret" reports, or hurt 6-month retention. Without that, it is an opinion. Bring finance in early: show how time spent relates to revenue today, and what the new metric predicts about revenue.

**Phase 1: build the metric properly (months 2-6).**

- Define "satisfied session" from signals that can be measured at scale: session-level survey on a sample, explicit feedback, return within 7 days, absence of negative actions (hide, report, quick exit). Calibrate a model that predicts survey satisfaction from behaviour, so every session gets a score, not only surveyed ones.
- Validate it the same way you would validate any proxy: across past experiments, does its treatment effect predict 3-6 month retention better than time spent does?
- Check sensitivity: can it detect the size of effects teams typically produce within a two-week test? A north star nobody can move in an experiment will be ignored.
- Publish the definition, its known weaknesses and its version number.

**Phase 2: shadow period (months 5-10).** Every experiment scorecard shows both metrics. Hold a monthly review of *disagreements*: launches where one says win and the other says loss. This is where you learn whether the new metric has blind spots (for example, it may penalise new content formats that users have not learned yet). Fix the definition before it carries goals.

**Phase 3: switch with exchange rates (months 9-14).** Make satisfied sessions the launch criterion, with time spent kept as a guardrail with an explicit floor ("no launch may reduce time spent by more than 0.5% without a VP review"). Publish the exchange rate between the two so trade-offs are decided once, centrally, not in every launch meeting.

**Phase 4: realign goals and incentives (planning cycle after the switch).** Team goals and bonus metrics move at a planning boundary, not mid-year. Some teams (for example autoplay or notification teams) will look worse under the new metric; give them a re-baselined goal rather than punishing past work.

**Governance that outlasts you.**

- A small metrics council (data science, product, finance, ML leads) owns definitions, versions and exchange rates. Changes go through review like an API change, with a deprecation window.
- One cumulative holdback per half-year so the org can see whether total progress on the new metric shows up in retention and revenue.

**Know if you were wrong.** Set kill criteria in advance: if after two quarters the new metric's wins fail to show up in the holdback's retention, or revenue falls outside an agreed band, revert or revise. Saying this up front is what gets finance and the CEO to agree.

**What candidates miss.** The hardest part is not the metric definition; it is that every existing roadmap was chosen to move the old metric. Expect a 1-2 quarter dip in measured "velocity" while teams re-plan, and say so before it happens.

</details>

**Follow-ups:**

- A large team's top project is neutral on satisfaction but +3% time spent. What happens to it?
- How do you stop the new metric from being gamed within a year?
- The CEO asks for a single number in the board deck. Which one, and why?

**Red flags:**

- Announces the new metric and switches goals in the same quarter.
- No validation against long-term outcomes; "satisfaction is obviously better".
- Ignores incentives and bonus plans.

#### Q36.25 — When the shopper is an AI agent
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Today about 2% of product searches on your marketplace come from AI shopping agents acting for users (assistants that browse, compare and sometimes check out). Some forecasts put this at 20-30% within three years. Your metric trees, ranking models and ads business all assume a human looking at a results page. What breaks, what would you measure now, and what multi-year bets would you make?

**Listen for:**

- Identifies which tree nodes assume a human: impressions, CTR, position effects, dwell, ad views.
- Starts by measuring agent traffic as its own segment, with detection and an honest uncertainty range.
- Recognises training data contamination: agent clicks and queries are a different distribution.
- Thinks about the business model: ads paid on human attention, and who the customer is.
- Makes staged, reversible bets with trigger points instead of an all-in rebuild.

<details markdown="1">
<summary>Model answer</summary>

**What breaks in the tree.**

- **Engagement nodes lose meaning.** An agent may fetch 50 results, "click" 20 product pages and buy one item in two seconds. CTR, dwell time and scroll depth stop measuring satisfaction. Position bias changes shape: an agent reads the top 50 equally well, but it may have its own biases (structured data, price, ratings).
- **Ads revenue.** CPM and CPC models assume a human sees the ad. An agent ignores ad slots or, worse, clicks them in bulk. Ad impressions to agents should not be billed as human impressions, so a growing share of traffic carries no ad value under the current model. At 25% agent share, ads revenue per search could fall by close to a quarter unless a new product replaces it.
- **Training data.** Click models and learning-to-rank labels learned from agents teach the ranker what agents like, not what humans like. Mixing them silently will degrade the human experience.
- **Experiments.** Agents can be randomised like users, but their behaviour can shift overnight when the agent provider updates its model, which looks like a treatment effect in your dashboards.

**What to measure now (months 0-6).**

1. **Detect and label agent traffic** using declared user agents, API keys, behaviour (request rate, no rendering, no mouse events), and partner agreements. Report agent share with a range, since detection is imperfect.
2. **Split every top-line tree into human and agent branches.** For agents, the success metric is outcome-based: *conversions per agent task*, return or cancellation rate after agent purchases (a proxy for whether the agent bought the right thing), and the end user's repeat purchase rate.
3. **Exclude agent traffic from training labels and ads billing** by default, then add it back deliberately as a separate signal.

**Multi-year bets, staged.**

- **Bet 1 (low cost, now): machine-readable catalogue quality.** Agents reward accurate structured data: attributes, stock, delivery dates, return policies. This also helps human search and LLM answers. It is a no-regret investment.
- **Bet 2 (12-24 months): an agent-facing interface.** A documented API or protocol for search, comparison and checkout, with rate limits, authentication and terms. Owning the interface lets you see intent, measure outcomes and keep the customer relationship, instead of being scraped.
- **Bet 3 (24-36 months, gated): new monetisation.** Options include sponsored placements disclosed to the agent, fees per agent-driven transaction, or seller tools that improve how products are represented to agents. Each one needs regulatory and trust review; undisclosed paid influence on agents is a serious trust risk.
- **Trigger points.** Write them down: if agent share of GMV passes 5%, fund bet 2 fully; if it passes 15%, re-plan the ads roadmap. Re-check every half-year, because forecasts in this area have been very wrong in both directions.

**Org implications.** Someone needs to own the agent channel end to end (metrics, API, partnerships), otherwise each team handles agents as noise in its own dashboard. Finance should see a revenue model with the agent share as an explicit input, so the ads exposure is visible early, not discovered in a bad quarter.

See [LLM agents](./29_llm_agents_tool_use_and_reasoning.md) and [computational advertising](./15_computational_advertising.md).

</details>

**Follow-ups:**

- A large agent provider asks for a revenue share in return for routing traffic to you. How do you evaluate it?
- How do you stop agent traffic from poisoning your click models during the period when detection is weak?
- Who is the "user" in a counter-metric for agent purchases: the agent, the person or the seller?

**Red flags:**

- Treats agents purely as bots to block.
- Keeps human engagement metrics for agent traffic.
- Proposes a full rebuild now with no trigger points or measurement.

## Case study / design exercise

**Prompt.** You are the newly appointed Principal ML engineer for a food delivery marketplace. Annual GMV is 12 billion dollars; the platform's take rate (commission plus delivery fees) is 18%; sponsored listings add revenue equal to 2% of GMV. Monthly active customers are 25 million; order frequency has been flat for three quarters while acquisition costs rise. Leadership asks: "Use ML to grow order frequency by 5% next year. Tell us what you'd do, what it's worth, and how we'll know."

**Data you may request (interviewer supplies on request):**

- Orders originate: home feed 45%, search 35%, reorder shortcut 12%, notifications and promotions 8%.
- 30% of app sessions end without an order; of those, a sampled survey says 35% "couldn't decide", 25% "too expensive or fees too high", 20% "delivery time too long", 20% other.
- Home feed: a single ranker optimises P(order) per impression; new customers (first 30 days) order at 40% of the rate of established ones.
- Promotions: 600 million dollars per year of discounts, targeted by a rules engine ("users inactive for 14 days get 20% off").
- Delivery ETA predictions have a median absolute error of 7 minutes; late deliveries correlate with a 15% lower 30-day reorder rate.

**Expected phases (30-45 minutes):**

1. **Metric tree (5-8 min).** Orders per customer per month $=$ sessions per customer $\times$ P(order $\mid$ session). Map levers: session frequency (notifications, promotions, habit), session conversion (ranking, search, decision support), and retention via experience quality (ETA accuracy, late deliveries). Identify north star (orders per active customer, or monthly ordering customers $\times$ frequency), input metrics and guardrails (contribution margin per order, restaurant concentration, courier utilisation).
2. **Sizing (10 min).** Size at least three levers from the data.
3. **Portfolio and prioritisation (8 min).** Which bets, in which order, with which teams; what is not ML.
4. **Framing of the top bet (8 min).** Decision, label, unit, model, launch and measurement.
5. **Risks and trade-offs (5 min).** Margin, marketplace balance, restaurants and couriers.

**Rubric:**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Decomposition | Correct tree for orders per customer; maps levers to drivers | Annotates couplings (promotions raise frequency but lower margin; ranking on fast restaurants interacts with courier supply) |
| Sizing | Order-of-magnitude estimates for 2-3 levers with stated assumptions | Ranges with the most uncertain factor named; flags which estimates need a cheap experiment first |
| Prioritisation | Ranks by impact and effort | Expected value with option value; recognises the promotions budget as the biggest lever and a causal problem |
| Framing | Sensible model and label for the top bet | Uplift framing for promotions; ETA accuracy as a trust lever; unit of decision is customer-week with a budget |
| Measurement | A/B plan with guardrails | Long-term holdouts, marketplace interference (restaurant and courier capacity), contribution-margin decision rule |
| Judgement | Notes non-ML levers | Says clearly which 5% is realistic, which is not, and what leadership must decide (margin vs growth) |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Tree.** Orders per month $= \text{MAC} \times \text{sessions per MAC} \times P(\text{order} \mid \text{session})$. The 5% target is on frequency per customer, so the levers are sessions per customer and session conversion. Guardrails: contribution margin per order (promotions and fees), restaurant-side concentration, courier utilisation and late-delivery rate.

**Sizing.**

- *Promotions retargeting (uplift).* 600 million dollars of discounts targeted by rules. Rules engines typically give a large share of discounts to customers who would have ordered anyway. If an uplift model can reallocate the same budget so that incremental orders per discount dollar rise 30% (a common outcome when moving from rules to uplift targeting, though highly context dependent), and promotions currently drive, say, 4% incremental orders, the gain is about $+1.2\%$ orders at constant spend, or the same orders at 20-25% lower spend (100+ million dollars, a margin win). Highest EV, moderate P(success), needs randomised data (exploration holdout).
- *Home feed decision support.* 30% of sessions end without an order; 35% of those "couldn't decide", which is about 10% of all sessions. If better ranking, reorder suggestions and personalised collections convert 10% of those, session conversion rises by about one percentage point on a base of 70%, about $+1.5\%$ orders. Cold-start customers are a sub-lever: they order at 40% of established rates; raising new-customer first-month frequency by 10% lifts total orders by a fraction of a percent this year but compounds via retention.
- *ETA accuracy and late-delivery reduction.* Late deliveries lower 30-day reorders 15%. If 12% of orders are late and better ETA prediction plus dispatch reduces late orders by a quarter, 3% of orders move from late to on-time, recovering $0.03 \times 0.15 \approx 0.45\%$ of future reorders, plus fewer misleading ETAs shown at browse time (which also affects conversion). Smaller, but improves trust and courier efficiency.
- *Fees.* 25% of non-ordering sessions cite price. Dynamic fee optimisation is a pricing lever with ML inside, but the decision is a margin trade owned by leadership.

**Portfolio.** Promotions uplift (largest, also a margin win), home feed decision support including new-customer ranking, and ETA accuracy as an enabling trust bet. Non-ML: fee transparency and the "couldn't decide" UX (curated collections, reorder shortcut prominence). Realistic combined effect: 2.5-4% frequency, with the honest message that 5% likely needs the fee lever, which is a business decision, not a model.

**Top bet framing (promotions).** Decision: for each customer-week, which offer (none, 10%, 20%, free delivery) to give, under a total budget. Target: conditional average treatment effect on orders and on contribution margin per offer arm. Data: a 5-10% randomised exploration arm across offers to train and evaluate uplift (two-model or doubly robust learners); offline evaluation by Qini curves and off-policy value estimates. Allocation: greedy by uplift per dollar subject to budget, or a Lagrangian with a dual price on spend. Launch: customer-level A/B against the rules engine at equal budget, primary metric incremental orders per discount dollar, guardrail margin per order; then a 5% long-term holdout to catch habituation (customers learning to wait for discounts).

**Marketplace caveats.** Shifting demand toward fast restaurants or particular hours can exceed courier capacity, raising late deliveries; experiments randomised by customer suffer interference via shared courier supply, so validate large changes with geo or time-switchback experiments.

</details>

## Rapid-fire round

1. Revenue $= T \times \text{CTR} \times \text{CVR} \times \text{AOV}$; CTR up 3%, AOV down 2%, other drivers flat. Approximate revenue change?
2. What is the difference between an input metric and a guardrail?
3. Why does per-impression CTR rise when you show fewer items?
4. Name two reasons summed A/B wins overstate cumulative impact.
5. What makes a metric a good surrogate for a long-term outcome?
6. Why train a notification model on uplift rather than P(open)?
7. Your ranking oracle shows 5% headroom. Is that worth a two-quarter project?
8. What is a painted-door test?
9. What's the biggest weakness of RICE for infrastructure work?
10. Every segment's conversion improved; the aggregate fell. First hypothesis?
11. When is a heuristic preferable to a model even if the model is slightly better?
12. What belongs in an ML spec that most PRDs omit?
13. What is a global holdout and what does it cost?
14. What does the Lagrange multiplier in a constrained ranking objective represent?

<details markdown="1">
<summary>Answers</summary>

1. About $+1\%$ (exactly $1.03 \times 0.98 - 1 = +0.94\%$).
2. An input metric is an objective a team tries to move; a guardrail is a constraint that must not degrade beyond a threshold.
3. The denominator falls faster than the numerator: removing low-quality impressions removes few clicks; total clicks may still fall.
4. Novelty decay and sub-additivity (overlapping headroom); also winner's curse from significance filtering.
5. Experiment-level (treatment-level) predictive relationship to the long-term outcome that is stable across types of change, not just user-level correlation.
6. P(open) targets users who would have engaged anyway; uplift targets those whose behaviour the notification changes, and lets you price the cost of sending.
7. Depends on surface value, realisable fraction (often a third to a half) and cost; 5% oracle headroom typically yields 1.5-2.5% realised, which is worth it on a large surface and not on a small one.
8. A fake entry point for an unbuilt feature that measures demand from click-through before building.
9. Zero direct reach, so enabling work with large option value always scores low.
10. Mix shift toward low-converting segments (Simpson's paradox).
11. When the lift is within the cost of maintenance, when explainability or predictability is required, or when the decision space is small and stable.
12. Pre-registered decision rule, kill criteria, alternatives considered including non-ML, and the sizing assumptions.
13. A small set of users kept on an older or simpler system across many launches to measure cumulative impact; it costs the holdout fraction times the impact gap in forgone value.
14. The exchange rate: how much of the objective you would give up per unit of constraint relaxation.

</details>

## Preparation notes for candidates

- **Practise decomposition until it is reflexive.** For any product you use (a food app, a video feed, an ads network), write the driver tree, name the levers, and identify which leaves an ML model can move. Do it with numbers you estimate from public information.
- **Learn to size on a whiteboard.** Most interviewers accept assumptions if they are stated and the arithmetic is clean. Practise multiplying chains of shares and lifts quickly, and always give a range and the most uncertain factor.
- **Carry three debugging stories.** A metric drop you diagnosed, a launch that looked good short term and was not, and a project you killed or should have. Structure them with the triage order in this chapter.
- **Know the statistics without reciting them.** Power, MDE, novelty effects and surrogates are covered in [Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md) and [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md); here you need to apply them to product decisions.
- **Common traps:** naming an architecture before the decision; treating CTR as value; summing experiment wins; aggregate pre/post comparisons; forgetting the supply side; never saying "we should not use ML here".
- **What interviewers remember:** a candidate who, unprompted, says "before building this, here's how I'd check whether the headroom exists" and then does the arithmetic.

## Further reading

- Kohavi, Tang and Xu, 2020, *Trustworthy Online Controlled Experiments* — the reference on metric design, guardrails, overall evaluation criteria and pitfalls such as Simpson's paradox in experiments.
- Athey, Chetty, Imbens and Kang, 2019, *The Surrogate Index: Combining Short-Term Proxies to Estimate Long-Term Treatment Effects More Rapidly and Precisely* — the formal basis for validated input metrics.
- Hohnhold, O'Brien and Tang, 2015, *Focusing on the Long-term: It's Good for Users and Business* — long-term holdouts and learning effects in ads load decisions.
- Gutierrez and Gérardy, 2017, *Causal Inference and Uplift Modelling: A Review of the Literature* — framing interventions such as notifications and promotions as uplift problems.
- Joachims, Swaminathan and Schnabel, 2017, *Unbiased Learning-to-Rank with Biased Feedback* — position-bias models used for oracle and counterfactual headroom estimates.
- Sculley et al., 2015, *Hidden Technical Debt in Machine Learning Systems* — why the maintenance cost of ML must be priced into any build decision.
- Zhao et al., 2019, *Recommending What Video to Watch Next: A Multitask Ranking System* — multi-objective value models trading engagement against satisfaction in production.
- Cagan, 2017, *Inspired: How to Create Tech Products Customers Love* — product discovery practices (painted doors, prototypes) from the PM side of the table.
