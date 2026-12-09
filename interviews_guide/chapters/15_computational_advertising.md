---
title: "15 - Computational Advertising"
tags: [interviews, advertising, auctions, mechanism-design, autobidding, pacing, calibration, attribution, privacy, incrementality]
---

# 15. Computational advertising

[Contents](../README.md) | [Previous: Recommender systems](./14_recommender_systems_end_to_end.md) | [Next: Search query understanding](./16_search_query_understanding_and_relevance.md)

> *In organic ranking a bad prediction costs attention; in ads it costs someone money, and they will notice.*

## Why this matters at Staff and Principal level

Ads is where machine learning meets mechanism design, accounting, and law. A recommender can be wrong in a way that only shows up in a long-term holdout; an ads system that is miscalibrated by 10% mis-charges advertisers by roughly 10% tomorrow, triggers refund requests next week, and changes the bidding behavior of every autobidder on the platform within hours. The models are the same family as organic CTR/CVR models (see [CTR prediction](./11_ctr_prediction.md) and [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)), but the system around them is a market with strategic participants, budget constraints, privacy regulation, and adversaries.

Senior candidates usually know "eCPM = bid times pCTR" and that second-price auctions are truthful. They plateau when asked *why* calibration matters more here than in organic ranking, what an autobidder actually computes, why a model that improves AUC can lower revenue, or why a standard user-randomized A/B test is biased in a budget-constrained marketplace. Staff candidates can derive truthful bidding, the dual of budget-constrained bidding, and the bias of naive marketplace experiments, and they connect each to an operational decision. Principal candidates reason about the market as a whole: auction format transitions, the economics of ad load, the multi-year erosion of measurement signals by privacy changes, and the trust contract with advertisers that keeps the business alive.

The best ads interviews alternate between a whiteboard derivation and a business consequence. This chapter is written to support exactly that alternation.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Auction theory | Knows GSP/second price; eCPM ranking | Proves truthfulness, shows GSP is not truthful, computes VCG prices, reserves via virtual values | Reasons about auction format changes, equilibrium effects, and advertiser trust |
| Bidding and pacing | Knows budgets exist | Derives optimal bids under budget/CPA via Lagrangian duality; designs PID pacing; bid shading | Designs the autobidding product strategy and its interaction with the auction |
| Prediction quality | Optimizes AUC/log loss | Treats calibration as a money-moving property; per-segment calibration; delayed feedback | Owns the measurement stack and its credibility with advertisers and finance |
| Measurement | Runs A/B tests | Knows marketplace interference, budget-split designs, ghost ads, geo experiments | Sets multi-year measurement strategy under privacy signal loss |
| Scope and influence | One model | Auction plus models plus pacing for a product line | Cross-product marketplace, policy, regulators, finance and sales alignment |

## Primer: what you must own

### The ecosystem

```mermaid
flowchart LR
  A[Advertiser] --> B[Demand side platform or ad network]
  B --> C[Ad exchange auction]
  D[Publisher inventory] --> E[Supply side platform]
  E --> C
  C --> F[Ad served to user]
  F --> G[Click and conversion events]
  G --> B
  G --> H[Measurement and attribution]
```

**Advertisers** buy outcomes (impressions, clicks, conversions, app installs, value). **Publishers** sell attention (inventory). **Exchanges** run auctions between them; SSPs represent publishers, DSPs represent advertisers. Large walled gardens (search engines, social apps, marketplaces) collapse all roles into one company: they own inventory, run the auction, provide the autobidder, and measure outcomes. The conflict of interest is real and is why measurement credibility is a Principal-level concern.

Pricing models: CPM (per thousand impressions), CPC (per click), CPA/oCPM (optimize for conversions, often charged per impression or click). Under all of them, the platform needs an **expected value per impression** to rank ads against each other and against organic content.

### eCPM and why calibration matters more in ads

For a CPC campaign with bid $b$ per click: $\mathrm{eCPM} = 1000 \cdot b \cdot \widehat{\mathrm{pCTR}}$. For a conversion-optimized campaign with bid $b$ per conversion: $\mathrm{eCPM} = 1000 \cdot b \cdot \widehat{\mathrm{pCTR}} \cdot \widehat{\mathrm{pCVR}}$. Ranking is by eCPM, often plus a quality or user-experience term.

In organic ranking, any strictly monotone transformation of scores gives the same ranking; only ordering matters. In ads, predictions multiply bids **across different advertisers** and determine **prices**. Consider second-price-per-click: winner $1$ pays per click $p_1 = \frac{b_2 \,\widehat{\mathrm{ctr}}_2}{\widehat{\mathrm{ctr}}_1}$ (just enough eCPM to tie the runner-up). If $\widehat{\mathrm{ctr}}_1 = k \cdot \mathrm{ctr}_1$ (over-predicted by factor $k$), expected revenue per impression is

$$
\mathrm{ctr}_1 \cdot p_1 = \mathrm{ctr}_1 \cdot \frac{b_2\,\widehat{\mathrm{ctr}}_2}{k\,\mathrm{ctr}_1} = \frac{b_2\,\widehat{\mathrm{ctr}}_2}{k}
$$

So over-prediction for the winner lowers revenue by factor $k$ and lets it win auctions it should lose (misallocation). Under-prediction for an advertiser overcharges it per click and starves its delivery. For conversion-optimized campaigns, autobidders consume pCVR directly to compute bids, so miscalibration distorts bids, pacing, and reported cost-per-acquisition. Calibration must hold **per segment that the auction compares** (per advertiser, per campaign objective, per placement), not only globally. A model with better AUC but worse per-advertiser calibration can lose revenue and advertiser trust.

### Auctions

**Second-price (Vickrey), single item.** Bidder with value $v$ bidding $b$, highest competing bid $p$. Utility $u(b) = (v - p)\mathbb{1}[b > p]$. Truthful bidding is weakly dominant:

- If $p < v$: bidding $v$ wins with utility $v - p > 0$. Any $b > p$ gives the same utility (price does not depend on own bid); any $b < p$ loses and gets 0. Cannot do better than $v$.
- If $p > v$: bidding $v$ loses, utility 0. Winning requires $b > p$ and yields $v - p < 0$. Cannot do better.
- Ties are measure-zero. Hence $b = v$ is optimal for every $p$, regardless of beliefs about others.

**GSP (generalized second price)** for $K$ slots with position click-through factors $\alpha_1 > \alpha_2 > \dots$: rank by bid (times quality), slot $k$ pays per click the next bid. GSP is **not** truthful. Example: $\alpha = (1.0, 0.4)$, values 10, 8, 2. Truthful bids: bidder 1 takes slot 1 at price 8, utility $1.0\,(10 - 8) = 2$. If bidder 1 bids 7, it takes slot 2 at price 2, utility $0.4\,(10-2) = 3.2 > 2$. Underbidding pays.

**VCG** charges each winner its externality. With slots sorted, the bidder in slot $k$ pays in total

$$
P_k = \sum_{j=k+1}^{K+1} (\alpha_{j-1} - \alpha_j)\, v_j, \quad \alpha_{K+1} = 0
$$

(where $v_j$ is the reported value of the bidder ranked $j$). In the example: bidder 1 pays $0.6 \cdot 8 + 0.4 \cdot 2 = 5.6$ total (5.6 per click), bidder 2 pays $0.4 \cdot 2 = 0.8$ total (2 per click). VCG is truthful; GSP with truthful bids would have collected $8 + 0.8 = 8.8$ versus VCG's $6.4$. Edelman, Ostrovsky, Schwarz (2007) and Varian (2007) show GSP has a locally envy-free equilibrium whose payments equal VCG's, so in equilibrium revenue is not obviously higher; GSP survived for simplicity and historical reasons. Practical systems add quality scores, reserve prices, and squashing ($\mathrm{bid} \cdot \mathrm{pCTR}^{s}$, $s<1$) to trade revenue against efficiency.

**First-price.** Winner pays own bid; not truthful; bidders must shade. Display exchanges moved to first price around 2019 largely because header bidding made "second price" opaque and multi-layered; first price is simpler to audit. With autobidders on both sides, the platform often offers **bid shading** as a service.

**Reserve prices and Myerson.** For i.i.d. values with CDF $F$ and density $f$, define the virtual value $\phi(v) = v - \frac{1 - F(v)}{f(v)}$. Expected revenue of any truthful mechanism equals expected virtual surplus of the winner. For regular distributions ($\phi$ increasing), the optimal auction is second price with reserve $r^*$ solving $\phi(r^*) = 0$ — independent of the number of bidders. Uniform $[0,1]$: $\phi(v) = 2v - 1$, $r^* = 0.5$. Two uniform bidders: no reserve revenue $\mathbb{E}[\min] = 1/3$; with $r^* = 0.5$ revenue rises to $5/12$. In practice reserves are learned per segment from bid landscapes, and over-aggressive reserves reduce fill and push advertisers to other channels — a long-term effect a short A/B test underestimates.

### Autobidding: bidding as optimization

Advertisers state goals ("spend 10k per day, maximize conversions", "target CPA 20", "target ROAS 4"); the platform's autobidder chooses per-auction bids. Model: auctions $i = 1..n$, value $v_i$ to the advertiser (e.g. $v_i = \mathrm{pCVR}_i \cdot$ conversion value), cost $c_i$ if won (in second price, the highest competing bid). Choose $x_i \in [0,1]$:

$$
\max_x \sum_i x_i v_i \quad \text{s.t.} \quad \sum_i x_i c_i \le B
$$

Lagrangian with $\lambda \ge 0$: $\mathcal{L} = \sum_i x_i (v_i - \lambda c_i) + \lambda B$. For fixed $\lambda$, set $x_i = 1$ iff $v_i \ge \lambda c_i$, i.e. $c_i \le v_i / \lambda$. In a second-price auction, bidding $b_i = v_i/\lambda$ wins exactly when $c_i \le v_i/\lambda$. So **the optimal policy is a single multiplier on value**: $b_i = v_i / \lambda^*$, with $\lambda^*$ the dual price that exactly exhausts the budget (or $\lambda^* = 0$, bid infinite in theory, capped in practice, if the budget does not bind). This is the LP-dual argument and is why production budget pacers control one scalar per campaign.

**Target CPA** (maximize conversions with average cost per conversion at most $T$), with values $p_i = \mathrm{pCVR}_i$:

$$
\max_x \sum_i x_i p_i \quad \text{s.t.} \quad \sum_i x_i c_i \le B, \quad \sum_i x_i c_i \le T\sum_i x_i p_i
$$

Duals $\lambda, \mu \ge 0$: win iff $p_i - \lambda c_i - \mu(c_i - T p_i) \ge 0$, i.e. $c_i \le p_i\frac{1 + \mu T}{\lambda + \mu}$. Optimal bid $b_i = p_i \frac{1 + \mu T}{\lambda + \mu}$. With no binding budget ($\lambda = 0$): $b_i = p_i (T + 1/\mu) \ge T p_i$. Counterintuitive and interview-worthy: **the CPA-optimal uniform bid exceeds $T \cdot \mathrm{pCVR}$**, because cheap conversions won below $T$ subsidize expensive ones above $T$ while the *average* stays at $T$. Target ROAS is identical with $p_i$ replaced by predicted conversion value. (Aggarwal, Badanidiyuru, Mehta, 2019, *Autobidding with Constraints*, generalizes this: uniform bidding is optimal for truthful auctions.)

### Budget pacing

A daily budget spent by 9am misses evening users and buys expensive morning inventory. Two mechanisms:

- **Throttling (probabilistic participation):** enter each auction with probability $\rho_t$; bid unchanged. Easy to reason about, preserves bids for reporting, but drops high-value and low-value opportunities alike — inefficient relative to the LP solution.
- **Bid modification (multiplier):** $b_i = v_i / \lambda_t$, adjust $\lambda_t$ over the day. Matches the dual solution, so it is more efficient; it changes the price level and is the standard for autobidding.

A PID controller on spend rate: error $e_t = \text{target spend}_t - \text{actual spend}_t$ (target from a forecasted traffic curve, not uniform over clock time),

$$
\log \lambda_{t+1} = \log \lambda_t - \big(k_p e_t + k_i \textstyle\sum_{s \le t} e_s + k_d (e_t - e_{t-1})\big)
$$

Controlling $\log\lambda$ keeps the multiplier positive and makes steps relative. Practical issues: conversion delay (spend is observed instantly, conversions hours later, so CPA controllers need delayed-feedback correction), integral windup at day boundaries, oscillation when many campaigns pace simultaneously in the same auctions (a multi-agent feedback system), and noisy low-volume campaigns needing slower gains.

### Bid shading in first-price auctions

Bidder with value $v$ facing highest-competing-bid CDF $G$ maximizes $(v - b)\,G(b)$. First-order condition:

$$
G(b) - (v - b)\,g(b) = 0 \;\Rightarrow\; b^* = v - \frac{G(b^*)}{g(b^*)}
$$

If $G$ is uniform on $[0,1]$, $b^* = v/2$. In a symmetric equilibrium with $n$ bidders and uniform values, $b(v) = \frac{n-1}{n} v$. In practice $G$ is learned per context from win/loss data, which is censored (you see only win or loss, unless the exchange returns a minimum-bid-to-win signal). Shading models are classifiers of win probability as a function of bid, $\hat G(b \mid x)$, and the shaded bid maximizes surplus over a grid. Errors are asymmetric: over-shading loses volume (silently); under-shading wastes money (visibly). Under budget constraints, combine: $b = \arg\max_b (v/\lambda - b)\,\hat G(b \mid x)$.

### Ad load and user experience

More ads raise short-term revenue and erode long-term engagement and ad effectiveness ("ad blindness"). Hohnhold, O'Brien, Tang (2015), *Focusing on the Long-term: It's Good for Users and Business*, showed long-run learned effects on ad clicks that short experiments miss, and used them to justify showing fewer, better ads. The operational version: model each ad's **user cost** (predicted negative engagement: hides, session end, reduced return) and include it in the auction score: $\mathrm{score} = \mathrm{eCPM} - \gamma \cdot \mathrm{userCost}$, with $\gamma$ the exchange rate between money and user value, set by long-term experiments.

### Blending ads with organic content

Feeds interleave ads and organic items. Approaches: fixed slots (simple, suboptimal), dynamic allocation where each position is assigned to an ad or organic item by comparing values in common currency. Let organic item value be $\gamma \cdot V_{\text{org}}$ (user value converted to money) and ad value $\mathrm{eCPM} + \gamma \cdot V_{\text{ad, user}}$; insert an ad at a position when its total value beats the displaced organic item's, subject to constraints (minimum spacing, maximum load per session). Spacing constraints matter because ad cost to user is superadditive when ads are adjacent.

### Attribution and privacy

Attribution decides which ad gets credit for a conversion: last-click, last-touch, view-through windows, data-driven (Shapley-like or model-based) attribution. All are correlational; only experiments measure causal lift.

Privacy changes have removed user-level cross-app and cross-site joins:

- **Apple ATT (2021):** apps must ask permission to track; opt-in rates were low, so the device identifier is unavailable for most iOS users.
- **SKAdNetwork:** Apple's privacy-preserving install attribution: delayed postbacks, limited conversion values (originally a 6-bit fine value; later versions add coarse values and multiple postback windows), crowd-anonymity thresholds that hide detail for small campaigns.
- **Privacy Sandbox (Chrome) and similar:** browser-mediated attribution with event-level reports carrying few bits with noise, and aggregatable reports summarized through an aggregation service with differential-privacy noise. The status and roadmap of specific browser APIs has shifted repeatedly; treat any specific API as a moving target and design for the general pattern (aggregate, noisy, delayed).

Consequences for ML: labels become **aggregate, delayed, and noisy**. Techniques: conversion modeling to impute missing user-level conversions, training on aggregate labels (learning from label proportions; calibrating model outputs to match aggregate counts), delayed-feedback models, server-side conversion APIs with first-party data under consent, and on-device learning. Measurement shifts toward incrementality experiments and media-mix models.

### Lift measurement

Correlational attribution overstates impact (ads target people who would convert anyway). Causal designs:

- **Intent-to-treat holdout:** randomize users into exposed-eligible and holdout; compare conversions. Unbiased, but diluted because many eligible users never see the ad, making it expensive.
- **PSA (public service announcement) control:** show a charity ad to control. Pays for control impressions and, critically, the PSA's delivery differs from the real ad's (the ad server optimizes differently), biasing the comparison.
- **Ghost ads (Johnson, Lewis, Nubbemeyer, 2017):** in control, run the auction as if the advertiser's ad were eligible; log where it *would* have won ("ghost impression") but serve the next ad. Compare exposed treatment users with ghost-exposed control users. No cost for control impressions, and it fixes the dilution. Requires the auction to be deterministic or logged with the same randomness.
- **Geo experiments (Vaver and Koehler, 2011):** randomize regions, compare regional outcomes with pre-period regression. Works without user identity — increasingly important post-ATT — at the cost of statistical power.

### Ad retrieval

Ads retrieval must respect **hard eligibility** (targeting criteria, budgets, schedules, policy, frequency caps) and find **high-eCPM** candidates. Targeting is a reverse problem: each ad is a boolean expression over user attributes; the request is the "document". Indexing boolean expressions (e.g. conjunction-normal-form indexes) retrieves ads whose constraints the user satisfies. On top, embedding retrieval matches users or queries to ads; to retrieve by approximate eCPM rather than relevance, fold the bid into the inner product, e.g. retrieve by $u^\top a + \log \mathrm{bid}_a$ (augment ad vectors with a $\log\mathrm{bid}$ coordinate and the query with a 1), refreshing as bids change. Budget-exhausted or throttled ads must be removed from retrieval quickly to avoid wasted candidate slots.

### Creative optimization

Dynamic creative optimization assembles headlines, images, and calls to action. With combinatorial creatives, use factorized models (per-component effects plus interactions) and bandits (Thompson sampling) over components. Pitfalls: creative-level CTR estimates have high variance; optimizing CTR alone selects clickbait that converts poorly (optimize downstream value); and advertisers need explainable reporting of which assets work.

### Marketplace experiments

User-randomized A/B tests in ads are biased because treatment and control **share advertiser budgets and compete in the same auctions**. If a treatment model makes an advertiser win more in treatment, it spends budget there, leaving less for control: treatment looks better, control looks worse, and the measured difference exaggerates the effect (cannibalization). Fixes:

- **Budget-split design** (Liu et al., 2021, *Trustworthy Online Marketplace Experimentation with Budget-split Design*): split each advertiser's budget proportionally to traffic, so each arm is a self-contained marketplace with its own budget.
- **Advertiser-side randomization** for advertiser-facing features (autobidder changes), with the caveat that advertisers compete with each other, so treated advertisers take share from control advertisers.
- **Cluster or switchback designs** for supply-side changes.

Always report both platform revenue and advertiser outcomes (cost per conversion, conversion volume), since the platform can trivially raise revenue by raising prices.

### Fraud and invalid traffic

Invalid traffic (IVT) is divided by industry standards into general (known crawlers, data-center traffic, filterable with lists and rules) and sophisticated (bots mimicking humans, click farms, click injection on mobile, SDK spoofing, domain spoofing in programmatic). Defenses: rule and list filters, behavioral anomaly models (graph-based detection of coordinated accounts, timing distributions), supply-chain authentication standards (ads.txt, sellers.json), and refunds. ML specifics: adversarial drift (labels are scarce and adversaries adapt), extreme class imbalance, and the business conflict — filtering IVT lowers billable volume, so detection must be independent and auditable.

## Question bank

Seventeen questions. In ads loops, insist on numbers: a candidate who cannot compute a price in a three-bidder example will not debug a pricing incident.

### Foundations

#### Q15.1 — Prove second-price truthfulness
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** Prove that truthful bidding is a dominant strategy in a sealed-bid second-price auction. Then tell me two reasons a real advertiser in a "second-price" ad auction might still not bid their value.

**Listen for:**

- Case analysis on the highest competing bid $p$ relative to $v$
- Price independent of own bid is the key property
- Real-world breakers: budgets, reserve prices set from bids, repeated auctions, multi-slot GSP, quality scores, uncertainty about value

<details markdown="1">
<summary>Model answer</summary>

Let $p$ be the highest competing bid. Utility is $u(b) = (v - p)\mathbb{1}[b > p]$. The price $p$ does not depend on $b$; $b$ only determines whether you win. If $v > p$, winning gives positive surplus and bidding $v$ wins; no bid does better. If $v < p$, winning gives negative surplus and bidding $v$ loses; no bid does better. If $v = p$, indifferent. So $b=v$ is weakly optimal for every $p$, hence dominant, without any beliefs about other bidders.

Why real advertisers deviate: (1) **Budget constraints** — with a binding budget, the optimal bid is $v/\lambda$ (the dual-scaled value), not $v$; truthfulness is per-auction, budgets couple auctions. (2) **GSP multi-slot** is not truthful (shading to a lower slot can pay). (3) **Reserve prices learned from past bids** make today's bid affect tomorrow's price (a dynamic incentive to shade). (4) **Uncertain value**: the advertiser does not know $v$ per impression; they bid an average and the platform's pCVR fills in. (5) **First-price layers** in the supply chain make the effective auction not second price.

</details>

**Follow-ups:**

- Does truthfulness hold if the platform multiplies bids by pCTR? (Yes, per-click value times a fixed factor; price per click is independent of own bid.)
- Why are dynamic reserves a strategic problem? (Bids leak into future prices; mitigate by learning reserves from aggregated or other bidders' data.)

**Red flags:**

- "Truthful because the winner pays less than their bid"
- Unaware that budgets break per-auction truthfulness

#### Q15.2 — Why calibration is a money-moving property
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** In organic feed ranking we mostly care about AUC. Why do ads teams obsess over calibration, and what specifically breaks if pCTR is 20% too high for one large advertiser?

**Listen for:**

- Ranking across advertisers multiplies predictions by bids; prices are derived from predictions
- Derivation that over-prediction lowers effective revenue and misallocates
- Autobidders and pacing consume predictions directly
- Calibration per segment (advertiser, objective, placement), not only global

<details markdown="1">
<summary>Model answer</summary>

Organic ranking is invariant to monotone transforms; ads are not, because eCPM is $b \times \widehat{\mathrm{ctr}}$ with $b$ varying across advertisers, and second-price CPC charges $p_1 = b_2\widehat{\mathrm{ctr}}_2/\widehat{\mathrm{ctr}}_1$.

Advertiser A has true ctr 1%, predicted 1.2% ($k=1.2$). (1) **Allocation:** A's eCPM is inflated 20%, so A wins auctions where B had higher true value; total welfare and long-run revenue fall. (2) **Price:** A's per-click price is divided by $1.2$, so the platform collects $1/1.2 \approx 83\%$ of the correct expected revenue on A's wins. (3) **Advertiser view:** A sees more clicks at a lower CPC — happy short term — while competitors lose delivery, and their reported CPA worsens. (4) **Autobidders:** for conversion objectives, pCVR miscalibration changes bids directly ($b = \mathrm{pCVR}\cdot T$-ish), pushing spend in wrong places and making realized CPA miss targets, which advertisers notice and which triggers make-goods.

Hence: calibration monitored per advertiser, campaign type, placement, and device, with automatic recalibration layers (isotonic or Platt per segment, or a calibration tower with segment features), and a gate in model launches: no launch if per-segment calibration error rises beyond tolerance even when log loss improves. Log loss itself captures calibration partly, which is one reason ads teams prefer it over AUC as the offline metric.

</details>

**Follow-ups:**

- Under-prediction instead? (Overcharges the advertiser per click, starves delivery; trust and refund risk.)
- How do delayed conversions bias calibration? (Recent examples lack conversions yet; model looks over-predicting without delay correction.)

**Red flags:**

- "Calibration only matters for reporting"
- Only global calibration ratio checked

#### Q15.3 — GSP versus VCG by hand
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Two ad slots with click-through factors 1.0 and 0.4. Three advertisers with per-click values 10, 8 and 2 (equal quality). Compute GSP prices under truthful bidding, show that GSP is not truthful, and compute VCG payments.

**Listen for:**

- GSP prices per click 8 and 2
- Deviation by top bidder to slot 2 gives 3.2 > 2
- VCG externality formula and numbers 5.6 and 0.8 totals
- Knowledge of the equilibrium equivalence result

<details markdown="1">
<summary>Model answer</summary>

GSP truthful: bidder 1 in slot 1 pays 8 per click, expected 1.0 click: utility $10 - 8 = 2$, payment 8. Bidder 2 in slot 2 pays 2 per click, 0.4 clicks: utility $0.4(8-2) = 2.4$, payment 0.8. Revenue 8.8.

Deviation: bidder 1 bids 5 (between 2 and 8) and gets slot 2, paying 2 per click: utility $0.4(10-2) = 3.2 > 2$. Not truthful.

VCG: each bidder pays the loss its presence imposes on others. Without bidder 1, bidder 2 moves to slot 1 (gains $0.6 \cdot 8$ more value) and bidder 3 enters slot 2 (gains $0.4 \cdot 2$): payment $4.8 + 0.8 = 5.6$ total, i.e. 5.6 per click. Bidder 2: without it, bidder 3 gets slot 2: payment $0.4 \cdot 2 = 0.8$ total, 2 per click. Revenue 6.4. Utilities: bidder 1 gets $10 - 5.6 = 4.4$, bidder 2 gets $3.2 - 0.8 = 2.4$; bidder 1 now prefers slot 1 (4.4) to slot 2 (3.2): truthful outcome stable.

General formula: slot $k$ pays $\sum_{j>k} (\alpha_{j-1} - \alpha_j) v_j$. Equilibrium: GSP has a locally envy-free Nash equilibrium (Edelman, Ostrovsky, Schwarz, 2007; Varian, 2007) whose revenue equals VCG's at the lowest such equilibrium, so GSP's higher truthful revenue is illusory once bidders adapt; autobidders make bidders adapt fast.

</details>

**Follow-ups:**

- Why did the industry keep GSP? (Simplicity, path dependence, revenue risk of switching, quality-score integration.)
- How do quality scores enter VCG? (Use $\alpha_k q_j$ as effective click rates; same externality logic.)

**Red flags:**

- Arithmetic errors on externality
- Believing GSP equals VCG under truthful bidding

#### Q15.4 — Reserve prices from first principles
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Derive the optimal reserve price for a second-price auction with i.i.d. bidder values uniform on [0, 1]. Does it depend on the number of bidders? How would you set reserves in a real ad exchange?

**Listen for:**

- Virtual value $\phi(v) = v - (1-F)/f$, reserve at $\phi(r)=0$: $r=0.5$
- Independence from number of bidders for regular i.i.d. distributions
- Revenue numbers for two bidders (1/3 to 5/12)
- Practical: per-segment learned reserves, dynamic incentive issues, long-term effects

<details markdown="1">
<summary>Model answer</summary>

Myerson: for any truthful mechanism, expected revenue equals the expected virtual value of the winner, $\mathbb{E}[\phi(v_{\text{win}})\mathbb{1}[\text{sold}]]$, with $\phi(v) = v - \frac{1-F(v)}{f(v)}$. To maximize, allocate to the highest virtual value if positive. For regular i.i.d. bidders, $\phi$ is increasing, so this is second price with reserve $r$ where $\phi(r) = 0$. Uniform: $F(v)=v$, $f=1$, $\phi(v) = 2v - 1$, $r = 1/2$. The reserve depends only on $F$, not on $n$.

Two bidders: without reserve, revenue $= \mathbb{E}[\min(v_1,v_2)] = 1/3$. With reserve $r$, revenue $= \frac13 + r^2 - \frac43 r^3$, which at $r = \frac12$ equals $\frac13 + \frac14 - \frac16 = \frac{5}{12} \approx 0.417$, a 25% increase, at the cost of not selling with probability $r^2 = 1/4$.

Real exchanges: values are heterogeneous and not i.i.d.; you learn reserves per segment (publisher, placement, geo, user type) from bid landscapes, often by optimizing $r \cdot P(\text{top bid} \ge r) + \mathbb{E}[\text{second bid} \cdot \mathbb{1}(\text{second} \ge r)]$ empirically. Caveats: (1) learning reserves from a bidder's own bids creates incentives to shade (use bids from other auctions or aggregate); (2) unsold impressions have opportunity cost (another demand source, house ads, user experience); (3) aggressive reserves shift advertiser budgets to competitors over months — long-term effects need long experiments; (4) with first price, reserves act as floors and interact with shading.

</details>

**Follow-ups:**

- What is the optimal reserve for exponential values? ($\phi(v) = v - 1/\theta$, so $r = 1/\theta$, the mean.)
- Personalized reserves per bidder? (Myerson with asymmetric bidders; strategic concerns.)

**Red flags:**

- Reserve equal to the mean value without derivation
- Ignoring the unsold-inventory opportunity cost

#### Q15.5 — Back-of-envelope ad revenue for a feed
`Level: Foundations` · `Type: Estimation` · `Time: ~8 min`

**Ask:** A social feed has 200M daily active users, each scrolling about 60 organic items a day. Product proposes going from 1 ad per 10 items to 1 ad per 8 items. Average eCPM is 6 (in whatever currency unit). Estimate today's daily ad revenue, the naive uplift from the change, and then tell me why the naive number is wrong.

**Listen for:**

- Clear chain: users × items × ad ratio × eCPM / 1000
- Recognition that eCPM falls as ad load rises (worse slots, auction depth, fatigue)
- Second-order engagement loss: fewer sessions and shorter sessions reduce the base
- Proposes a holdout or ad-load ladder experiment measured over weeks, not days

<details markdown="1">
<summary>Model answer</summary>

**Today.** Ad impressions per user per day $\approx 60/10 = 6$ (treat the ratio as ads per organic item; a careful candidate notes ambiguity and picks one). Daily impressions $= 2\times 10^8 \times 6 = 1.2\times 10^9$. Revenue $= 1.2\times 10^9 \times 6 / 1000 = 7.2\times 10^6$ per day, about 2.6 billion a year.

**Naive uplift.** At 1 in 8, impressions per user $= 7.5$, a 25% increase, so revenue rises to about 9.0M per day if eCPM is held fixed.

**Why that is wrong.** Three effects pull it down:

1. **Marginal eCPM is lower than average eCPM.** The extra impressions are filled by the auction's marginal candidates. With fixed advertiser demand (budgets are finite), more supply clears at lower prices. If many campaigns are budget-constrained, total spend barely moves: you have sold more impressions for roughly the same money, and eCPM drops roughly in proportion. A realistic marginal eCPM might be 40-70% of the average.
2. **Budget-constrained demand.** Revenue is bounded by $\sum_a \min(B_a, \text{spend}_a)$. When a large share of spend comes from capped campaigns, ad load mostly redistributes spend and reduces prices. Uplift comes only from uncapped, performance advertisers whose ROAS stays above target at the new prices.
3. **Engagement decay.** Users exposed to higher ad load reduce sessions slowly over weeks (ad blindness, churn). A 1-2% drop in time spent erodes both organic value and the impression base. Short A/B tests overstate the gain because the decay is gradual; long-running ad-load holdouts typically show the long-term effect is a meaningful fraction of the short-term gain.

A realistic estimate: impressions +25%, marginal eCPM perhaps 50% of average, so revenue $+12.5\%$ before engagement loss, minus a few percent of base from long-term engagement erosion, leaving a high single-digit net lift, which then must be weighed against user-value metrics.

**How to decide.** Run an ad-load ladder (several arms, e.g. 1/12, 1/10, 1/8, 1/6) with long-duration user-level holdouts, measure revenue, sessions per user and retention over 4-8 weeks, and fit the curve so you can choose the ad load where the marginal revenue equals the marginal cost in user value. Better still, make ad load personalized and dynamic (see the blending discussion in the primer) rather than a global constant.

</details>

**Follow-ups:**

- How would you price the long-term engagement cost in revenue terms? (Lifetime value of a session: future revenue per session times the measured session loss.)
- What changes if most demand is brand CPM with fixed budgets? (Uplift near zero; you are deflating prices.)

**Red flags:**

- Reports +25% revenue without questioning eCPM stability
- Ignores budget constraints on the demand side
- Proposes a one-week A/B test as definitive

#### Q15.6 — CPM, CPC, CPA and who carries the risk
`Level: Foundations` · `Type: Concept` · `Time: ~6 min`

**Ask:** Advertisers can buy on CPM, CPC, CPA, or "optimized CPM" (pay per impression, bid for conversions). For each, who carries which uncertainty, how does the platform put them in one auction, and why did the industry drift towards optimized CPM?

**Listen for:**

- Common currency: expected value per impression (eCPM)
- Risk shifts to the platform as the billing event moves down funnel
- Prediction error becomes the platform's financial exposure under CPC/CPA
- Optimized CPM: advertiser pays per impression, platform optimizes for conversions; aligns billing with the platform's controllable unit

<details markdown="1">
<summary>Model answer</summary>

Every bid is converted to expected revenue per thousand impressions so that one auction can rank them:

$$
\mathrm{eCPM} = 1000 \times
\begin{cases}
b_{\mathrm{cpm}}/1000 & \text{CPM} \\
b_{\mathrm{cpc}} \cdot \mathrm{pCTR} & \text{CPC} \\
b_{\mathrm{cpa}} \cdot \mathrm{pCTR} \cdot \mathrm{pCVR} & \text{CPA}
\end{cases}
$$

**Risk allocation.**

- **CPM**: advertiser pays per impression. They carry click and conversion uncertainty; the platform carries almost none. Brand advertisers like it because they buy reach; performance advertisers dislike it because they bear the creative and targeting risk.
- **CPC**: platform is paid only on click, so pCTR error is the platform's exposure. Over-predicted pCTR means impressions given away; under-predicted means lost auctions. Advertiser still bears conversion risk and click quality.
- **CPA**: platform is paid only on conversion. Now pCTR, pCVR, conversion delay, attribution and fraud are all platform risks. Conversion tracking is controlled by the advertiser, which creates a moral hazard (under-reporting conversions lowers their cost) and makes billing disputes more frequent.
- **Optimized CPM (oCPM)**: advertiser states a conversion goal and bid or target; the platform ranks by $\text{bid} \times \mathrm{pCTR} \times \mathrm{pCVR}$ but bills per impression at the auction price. The platform optimizes delivery towards conversions; the advertiser bears realized-conversion variance but is protected on average by the autobidder's target constraint.

**Why the drift to oCPM.** (1) Billing on impressions avoids the moral hazard of advertiser-reported conversions being the invoice basis. (2) Revenue recognition is immediate rather than waiting days for delayed conversions. (3) Conversion signals became noisier after privacy changes; billing on them would create disputes. (4) With autobidding, the advertiser's real contract is "hit my CPA target", which the platform can honour statistically without billing per conversion. The cost is that the platform's calibration now directly determines whether advertisers hit targets, so miscalibration shows up as advertiser churn rather than as a line item.

A subtle point candidates often miss: under CPC with second-price, the charged price per click is $b_2 \mathrm{pCTR}_2 / \mathrm{pCTR}_1$, so the winner's own pCTR enters the price. Over-predicting the winner's pCTR lowers their price; this is why pricing and calibration are inseparable.

</details>

**Follow-ups:**

- Which model gives the platform the strongest incentive to invest in conversion modelling? (CPA and oCPM; under CPM it only matters through advertiser retention.)
- How would you guard against advertisers deflating reported conversions under CPA? (Platform-side signals, conversion API validation, anomaly detection on reported rates.)

**Red flags:**

- Thinks different pricing models need separate auctions
- No notion that billing event determines whose risk prediction error is

### Depth

#### Q15.7 — Optimal bidding under a budget
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** An advertiser has a daily budget and wants to maximize total conversion value across second-price auctions. Derive the optimal bidding strategy and explain how you would implement it online.

**Listen for:**

- LP formulation and Lagrangian
- Optimal bid $v/\lambda$; single scalar per campaign
- Complementary slackness: $\lambda = 0$ if budget does not bind
- Online: estimate $\lambda$ via dual descent or PID against forecast traffic

<details markdown="1">
<summary>Model answer</summary>

Primal (LP relaxation): $\max \sum_i x_i v_i$ s.t. $\sum_i x_i c_i \le B$, $0 \le x_i \le 1$. Lagrangian $\mathcal{L}(x,\lambda) = \sum_i x_i(v_i - \lambda c_i) + \lambda B$. For a given $\lambda$, the maximizing $x_i = \mathbb{1}[v_i \ge \lambda c_i]$. Dual: $\min_{\lambda\ge 0} \lambda B + \sum_i (v_i - \lambda c_i)^+$. Subgradient in $\lambda$: $B - \sum_i c_i \mathbb{1}[v_i \ge \lambda c_i]$ (budget minus spend). At the optimum spend equals $B$ if $\lambda^*>0$ (complementary slackness).

Implementation in a second-price auction: we do not know $c_i$ before bidding, but bidding $b_i = v_i/\lambda$ wins exactly when $c_i \le v_i/\lambda$, which is the optimal rule. So the policy is fully described by $\lambda$. Online, $\lambda$ is unknown because future traffic is unknown; update by stochastic dual descent: $\lambda_{t+1} = [\lambda_t - \eta(\rho - c_t)]^+$ where $\rho = B/T$ is the per-period target spend and $c_t$ realized spend (Balseiro and Gur style analyses give regret guarantees under stationarity). In production, target spend follows forecast traffic curves (by hour, by day of week) rather than uniform $\rho$, and a PID controller on $\log\lambda$ handles noise.

Remarks: (1) the result needs truthful (second-price-like) auctions; under first price, combine with shading: maximize $(v_i/\lambda - b)\hat G(b)$; (2) $v_i$ is predicted, so calibration errors scale bids; (3) many campaigns pacing simultaneously create coupled dynamics; damp gains; (4) the integral relaxation is fine because individual auctions are tiny relative to budget.

</details>

**Follow-ups:**

- Why is throttling suboptimal compared to this? (It drops high $v/c$ auctions at the same rate as low ones.)
- What if values are delayed (conversions arrive hours later)? (Pace on predicted value; correct with delayed-feedback models.)

**Red flags:**

- Bid equals value regardless of budget
- No online estimation story

#### Q15.8 — Target CPA autobidding
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** An advertiser says "target CPA 20 dollars". A junior engineer sets bid = 20 times pCVR. Is that optimal? Derive the optimal bid and explain the intuition.

**Listen for:**

- CPA constraint as average, not per-auction
- Lagrangian with both budget and CPA duals; bid $p(1+\mu T)/(\lambda+\mu)$
- Without binding budget, bid $= p(T + 1/\mu) > Tp$
- Practical risks: miscalibration amplified, delayed conversions, advertiser perception

<details markdown="1">
<summary>Model answer</summary>

The target is an **average**: total spend $\le T \times$ total conversions. Problem: $\max \sum x_i p_i$ s.t. $\sum x_i c_i \le T \sum x_i p_i$ (and optionally $\le B$). Lagrangian with $\mu$ for CPA and $\lambda$ for budget: per-auction term $x_i[p_i - \lambda c_i - \mu(c_i - T p_i)] = x_i[p_i(1+\mu T) - c_i(\lambda+\mu)]$. Win iff $c_i \le p_i\frac{1+\mu T}{\lambda + \mu}$; in second price, bid exactly that. If budget is slack ($\lambda=0$): $b_i = p_i(T + 1/\mu)$.

So bidding $T\cdot p_i$ is suboptimal: it wins only auctions whose cost is below $T p_i$, so realized CPA is **strictly below** $T$ (because second price charges less than the bid), leaving conversions on the table. The optimal bid is higher, chosen so that cheap conversions subsidize expensive ones and the average lands exactly on $T$. Intuition: you are buying conversions in order of cost-per-conversion $c_i/p_i$ until the average hits $T$ — the marginal conversion costs more than $T$.

Implementation: a controller adjusts the multiplier $m = T + 1/\mu$ on $p_i$ to make realized CPA (with delay-corrected conversions) track $T$. Risks: (1) **Miscalibration** — if pCVR is 30% high, bids are 30% high and realized CPA overshoots until the controller catches up; per-advertiser calibration matters. (2) **Conversion delay** — CPA computed on immature data looks great early in the day; use delayed-feedback estimates. (3) **Variance on small campaigns** — few conversions make CPA noisy; slow gains and pooling priors. (4) **Advertiser perception** — some advertisers interpret target CPA per-conversion; communicate that it is an average.

</details>

**Follow-ups:**

- Target ROAS? (Replace $p_i$ by predicted conversion value; same structure.)
- What happens in first price? (Bid must be shaded relative to the dual-derived value.)

**Red flags:**

- Accepting bid $= T \cdot$ pCVR as optimal
- No handling of conversion delay

#### Q15.9 — Pacing controller design
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Sketch a pacing controller in code that adjusts a campaign's bid multiplier every minute to spend its daily budget smoothly along a forecast traffic curve. What are the failure modes?

**Listen for:**

- Target cumulative spend from forecast curve, not uniform time
- Controlling log multiplier; PI(D) with anti-windup and clamping
- Handling low volume and noise
- Interaction effects across campaigns

<details markdown="1">
<summary>Model answer</summary>

```python
import math

class PacingController:
    def __init__(self, daily_budget, traffic_curve, kp=0.5, ki=0.05, kd=0.0,
                 min_mult=0.05, max_mult=5.0, integral_limit=3.0):
        # traffic_curve: list of expected traffic fractions per minute, sums to 1
        self.budget = daily_budget
        cum, self.target_cum = 0.0, []
        for f in traffic_curve:
            cum += f
            self.target_cum.append(cum)
        self.kp, self.ki, self.kd = kp, ki, kd
        self.log_mult = 0.0
        self.integral = 0.0
        self.prev_err = 0.0
        self.min_log, self.max_log = math.log(min_mult), math.log(max_mult)
        self.integral_limit = integral_limit

    def update(self, minute, spent_so_far):
        target = self.budget * self.target_cum[minute]
        # relative error: positive when underspending
        err = (target - spent_so_far) / max(self.budget, 1e-9)
        self.integral = max(-self.integral_limit,
                            min(self.integral_limit, self.integral + err))
        deriv = err - self.prev_err
        self.prev_err = err
        self.log_mult += self.kp * err + self.ki * self.integral + self.kd * deriv
        self.log_mult = max(self.min_log, min(self.max_log, self.log_mult))
        if spent_so_far >= self.budget:
            return 0.0
        return math.exp(self.log_mult)

# bid for an auction: base_value * controller multiplier
```

Design points: the target is cumulative spend along the forecast curve (traffic at 3am is a fraction of 8pm), so the controller tracks shape rather than clock time. Controlling $\log$ multiplier keeps it positive and makes steps proportional. Error normalized by budget makes gains transferable across campaign sizes. Anti-windup clamps the integral (otherwise a morning outage leads to an evening overspend burst). Hard stop at budget. The multiplier maps to $1/\lambda$ in the dual derivation.

Failure modes: (1) **forecast error** — a holiday traffic pattern makes the controller chase; blend forecast with realized traffic. (2) **low-volume campaigns** — spend is lumpy; use larger update windows. (3) **reporting lag** — spend arrives with delay from distributed ad servers; overspend risk at the end of day; keep a safety margin and use pending-spend estimates. (4) **herding** — thousands of controllers responding to the same traffic shift raise prices together; oscillations; damp gains and stagger updates. (5) **end-of-day dynamics** — controllers rush to spend leftover budget, buying poor inventory; cap the multiplier's rate of change.

</details>

**Follow-ups:**

- How would you tune gains? (Simulation with replayed auction logs; stability analysis; per-segment defaults.)
- How do you pace a CPA goal and a budget simultaneously? (Two controllers on $\lambda$ and $\mu$, or a single bid computed from both duals.)

**Red flags:**

- Uniform per-minute spend target
- No clamping or anti-windup

#### Q15.10 — Bid shading under first price
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Your DSP must move from second-price to first-price exchanges. Derive the optimal shaded bid, explain how you would estimate what you need from data, and what errors cost.

**Listen for:**

- Maximize $(v-b)G(b)$, FOC $b = v - G/g$
- Uniform example: $v/2$; symmetric equilibrium $(n-1)v/n$
- Learning win-rate curves from censored data; min-bid-to-win feedback
- Asymmetric error costs and interaction with pacing

<details markdown="1">
<summary>Model answer</summary>

Expected surplus of bid $b$ with value $v$: $(v-b)\,G(b)$ where $G(b) = P(\text{highest competing bid} < b)$. FOC: $G(b) = (v-b)g(b)$, so $b^* = v - G(b^*)/g(b^*)$. Uniform $G(b) = b$ on $[0,1]$: $b = v - b \Rightarrow b^* = v/2$. With $n$ symmetric bidders and uniform values, the Bayes-Nash equilibrium is $b(v) = \frac{n-1}{n}v$ — more competition, less shading.

Estimating $G$: from logs we see (bid, win/loss) per auction with context $x$. Fit $\hat G(b\mid x)$ as a win-probability model monotone in $b$ — e.g. a log-normal or logistic model in $\log b$ whose parameters are predicted from context (publisher, placement, time, user features). If the exchange reports the minimum bid to win on losses (some do), the data is less censored and a direct distribution model works. Then at serving, compute $b^* = \arg\max_b (v - b)\hat G(b\mid x)$ over a small grid or in closed form for parametric $G$. With a budget, replace $v$ by $v/\lambda$.

Error costs: over-shading reduces win rate (lost volume, may show as under-delivery days later); under-shading overpays (visible as higher CPM). Because the surplus curve is flat near the optimum, small errors in $\hat G$ are cheap, but systematic bias by segment is not. Exploration: occasionally bid off-optimal to keep learning $G$ in regions you would never sample. Watch for **feedback**: as all DSPs shade with learned models, $G$ shifts; retrain frequently.

</details>

**Follow-ups:**

- Why did the industry move to first price? (Header bidding made multi-stage second price opaque; first price is transparent.)
- Can the exchange provide shading as a service? (Yes; conflicts of interest and trust issues.)

**Red flags:**

- Shading by a fixed percentage with no data
- Treating losses as uninformative

#### Q15.11 — Conversion modeling after ATT
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** After a mobile OS privacy change, 70% of your iOS conversions can no longer be joined to ad clicks at the user level; you receive delayed, aggregated, coarse postbacks instead. Your pCVR model's training data has collapsed. What do you do?

**Listen for:**

- Characterize the missingness (biased, not random); labels become aggregate and delayed
- Learning from aggregates: calibrate to aggregate counts, label proportions
- First-party and consented signals, server-side conversion APIs
- Measurement shift to incrementality, geo and MMM

<details markdown="1">
<summary>Model answer</summary>

Step 1, characterize: the 30% still joinable are consenting users — systematically different (often more engaged). Training only on them biases the model. Aggregated postbacks give campaign-level counts with delay and coarse values, with thresholds hiding small campaigns.

Step 2, modeling:

- **Train on observable user-level data plus aggregate constraints.** Fit the user-level model on consented and other platforms' data, then add a loss term forcing predicted conversions summed per campaign-day to match the aggregate counts (learning from label proportions): $\mathcal{L} = \mathcal{L}_{\text{user}} + \beta\sum_{g}\big(\sum_{i \in g}\hat p_i - y_g\big)^2/\mathrm{Var}_g$.
- **Calibration layer per campaign** fitted on aggregates, so the money-moving property (calibration) holds even when discrimination degrades.
- **Delayed-feedback modeling** since aggregates arrive one or more days late: predict with a delay model and correct as postbacks arrive.
- **Transfer** from platforms where joins still exist (Android, web with first-party data), with domain adaptation features.
- **First-party signals:** advertiser server-side conversion APIs with hashed, consented identifiers; on-device modeling where allowed.

Step 3, autobidding: bid on calibrated predictions; slow controllers since feedback is delayed; widen uncertainty.

Step 4, measurement: shift advertiser reporting toward modeled conversions with disclosed methodology, and offer incrementality tests (geo experiments, conversion lift with privacy-safe aggregation). Expect discrimination (AUC) loss; protect calibration first because that is what moves money.

Compliance: anything that re-identifies users across apps against the policy is off the table; design reviews with legal for each signal.

</details>

**Follow-ups:**

- How do you validate a model whose labels you cannot observe? (Aggregate calibration, holdout platforms, lift tests.)
- Crowd-anonymity thresholds hide small campaigns' values. (Pool across campaigns; hierarchical priors.)

**Red flags:**

- Suggesting fingerprinting or circumventing the policy
- Training only on consented users without bias correction

#### Q15.12 — Measuring incremental lift
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** A large advertiser says your platform's attributed conversions are inflated and wants proof of incrementality. Design the experiment. Compare ITT holdouts, PSA, ghost ads, and geo experiments.

**Listen for:**

- Attribution is correlational; selection by targeting
- ITT dilution and the resulting power problem
- PSA bias from differing delivery; ghost ads fix
- Geo when identity is unavailable; power and pre-period matching

<details markdown="1">
<summary>Model answer</summary>

Randomize users into treatment (eligible for the advertiser's ads) and control (ineligible). **ITT** compares all users in each arm; unbiased, but if only 10% of eligible users are exposed, the effect is diluted 10x and the variance of the difference is unchanged, so the required sample size grows by about $10^2 = 100$x. **PSA** shows control users a charity ad to identify "would-have-been-exposed" control users; but the ad server optimizes the real ad and the PSA differently (different users get them), so exposed groups are not comparable, and the advertiser pays for PSA impressions. **Ghost ads** run the full auction for control users with the advertiser's ad included, record the "ghost" win, then serve the runner-up. Compare treatment-exposed vs control-ghost-exposed: same selection mechanism, no PSA cost. Lift $= \frac{\text{conv}_T - \text{conv}_C}{\text{conv}_C}$ among (ghost-)exposed, with incremental conversions $= \text{conv}_T - \text{conv}_C$ and incremental CPA $= \text{spend}/(\text{conv}_T - \text{conv}_C)$. Requirements: deterministic or replayable auction, ghost prediction logged at the same point in the funnel, and checks that ghost-exposed and exposed groups have matching pre-period behavior.

**Geo experiments:** randomize regions to on/off, compare regional conversions against forecasts from pre-period regression (or time-based regression designs). No user identity needed, robust to privacy changes; but fewer units means low power, spillovers across geos, and seasonality confounds.

Practical numbers: typical lift studies need millions of users and weeks; report confidence intervals and an incremental ROAS comparable to the advertiser's attributed ROAS. The ratio (incremental/attributed) is the most persuasive output.

</details>

**Follow-ups:**

- What if the advertiser's ads also run on other platforms? (Cross-platform contamination; lift measures your platform's marginal effect.)
- How do you make ghost ads work with first-price shading? (Log the would-be bid and win; same pipeline in both arms.)

**Red flags:**

- Using attributed conversions as proof
- Not knowing why PSA is biased

#### Q15.13 — Debugging budget overdelivery
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** Finance flags that small-budget campaigns (daily budget under 50 units) overspend their daily budget by 15-30% on average, while large campaigns are within 1%. The platform refunds the overage, so it is losing money. Your pacing controller is the standard throttle-plus-bid-multiplier design. Walk me through the diagnosis and the fix.

**Listen for:**

- Spend feedback latency relative to budget size is the first suspect
- Granularity: a single expensive click or conversion-billed event can exceed remaining budget
- Distributed serving: many ad servers each allow delivery before the global counter updates
- Fixes: reserve-based admission, probabilistic throttling near the cap, local token budgets, predicted in-flight spend

<details markdown="1">
<summary>Model answer</summary>

The size dependence is the clue. Overspend that scales inversely with budget points to a fixed absolute overshoot, which is a latency or granularity effect, not a model error.

**Hypotheses, ordered by prior.**

1. **Feedback delay.** Spend is aggregated from billing events through a stream pipeline with, say, 30-90 seconds of lag. During that window every ad server still sees the campaign as having budget. If a campaign spends at rate $r$ per second and the lag is $L$, the expected overshoot when it hits the cap is about $rL$. For a large campaign that is tiny relative to budget; for a small campaign whose spend is bursty (it wins a cluster of auctions when a matching user cohort is active) it is a large fraction.
2. **In-flight clicks.** Under CPC billing, impressions served before the cap can still be clicked minutes later. The charge arrives after the cap is hit. Expected in-flight spend is $\sum_{\text{recent imps}} \mathrm{pCTR}_i \cdot \mathrm{price}_i$; for conversion billing the tail is hours.
3. **Fan-out across servers.** With $N$ serving replicas each caching the "budget remaining" flag, up to $N$ concurrent auctions can win in the same instant. Small campaigns targeting broad audiences get hit by this burst.
4. **Event granularity.** A single click priced at 3 units is 6% of a 50-unit budget. The last admitted event can overshoot by up to one max-price event.
5. **Timezone and day-boundary bugs** (budget reset in one timezone, spend counted in another) are worth ten seconds of checking, because they produce the same symptom for a subset of campaigns.

**How to confirm.** Plot overshoot in absolute units (not percentage) against budget; a flat line confirms a fixed-latency effect. Join the timestamp of the last served impression to the timestamp at which the counter crossed the cap: the gap is the lag. Split overshoot by billing type: if CPC and CPA overshoot more than CPM, in-flight charges dominate.

**Fixes.**

- **Account for committed spend.** Maintain remaining budget minus predicted in-flight spend: $B_{\text{rem}} - \sum_i \mathrm{pCTR}_i \cdot p_i$ over impressions not yet resolved. Stop admission when this hits zero.
- **Soft landing.** As remaining budget falls below some multiple of the per-minute spend rate, ramp the throttle probability up smoothly, so delivery decelerates rather than hitting a wall.
- **Local token buckets.** Allocate each serving shard a small slice of the remaining budget, refreshed centrally. A shard cannot spend beyond its slice without fetching more, bounding the fan-out overshoot to the slice size.
- **Admission by max price.** Do not admit a request whose worst-case charge exceeds the remaining committed-adjusted budget.
- **Accept a policy tolerance.** Many platforms contractually allow a small overspend on a day, balanced over a billing period; make the engineering target consistent with the contract.

The trade-off is underdelivery: aggressive safety margins leave budget unspent, which advertisers also dislike. Measure both overspend and underdelivery as a pair.

</details>

**Follow-ups:**

- Why does a PID-style bid multiplier not fix this? (It acts on the spend rate over the day, not on the last-minute discontinuity; it also sees the same delayed signal.)
- How do you set the token slice size? (Trade overshoot bound against coordination traffic; scale with the campaign's spend rate.)

**Red flags:**

- Blames the pCTR model first
- Proposes "just make the pipeline faster" without bounding the in-flight charges
- Ignores underdelivery as the cost of the fix

#### Q15.14 — Auction replay to evaluate a reserve change
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** You have logs of single-slot second-price auctions: for each auction, all eligible bids as eCPMs. Write a function that replays the logs under a new reserve price and reports revenue and fill rate. Then tell me what the replay cannot tell you.

**Listen for:**

- Correct second-price-with-reserve rule: price is the max of the second bid and the reserve, no sale if top bid is below reserve
- Handles zero or one bidder
- Names the limits: bidders and autobidders react, budgets re-equilibrate, logged bids were truncated by upstream filtering
- Suggests a budget-aware simulator or a randomized reserve experiment to validate

<details markdown="1">
<summary>Model answer</summary>

```python
from typing import List, Tuple


def replay_reserve(auctions: List[List[float]], reserve: float) -> Tuple[float, float]:
    """Replay single-slot second-price auctions with a reserve.

    auctions: list of auctions, each a list of eCPM bids (non-negative).
    Returns (total revenue in eCPM units / 1000, fill rate).
    """
    revenue = 0.0
    filled = 0
    for bids in auctions:
        if not bids:
            continue
        top_two = sorted(bids, reverse=True)[:2]
        top = top_two[0]
        if top < reserve:
            continue
        second = top_two[1] if len(top_two) > 1 else 0.0
        price = max(second, reserve)
        revenue += price / 1000.0
        filled += 1
    fill_rate = filled / len(auctions) if auctions else 0.0
    return revenue, fill_rate


if __name__ == "__main__":
    logs = [[5.0, 3.0], [2.0], [4.0, 3.9, 1.0], [], [1.0, 0.5]]
    for r in [0.0, 1.5, 3.5]:
        print(r, replay_reserve(logs, r))
```

Using `heapq.nlargest(2, bids)` makes it linear per auction; worth mentioning for very deep auctions.

**What the replay gets right.** For a fixed set of bids, raising the reserve does two things: it lifts the price in auctions where the reserve falls between the second and top bids (thin auctions, the main source of gain), and it loses auctions where the top bid is below the reserve. The replay measures that trade-off exactly, assuming bids do not change. It is the empirical version of the Myerson argument covered earlier in the chapter.

**What it cannot tell you.**

1. **Bidder response.** Autobidders under budget or CPA targets re-optimize. If a budget-constrained campaign pays more per auction, it wins fewer auctions over the day, and spend shifts elsewhere. Total revenue from capped advertisers is roughly fixed; the replay double counts gains.
2. **Inventory re-allocation.** Unsold impressions do not disappear in a feed; they become organic slots or go to a backfill network. The replay counts them as zero.
3. **Logging truncation.** Logs often contain only bids that survived upstream retrieval and pre-ranking, so low bids are missing; the empirical second-price distribution is biased.
4. **Dynamic incentives.** If reserves are learned from logged bids, advertisers learn to shade; replay assumes truthfulness forever.
5. **Advertiser value.** Higher prices reduce advertiser surplus, which affects retention over months.

**Validation path.** Use replay to pick candidate reserves, then a budget-split or advertiser-randomized experiment (to avoid the marketplace interference discussed in the primer) at two or three reserve levels, measured over at least a full budget cycle.

</details>

**Follow-ups:**

- Extend to per-segment reserves and optimize. (Grid or Myerson-style virtual value estimate per segment; watch overfitting on thin segments.)
- How would you correct for truncated logging? (Log a random sample of full candidate sets; model the bid distribution below the cutoff.)

**Red flags:**

- Charges the reserve when there is a higher second bid, or charges the top bid
- Treats replay revenue as the expected launch impact

### Staff

#### Q15.15 — Marketplace A/B test bias
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Your new pCTR model shows +4% revenue in a 50/50 user-randomized A/B test. After full launch, revenue rises only 0.5%. Explain what happened and redesign the experiment.

**Listen for:**

- Budget cannibalization between arms; shared auctions and competitors
- Direction of bias and why it inflates treatment
- Budget-split design, advertiser-level and cluster designs
- Report advertiser outcomes too

<details markdown="1">
<summary>Model answer</summary>

Advertisers' budgets are shared across arms. If the treatment model allocates more efficiently, budget-constrained advertisers spend more of their daily budget in treatment traffic (they win more there), leaving less in control. Treatment gains revenue partly by **taking it from control**; control looks worse than it would be in a world without treatment. The measured difference is roughly $(\text{true effect}) + (\text{cannibalized spend})$. At 100% rollout, budgets are fixed; total spend for budget-constrained advertisers cannot increase much, so the real gain comes only from unconstrained advertisers and price effects: 0.5%.

Also: pacing controllers react to combined spend, so treatment changes control bids; competitors' bid responses and autobidders adapt over days (a short test misses equilibrium).

Redesign: **budget-split**: split each advertiser's budget (and pacing state) into two independent copies proportional to the arm traffic split; each arm is a separate marketplace with its own budgets, so no cross-arm spend transfer. Cost: halving budgets makes each sub-marketplace smaller (thinner auctions), which changes dynamics slightly; validate with A/A tests on budget-split. Alternatives: advertiser-randomized experiments for bidder-side changes, run long enough for autobidders to converge (1-2 weeks), and switchback designs for supply-wide changes.

Report: revenue, advertiser value (conversions, CPA), user metrics — a model that raises revenue by raising prices while advertiser CPA worsens is not a win.

</details>

**Follow-ups:**

- How would you detect cannibalization in the existing test? (Compare spend share by budget-constrained versus unconstrained advertisers.)
- What does budget-split not fix? (User-side effects like ad load; competitor learning across arms.)

**Red flags:**

- Blaming novelty effects only
- Not separating budget-constrained advertisers

#### Q15.16 — Ad load and organic blending
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Your feed currently shows an ad every 5th slot. Design a dynamic ad allocation policy and the experimentation plan that would convince both the revenue and the user-experience leadership.

**Listen for:**

- Common currency: exchange rate between money and user value
- Ad user-cost modeling; spacing constraints
- Long-term effects (ad blindness, retention); long holdouts
- Equilibrium with advertisers' budgets and auctions

<details markdown="1">
<summary>Model answer</summary>

Formulation: for each position, decide ad or organic to maximize $\sum_{\text{positions}} [\text{revenue} + \gamma\cdot \text{user value}]$ subject to constraints (minimum gap $g$ between ads, maximum ads per session, first-ad position). Ad candidate value: $\mathrm{eCPM} - \gamma\cdot \mathrm{userCost}_{\text{ad}}$ where user cost predicts negative effects (hide, session exit, reduced future sessions); organic value: $\gamma\cdot V_{\text{org}}$ from the organic value model. Insert an ad at position $k$ if its net value exceeds the value of the organic item it displaces (and the shift of subsequent items). Dynamic: users with high ad tolerance and high-value ads see more; users with high churn risk see fewer.

$\gamma$ is the crux: it converts user value to money. Estimate it from long-term experiments: run several ad-load arms (e.g. every 4th, 5th, 7th slot) with long holdouts, measure long-run revenue including learned effects (ad blindness reduces future CTR; reduced sessions reduce future inventory). Hohnhold et al. (2015) is the reference pattern: long-term effects often reverse short-term revenue gains from higher load.

Experiment plan: (1) long-running ad-load holdouts to estimate the user-value curve; (2) dynamic policy vs fixed with budget-split (budgets matter since more inventory lowers prices); (3) report revenue per user over 8+ weeks, sessions, retention, advertiser CPA (more inventory lowers prices, better for advertisers in the short term), and ad CTR trend (blindness).

Narrative for leadership: same or fewer ads on average with better targeting of placement yields equal revenue at lower user cost — present the Pareto frontier, let leadership pick the point.

</details>

**Follow-ups:**

- How do you prevent the dynamic policy from concentrating ads on low-engagement users? (Fairness/experience constraints; per-user caps.)
- What changes when inventory increases and prices fall? (Auction equilibrium; autobidders re-optimize.)

**Red flags:**

- Optimizing short-term revenue per session
- No long-term measurement

#### Q15.17 — Ads retrieval with eligibility and value
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Design the retrieval stage for an ads system with 20M active ads, complex targeting, budgets that exhaust during the day, and a 20 ms budget. Retrieval quality is measured by the eCPM of what reaches the auction.

**Listen for:**

- Boolean targeting index plus embedding retrieval
- Value-aware retrieval: inner product plus log bid, MIPS augmentation
- Real-time eligibility updates for budget, pacing, frequency caps
- Measuring recall against the full auction

<details markdown="1">
<summary>Model answer</summary>

Two complementary paths, merged:

1. **Targeting-first:** a boolean-expression index (ads as DNF/CNF of attribute predicates; request attributes as query) returns all eligible ads for explicit targeting (e.g. geo and age and interest). For broad targeting it returns too many; prune with a lightweight eCPM estimate per ad (bid times a prior CTR by segment).
2. **Embedding retrieval:** two-tower user-ad model trained on clicks/conversions with logQ correction. To retrieve by value rather than relevance: $\log \mathrm{eCPM} \approx \log \mathrm{bid} + \log \mathrm{pCTR}$ where $\log\mathrm{pCTR}\approx u^\top a$; concatenate $\tilde a = [a; \log \mathrm{bid}_a]$, $\tilde u = [u; 1]$, so MIPS on $\tilde u^\top \tilde a$ returns high-value ads. Bid changes need index updates — keep bid as a separate attribute and re-rank a larger ANN candidate set if updates are too frequent.

Eligibility filters applied at retrieval: budget-exhausted, paused, frequency-capped, policy-blocked. Budget state changes minute-to-minute; use a real-time eligibility bitmap pushed to retrieval servers (seconds of staleness) rather than rebuilding indexes. Pacing throttles can be applied here to avoid wasting candidate slots.

Latency: targeting index under 5 ms, ANN under 10 ms with sharding by ad ID, merge and dedupe under 2 ms. Candidate count: around 1-2k into a pre-ranker, a few hundred into the auction.

Measurement: **auction recall** — for a sample of requests, run the full ranker over all eligible ads offline (expensive but feasible on samples) and measure the fraction of the true top-k eCPM captured, plus revenue loss from retrieval misses. Check advertiser-side coverage: small advertisers must not be systematically excluded by embedding retrieval (fairness and trust).

</details>

**Follow-ups:**

- How do you handle a new ad with no embedding history? (Content-based tower from creative and landing page; exploration.)
- How do you ensure retrieval respects advertiser exclusions (brand safety)? (Hard filters post-ANN with over-fetch.)

**Red flags:**

- Retrieval by relevance only, ignoring bid
- Rebuilding the index for every budget change

#### Q15.18 — Calibration incident post-mortem
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Monday morning: revenue is up 6% overnight, and by noon finance flags that several large advertisers' CPCs dropped 15% while their click volumes rose 25%. A pCTR model was pushed Sunday. Walk me through triage, root cause hypotheses, and what controls should have prevented it.

**Listen for:**

- Recognize over-prediction pattern (more wins, lower per-click price)
- Immediate mitigation: rollback; quantify impact; make-goods
- Hypotheses: feature skew, missing calibration layer, label change, segment-specific bias
- Preventive gates: per-segment calibration checks, canary with money metrics

<details markdown="1">
<summary>Model answer</summary>

The pattern fits over-prediction for those advertisers: inflated pCTR raises their eCPM (more wins, more clicks) and lowers per-click price ($p_1 = \mathrm{eCPM}_2/\widehat{\mathrm{ctr}}_1$). Revenue may rise short term (more volume for high bidders, more clicks overall) but competitors are displaced, realized CTR is below predicted, and advertisers' conversion rates per click will drop.

Triage: (1) roll back immediately — calibration incidents compound as autobidders adapt; (2) compute predicted vs realized CTR by advertiser, placement, device since the push; (3) quantify misallocation and overcharge/undercharge for finance and sales; decide make-goods.

Root cause candidates: a feature with training-serving skew affecting a segment (e.g. a new feature present in training logs but defaulted at serving for a platform); the calibration layer not retrained with the new model (calibrators are model-specific); a label definition change (e.g. counting invalid clicks before IVT filtering); a data pipeline that dropped negatives for some segment (downsampling not corrected: if negatives are sampled at rate $w$, correct with $p = \frac{p'}{p' + (1-p')/w}$); a new advertiser-ID embedding overfitting.

Controls: launch gates on per-segment calibration (predicted/observed ratio within ±5% for top advertisers and all major placements on replay and canary); canary at 1% with **money metrics** (CPC, win rate shifts by advertiser) not just log loss; automatic post-deployment calibration monitors with alerting on drift; calibrators versioned with models; and a rule that money-moving model pushes do not happen on weekends without on-call coverage.

</details>

**Follow-ups:**

- Why might log loss on the eval set have improved anyway? (Segment issue diluted globally; offline eval lacked serving skew.)
- How do you decide make-goods? (Counterfactual re-run of auctions with corrected predictions.)

**Red flags:**

- Celebrating the revenue lift
- Not connecting CPC drop to over-prediction mechanics

#### Q15.19 — Generative creatives at scale
`Level: Staff` · `Type: Design` · `Time: ~18 min`

**Ask:** Leadership wants every advertiser to get automatically generated ad variants: rewritten headlines, background-swapped product images, resized formats, produced by LLMs and diffusion models. You own the system that decides which variants exist, which get served, and how we know it worked. Design it.

**Listen for:**

- Pipeline separation: generate offline or near-line, gate on policy and brand safety, serve through the normal auction with a creative-selection layer
- Exploration: many variants with no history; bandits or a creative-aware CTR model with priors from content features
- Measurement: advertiser-level incrementality, not variant-level CTR; guard against clickbait
- Advertiser control and liability: opt-in or opt-out, review, claims accuracy
- Cost: generation and moderation compute, cache and dedupe

<details markdown="1">
<summary>Model answer</summary>

**Shape of the system.**

```mermaid
flowchart LR
  A[Advertiser assets and landing page] --> B[Variant generator LLM and diffusion]
  B --> C[Policy and claims checks]
  C --> D[Variant store with embeddings]
  D --> E[Creative selection in auction]
  E --> F[Serving and logging]
  F --> G[Feedback to selection and generator]
```

1. **Generation, offline.** Generate a bounded set per ad (say 5-20 variants) when the advertiser uploads, conditioned on landing-page content, brand guidelines and the placement's format constraints. Online generation per impression is unnecessary and unaffordable; personalization comes from selection, not per-user generation.
2. **Gating.** Every variant passes the same ad-policy classifiers as human creatives, plus checks specific to generation: claims grounding (does the text assert prices, discounts, health claims not present on the landing page?), trademark and likeness checks on images, and text-in-image OCR. Hallucinated claims are the biggest liability: the platform authored them. Low-confidence variants go to advertiser review rather than straight to serving.
3. **Selection.** The ranking model must score creatives, not only ads. Use content embeddings of the variant (text and image encoders) as features so a new variant inherits a prior from similar creatives. On top, a contextual bandit (Thompson sampling over variants within an ad, conditioned on context) allocates exploration. The auction still ranks ads by eCPM; the selected variant's pCTR feeds that eCPM, which means the exploration bonus must not leak into pricing. Price on the calibrated mean, explore in selection.
4. **Objective.** Optimize for the advertiser's objective (conversions, value), not CTR. Generated text optimized on CTR drifts towards clickbait, which lowers conversion rate and erodes landing-page trust. Add a conversion-weighted reward and a negative-feedback penalty (hides, reports).

**Measurement.** Variant-level CTR comparisons are confounded by selection. The question that matters is whether enabling generation increases advertiser outcomes at the same spend. Randomize at the advertiser or campaign level: treatment campaigns get generated variants, control does not; compare conversions per unit spend and advertiser retention. Watch the marketplace effect: if treatment advertisers win more auctions, control advertisers lose some, inflating the measured gain. Budget-split designs help.

**Cost envelope.** Suppose 10M active ads, 10 variants each, refreshed monthly: 100M generations a month. At a few cents of compute per image generation, that is a material but bounded line item; dedupe identical assets across campaigns, cache by asset hash, and skip generation for ads with low spend.

**Advertiser trust.** Provide opt-out, preview and per-variant reporting. Large brands will demand approval; small advertisers want it automatic. Make the default differ by segment.

</details>

**Follow-ups:**

- A generated variant states "50% off" that was never on the site, and the advertiser complains. What is the systemic fix? (Grounding checks against extracted landing-page facts; hard constraint on numeric claims.)
- How do you prevent the generator from converging to near-identical variants? (Diversity constraint in generation, dedupe by embedding distance.)

**Red flags:**

- Ranks variants by raw CTR
- No policy gate distinct from human-created ads
- Measures success by variant CTR uplift alone

#### Q15.20 — Revenue up, advertiser ROAS down
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A new pCVR model launched after a two-week A/B test showing +2.5% platform revenue and neutral user metrics. Six weeks later, sales escalates: several large retail advertisers report their measured return on ad spend fell about 10%, and some are cutting budgets. Your dashboards still show revenue up. What happened, and what do you change in the launch process?

**Listen for:**

- Platform revenue and advertiser value are different objectives; short tests measure the first
- Candidates: miscalibration upward on certain segments, shift towards conversions that would have happened anyway (low incrementality), price increases from sharper competition
- Advertiser-side metrics: realized CPA versus target, conversion value per spend, by segment
- Launch criteria including advertiser-side guardrails and a long-term holdout

<details markdown="1">
<summary>Model answer</summary>

**Frame first.** Revenue is $\sum \text{price}$; advertiser ROAS is $\text{conversion value} / \text{spend}$. A model can increase the former while decreasing the latter, and a two-week test with fixed budgets hides it because advertisers have not yet reacted.

**Likely mechanisms.**

1. **Upward miscalibration on a segment.** If the new model over-predicts pCVR for retail or for a placement, autobidders bid higher ($b \propto \mathrm{pCVR} \times \text{target}$), prices rise, spend rises, but conversions do not. Realized CPA exceeds target, which is exactly the complaint. Check: predicted versus realized conversions per advertiser vertical and placement, using the delay-corrected realized count.
2. **Selection on non-incremental conversions.** The model got better at finding users who were going to buy anyway (retargeting heavy users, branded-intent users). Attributed conversions look fine on the platform's attribution, but the advertiser's own measurement (geo tests, MMM, holdouts) sees lower incremental return. This is the classic attribution-versus-incrementality gap.
3. **Price inflation from sharper competition.** Better discrimination raises the second-highest eCPM in valuable auctions; advertisers pay more per conversion even if allocation improved. That is a legitimate transfer of surplus to the platform but advertisers experience it as ROAS loss.
4. **Measurement mismatch.** Advertisers' ROAS uses their own attribution window or a different conversion source; a model change shifted conversions outside their window (for example, more view-through conversions). Check by recomputing ROAS under the advertiser's definition.

**Diagnostic plan.** Compare treatment and control on advertiser-side metrics from the original experiment if logs exist: realized CPA over target, conversion value per spend, per vertical. Re-run a holdout for affected advertisers. Separate the price effect (cost per auction won) from the allocation effect (conversions per impression won).

**Fixes.**

- If miscalibration: segment-level recalibration and a launch gate on per-vertical calibration error.
- If incrementality: add lift-based labels or debias towards incremental conversions (uplift-aware training using lift-study data), and offer advertisers incrementality reporting.
- If price transfer: this is a policy decision. Some platforms deliberately cap how much model-driven price increases can raise effective CPA, because advertiser retention is worth more than short-term take rate.

**Process change.** Launch scorecards must include advertiser-value metrics: target attainment rate (share of campaigns within tolerance of their CPA or ROAS goal), surplus estimates, and a long-term holdout (a small percentage of traffic or advertisers kept on the old model for months) to catch budget reallocation. The test should run long enough for autobidders and advertisers to adjust, and analysis should be by advertiser segment, not only in aggregate.

</details>

**Follow-ups:**

- How do you estimate advertiser surplus when you do not know their values? (Use stated targets as value proxies under autobidding.)
- Who should own the advertiser-value guardrail organizationally? (Shared between ads quality and the advertiser-facing product org, with veto rights.)

**Red flags:**

- "Revenue is up, so the advertisers are wrong"
- No distinction between attributed and incremental conversions
- Only proposes recalibration without checking price effects

### Principal

#### Q15.21 — Changing the auction format
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Leadership proposes moving your search ads auction from GSP to first price, citing transparency and industry trends. You own the recommendation. How do you analyze it and what would you recommend?

**Listen for:**

- Revenue equivalence intuition and its failure modes (asymmetry, budgets, learning)
- Dependence on autobidding: most bids are machine-set, so the auction plus bidder is the product
- Transition risk: bidder learning, revenue dip, advertiser trust
- Simulation and staged rollout plan

<details markdown="1">
<summary>Model answer</summary>

Theory: revenue equivalence says that under symmetric, independent, risk-neutral bidders, standard auctions yield equal expected revenue in equilibrium. In reality bidders are asymmetric, budget-constrained, and learning; revenue can go either way. What matters operationally is that **most bids are set by the platform's own autobidder**. Under GSP, the autobidder computes $v/\lambda$ and the auction sets prices; under first price, the autobidder must shade. So "first price plus platform shading" is roughly equivalent to "second-price-like" for autobidded traffic, and differences arise for manual bidders and third-party bidding tools.

Pros: transparency (price equals bid), simpler auditing, alignment with display exchanges, robustness to multi-layer intermediaries, and simpler reasoning with uniform bidding under autobidding (recent theory studies price of anarchy of autobidding in various formats). Cons: manual bidders who do not shade overpay (short-term revenue up, long-term trust down) or shade badly; third-party tools must rebuild; transition dynamics cause revenue volatility; reserve prices need re-learning.

Analysis plan: (1) counterfactual simulation on logged auctions with bidder response models (autobidders re-optimize; manual bidders modeled as partially shading); (2) estimate revenue, advertiser surplus, and welfare under each; (3) advertiser-randomized or budget-split experiments with long durations; (4) communication plan with sales; shading tool offered to all advertisers at launch.

Recommendation shape: if more than ~80-90% of spend is autobidded and the main driver is transparency, the change is low-risk technically but high-risk communicationally; do it only with a shading product and a long, staged rollout. If the motivation is revenue, push back: format changes rarely raise long-run revenue and they burn advertiser trust.

</details>

**Follow-ups:**

- How would you detect harm to small manual advertisers? (Surplus per advertiser segment; churn.)
- What happens to reserve prices? (Need re-estimation; floors bind differently.)

**Red flags:**

- Treating the decision as purely theoretical
- Ignoring the autobidder's role

#### Q15.22 — A multi-year strategy for signal loss
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Over the next three years, expect continued erosion of cross-site and cross-app identifiers and more regulation. As the principal for ads ML, what is your strategy for targeting, conversion modeling, and measurement?

**Listen for:**

- Portfolio: first-party data, contextual and on-device models, aggregate learning, modeled conversions
- Measurement: incrementality and MMM as first-class products
- Privacy-enhancing tech: aggregation, differential privacy, clean rooms
- Org: legal/policy partnership, advertiser trust, investment sequencing

<details markdown="1">
<summary>Model answer</summary>

Premise: user-level, cross-context labels and features will keep shrinking; design every system to work on aggregate, delayed, noisy signals and first-party context.

Targeting: shift weight to **contextual** (content, query, page semantics via LLM embeddings), **first-party on-platform behavior** (what users do on your surfaces), and **on-device personalization** where models run locally and only aggregates leave the device. Invest in content understanding as a core capability.

Conversion modeling: (1) server-side conversion APIs with consented first-party identifiers from advertisers; (2) learning from aggregate labels (label proportions, calibrated to aggregate reports), robust to differential privacy noise; (3) modeled conversions with transparent methodology; (4) transfer learning across surfaces where consent exists.

Measurement: make incrementality the currency. Productize conversion lift (ghost-ad-based where possible) and geo experiments; build a media-mix model offering calibrated by lift experiments; publish methodology. This both survives privacy changes and differentiates on trust.

Infrastructure: privacy-enhancing technologies (aggregation services, clean rooms for advertiser data joins with query restrictions, DP budgets per advertiser), data minimization by design, retention limits.

Sequencing: year 1 — aggregate-label training and calibration, server-side APIs, lift products; year 2 — contextual and on-device models, MMM; year 3 — reduce reliance on any remaining identifiers to near zero. Org: a standing privacy engineering team embedded with ads ML, legal review in design, and an advertiser council for measurement changes.

Kill criteria and bets: on-device training is a research bet — evaluate by whether it closes a meaningful fraction of the conversion-model gap; if not, keep it narrow.

</details>

**Follow-ups:**

- How do you avoid modeled conversions being seen as self-grading? (Third-party verification, lift-calibrated models, published validation.)
- What do you stop doing? (User-level cross-context joins; fragile fingerprint-like signals.)

**Red flags:**

- Plans to work around platform policies
- Measurement left as attribution-only

#### Q15.23 — Invalid traffic and advertiser trust
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** A major advertiser's third-party verifier claims 12% of their clicks on your network are invalid; your systems flag 3%. The advertiser threatens to leave, and sales wants you to "fix the numbers". How do you handle this, technically and organizationally?

**Listen for:**

- Reconcile definitions and methodology before arguing
- Independent IVT detection organization and auditing
- Technical: supply-path analysis, graph and timing anomalies, refunds
- Incentive conflicts; never adjusting numbers for commercial reasons

<details markdown="1">
<summary>Model answer</summary>

First, reconcile: verifiers and platforms differ in definitions (general vs sophisticated IVT, accidental clicks, quick-back clicks, data-center traffic), measurement points (click vs landing), and coverage (some verifiers flag traffic they cannot observe as suspicious). Get the click-level list, join on click IDs, and classify disagreements: definitional, coverage, or genuine detection gaps.

Technical investigation of genuine gaps: break down by supply source (a few publishers or apps often account for most invalid traffic), look at timing distributions (click injection shows clicks moments before install), device and IP clustering, graph analysis of coordinated accounts, conversion-rate anomalies (clicks that never convert at any advertiser). Update detection models; refund invalid clicks retroactively; cut off bad supply.

Organizational: IVT detection must be **independent** of revenue teams, with its own leadership and metrics (precision measured by manual audits; recall estimated through honeypots and red-team traffic). Accreditation by industry bodies gives external credibility. Response to sales: we never change numbers for commercial reasons; we change them when methodology finds real invalid traffic, and then we refund everyone affected, not just the loud advertiser. That consistency is the product.

Strategic: invest in supply-chain transparency (authorized-seller standards), pre-bid filtering, and transparency reporting so advertisers can audit. Track trust metrics: refund rates, verifier discrepancy over time, advertiser churn attributed to quality.

</details>

**Follow-ups:**

- How do you estimate recall of IVT detection when you cannot see what you miss? (Honeypot inventory, injected synthetic bot traffic, cross-verifier agreement.)
- Should refunds be automatic? (Yes for confirmed IVT, with transparent reporting.)

**Red flags:**

- Adjusting numbers for one advertiser
- Dismissing the verifier without data

#### Q15.24 — Monetizing generative answers
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your search product is shifting traffic from ten blue links to LLM-generated answers. Ads revenue on answer pages is a fraction of classic results pages, and the CFO asks for a plan. Lay out the mechanism options, the measurement and trust constraints, and the multi-year bet you would make.

**Listen for:**

- Why classic position auctions do not transfer: no ordered slots, attention concentrated, fewer clicks
- Mechanism options: adjacent ad units, sponsored citations or product cards, ads inside the generated text, conversational follow-up placements
- Separation of organic answer and paid content as a hard trust constraint; disclosure and regulation
- New value signals: answer-level conversion, assisted conversions, lower CTR but higher intent
- Staged plan with reversible experiments and explicit user-trust guardrails

<details markdown="1">
<summary>Model answer</summary>

**What breaks.** Classic search ads sell ordered slots with position-dependent click-through. An answer page has one dominant region; users click less because the answer satisfies them. Fewer clicks per query lowers CPC revenue even if intent is unchanged. Meanwhile the answer is a strong recommendation, so any paid influence on its content is a trust and regulatory hazard.

**Mechanism options, from safest to riskiest.**

1. **Adjacent units.** Ads beside or below the answer, auctioned as before, with relevance conditioned on the answer content rather than only the query. Low risk, modest revenue; works today.
2. **Sponsored product or source cards.** When the answer recommends a category (running shoes for flat feet), clearly labelled sponsored cards appear alongside organic citations. Allocation by an auction with a relevance floor against the answer. Revenue closer to shopping ads.
3. **Conversational follow-ups.** Sponsored suggested next questions or actions ("Compare prices at..."), auctioned per turn. Natural in multi-turn sessions; needs per-session frequency caps.
4. **Ads woven into generated text.** Research exists on auctions over LLM outputs (for example token-level or summary-level mechanisms that aggregate advertiser preferences), but these blur the organic-paid boundary. I would not ship this in a general answer product; the trust and disclosure cost exceeds the revenue.

**Hard constraints.** (a) The organic answer is generated without access to bids; enforce architecturally, not by policy: the generation service cannot read the ads index. (b) Every paid element is labelled and separable. (c) Regulatory exposure: consumer-protection rules on disclosure, and in some jurisdictions platform self-preferencing rules. (d) Publisher ecosystem: answers that consume publisher content without sending traffic undermine supply; a revenue-share or traffic commitment may be part of the strategy.

**Measurement.** CTR is the wrong currency. Advertisers care about conversions; answer-adjacent ads may have lower CTR but higher conversion rate because the user is further along. Invest in conversion-based bidding for these surfaces, incrementality studies proving value, and a new pricing unit (oCPM or per-engaged-view) so advertisers are not paying for clicks that no longer happen. Internally, track revenue per query with a long-term user-trust holdout: a slice of users never sees new ad formats, to measure engagement and query volume over quarters.

**The multi-year bet.**

- Year 1: adjacent units and sponsored cards; build answer-conditioned ad relevance models and conversion bidding for the surface; set up trust holdouts.
- Year 2: agentic and transactional flows (book, buy, compare) where the platform can take a transaction fee or lead fee; this aligns revenue with completing user tasks rather than diverting attention.
- Year 3: a performance-based marketplace for actions taken by agents on behalf of users, with explicit rules on how agents choose merchants.

Revenue per query will probably fall before it recovers; the CFO needs that curve presented honestly with leading indicators (query growth, conversion per query) that justify it.

</details>

**Follow-ups:**

- How would you price a sponsored citation when there is no position? (Relevance-gated auction with a single winner per answer, priced by second-price on eCPM with a quality floor.)
- What happens to the CPC business if competitors give ad-free answers? (Pressure to keep load low; differentiate on answer quality and commerce integration.)

**Red flags:**

- Proposes inserting paid content into the answer text without separation
- Measures success by CTR on answer pages
- No consideration of publishers or regulation

#### Q15.25 — Running the auction and the bidders
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** On your platform, over 80% of spend now flows through your own autobidders, which bid on behalf of advertisers in auctions that you also design and price. An advertiser coalition and a regulator ask how you prevent conflicts of interest. As the senior technical leader, what is your position, what technical and governance commitments do you make, and what do you refuse?

**Listen for:**

- Names the conflict precisely: the platform controls valuation inputs, bid strategy, reserve prices and the auction rules simultaneously
- Distinguishes legitimate optimization from extraction (for example, inflating bids to approach budgets or targets)
- Technical commitments: bidder objective defined in advertiser terms, auditability, separation of reserve-setting from bidder logs, consistent pricing rules
- Recognizes that with autobidding, revenue maximization and advertiser value-max interact via the constraints, not via truthful bids
- Governance: published guarantees, independent audits, internal firewalls; refuses demands that would weaken fraud or privacy protection

<details markdown="1">
<summary>Model answer</summary>

**The conflict, stated precisely.** With autobidding, the advertiser specifies a budget and a target (CPA or ROAS). The platform supplies the conversion predictions, computes the bid, sets reserves and runs the auction. Every knob that sets price is controlled by the seller. The advertiser's only protections are the constraints: if the autobidder spends the budget and meets the target on the platform's own measurement, the advertiser has formally got what they asked for, even if their surplus was fully extracted. Recent mechanism-design work on autobidding (value-maximizing bidders under return-on-spend constraints) shows that the platform can push prices up to the constraint boundary, and that classical truthful-auction intuitions do not protect advertisers in this regime.

**My position.** Long-run revenue depends on advertisers believing that the bidder is their agent. A platform that extracts all surplus loses budgets to competitors and invites regulation. So the commitments are both ethical and commercial.

**Technical commitments.**

1. **Objective transparency.** The autobidder's objective is defined in advertiser terms: maximize conversions or value subject to budget and target. Publish it. No hidden term for platform revenue in the bidder's objective.
2. **Firewall between bidder and pricing.** Reserve prices and auction parameters are not set using individual bidders' private targets, and the bidder does not get privileged information about other advertisers' bids. Enforce with separate services, access controls, and logged data lineage that auditors can inspect.
3. **Calibration guarantees.** Since predicted conversions drive bids, commit to calibration targets per segment and to make-goods when systematic over-prediction is found. Report predicted versus realized conversions to advertisers.
4. **Consistent rules.** Same auction rules for platform-bid and self-bid advertisers; no preferential treatment of autobidder traffic in tie-breaks or reserves.
5. **Auditability.** Log enough (bids, prices, reserves, model versions) for an independent auditor to replay auctions and verify the rules, with privacy-preserving access.
6. **Advertiser controls.** Bid caps, target floors, the option to supply their own conversion values, and spend reports at a granularity that allows them to verify incrementality.

**What I refuse.** Releasing raw auction logs or other advertisers' bids (privacy and competition harm), disclosing fraud-detection features (adversaries would game them), or committing to fixed take rates that prevent auction improvements. I offer audited guarantees instead of raw data.

**Organization.** A separate team owns the bidder with an advertiser-value charter and metrics (target attainment, surplus estimates), distinct from the team owning auction revenue; conflicts escalate to a review forum with documented decisions. An internal ethics and policy review signs off on auction changes that move more than a threshold of revenue. Expect this to be slower; that is the point.

</details>

**Follow-ups:**

- Is a first-price auction more or less exposed to this conflict than second price, under autobidding? (Format matters less than who controls bids; with autobidders both can reach similar outcomes.)
- How would you quantify surplus extraction internally? (Compare realized CPA to target across campaigns; persistent bunching at the target boundary signals extraction.)

**Red flags:**

- "Advertisers chose their targets, so there is no conflict"
- Offers to publish raw auction data as a trust measure
- No organizational separation, only technical promises

## Case study / design exercise

**Prompt.** Design the conversion-optimized ads system for an e-commerce marketplace's in-app feed and search results. Advertisers are sellers on the marketplace; they set either a daily budget with "maximize conversions" or a target ROAS. The marketplace observes purchases first-party (no external attribution needed for on-platform sales), but 30% of advertisers also want to drive off-platform app installs, which are measured through OS-level privacy-preserving postbacks.

**Constraints and numbers.**

- 50M DAU, 400k active advertisers, 30M promoted listings.
- Feed and search requests: 200k QPS peak; ads latency budget 40 ms within a 120 ms page budget.
- Average pCTR 1.5%, pCVR after click 3%, conversion delay median 2 hours, 90th percentile 3 days.
- Current ad load: fixed 1 in 6 slots in feed, top 2 and every 8th in search.

**Expected phases (30-45 min).**

1. Objectives: platform revenue, advertiser ROI, buyer experience, organic seller fairness (5 min).
2. Retrieval with eligibility and value (5 min).
3. Prediction: pCTR, pCVR with delayed feedback, calibration by segment (8 min).
4. Auction and autobidding: format, reserve, budget and ROAS bidding via duals, pacing (10 min).
5. Blending with organic results and ad load (5 min).
6. Measurement: budget-split experiments, incrementality for sellers, privacy for off-platform (7 min).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Auction and bidding | Second-price-like auction with eCPM; derives bid $v/\lambda$ | Derives tROAS bid with both duals; explains interaction with marketplace organic economics |
| Prediction | pCTR and pCVR with ESMM-style training and calibration | Delayed-feedback model, per-segment calibration gates, aggregate-label training for off-platform |
| Blending | Common-currency allocation with constraints | Estimates exchange rate via long-term experiments; considers organic sellers crowded out |
| Measurement | Budget-split A/B | Seller-level incrementality product, cannibalization of organic sales measured |
| Risk | Calibration monitoring, pacing failure modes | Marketplace health: sellers paying for sales they would have had organically; trust strategy |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Objectives.** A marketplace ad is special: the buyer might have bought the same item organically. The platform's long-term interest is incremental value to sellers, not attributed sales. Objective: maximize revenue $+$ $\gamma_b$ buyer value, subject to advertiser ROI constraints met on average and organic-seller fairness guardrails.

**Retrieval.** Query/user-to-listing two-tower over promoted listings (reuse organic retrieval embeddings), augmented with $\log\mathrm{bid}$ for value-aware MIPS; eligibility bitmap for budget and pacing state updated every few seconds; category and policy filters. About 1k candidates.

**Prediction.** Shared-bottom multi-task model with pCTR and post-click pCVR trained over the entire impression space (ESMM-style, see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)) to avoid sample selection bias. Delayed feedback: train with a delay model or importance-weighted relabeling; recent data is the most valuable and the most incomplete. Calibration layer per advertiser size bucket, category, and placement; launch gate at ±5% predicted/observed. For off-platform installs: train on aggregate postback counts as campaign-level constraints.

**Auction.** Rank by $\mathrm{eCPM} - \gamma\cdot\mathrm{userCost}$; second-price-like pricing for simplicity with platform autobidding. Max-conversions with budget: $b = \mathrm{pCVR}_{\text{imp}}\cdot\bar v/\lambda$ (conversion value or unit). tROAS target $R$: maximize value $\sum x_i w_i$ subject to $\sum x_i c_i \le \frac{1}{R}\sum x_i w_i$ and budget; bid $w_i\frac{1+\mu/R}{\lambda+\mu}$. Pacing: PID on $\log$ multipliers along a traffic forecast; CPA/ROAS controllers use delay-corrected conversions with slower gains. Reserves per category from bid landscapes, conservative.

**Blending.** Dynamic allocation with exchange rate $\gamma$ from ad-load experiments; spacing constraints; top-of-search slots only when ad relevance exceeds organic relevance threshold (protect search quality).

**Measurement.** Budget-split A/B for model and auction changes; seller incrementality via ghost-ad style holdouts at listing level (incremental sales versus attributed); organic cannibalization metric (fraction of ad-attributed sales that would have occurred organically). Report seller ROAS incrementally to keep trust.

**Risks.** Sellers paying for organic sales (long-term churn), ads degrading search relevance, pacing herd effects on sales events (holiday traffic spikes need forecast-aware pacing), calibration drift during promotions.

</details>

## Rapid-fire round

1. eCPM for a CPC ad?
2. Which auction is dominant-strategy truthful: GSP, VCG, first price?
3. Virtual value for uniform [0,1]?
4. Optimal reserve for exponential values with rate $\theta$?
5. Optimal bid under a budget in a second-price auction?
6. Why is the tCPA-optimal bid above $T\cdot$pCVR?
7. Throttling versus bid modification: which matches the LP solution?
8. Optimal first-price bid against uniform $G$ on [0,1]?
9. Main bias of user-randomized ads A/B tests?
10. Why is PSA control biased?
11. What does ghost ads log in control?
12. Why control $\log\lambda$ rather than $\lambda$?
13. Over-predicted pCTR for the winner does what to per-click price?
14. Correct a probability from a model trained with negatives downsampled at rate $w$?
15. Two causes of conversion label loss after privacy changes?

<details markdown="1">
<summary>Answers</summary>

1. $1000 \times \mathrm{bid} \times \mathrm{pCTR}$.
2. VCG (and single-item second price). GSP and first price are not.
3. $\phi(v) = 2v - 1$.
4. $r = 1/\theta$, since $\phi(v) = v - 1/\theta$.
5. $b = v/\lambda^*$, value scaled by the inverse budget dual.
6. The constraint is an average; cheap wins subsidize expensive ones, and second price charges less than the bid.
7. Bid modification (value-threshold on $v/c$); throttling drops opportunities uniformly.
8. $b = v/2$.
9. Budget cannibalization between arms sharing advertiser budgets and auctions.
10. The ad server delivers the PSA to different users than the real ad, so exposed groups differ.
11. Where the advertiser's ad would have won and been shown, while serving the runner-up.
12. Keeps the multiplier positive and makes updates proportional (multiplicative).
13. Lowers it by the over-prediction factor, reducing revenue and misallocating.
14. $p = \frac{p'}{p' + (1-p')/w}$.
15. Loss of user-level identifiers (opt-in requirements) and aggregated, delayed, noisy reporting with thresholds.

</details>

## Preparation notes for candidates

- **Do the math by hand.** Second-price truthfulness, a three-bidder GSP/VCG example, Myerson reserve for uniform values, the budget dual, the tCPA bid, first-price shading. Each should take minutes.
- **Always ask "who pays for this error?"** Every modeling mistake in ads moves money between platform, advertisers, and users. Interviewers reward candidates who trace that flow.
- **Learn the marketplace experiment pitfalls.** Budget cannibalization is the single most common Staff-level ads question that senior candidates miss.
- **Know the privacy landscape at the pattern level** (aggregate, delayed, noisy, consented) rather than memorizing API names that change.
- **Build a toy simulator:** a few hundred bidders with budgets and values, a second-price auction, and a pacing controller. Watch oscillations appear when controllers share auctions; then switch to first price and implement shading.
- **Traps:** treating calibration as cosmetic, assuming user-randomized A/B tests are unbiased, and equating attribution with incrementality.

## Further reading

- Vickrey, 1961, *Counterspeculation, Auctions, and Competitive Sealed Tenders* — second-price auctions.
- Myerson, 1981, *Optimal Auction Design* — virtual values and optimal reserves.
- Edelman, Ostrovsky, Schwarz, 2007, *Internet Advertising and the Generalized Second-Price Auction* — GSP equilibria and VCG comparison.
- Varian, 2007, *Position Auctions* — symmetric Nash equilibria of position auctions.
- Krishna, *Auction Theory* (book) — rigorous reference for equilibrium bidding and revenue equivalence.
- Aggarwal, Badanidiyuru, Mehta, 2019, *Autobidding with Constraints* — optimal uniform bidding under budget and CPA constraints.
- Balseiro and Gur, 2019, *Learning in Repeated Auctions with Budgets: Regret Minimization and Equilibrium* — online dual pacing.
- McMahan et al., 2013, *Ad Click Prediction: a View from the Trenches* — production CTR modeling and calibration.
- He et al., 2014, *Practical Lessons from Predicting Clicks on Ads at Facebook* — calibration, negative downsampling correction.
- Chapelle, 2014, *Modeling Delayed Feedback in Display Advertising* — delayed conversions.
- Hohnhold, O'Brien, Tang, 2015, *Focusing on the Long-term: It's Good for Users and Business* — long-term ad load effects.
- Johnson, Lewis, Nubbemeyer, 2017, *Ghost Ads: Improving the Economics of Measuring Online Ad Effectiveness* — lift measurement.
- Vaver and Koehler, 2011, *Measuring Ad Effectiveness Using Geo Experiments* — geo designs.
- Liu et al., 2021, *Trustworthy Online Marketplace Experimentation with Budget-split Design* — marketplace A/B tests.

[Contents](../README.md) | [Previous: Recommender systems](./14_recommender_systems_end_to_end.md) | [Next: Search query understanding](./16_search_query_understanding_and_relevance.md)
