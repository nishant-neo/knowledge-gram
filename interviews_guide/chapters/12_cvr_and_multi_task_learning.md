---
title: "12 - CVR and Multi-Task Learning"
tags: [interviews, cvr, conversion, multi-task-learning, delayed-feedback, ads, recommendation, ltv, uplift]
---

# 12. CVR and multi-task learning

[Contents](../README.md) | [Previous: CTR prediction](./11_ctr_prediction.md) | [Next: User modeling and embeddings](./13_user_modeling_and_embeddings.md)

> *Every label you train on was filtered by a decision someone made earlier; the model learns that decision unless you teach it otherwise.*

## Why this matters at Staff and Principal level

Clicks are cheap, plentiful and immediate. Conversions are what advertisers pay for and what product teams are judged on, and they are rare, delayed, observed only after an earlier funnel step, defined by an attribution policy someone in another org wrote, and increasingly reported through privacy-preserving channels that aggregate and delay them. A conversion model sits on top of all of that. Getting it wrong does not just lose NE: it misprices every impression in an optimised-bidding auction and it directly moves advertiser spend.

Multi-task learning is the companion skill. Real ranking systems predict a dozen outcomes (click, like, share, comment, hide, watch time, purchase, subscription, return visit) and combine them into one score. How you share representations between tasks, how you weight their losses, and how you fuse their predictions into a value function determine the product's behaviour more than any single head's architecture. That fusion is a product decision dressed as maths, and Staff-plus engineers are expected to own it.

Senior candidates know ESMM and MMoE as diagrams. Staff candidates can derive why ESMM's product structure addresses sample selection bias and where it does not, can write the likelihood for delayed feedback, and can debug a seesaw between tasks. Principal candidates can design the value model governance for an org, reason about which conversion signal to trust when the platform loses deterministic attribution, and articulate when to stop predicting outcomes and start predicting *incremental* outcomes. Where people plateau: treating the label as ground truth rather than as the output of a data-generating process.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Label understanding | Knows CVR is post-click and sparse | Explains selection bias, delay, attribution windows and their effect on the training distribution | Shapes attribution and signal strategy; anticipates measurement regime changes |
| Mechanism depth | Describes ESMM, MMoE | Derives ESMM, delayed-feedback likelihoods, importance weights; knows critiques | Chooses among estimators by bias-variance and operational cost at org scale |
| Multi-task design | Uses shared-bottom or MMoE | Diagnoses negative transfer and seesaw; chooses loss weighting with evidence | Designs value-model governance, multi-objective trade-off process across teams |
| Production judgement | Trains offline on fixed windows | Builds streaming CVR training with delay correction and calibration monitoring | Owns the economic consequences: bidding, advertiser trust, incrementality |
| Influence | Executes within a team | Aligns ads, measurement and product teams on label definitions | Sets multi-year direction for objectives, measurement and causal methods |

## Primer: what you must own

This primer covers how ranking systems predict what happens *after* a click: conversions, their delays, their value, and how several such predictions are learned together and combined into one score. It starts with the funnel and its notation, moves through the two classic data problems (selection bias and sparsity) and the models built to fix them (ESMM, ESCM2), then turns to conversion labels and delayed feedback. The second half covers multi-task architectures, negative transfer, loss weighting, multi-objective fusion, value regression with ZILN, and uplift modeling. Each section starts with the idea in one sentence, builds intuition with a small numeric example, and only then introduces the formulas, with every symbol defined where it appears.

### 1. The funnel and its notation

**The idea in one sentence.** A user first sees an ad (impression), may then click it, and may then convert (buy, install, subscribe), and each step has its own probability that the system must predict.

**Building intuition.** Picture 1,000,000 impressions of an ad. Suppose 2% are clicked, giving 20,000 clicks. Suppose 5% of those clicks lead to a purchase, giving 1,000 conversions. Three different rates describe this funnel:

- The click-through rate is $20{,}000 / 1{,}000{,}000 = 0.02$.
- The post-click conversion rate is $1{,}000 / 20{,}000 = 0.05$.
- The rate of "clicked *and* converted" per impression is $1{,}000 / 1{,}000{,}000 = 0.001$, which is exactly $0.02 \times 0.05$.

The key point is that these three rates have *different denominators*. The first and third are measured over all impressions; the second is measured only over clicks.

**The notation.** Impression $\to$ click $\to$ conversion. Let $x$ be the features of an impression (user, ad, context), $y\in\{0,1\}$ whether it was clicked, and $z\in\{0,1\}$ whether it converted. For click-through conversions, $z=1$ is only possible if $y=1$. The three quantities are:

- $\text{pCTR} = p(y=1\mid x)$, defined on all impressions.
- $\text{pCVR} = p(z=1\mid y=1, x)$, the post-click conversion rate, defined on clicked impressions.
- $\text{pCTCVR} = p(y=1, z=1\mid x)$, defined on all impressions.

Here the vertical bar $\mid$ means "given", so $p(z=1\mid y=1,x)$ reads "the probability of conversion given that the impression was clicked and has features $x$".

The diagram below shows the funnel and where each quantity lives.

```mermaid
flowchart LR
    A[Impression: all traffic] -->|pCTR| B[Click]
    B -->|pCVR| C[Conversion]
    A -->|pCTCVR equals pCTR times pCVR| C
    A -->|no click| D[No click: CVR never observed]
```

**Why prices depend on it.** In oCPC or oCPM bidding, the advertiser bids per conversion, while the platform charges per click (oCPC, optimised cost per click) or per thousand impressions (oCPM, optimised cost per mille). To rank ads in the auction, the platform converts every bid into expected revenue per thousand impressions:

$$
\text{eCPM} = 1000\times \text{bid}_{\text{conv}}\times \text{pCTR}\times\text{pCVR}
$$

Here $\text{eCPM}$ is the expected cost (revenue) per mille, $\text{bid}_{\text{conv}}$ is the advertiser's bid per conversion, and the product $\text{pCTR}\times\text{pCVR}$ is the expected number of conversions per impression.

With a bid of USD 50 per conversion, pCTR of 0.02 and pCVR of 0.05, the eCPM is $1000 \times 50 \times 0.02 \times 0.05 = 50$, so USD 50 per thousand impressions. If pCVR is over-predicted by 20% (0.06 instead of 0.05), eCPM becomes USD 60. **Errors in pCVR multiply directly into prices**: the ad wins auctions it should lose and the advertiser pays for conversions that do not come. [Chapter 15](./15_computational_advertising.md) covers auctions in depth, and [Chapter 11](./11_ctr_prediction.md) covers the pCTR side.

**Typical magnitudes.** In e-commerce or app-install ads, CTR is about 0.5 to 3% and post-click CVR about 1 to 10%, so pCTCVR is around $10^{-4}$ to $10^{-3}$. A day with $10^{10}$ impressions yields about $10^8$ clicks and $10^6$ to $10^7$ conversions, spread across millions of ads. That sounds like a lot, but divided across millions of ads it is only a handful per ad. **Per-ad conversion data is thin**, and that thinness drives most of the design choices in this chapter.

### 2. Sample selection bias and data sparsity

**The idea in one sentence.** If you train a conversion model only on clicked impressions but use it to score every impression, you train on one population and serve on another, and you also train on very little data.

**Building intuition.** The naive approach trains pCVR on clicked impressions only, with $z$ as the label, and serves it on all impressions. Imagine an ad shown half the time in a top slot and half the time in a bottom slot. Top-slot CTR is 4%; bottom-slot CTR is 0.5%. Out of every 100 impressions, the top slot produces $50 \times 0.04 = 2$ clicks and the bottom slot produces $50 \times 0.005 = 0.25$ clicks. So $2 / 2.25 \approx 89\%$ of the clicks (the training data) come from the top slot, even though serving traffic is split 50/50. The model learns mostly about top-slot users and must guess about the rest.

The two problems were named in the ESMM paper (Ma et al., 2018):

- **Sample selection bias (SSB)**: the training distribution $p(x\mid y=1)$ differs from the serving distribution $p(x)$. Here $p(x\mid y=1)$ is the distribution of features among clicked impressions, and $p(x)$ is the distribution over all impressions. Clicked impressions over-represent attractive creatives, engaged users and top positions. The model never sees the non-clicked region; its predictions there are extrapolation.
- **Data sparsity (DS)**: clicked data is 1 to 3% of impressions, so embeddings for ads and users learn from far fewer examples than the CTR model gets.

The diagram below shows how the naive setup creates both problems.

```mermaid
flowchart LR
    A[All impressions: serving population] --> B[Click filter]
    B -->|1 to 3 percent| C[Clicked impressions: training data]
    C --> D[Naive CVR model]
    D --> E[Scores all impressions]
    A --> E
    C -.->|few examples| F[Data sparsity]
    E -.->|unseen region| G[Selection bias]
```

**The subtle point that strong candidates make.** If the model were a perfect estimator of $p(z\mid y=1,x)$ for every $x$, SSB would not matter, because that conditional probability is exactly what you want. SSB hurts because models are not perfect: capacity and regularisation are spent on the clicked region, and the extrapolation to unclicked regions is uncontrolled.

It becomes a genuine *bias*, not just poor extrapolation, when there are **unobserved confounders**. A confounder is a hidden factor that affects both clicking and converting. Suppose some users have high purchase intent that the features do not capture. They click more *and* convert more. Then among clicked impressions, high-intent users are over-represented, and $p(z\mid y=1,x)$ is not the counterfactual "conversion rate if clicked" for impressions that were not clicked. Formally this is the **missing-not-at-random (MNAR)** problem: whether the conversion label is observed depends on factors related to the label itself. [Chapter 30](./30_causal_inference_beyond_ab_tests.md) covers this family of problems more broadly.

**A common confusion.** SSB is not "the model is trained on too few rows". That is sparsity. SSB is about *which* rows: even with infinite clicked data, the unclicked region remains unobserved.

### 3. ESMM: entire space multi-task model

**The idea in one sentence.** Instead of supervising pCVR on clicks only, ESMM supervises pCTR and the product pCTR $\times$ pCVR on *all* impressions, so the CVR tower learns indirectly from the entire space.

**Building intuition.** Labels for "clicked" and "clicked and converted" exist for every impression. A non-clicked impression has $y=0$ and therefore $yz=0$. So you can train two quantities that are both defined over all impressions, and recover pCVR as the factor that links them. With pCTR $=0.02$ and pCVR $=0.05$, the model outputs pCTCVR $=0.001$, and both the click label and the click-and-convert label grade it on every impression.

**The formula.** ESMM models pCTR and pCVR with two towers sharing embeddings, and supervises only quantities defined on the entire impression space:

$$
p(y=1,z=1\mid x) = \underbrace{p(y=1\mid x)}_{\text{pCTR}}\times\underbrace{p(z=1\mid y=1,x)}_{\text{pCVR}} .
$$

This is the chain rule of probability: the chance of clicking and converting equals the chance of clicking times the chance of converting given a click. The loss over all $N$ impressions is

$$
\mathcal{L} = \sum_{i=1}^{N}\ell\big(y_i,\ f_{\text{ctr}}(x_i)\big) + \sum_{i=1}^{N}\ell\big(y_i z_i,\ f_{\text{ctr}}(x_i)\, f_{\text{cvr}}(x_i)\big),
$$

Here $\ell$ is binary cross-entropy, $f_{\text{ctr}}(x_i)$ and $f_{\text{cvr}}(x_i)$ are the outputs of the CTR and CVR towers for impression $i$, $y_i$ is its click label, and $y_iz_i$ is its click-and-convert label.

**How the CVR tower learns.** The CVR tower receives no direct label; it is trained through the product. Gradients for $f_{\text{cvr}}$ flow from every impression, including non-clicked ones (where the CTCVR label is 0). Shared embeddings get click-level data volume, addressing sparsity. To see how much signal a non-clicked impression sends, write $a = f_{\text{ctr}}$, $b = f_{\text{cvr}}$, $p = ab$. For label 0, the cross-entropy is $-\log(1-p)$ and its derivative with respect to $b$ is $a/(1-p)$. With $a=0.02$ and $b=0.05$, that is $0.02/0.999 \approx 0.02$: a small push downward on pCVR, scaled by pCTR.

The diagram shows the architecture.

```mermaid
flowchart TD
  A[Impression features] --> B[Shared embeddings]
  B --> C[CTR tower]
  B --> D[CVR tower]
  C --> E[pCTR]
  D --> F[pCVR]
  E --> G[Product]
  F --> G
  G --> H[pCTCVR]
  E --> I[Loss on click label]
  H --> J[Loss on click and convert label]
```

**Critiques that matter.**

- On non-clicked impressions, the CTCVR loss pushes the product toward zero. The gradient is split between towers, so the CVR tower can be pushed down on unclicked impressions even though their counterfactual CVR may be high. ESCM2 (Wang et al., 2022) argues ESMM's CVR estimate is biased in expectation ("inherent estimation bias") and that the CVR tower is not constrained to represent the causal post-click effect ("potential independence priority").
- Division is ill-posed: you cannot recover pCVR by dividing pCTCVR by a near-zero pCTR, which is why the towers must be explicit. For example, if pCTCVR is 0.0002 and the true pCTR is 0.001, pCVR is 0.2; but if pCTR is estimated as 0.0005, the division gives 0.4, and a slightly smaller pCTR estimate gives a "probability" above 1.
- Know which quantity your auction consumes. When the product's goal is $\text{pCTCVR}$ (oCPM), what you actually need is the product, and ESMM is natural. When you charge per click, you need $\text{pCVR}$ on the clicked distribution, which naive training estimates directly; the SSB issue is then about ranking unclicked-but-would-click candidates.

### 4. ESCM2: counterfactual regularisation

**The idea in one sentence.** ESCM2 keeps ESMM's structure but adds a CVR loss on clicked impressions that is reweighted by the inverse of the click probability, so that the clicked examples stand in for the whole impression population.

**Building intuition.** Think of a survey where only some people answer. If people who rarely answer do respond, each of their answers should count more, because they represent many similar people who stayed silent. Inverse propensity scoring (IPS) does exactly this. The "propensity" is the probability that an example is observed; here, an impression's conversion label is observed only if it is clicked, so the propensity is pCTR.

Take three clicked impressions with predicted pCTR of 0.5, 0.05 and 0.01. Their IPS weights are $1/0.5 = 2$, $1/0.05 = 20$ and $1/0.01 = 100$. The click on the 1%-CTR impression represents about 100 similar impressions that were shown, mostly not clicked, and whose conversion behaviour we never saw.

**The formula.** ESCM2 adds a counterfactual risk term for CVR, using pCTR as the propensity of being observed (clicked). The IPS version:

$$
\mathcal{L}_{\text{cvr}}^{\text{IPS}} = \frac{1}{N}\sum_{i=1}^{N} \frac{y_i}{\hat p_{\text{ctr}}(x_i)}\ \ell\big(z_i, f_{\text{cvr}}(x_i)\big).
$$

Here $N$ is the number of impressions, $y_i$ is 1 only for clicked impressions (so unclicked ones contribute nothing), $\hat p_{\text{ctr}}(x_i)$ is the estimated click propensity, and $\ell(z_i, f_{\text{cvr}}(x_i))$ is the CVR cross-entropy on the conversion label.

**Why it is unbiased, step by step.** If $\hat p_{\text{ctr}}$ is the true click propensity and clicking is ignorable given $x$ (no hidden confounders), then for each impression the expected value of $y_i / \hat p_{\text{ctr}}(x_i)$ is $p_{\text{ctr}}(x_i)/p_{\text{ctr}}(x_i) = 1$. So the expectation of the IPS loss equals the CVR loss over all impressions *as if every impression had been clicked*. That is the entire-space CVR risk we wanted.

**The doubly robust version.** The doubly robust (DR) estimator adds an imputation model that predicts the CVR error on every impression, including unclicked ones, and then uses IPS only to correct the imputation's mistakes on clicked ones. A standard form is

$$
\mathcal{L}_{\text{cvr}}^{\text{DR}} = \frac{1}{N}\sum_{i=1}^{N}\left[\hat e_i + \frac{y_i\,(e_i - \hat e_i)}{\hat p_{\text{ctr}}(x_i)}\right],
$$

where $e_i = \ell(z_i, f_{\text{cvr}}(x_i))$ is the actual CVR loss (known only when clicked) and $\hat e_i$ is the imputed loss. It is unbiased if either the propensity or the imputation is correct, hence "doubly robust".

**Total loss.**

$$
\mathcal{L} = \mathcal{L}_{\text{ctr}} + \lambda_c\mathcal{L}_{\text{cvr}}^{\text{IPS or DR}} + \lambda_g\mathcal{L}_{\text{ctcvr}}
$$

Here $\lambda_c$ weights the counterfactual CVR term and $\lambda_g$ weights the ESMM-style global CTCVR term.

**Practical caveat.** $1/\hat p_{\text{ctr}}$ with CTR around 1% gives weights of 100, with tails to the 1000s. A handful of tiny-propensity examples can dominate a batch and make training noisy. The standard remedies:

- **Clip propensities**, for example at the 0.01 to 0.05 quantile. Clipping at 0.05 caps the largest weight at 20 instead of 100 in the example above.
- **Self-normalise**: divide by the sum of weights in the batch instead of by $N$, so the weights average to 1.
- **Accept some bias for variance.** Both tricks introduce a small bias but greatly reduce variance; in practice that trade is almost always worth it.

### 5. Conversion labels: attribution windows and delay

**The idea in one sentence.** A conversion label is a policy, not a fact: someone decides which events count, for how long after a click, and which touch gets credit, and conversions arrive late, so recent clicks look like negatives.

**Building intuition.** A user clicks a shoe ad on Monday, adds the shoes to the cart, and buys on Thursday after seeing two more ads. Did the Monday click convert? Under a 1-day window, no. Under a 7-day last-click window, credit goes to whichever ad was clicked last. Under a linear multi-touch model, the credit is split. The same behaviour yields different labels depending on the policy.

The choices include:

- **Attribution window**: count a conversion if it occurs within $W$ days of the click (common choices are 1, 7, 28 days for click-through) and possibly within 1 day of a view (view-through).
- **Attribution model**: last touch, last click, first touch, multi-touch (linear, time-decay, data-driven Shapley-style). In practice ad platforms mostly do last-click within their own surfaces, and the advertiser's measurement may disagree.
- **Deduplication and event types**: purchase versus add-to-cart; multiple purchases per click; value per conversion.

**Delay is heavy-tailed.** In e-commerce, a large share of conversions occur within the first hour after click, but a long tail extends over days. App installs are fast; subscriptions and high-consideration purchases are slow. As an illustrative profile, suppose 60% of eventual conversions arrive within one hour, 85% within one day, and essentially all within seven days.

**Fake negatives.** If you train at time $t$ on clicks from $t-\Delta$, any click whose conversion has not happened yet is labelled negative. These are **fake negatives**. With the profile above and a true CVR of 5%, training on clicks that are one day old observes only $0.85 \times 5\% = 4.25\%$, so the model under-predicts by 15%. For a slow-converting advertiser the gap is larger.

The diagram shows how the same click's label changes depending on when you look.

```mermaid
flowchart LR
    A[Click at time 0] --> B[Label read after 1 hour: negative]
    A --> C[Label read after 1 day: negative]
    A --> D[Conversion at day 3]
    D --> E[Label read after 7 days: positive]
    B -.->|fake negative| F[Model under-predicts]
    C -.->|fake negative| F
```

**The basic trade-off.**

| Strategy | Labels | Freshness | Who suffers |
| --- | --- | --- | --- |
| Wait the full window $W$ before labelling | Correct | Model is $W$ days stale | New ads and campaigns, which the model has never seen |
| Label immediately | Biased toward under-prediction | Fresh | Slow-converting advertisers |

Everything in delayed-feedback modelling, covered in the next two sections, is about having both: fresh models and unbiased labels.

### 6. Delayed feedback: DFM

**The idea in one sentence.** The delayed feedback model (DFM) predicts two things jointly, whether a click will *eventually* convert and how long the conversion takes, so that an unconverted recent click counts as weak evidence rather than a hard negative.

**Building intuition.** Suppose a click's eventual conversion probability is $p=0.05$ and conversions arrive on average one day after the click (rate $\lambda = 1$ per day). Now look at a click that has not converted yet.

- After $e = 0.1$ day: the chance a would-be converter has *not yet* converted is $e^{-0.1} = 0.905$. The probability of seeing "no conversion yet" is $0.95 + 0.05 \times 0.905 = 0.9952$, and the probability this click will still convert is $0.05 \times 0.905 / 0.9952 \approx 0.045$. Almost no information: the click is still nearly as likely to convert as any other.
- After $e = 5$ days: $e^{-5} = 0.0067$, so the probability of seeing "no conversion yet" is $0.95 + 0.05 \times 0.0067 = 0.9503$, and the chance it will still convert is $0.000337 / 0.9503 \approx 0.00035$. It is nearly a true negative.

The model makes this reasoning part of the likelihood.

**The formulas.** Chapelle (2014) models eventual conversion $C$ and delay $D$ jointly:

$$
p(C=1\mid x) = \sigma(w_c^\top x),\qquad p(D=d\mid x, C=1) = \lambda(x)e^{-\lambda(x)d},\quad \lambda(x)=\exp(w_d^\top x).
$$

Here $C$ is 1 if the click will eventually convert, $D$ is the delay from click to conversion, $\sigma$ is the logistic sigmoid, $w_c$ and $w_d$ are learned weights for the conversion and delay models, and $\lambda(x)$ is the rate of an exponential delay distribution (mean delay $1/\lambda(x)$). The exponential keeps $\lambda$ positive.

At training time, each click has elapsed time $e$ since the click. There are two cases.

If a conversion has been observed with delay $d\le e$, the likelihood is

$$
p(C=1\mid x)\,\lambda(x)e^{-\lambda(x)d}.
$$

That is: it converts, and it does so at exactly delay $d$.

If no conversion is observed yet, either it will never convert, or it will convert later than $e$:

$$
p(C=0\mid x) + p(C=1\mid x)\,P(D>e\mid x, C=1) = 1 - p(x) + p(x)\,e^{-\lambda(x)e}.
$$

Here $p(x)$ is shorthand for $p(C=1\mid x)$, and $e^{-\lambda(x)e}$ is the exponential survival function, the probability that the delay exceeds $e$. (Note that the $e$ in the exponent's base is Euler's number, while the $e$ in $\lambda(x)e$ is elapsed time.)

Maximise the sum of log-likelihoods over all clicks. Then serve $p(C=1\mid x)$, the eventual conversion probability.

The diagram shows how DFM treats each training click.

```mermaid
flowchart TD
    A[Click with elapsed time e] --> B[Conversion observed so far]
    B -->|yes, delay d| C[Likelihood: converts and delay equals d]
    B -->|not yet| D[Likelihood: never converts or delay exceeds e]
    C --> E[Joint training of conversion and delay models]
    D --> E
    E --> F[Serve eventual conversion probability]
```

**Interpretation.** An unconverted click with small elapsed time is barely evidence of non-conversion; one with elapsed time far exceeding typical delays is nearly a true negative.

**Caveats.** Real delay distributions are not exponential; mixtures, Weibull, or non-parametric hazards with time buckets work better. Conceptually, DFM is a survival model with a cure fraction (a share of subjects who never experience the event), which is exactly what it is.

### 7. Importance weighting for streaming: fake negatives, FNW, FSIW, ES-DFM

**The idea in one sentence.** In a streaming pipeline the labels you see follow a distorted distribution, and you can still learn the true one by giving each example a weight equal to "true probability of this label" divided by "observed probability of this label".

**Building intuition.** In continuous (streaming) training, examples are sent to the trainer as soon as possible, and late conversions arrive later as corrections. The stream therefore contains too many negatives. Importance weighting fixes this the same way a pollster fixes an over-sampled group: down-weight what is over-represented, up-weight what is under-represented.

**The general identity.** In continuous training the observed label distribution $b(y\mid x)$ differs from the true $p(y\mid x)$. The identity behind most methods:

$$
\mathbb{E}_{p}\big[\ell(y,f(x))\big] = \sum_y p(y\mid x)\ell(y,f) = \sum_y b(y\mid x)\,\frac{p(y\mid x)}{b(y\mid x)}\,\ell(y,f) = \mathbb{E}_{b}\big[w(x,y)\,\ell(y,f(x))\big].
$$

Here $\mathbb{E}_p$ is the expectation under the true label distribution, $\mathbb{E}_b$ the expectation under the observed (biased) stream, $\ell$ the loss, $f(x)$ the model's prediction, and $w(x,y)$ the importance weight. The middle step multiplies and divides by $b(y\mid x)$, which changes nothing but lets us read the sum as an expectation under $b$.

So weight each observed example by $w(x,y)=p(y\mid x)/b(y\mid x)$. Different streaming protocols give different $b$.

**Fake negative weighting (FNW)** (Ktena et al., 2019). Every click enters the stream immediately as a negative; when the conversion arrives, the same example is inserted again as a positive. With true rate $p$, per $x$ the stream contains $1$ negative copy and $p$ positive copies on average, so

$$
b(1\mid x)=\frac{p}{1+p},\qquad b(0\mid x)=\frac{1}{1+p}.
$$

The weights follow directly:

- Positives: $p/b(1\mid x) = 1+p$.
- Negatives: $(1-p)/b(0\mid x) = (1-p)(1+p)$.

Use the model's own (stop-gradient) estimate for $p$, meaning the weight is computed from the current prediction but no gradient flows through it.

*Worked example.* With $p = 0.05$: $b(1\mid x) = 0.05/1.05 \approx 0.0476$ and $b(0\mid x) \approx 0.9524$. Positives get weight $1.05$; negatives get weight $0.95 \times 1.05 = 0.9975$. Check: $0.0476 \times 1.05 = 0.05$ and $0.9524 \times 0.9975 = 0.95$, which recovers the true distribution.

**Fake negative calibration (FNC).** Train naively on the duplicated stream, which estimates $b=p/(1+p)$, then invert: $p=b/(1-b)$. With $b = 0.0476$, $p = 0.0476/0.9524 = 0.05$.

**ES-DFM** (Yang et al., 2021). Wait a short elapsed window (for example one hour) before emitting a negative, emit late conversions as duplicated positives, and derive weights using an auxiliary model of the probability that a conversion falls beyond the waiting window. It trades a little freshness for much smaller label noise, because most conversions (often the majority, per Section 5) land inside that first hour.

**DEFER** (Gu et al., 2021). Also duplicates real negatives after the attribution window closes, keeping the feature distribution equal to the true one, so weights are simpler and the model eventually sees every example with its true label.

**FSIW** (Yasui et al., 2020). Importance weights based on elapsed time, estimated by auxiliary classifiers of whether an observed label is final.

The diagram compares when each protocol emits examples.

```mermaid
flowchart LR
    A[Click] --> B[FNW: emit negative now]
    A --> C[ES-DFM: wait short window]
    A --> D[DEFER: emit now, re-emit real negatives after window]
    B --> E[Late conversion: emit duplicate positive]
    C --> E
    D --> E
    E --> F[Trainer applies importance weights]
```

| Method | When negatives are emitted | What is estimated for the weights |
| --- | --- | --- |
| FNW | Immediately | Eventual CVR from the model itself |
| FNC | Immediately | None during training; calibrate after |
| ES-DFM | After a short waiting window | Probability conversion falls beyond the window |
| DEFER | Immediately, plus real negatives re-emitted after the window | Simpler weights, true feature distribution |
| FSIW | Depends on elapsed time | Probability an observed label is final |

**A caveat that applies to all of them.** All of these rely on an estimate of something you cannot observe directly (eventual CVR or delay distribution). The weights inherit its errors, so you still need calibration on matured labels as a backstop.

### 8. Multi-task architectures

**The idea in one sentence.** Multi-task models share some parameters across related predictions (click, conversion, like, watch time) to pool data, and the architecture decides how much is shared and how each task chooses what to use.

**Building intuition.** Think of a hospital. A shared-bottom model is one general doctor who sees every patient and passes notes to specialists. MMoE is a team of doctors, where each specialist decides how much to listen to each doctor. PLE gives each specialist a personal assistant as well, so their private concerns are not drowned out by the shared team.

**Shared-bottom.** One shared network feeds per-task towers. It is the cheapest option and gives the strongest regularisation (each task acts as a constraint on the others), but it suffers the most negative transfer when tasks conflict, because every task must use the same representation.

**MMoE** (Ma et al., 2018, KDD). The multi-gate mixture-of-experts model has $E$ experts $f_e(x)$, per-task gates $g^t(x)=\text{softmax}(W_tx)$, and task input

$$
h^t=\sum_{e=1}^{E} g^t_e(x)\,f_e(x).
$$

Here $f_e(x)$ is the output of expert $e$ (a small network), $W_t$ is the gate weight matrix for task $t$, $g^t_e(x)$ is the weight task $t$ assigns to expert $e$ (the gate weights sum to 1), and $h^t$ is the mixed representation fed to task $t$'s tower. Tasks choose their own expert mixtures: correlated tasks share experts, uncorrelated ones separate.

The diagram shows MMoE with three experts and two tasks.

```mermaid
flowchart LR
  A[Input] --> B[Expert 1]
  A --> C[Expert 2]
  A --> D[Expert 3]
  A --> G1[Gate task A]
  A --> G2[Gate task B]
  B --> M1[Mix A]
  C --> M1
  D --> M1
  B --> M2[Mix B]
  C --> M2
  D --> M2
  G1 --> M1
  G2 --> M2
  M1 --> T1[Tower A]
  M2 --> T2[Tower B]
```

*Worked example.* Simplify each expert's output to one number: $f_1 = 1.0$, $f_2 = 2.0$, $f_3 = -1.0$. Task A's gate outputs $(0.7, 0.2, 0.1)$, so $h^A = 0.7 + 0.4 - 0.1 = 1.0$. Task B's gate outputs $(0.1, 0.3, 0.6)$, so $h^B = 0.1 + 0.6 - 0.6 = 0.1$. The same experts give the two tasks very different inputs.

**Known failure: gate collapse.** All tasks put nearly all weight on one expert, and MMoE degenerates into shared-bottom. Monitor **gate entropy**, $-\sum_e g_e \log g_e$. For three experts, a uniform gate has entropy $\ln 3 \approx 1.10$; task A's gate above has $0.25 + 0.32 + 0.23 \approx 0.80$; a collapsed gate approaches 0. Remedies include expert dropout or load-balancing losses.

**PLE** (Tang et al., 2020). Progressive Layered Extraction uses Customized Gate Control (CGC) layers with explicit task-specific experts plus shared experts. Each task's gate mixes its own experts and the shared experts, never another task's private experts. The layers are stacked for progressive extraction. PLE was designed against the **seesaw phenomenon** (improving one task degrades another) observed at Tencent.

The diagram shows one CGC layer for two tasks.

```mermaid
flowchart LR
    A[Input] --> SA[Experts private to task A]
    A --> SS[Shared experts]
    A --> SB[Experts private to task B]
    SA --> GA[Gate A]
    SS --> GA
    SS --> GB[Gate B]
    SB --> GB
    GA --> TA[Tower A]
    GB --> TB[Tower B]
```

**Task towers and task-specific features.** Sometimes the right fix for conflict is simply task-specific inputs, for example feeding watch-time features into the watch-time tower only.

**Cascade structures.** ESMM-style products for funnel tasks (Section 3), and conditional heads, for example predicting purchase given add-to-cart.

| Architecture | What is shared | Strength | Main risk |
| --- | --- | --- | --- |
| Shared-bottom | Entire lower network | Cheap, strong regularisation | Most negative transfer under conflict |
| MMoE | Expert pool, per-task gates | Tasks pick their own mixture | Gate collapse |
| PLE | Shared experts plus private experts | Resists seesaw | More parameters and tuning |
| Task-specific features | Backbone, with private inputs | Simple, targeted | Needs domain knowledge |
| Cascade | Funnel structure via products | Matches probability chain | Errors propagate down the chain |

### 9. Negative transfer and the seesaw

**The idea in one sentence.** Negative transfer is when training tasks together makes a task worse than training it alone, and the seesaw is its most visible form: one task goes up exactly when another goes down.

**Building intuition.** Two people share one steering wheel. If they want to go to nearby places, sharing saves fuel. If they want to go in opposite directions, the car zigzags and neither arrives. Shared parameters are the steering wheel; task gradients are the hands.

You can measure the "opposite directions" directly. Suppose on a shared layer the click task's gradient is $g_1 = (1, 2)$ and the watch-time task's is $g_2 = (-2, 0.5)$. Their dot product is $1 \times (-2) + 2 \times 0.5 = -1$, which is negative: a step that helps one task hurts the other. Their cosine similarity is $-1 / (\sqrt{5} \times \sqrt{4.25}) \approx -1/4.61 \approx -0.22$.

**Causes.**

- **Conflicting gradients** on shared parameters, as in the example above.
- **Imbalanced loss scales**: a regression loss in squared seconds swamping binary cross-entropy. A 30-second watch-time error gives a squared loss of 900, while a typical click cross-entropy is around 0.1, so the shared layers learn almost only watch time.
- **Different data distributions**: tasks defined on different subsets, for example a purchase head trained only on clicks.
- **Different optimal learning dynamics**: a sparse task overfits while a dense task is still learning.

**Diagnostics.**

- Compare each task to a single-task baseline.
- Measure the cosine similarity between task gradients on the shared layers over training.
- Check MMoE gate distributions (Section 8).
- Look at per-task loss curves for one task diverging when another improves.

The diagram below is a simple triage path from symptom to fix, which the next section expands on.

```mermaid
flowchart TD
    A[Task worse than single-task baseline] --> B[Check loss scales]
    B -->|very different| C[Normalise units or reweight losses]
    B -->|similar| D[Check data definitions per task]
    D -->|different subsets| E[Fix task definitions or use cascades]
    D -->|same| F[Measure gradient cosine on shared layers]
    F -->|persistently negative| G[PLE style experts or gradient surgery]
    F -->|near zero or positive| H[Tune capacity and learning rates]
```

### 10. Loss weighting

**The idea in one sentence.** The multi-task loss is a weighted sum of per-task losses, and the weights can be set by hand, learned from each task's noise level, adjusted to balance gradient sizes, or replaced by direct surgery on conflicting gradients.

**Building intuition.** The total loss is

$$
\mathcal{L} = \sum_t w_t\mathcal{L}_t
$$

where $\mathcal{L}_t$ is the loss of task $t$ and $w_t$ its weight. The weights decide which task the shared layers listen to. Each method below answers "how should the weights be chosen?" differently.

**Manual weights.** Tuned by validation and online value. This is still the most common choice in production, because the weights encode business priority, not just optimisation convenience.

**Uncertainty weighting** (Kendall et al., 2018). Treat each task's noise as a learnable homoscedastic variance $\sigma_t^2$ (homoscedastic means the same for every example of the task). For regression:

$$
\mathcal{L} = \sum_t \frac{1}{2\sigma_t^2}\mathcal{L}_t + \log\sigma_t .
$$

The first term down-weights noisy tasks; the $\log\sigma_t$ term stops the model from making every $\sigma_t$ infinite. Substitute $s_t=\log\sigma_t^2$ for numerical stability:

$$
\mathcal{L} = \sum_t \tfrac12 e^{-s_t}\mathcal{L}_t + \tfrac12 s_t .
$$

Now set the derivative in $s_t$ to zero, step by step:

$$
\frac{\partial \mathcal{L}}{\partial s_t} = -\tfrac12 e^{-s_t}\mathcal{L}_t + \tfrac12 = 0 \quad\Rightarrow\quad e^{s_t}=\mathcal{L}_t .
$$

So at the optimum the effective weight $\tfrac12 e^{-s_t}$ is proportional to $1/\mathcal{L}_t$: **it equalises the scales of the tasks' losses.** For example, with a watch-time loss of 0.5 and a purchase loss of 0.01, the effective weights are proportional to 2 and 100, so the purchase task is upweighted 50 times relative to watch time. This is useful when tasks have arbitrary units, and less useful when a rare-event task has a tiny loss for good reasons, because it then gets upweighted a lot.

**GradNorm** (Chen et al., 2018). Adjust $w_t$ so the gradient norm of each weighted task on the last shared layer,

$$
G_t=\lVert\nabla_W w_t\mathcal{L}_t\rVert ,
$$

tracks $\bar G\cdot r_t^{\alpha}$. Here $W$ is the last shared layer's weights, $\bar G$ is the average gradient norm across tasks, $r_t$ is the task's relative inverse training rate (its loss ratio to its initial loss, normalised by the average across tasks), and $\alpha$ is a hyperparameter controlling how strongly to rebalance. Tasks that train slowly get more gradient.

**PCGrad** (Yu et al., 2020). For each pair with conflicting gradients ($g_i^\top g_j<0$), project $g_i$ onto the plane orthogonal to $g_j$:

$$
g_i \leftarrow g_i - \frac{g_i^\top g_j}{\lVert g_j\rVert^2}\,g_j .
$$

Here $g_i$ and $g_j$ are the gradients of tasks $i$ and $j$ on the shared parameters. This removes destructive interference. Using the example from Section 9, $g_1 = (1, 2)$, $g_2 = (-2, 0.5)$, $g_1^\top g_2 = -1$ and $\lVert g_2\rVert^2 = 4.25$. Then $g_1 \leftarrow (1,2) + 0.235 \times (-2, 0.5) = (0.53, 2.12)$, and the new dot product with $g_2$ is $-1.06 + 1.06 = 0$: the conflict is gone. PCGrad requires per-task gradients on shared parameters, meaning $T$ backward passes (one per task) or per-task gradient hooks; at billion-parameter scale, restrict it to the shared dense layers.

**MGDA** (Sener and Koltun, 2018). Find the minimum-norm convex combination of task gradients, which is a Pareto-stationary direction (no task can be improved without hurting another). For two tasks, the combination $\alpha g_1 + (1-\alpha) g_2$ has the closed form $\alpha = \frac{(g_2 - g_1)^\top g_2}{\lVert g_1 - g_2\rVert^2}$, clipped to $[0,1]$. With the same gradients, $\alpha = 5.25 / 11.25 \approx 0.47$, giving the direction $(-0.6, 1.2)$. Its dot product with both $g_1$ and $g_2$ is $1.8$, so a step along it helps both tasks.

The diagram places the methods by what they act on.

```mermaid
flowchart TD
    A[Multi-task loss] --> B[Act on loss weights]
    A --> C[Act on gradients]
    B --> D[Manual: business priority]
    B --> E[Uncertainty: equalise loss scale]
    B --> F[GradNorm: balance gradient norms]
    C --> G[PCGrad: project out conflicts]
    C --> H[MGDA: min-norm common direction]
```

| Method | What it balances | Cost | Watch out for |
| --- | --- | --- | --- |
| Manual | Business priority | Online experiments | Slow to tune |
| Uncertainty weighting | Loss scales | Negligible | Over-boosts rare-event tasks |
| GradNorm | Gradient norms and training speed | Extra gradient norms per step | Extra hyperparameter $\alpha$ |
| PCGrad | Gradient direction conflicts | One backward pass per task | Expensive at scale |
| MGDA | Pareto-stationary direction | Small optimisation per step | Ignores business priority |

**In my experience at scale.** These methods give modest offline gains and can interact badly with business-weighted value models. Fix loss scale and data-definition problems first; use PLE-style architectures for real conflicts; use gradient surgery when you can measure persistent conflict on shared layers.

### 11. From predictions to a value: multi-objective fusion

**The idea in one sentence.** A ranker has many heads (click, like, share, watch time, conversion), and fusion is the formula that turns their predictions into one number to sort by.

**Building intuition.** Two candidate posts, with two heads, pClick and pShare:

| Item | pClick | pShare |
| --- | --- | --- |
| A | 0.10 | 0.002 |
| B | 0.06 | 0.004 |

With an additive rule that values one share at 20 clicks, $V_A = 0.10 + 20 \times 0.002 = 0.14$ and $V_B = 0.06 + 20 \times 0.004 = 0.14$. A tie. Now suppose the share head is over-predicted by 20% for every item. Then $V_A = 0.10 + 0.048 = 0.148$ and $V_B = 0.06 + 0.096 = 0.156$, and B now wins. Nothing about the items changed; only a calibration error did.

With a multiplicative rule and exponents of 1, $V_A = 0.10 \times 0.002 = 0.00020$ and $V_B = 0.06 \times 0.004 = 0.00024$. Scaling every pShare by 1.2 multiplies both scores by 1.2, so the order does not change.

**The two dominant forms.**

$$
\text{additive: } V = \sum_t w_t\,\hat p_t, \qquad \text{multiplicative: } V = \prod_t \hat p_t^{\alpha_t}\ \Leftrightarrow\ \log V = \sum_t \alpha_t\log\hat p_t .
$$

Here $\hat p_t$ is the prediction of head $t$, $w_t$ is an additive weight (an exchange rate), and $\alpha_t$ is a multiplicative exponent. Taking logs shows that multiplicative fusion is just additive fusion in log space.

**Properties to know.**

- **Additive fusion is in units** (expected likes, expected seconds), and the weights have interpretations as exchange rates ("one share is worth 20 likes"). It is sensitive to calibration of every head: a head 20% over-predicted silently increases its weight by 20%, as in the example.
- **Multiplicative fusion is invariant to a constant per-head miscalibration.** A factor $c$ multiplies every candidate's score by $c^{\alpha_t}$, so the ranking is unchanged. It is not invariant to slice-dependent miscalibration (for example, over-prediction only for new users). It behaves like a soft AND: a near-zero prediction on any task kills the item. If item B's pShare were 0.00001, its multiplicative score would collapse to $6\times 10^{-7}$ regardless of a high pClick.
- **Ads blend**: $\text{score} = \text{eCPM} + \text{quality terms}$ (user value, negative-feedback penalties), all in money-equivalent units.
- **Weight search**: online, via A/B sweeps, Bayesian optimisation over weights with multiple online metrics, or offline counterfactual estimation with logged propensities. The goal is a point on the Pareto frontier of business metrics chosen by product leadership, not by the model team alone. [Chapter 21](./21_evaluation_metrics_and_the_online_offline_gap.md) discusses why offline and online metrics can disagree here.

The diagram shows the fusion stage and the outer loop that tunes it.

```mermaid
flowchart LR
    A[Click head] --> D[Fusion formula]
    B[Share head] --> D
    C[Watch time head] --> D
    D --> E[Ranked list]
    E --> F[A/B tests on business metrics]
    F -->|weight search| G[Pareto point chosen by product leadership]
    G -->|new weights| D
```

| Fusion | Units | Constant miscalibration | Behaviour |
| --- | --- | --- | --- |
| Additive | Interpretable exchange rates | Changes ranking | Soft OR: strong head can carry the item |
| Multiplicative | Log-space, unitless | Ranking unchanged | Soft AND: one near-zero head kills the item |

### 12. LTV and regression targets: ZILN

**The idea in one sentence.** Purchase value and lifetime value (LTV) are mostly zeros plus a few very large numbers, so ZILN models them as "probability of buying at all" times "a log-normal distribution of how much, if they buy".

**Building intuition.** Out of 1,000 users, perhaps 900 spend nothing, 95 spend 10 to 100 dollars, and 5 "whales" spend thousands. Two naive regressions both fail:

- **MSE on raw values is dominated by whales.** One user with a 5,000-dollar error contributes as much squared loss as 2,500 users with 100-dollar errors.
- **MSE on $\log(1+y)$ underestimates the mean.** It predicts something like a typical (median-like) spend, but for skewed data the mean is much larger than the median, and bidding and budgeting need the mean.

ZILN (zero-inflated log-normal) handles both by splitting the problem.

**The model.** ZILN (Wang et al., 2019) models

$$
p(y) = (1-q)\,\mathbb{1}[y=0] + q\,\text{LogNormal}(y;\mu,\sigma),
$$

with $q,\mu,\sigma$ outputs of a network. Here $y$ is the spend, $q$ is the probability of spending anything, $\mathbb{1}[y=0]$ is 1 when $y=0$ and 0 otherwise, and $\text{LogNormal}(y;\mu,\sigma)$ means $\log y$ is normally distributed with mean $\mu$ and standard deviation $\sigma$.

**The loss.** The negative log-likelihood per example is

$$
-\mathbb{1}[y=0]\log(1-q) - \mathbb{1}[y>0]\left[\log q - \log\!\big(y\sigma\sqrt{2\pi}\big) - \frac{(\log y-\mu)^2}{2\sigma^2}\right].
$$

The first term is a classification loss on "spends or not". The bracket is $\log q$ plus the log-normal log-density, which only applies to spenders.

*Worked example.* Let the network output $q = 0.1$, $\mu = 3$, $\sigma = 1$.

- For a non-spender ($y = 0$), the loss is $-\log 0.9 \approx 0.105$.
- For a spender with $y = 20$: $\log 20 \approx 3.00$, so the squared term is nearly 0; $\log(20 \times 1 \times 2.507) \approx 3.91$; $\log q \approx -2.30$. The loss is $2.30 + 3.91 \approx 6.22$.

**Point prediction for ranking or bidding.**

$$
\mathbb{E}[y]=q\,\exp(\mu+\sigma^2/2)
$$

With the numbers above, $\mathbb{E}[y] = 0.1 \times e^{3.5} \approx 0.1 \times 33.1 = 3.31$. Compare the spender median $e^{\mu} = e^3 \approx 20.1$ with the spender mean $e^{3.5} \approx 33.1$: the $\sigma^2/2$ term is exactly what a log-space regression forgets, which is why it underestimates the mean.

The diagram shows the two-part structure.

```mermaid
flowchart LR
    A[User features] --> B[Shared network]
    B --> C[q: probability of any spend]
    B --> D[mu and sigma: log-normal spend]
    C --> E[Expected value: q times exp of mu plus half sigma squared]
    D --> E
    E --> F[Ranking or bidding]
```

**How to evaluate.** Evaluate with normalized Gini (how well the model ranks high-value users above low-value ones) and decile calibration charts (predicted versus actual mean value in each decile of prediction), not just MSE, which is again dominated by a few whales.

### 13. Uplift modeling basics

**The idea in one sentence.** A conversion model predicts who will convert after seeing an ad, but what the advertiser really pays for is who converts *because of* the ad, and uplift models estimate that difference.

**Building intuition.** Run a randomised test: half of eligible users see the ad (treatment), half do not (control). Treated users convert at 3.0%, control users at 2.5%. A conversion model would happily predict "3% will convert" for the treated group, but only $3.0 - 2.5 = 0.5$ percentage points are caused by the ad. In other words, $2.5/3.0 \approx 83\%$ of the treated conversions would have happened anyway. Many converters would have converted anyway, and an ad system that targets them wastes budget.

**The formula.** A conversion model predicts $P(\text{convert}\mid x, \text{shown})$. What the advertiser should pay for is the incremental effect

$$
\tau(x)=\mathbb{E}[Y\mid T=1,x]-\mathbb{E}[Y\mid T=0,x]
$$

Here $Y$ is the outcome (conversion), $T$ is the treatment indicator (1 if shown the ad, 0 if not), $x$ is the user's features, and $\tau(x)$ is the conditional average treatment effect for users like $x$.

**Estimators.**

- **S-learner** ("single"): one model with treatment as a feature; $\hat\tau = f(x,1)-f(x,0)$. It can ignore $T$ if $T$ is weak relative to $x$, since a tree or network may simply never split on it, giving an estimated uplift near zero.
- **T-learner** ("two"): separate models per arm; the estimate is a noisy difference of two noisy estimates.
- **X-learner** (Künzel et al., 2019): impute individual effects using the other arm's model and combine with propensity weights; good with unbalanced arms (for example a 90/10 split).
- **Transformed outcome**: with randomisation probability $e$, define

$$
Z=Y\left(\frac{T}{e}-\frac{1-T}{1-e}\right),
$$

which has $\mathbb{E}[Z\mid x]=\tau(x)$, so you regress $Z$ on $x$ with any ordinary regression model. Here $e$ is the probability of being assigned to treatment (not Euler's number). *Check with the example:* with $e = 0.5$, treated converters get $Z = 2$ and control converters get $Z = -2$. The expected $Z$ is $0.5 \times 2 \times 0.030 - 0.5 \times 2 \times 0.025 = 0.030 - 0.025 = 0.005$, exactly the 0.5-point uplift.

The diagram shows the uplift workflow from data to evaluation.

```mermaid
flowchart LR
    A[Randomised treatment data] --> B[S-learner]
    A --> C[T-learner]
    A --> D[X-learner]
    A --> E[Transformed outcome regression]
    B --> F[Estimated uplift per user]
    C --> F
    D --> F
    E --> F
    F --> G[Uplift or Qini curves on holdout]
```

| Estimator | Models trained | Strength | Weakness |
| --- | --- | --- | --- |
| S-learner | One, with $T$ as a feature | Simple, shares data | May ignore a weak $T$ |
| T-learner | One per arm | Simple, flexible | Noisy difference of two noisy estimates |
| X-learner | Per-arm plus imputed effects | Good with unbalanced arms | More moving parts |
| Transformed outcome | One regression on $Z$ | Directly targets $\tau(x)$ | High variance of $Z$ |

**Requirements.**

- **Randomised treatment data**: holdouts, ghost ads or PSA controls (public service announcement ads shown to the control group in place of the real ad).
- **Evaluation with uplift or Qini curves**: there is no individual-level ground truth, because no user is both treated and untreated. These curves rank users by predicted uplift and measure the cumulative incremental conversions in randomised groups.
- **Much more data than for response models**: uplift effects are small relative to outcome variance. In the example, the signal is 0.5 points on top of a 2.5 to 3% base rate.

[Chapter 30](./30_causal_inference_beyond_ab_tests.md) covers heterogeneous treatment effects in more depth.

### Key takeaways

- Funnel rates have different denominators: pCTR and pCTCVR live on all impressions, pCVR on clicks only. eCPM multiplies bid, pCTR and pCVR, so pCVR errors become pricing errors.
- Training pCVR on clicks only causes sample selection bias and data sparsity; SSB becomes a true bias when hidden confounders make the data missing-not-at-random.
- ESMM trains pCTR and pCTCVR on the entire space and learns pCVR through the product; ESCM2 adds IPS or doubly robust CVR losses with pCTR as the propensity, which need clipping and self-normalisation.
- Conversion labels are policies (window, attribution model, event type), and delay creates fake negatives. DFM models eventual conversion and delay jointly as a survival model with a cure fraction.
- Streaming methods (FNW, FNC, ES-DFM, DEFER, FSIW) reweight examples by $p(y\mid x)/b(y\mid x)$; all depend on estimates, so keep calibration on matured labels as a backstop.
- Shared-bottom, MMoE and PLE trade sharing against conflict; diagnose negative transfer with single-task baselines, gradient cosines, gate entropy and per-task loss curves before reaching for loss-weighting or gradient surgery.
- Additive fusion is interpretable but calibration-sensitive; multiplicative fusion is robust to constant miscalibration but acts as a soft AND. The chosen Pareto point is a product decision.
- Use ZILN for zero-inflated, heavy-tailed value with $\mathbb{E}[y]=q\exp(\mu+\sigma^2/2)$, and uplift models on randomised data, evaluated with Qini curves, when the goal is incremental conversions.

## Question bank

The bank moves from label semantics to estimators to system and org design. Interviewers should always ask candidates to state which conversion quantity the downstream consumer needs before evaluating any modelling answer.

### Foundations

#### Q12.1 — Why post-click CVR is hard
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** We train pCVR on clicked impressions with conversion as the label and use it to rank all candidate ads. What can go wrong? Distinguish the problems precisely.

**Listen for:**

- Sample selection bias: train on $p(x\mid y=1)$, infer on $p(x)$.
- Data sparsity: clicks are 1 to 3% of impressions; conversions rarer still.
- Delay and attribution: labels incomplete at training time.
- Nuance: SSB hurts through imperfect models and unobserved confounding, not if the conditional were learned perfectly.
- Which quantity the auction needs.

<details markdown="1">
<summary>Model answer</summary>

Four distinct issues.

1. **Sample selection bias.** Training rows are clicked impressions; serving rows are all candidate impressions, most of which would not have been clicked. The clicked region over-represents attractive creatives, engaged users and good positions. If the model were the exact conditional $p(z=1\mid y=1,x)$ everywhere, this would not matter; in reality the model's capacity and regularisation are fitted to the clicked region and it extrapolates in the rest. Worse, if clicking depends on unobserved factors that also drive conversion (intent you cannot see), then $p(z\mid y=1,x)$ is not even the right counterfactual for unclicked impressions: missing-not-at-random.
2. **Data sparsity.** With CTR 1% and CVR 3%, a $10^{10}$-impression day gives $10^8$ clicks and $3\times10^6$ conversions over millions of ads. Ad- and user-level embeddings learned only from clicked data are noisy.
3. **Delayed labels.** At training time recent clicks have not converted yet; they look negative.
4. **Label definition.** Attribution window and model, deduplication, conversion type. Different advertisers optimise different events with very different base rates; one model must handle event type as a feature or have per-event heads.

Then the question: oCPM needs $\text{pCTR}\times\text{pCVR}$ on every impression (entire space), so SSB matters directly. A per-click-charged system needs pCVR conditional on click for pricing, but still ranks candidates that have not been clicked, so SSB matters for allocation. Both need calibrated outputs.

</details>

**Follow-ups:**

- Give an example of unobserved confounding in a click-to-conversion funnel. (Users comparing prices click many ads, convert on one; "shopping mode" is not observed.)
- Why not just train pCTCVR directly with one model? (Possible; loses the decomposition useful for click pricing and loses the click-level supervision of a separate head; ESMM gives both.)

**Red flags:**

- Treats SSB and sparsity as the same thing.
- Unaware of label delay.

#### Q12.2 — Derive and critique ESMM
`Level: Foundations` · `Type: Math` · `Time: ~15 min`

**Ask:** Derive the ESMM objective. Explain how it addresses sample selection bias and sparsity, and then tell me why some people argue it is still biased.

**Listen for:**

- Chain rule $p(y,z\mid x)=p(y\mid x)p(z\mid y,x)$.
- Losses on CTR and CTCVR over all impressions; CVR tower trained implicitly.
- Shared embeddings transfer from the click task.
- Critique: unclicked impressions push the product, hence possibly the CVR tower, toward zero; ESCM2's inherent estimation bias; no causal constraint.
- Why not divide pCTCVR by pCTR.

<details markdown="1">
<summary>Model answer</summary>

By the chain rule, $p(y=1,z=1\mid x)=p(y=1\mid x)\,p(z=1\mid y=1,x)$. ESMM parameterises the two factors with towers $f_{\text{ctr}}$ and $f_{\text{cvr}}$ on shared embeddings and minimises

$$
\sum_{i=1}^{N}\text{BCE}\big(y_i, f_{\text{ctr}}(x_i)\big) + \sum_{i=1}^{N}\text{BCE}\big(y_iz_i,\ f_{\text{ctr}}(x_i)f_{\text{cvr}}(x_i)\big)
$$

over all impressions. Both supervised quantities are defined on the entire space, so the training and inference distributions match; the CVR tower is evaluated and receives gradient on every impression via the product. The shared embedding layer receives the click task's 30 to 100x more labels, addressing sparsity.

Why not estimate pCTCVR and pCTR separately and divide? Both are small, the ratio is numerically unstable and not bounded in $[0,1]$.

Critique. Look at the gradient of the CTCVR loss for an unclicked impression with respect to the CVR logit: label is 0, prediction $\hat p_{\text{ctr}}\hat p_{\text{cvr}}$, so the loss pushes the product down, and part of that push goes to the CVR tower in proportion to $\hat p_{\text{ctr}}$. The impression's counterfactual post-click conversion probability may be high, but ESMM gives it a gradient towards lower CVR. ESCM2 formalises this: ESMM's CVR estimator is biased relative to the entire-space CVR risk (they call it inherent estimation bias), and it imposes no constraint that the CVR tower represents a causal, click-independent effect. Their fix is an IPS or doubly robust CVR loss on clicked samples weighted by $1/\hat p_{\text{ctr}}$, added as a regulariser. Empirically, ESMM is a strong, simple baseline; whether ESCM2-style terms help depends on how good your CTR propensities are, and the variance of IPS weights at CTR 1% is a real cost.

</details>

**Follow-ups:**

- Should the CTR tower in ESMM be the production CTR model? (Often yes, sharing embeddings; or freeze it and use as propensity.)
- How does ESMM extend to longer funnels (impression, click, add-to-cart, purchase)? (Chain more factors; ESM²-style; beware vanishing products.)
- What metric would show ESMM fixed SSB? (CVR calibration and AUC on unbiased data, e.g. a randomly served slice, not on clicked-only test sets.)

**Red flags:**

- Claims ESMM is unbiased by construction.
- Evaluates pCVR only on clicked holdout and claims SSB fixed.

#### Q12.3 — Attribution windows and label definitions
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Product asks you to "predict conversions". Before modelling, what decisions about the label do you need, and how does each affect the model?

**Listen for:**

- Window length and click-through vs view-through.
- Attribution model and cross-channel disagreement.
- Event type, deduplication, multiple conversions, conversion value.
- Label maturity and freshness trade-off.
- Who owns the definition; consistency with billing and advertiser reports.

<details markdown="1">
<summary>Model answer</summary>

1. **Window**: conversions within $W$ after click (e.g. 7 days), and whether view-through conversions within e.g. 1 day of an impression count. Longer windows increase positives and delay label maturity; a 28-day window means the model can never be fully fresh.
2. **Attribution model**: last-click on our platform is standard internally; advertisers may use their own multi-touch or third-party measurement. If billing uses one definition and the model another, the model optimises something you do not charge for.
3. **Event**: purchase, install, registration, add-to-cart. Base rates differ by orders of magnitude. Either per-event heads or event type as a strong feature, with calibration per event.
4. **Counting**: first conversion only, or all? With value? Dedup across devices?
5. **Source and reliability**: pixel, server-side API, SDK, aggregated privacy-preserving reports. Each has different delays, loss rates and noise.
6. **Maturity**: the trade-off between waiting for the window to close and training fresh with delayed-feedback correction.

Each choice changes the positive rate, the delay distribution and the meaning of "calibrated". I insist the definition is written down, versioned, identical across training, evaluation, billing and advertiser reporting, or the discrepancy is documented and modelled.

</details>

**Follow-ups:**

- An advertiser changes from a 7-day to a 1-day window. What happens to your model? (Label rate drops; per-advertiser calibration breaks; window must be a feature or labels recomputed.)
- How do view-through conversions bias your model? (Credit to impressions that may not have caused anything; incrementality problem.)

**Red flags:**

- Treats "conversion" as a given column in a table.

#### Q12.4 — Shared-bottom, MMoE, PLE
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Compare shared-bottom, MMoE and PLE. When would you choose each, and how would you know you chose wrong?

**Listen for:**

- Correct equations for MMoE gating.
- PLE's task-specific plus shared experts and progressive layers; seesaw motivation.
- Cost and serving implications.
- Diagnostics: single-task baselines, gate entropy, gradient conflict.

<details markdown="1">
<summary>Model answer</summary>

Shared-bottom: $h=f(x)$, $\hat y_t = \text{tower}_t(h)$. Maximum sharing; best when tasks are highly correlated and some are data-poor (the poor ones benefit). Fails when tasks conflict.

MMoE: experts $f_1..f_E$, per-task softmax gates $g^t(x)$, $h_t=\sum_e g^t_e(x)f_e(x)$. Each task learns how much to share. More robust to weakly correlated tasks at modest extra cost (experts are usually smaller than the shared bottom they replace). Watch for gate collapse: all tasks routing to one expert reproduces shared-bottom.

PLE: each extraction layer has task-specific experts (only that task's gate can use them) and shared experts; gates mix own plus shared; multiple layers progressively separate. Explicitly designed for the seesaw: tasks with complex correlation where MMoE improves one at the expense of the other.

Choice: start with shared-bottom if tasks are strongly correlated and you need cheap serving; MMoE as default for 3 to 10 engagement tasks; PLE when you observe the seesaw or when a high-value task (purchase) is being sacrificed for a high-volume one (click). Detection: train single-task baselines for each high-value task; if MTL is worse than single-task on that task, you have negative transfer. Monitor gate entropy and expert utilisation; measure gradient cosine similarity between tasks on shared parameters.

</details>

**Follow-ups:**

- Do experts need to be on all features? (No; task-specific features into task-specific experts or towers is often the cheapest fix.)
- How do you serve 12 task heads within latency? (Heads are cheap; experts dominate; share the user-side computation per request.)

**Red flags:**

- Cannot write the gating equation.
- Chooses PLE "because it is newer".

#### Q12.5 — Back-of-envelope: how many conversions does a CVR model actually see?
`Level: Foundations` · `Type: Estimation` · `Time: ~10 min`

**Ask:** An ads platform serves 20 billion impressions a day. Average CTR is 1.5%, and post-click CVR is 2%. There are 2 million active campaigns and the conversion label uses a 7-day window. Estimate the daily positive counts for CTR and CVR, the per-campaign conversion rate of evidence, and what that implies for features, model architecture and evaluation.

**Listen for:**

- Clicks: $2\times 10^{10}\times 0.015 = 3\times 10^{8}$; conversions: $3\times 10^{8}\times 0.02 = 6\times 10^{6}$ per day.
- Per campaign, about 3 conversions a day on average, but heavy-tailed: the median campaign sees far fewer.
- Implications: shared representations, hierarchical/backoff features, multi-task transfer from clicks, and caution on per-campaign AUC or calibration claims.
- Labels for "today" are incomplete for a week, so the effective fresh positive count is smaller still.

<details markdown="1">
<summary>Model answer</summary>

Start with the funnel arithmetic.

$$
N_{\text{click}} = 2\times 10^{10}\times 0.015 = 3\times 10^{8}, \qquad N_{\text{conv}} = 3\times 10^{8}\times 0.02 = 6\times 10^{6}.
$$

So the CTR model has 300 million positives a day; the CVR model has 6 million, a factor of 50 fewer, and it trains only on the click space (300 million rows) instead of the full impression space. That is the data-sparsity half of the ESMM motivation made concrete.

Per campaign: $6\times 10^{6}/2\times 10^{6} = 3$ conversions per campaign per day on average. Conversion volume follows something like a power law, so perhaps the top 1% of campaigns produce half of all conversions and the median campaign sees zero to one per day. A campaign-ID embedding for the median campaign is therefore learned from a handful of positives a week. It will be noise unless you regularise hard or back off to coarser entities (advertiser, vertical, conversion type, landing-page domain).

Delay matters too. With a 7-day window and a typical delay distribution where perhaps 60% of conversions arrive in the first day, a model retrained daily on yesterday's clicks sees only about 60% of their eventual positives. If you wait for the full window, the freshest fully labelled data is a week old. Either way, the effective fresh positive rate is lower than 6 million a day.

What this implies:

- **Architecture:** share the bottom with CTR (shared-bottom, MMoE or ESMM-style) so CVR borrows representation from 50 times more click signal. Train CTCVR over impressions to escape selection bias.
- **Features:** prefer generalising features (advertiser vertical, price band, conversion type, historical smoothed CVR with Bayesian shrinkage) over raw high-cardinality IDs. For count features use something like $(c + \alpha\,\bar p)/(n + \alpha)$ shrinkage towards a prior.
- **Evaluation:** 6 million positives a day is plenty for global AUC, but a per-campaign calibration report needs aggregation: a campaign with 3 conversions a day has a relative standard error on its observed CVR of roughly $1/\sqrt{3}\approx 58\%$ daily. Evaluate calibration over weeks or over buckets of campaigns, not per campaign per day.
- **Bidding:** because pCVR feeds directly into the bid ($\text{bid}\times\text{pCTR}\times\text{pCVR}$), calibration error on small campaigns becomes spend error. Shrinkage towards priors is a business requirement, not only a modelling nicety.

The thing nobody tells you: the CVR "dataset" looks large in rows and is small in information. Design for the long tail of campaigns, because that is where both the variance and the advertiser complaints live.

</details>

**Follow-ups:**

- How many days of data do you need before a new campaign's observed CVR is within ±20% relative at 95% confidence? (Relative error is about $1.96/\sqrt{k}$ for $k$ conversions, so $k \ge 96$: about a month at 3 a day.)
- If the platform moves to optimising for purchases at 0.3% post-click, redo the numbers.
- What changes for a view-through conversion label?

**Red flags:**

- Arithmetic slips by orders of magnitude, or confuses CVR on impressions with CVR on clicks.
- Treats per-campaign daily CVR as a reliable metric.
- Ignores label delay when counting usable positives.

#### Q12.6 — Why multiplying pCTR by pCVR compounds calibration error
`Level: Foundations` · `Type: Concept | Math` · `Time: ~10 min`

**Ask:** The auction ranks by $\text{eCPM} = \text{bid}\times\widehat{\text{pCTR}}\times\widehat{\text{pCVR}}$ for conversion-optimised campaigns. Each model is individually "well calibrated" on its own validation set. Explain why the product can still be badly miscalibrated, and how you would measure and fix it.

**Listen for:**

- Relative errors add in log space: if each is off by a factor, the product is off by the product of factors.
- Calibration on average is not calibration conditionally; correlated errors across the two models do not cancel.
- pCVR is validated on clicked traffic but applied to all candidates in the auction, including ones that would rarely be clicked.
- Measure calibration of the product against impression-level conversions (CTCVR), sliced by the ranking score.
- Fixes: train or calibrate CTCVR directly, joint calibration layer, ESMM-style objective.

<details markdown="1">
<summary>Model answer</summary>

Write each prediction as truth times a multiplicative error: $\hat a = a\,e_1$ and $\hat b = b\,e_2$. Then

$$
\hat a\,\hat b = a\,b\,e_1 e_2, \qquad \log(\hat a \hat b) - \log(ab) = \log e_1 + \log e_2 .
$$

Log errors add. Two models each 10% high on a segment produce a 21% high product. Worse, "calibrated" usually means calibrated in aggregate: $E[\hat a] = E[a]$ over the validation set. That does not imply $E[\hat a\hat b] = E[ab]$, because

$$
E[\hat a \hat b] = E[\hat a]\,E[\hat b] + \text{Cov}(\hat a, \hat b),
$$

and the analogous expansion holds for the truth. If both models are over-confident on the same segments, for example on new advertisers or on users with sparse history, their errors are positively correlated and the product overshoots exactly where the auction is most sensitive.

There are three concrete reasons this bites in production.

1. **Different populations.** pCTR is calibrated on impressions; pCVR is calibrated on clicks. At serving, pCVR is evaluated on every candidate, including those with very low pCTR whose click population was never seen in training. Those are the sample-selection-bias regions where pCVR is least trustworthy.
2. **Selection by the auction.** The winners are the candidates with the largest $\hat a\hat b$, so they are enriched for positive errors (winner's curse). Calibration on random validation data overstates calibration on won impressions. Measured on delivered traffic, the product is systematically high.
3. **Conditional miscalibration.** Each model may be calibrated globally and by its own score bucket, but not by the other model's score bucket.

How to measure: log both predictions on served impressions and compute, over impressions, the ratio of $\sum \hat a\hat b$ to observed conversions, sliced by deciles of the product, by advertiser size, by conversion type and by the pCTR decile. A good report is a reliability diagram of the product against impression-level conversions, plus the same restricted to auction winners.

How to fix:

- Model CTCVR directly on the impression space, as ESMM does, so the quantity used for ranking is what gets supervised.
- Add a joint calibration stage, for example isotonic or a small piecewise-linear model on $(\log\hat a, \log\hat b, \text{segment})$, fitted against impression-level conversion labels.
- For winner's-curse bias, calibrate on delivered traffic or shrink uncertain predictions (lower confidence bound for new campaigns).
- Monitor the product, not just the components; alert on the ratio of predicted to observed conversions per advertiser over a rolling window long enough to absorb delay.

</details>

**Follow-ups:**

- Why does the winner's curse grow with the number of candidates in the auction?
- If you could calibrate only one model, which and why?
- How does label delay corrupt the observed/predicted ratio, and how do you correct for it?

**Red flags:**

- Assumes that two calibrated models multiply into a calibrated product.
- Validates pCVR only on clicked traffic and calls it done.
- Ignores that the auction selects on the errors.

### Depth

#### Q12.7 — Write the delayed-feedback likelihood
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Write the likelihood of Chapelle's delayed feedback model. Explain how an unconverted click contributes and what assumption is most likely wrong in practice.

**Listen for:**

- Joint model of conversion and delay; exponential delay with rate $\lambda(x)$.
- Converted: $p\lambda e^{-\lambda d}$; unconverted with elapsed $e$: $1-p+pe^{-\lambda e}$.
- Interpretation by elapsed time.
- Exponential is wrong: multimodal, heavy tails; use mixtures or piecewise hazards.
- Identifiability needs varied elapsed times; serve $p(C=1\mid x)$.

<details markdown="1">
<summary>Model answer</summary>

Let $C$ be eventual conversion, $D$ delay, $e_i$ elapsed time since click for example $i$ at training time, $p(x)=\sigma(w_c^\top x)$, $\lambda(x)=\exp(w_d^\top x)$, $D\mid C=1\sim\text{Exp}(\lambda(x))$. Observed label $Y_i=1$ if converted with $d_i\le e_i$.

$$
\log L = \sum_{i:Y_i=1}\Big[\log p(x_i) + \log\lambda(x_i) - \lambda(x_i)d_i\Big] + \sum_{i:Y_i=0}\log\Big[1-p(x_i)+p(x_i)e^{-\lambda(x_i)e_i}\Big].
$$

An unconverted click with $e_i\ll1/\lambda$ has $e^{-\lambda e_i}\approx1$, contributing $\log 1\approx0$: almost no information. With $e_i\gg1/\lambda$ it contributes $\log(1-p)$, a true negative. The model learns from both how many convert and when.

Wrong assumptions: delay is not exponential. Real distributions are multi-modal (immediate conversions plus a daily-cycle bump plus a long tail), and depend on advertiser and vertical. Use a mixture of exponentials, Weibull, or a discrete-time hazard model with time buckets. The DFM also assumes delay is independent of whether you observe it (no censoring other than elapsed time) and that the attribution window is infinite; with a finite window $W$, define $C$ as converting within $W$ and truncate. Non-convexity: fit with EM or directly with SGD in a neural parameterisation; initialise $p$ from a naive model.

</details>

**Follow-ups:**

- How do you parameterise this in a deep model? (Two heads on shared layers: conversion logit and log-rate or hazard per bucket.)
- What do you serve? (Only $p(C=1\mid x)$; the delay head is a nuisance model, though it is useful for pacing.)

**Red flags:**

- Treats all unconverted clicks as negatives "with a smaller weight" without a principled form.

#### Q12.8 — Fake negative weighting derivation
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** In streaming training, every click is ingested immediately as a negative, and re-ingested as a positive if it converts. Derive importance weights that make the training objective unbiased, and alternatively the post-hoc correction.

**Listen for:**

- General identity: weight $p(y\mid x)/b(y\mid x)$.
- $b(1\mid x)=p/(1+p)$, $b(0\mid x)=1/(1+p)$.
- Weights $1+p$ and $(1-p)(1+p)$.
- FNC: $p=b/(1-b)$.
- Weights need $p$ itself, estimated by the model; variance and stability issues.

<details markdown="1">
<summary>Model answer</summary>

For each click with true eventual conversion probability $p=p(x)$, the stream contains one negative copy always and one positive copy with probability $p$. So the observed distribution has $b(1\mid x)=\frac{p}{1+p}$ and $b(0\mid x)=\frac{1}{1+p}$.

Importance weighting: $\mathbb{E}_p[\ell]=\mathbb{E}_b[w\ell]$ with $w(x,y)=p(y\mid x)/b(y\mid x)$:

$$
w(x,1)=\frac{p}{p/(1+p)}=1+p,\qquad w(x,0)=\frac{1-p}{1/(1+p)}=(1-p)(1+p).
$$

Use the current model's $\hat p$ with stop-gradient. Since $p$ is small (a few percent), weights are close to 1; the positive weight slightly upweights positives and the negative weight slightly downweights negatives. Note the negative copy of an eventually-converting click is still trained on as a negative; the weighting corrects in expectation, not per example.

Alternative (fake negative calibration): train a plain classifier on the stream, which estimates $b=p/(1+p)$; at serving map $p=b/(1-b)$. Since $b<1/2$ for $p<1$, this is well-defined. FNC is simpler but the classifier's errors on $b$ get amplified near $b\to1/2$ (irrelevant at CVR rates).

Practical caveats: the method assumes every positive eventually arrives within the window and that its duplicate is inserted; if conversions arrive after the attribution window, they are true negatives. The model sees the positive late, so there is still a freshness lag for the positive signal. Relative to waiting a fixed window, FNW gives freshness at the cost of some noise; ES-DFM and DEFER refine it with a short wait and real-negative duplication.

</details>

**Follow-ups:**

- What happens with negative downsampling on top? (Weights compose; negative copies sampled at rate $w$ need $1/w$, or logit shift; be careful that duplicated positives are never downsampled.)
- How does DEFER change $b$? (Duplicates real negatives at window close so every example appears with its true label, and the feature distribution matches.)

**Red flags:**

- Gets $b(1\mid x)=p$.
- Unaware that the weights depend on the quantity being estimated.

#### Q12.9 — Uncertainty weighting, GradNorm, PCGrad
`Level: Senior` · `Type: Math | Concept` · `Time: ~15 min`

**Ask:** Derive what uncertainty weighting does to the effective task weights at optimum, contrast it with GradNorm and PCGrad, and tell me when you would use none of them.

**Listen for:**

- $\tfrac12 e^{-s}\mathcal{L}+\tfrac12 s$; optimum $e^{s}=\mathcal{L}$, weight $1/\mathcal{L}$.
- GradNorm balances gradient magnitudes by training rate.
- PCGrad projects conflicting gradients; cost of per-task gradients.
- Business weights versus optimisation weights; value model downstream.
- Fix loss scales and data issues first.

<details markdown="1">
<summary>Model answer</summary>

Uncertainty weighting: $\mathcal{L}_{\text{tot}}=\sum_t \tfrac12 e^{-s_t}\mathcal{L}_t+\tfrac12 s_t$. Derivative in $s_t$: $-\tfrac12 e^{-s_t}\mathcal{L}_t+\tfrac12 = 0 \Rightarrow e^{s_t}=\mathcal{L}_t$. The effective weight on $\mathcal{L}_t$ is $\tfrac12 e^{-s_t}=\frac{1}{2\mathcal{L}_t}$: each task contributes roughly equally, regardless of units. That is great for mixing a depth-regression loss with segmentation (its origin), but for a click task (BCE around 0.05) and a purchase task (BCE around 0.002), it upweights the purchase task 25x, which may or may not be what you want.

GradNorm: learn $w_t$ so that $\|\nabla_W w_t\mathcal{L}_t\|$ on the last shared layer approaches $\bar G\,r_t^\alpha$, where $r_t$ is the task's loss ratio $\mathcal{L}_t(\tau)/\mathcal{L}_t(0)$ divided by the mean ratio. Tasks that are learning slower get more gradient. Requires an extra gradient-norm computation per task on one layer; cheap-ish.

PCGrad: compute per-task gradients $g_t$ on shared parameters; when $g_i^\top g_j<0$, replace $g_i$ by its projection onto the normal plane of $g_j$; sum. Removes destructive interference. Needs $T$ gradients on the shared parameters: $T$ backward passes through the shared trunk or per-task hooks; at scale restrict to the dense shared layers, not embeddings.

When none: when the task weights are business decisions. If the value model is $V=\sum_t w_t\hat p_t$ with calibrated heads, the training loss weights only affect how well each head is learned, and you mostly want each head to be as good as it would be alone. Often the best approach is: normalise losses (e.g. per-task NE-style scaling), fix data issues (tasks defined on different subsets), use an architecture that reduces conflict (PLE, task-specific features), and tune a few weights for the heads that matter most. I adopt gradient methods only after measuring persistent negative cosine between task gradients on shared layers and a gap to single-task baselines.

</details>

**Follow-ups:**

- Why might uncertainty weighting destabilise a rare-event head? (Upweights it heavily early when its loss is tiny, overfitting.)
- How would you measure gradient conflict cheaply in production training? (Sample batches periodically, compute per-task grads on one shared layer, log cosine.)

**Red flags:**

- Treats any of these as a default to always use.
- Confuses loss weights with value-model weights.

#### Q12.10 — Diagnosing a seesaw
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** You add a "purchase" head to an MMoE model with click, add-to-cart and dwell-time heads. Purchase NE is good, but click NE drops 0.4% and dwell regresses. Diagnose and fix.

**Listen for:**

- Compare to single-task baselines and the pre-change model.
- Loss scale and data subset issues (purchase defined on clicked data only?).
- Gate collapse or expert hijacking; inspect gate distributions.
- Gradient conflict measurements.
- Fixes: PLE with task-specific experts, ESMM-style chaining, loss rescaling, stop-gradient from new head into shared layers, separate model.

<details markdown="1">
<summary>Model answer</summary>

Step 1: establish baselines. Click NE versus the old model and versus a click-only model on the same data. If the old model matched click-only, the new head is causing negative transfer.

Step 2: data definition. Is purchase trained on all impressions with label 0 for unclicked, or only on clicks? If only on clicks, the purchase loss is computed on a different subset, and its gradients on shared layers are focused on the clicked region; with a large weight it reshapes shared representations. ESMM-style chaining (purchase = click times post-click purchase) aligns its support with the other tasks.

Step 3: loss scale. Purchase positive rate is tiny; if someone upweighted it (or used uncertainty weighting) to make it learn, it dominates the shared gradient.

Step 4: routing. Inspect MMoE gates: if click and purchase now route to the same experts which purchase dominates, you have expert hijacking.

Step 5: gradient conflict. Cosine between click and purchase gradients on shared layers; persistent negatives confirm conflict.

Fixes, in order of cost: rescale the purchase loss; chain purchase through the funnel; give purchase task-specific experts (PLE) and keep shared experts; stop-gradient from the purchase head into some shared layers (purchase uses but does not modify them); PCGrad on shared dense layers; as a last resort, a separate purchase model, possibly distilling from the main one. Validate online: purchase heads affect value models, so also check the value-model ranking change, not just NE.

</details>

**Follow-ups:**

- When is a separate model the right answer? (When the task has a different serving path, very different data, or the org needs independent iteration.)
- How do you prevent the next new head from causing the same issue? (A gate: new heads must not regress existing heads beyond a threshold, enforced in CI-like offline eval.)

**Red flags:**

- Immediately reaches for a new architecture without checking data definitions.

#### Q12.11 — ESCM2 and the variance problem
`Level: Senior` · `Type: Math` · `Time: ~10 min`

**Ask:** Write the IPS-weighted CVR loss used in ESCM2-style methods. Show it is unbiased under which assumptions, and what you do about its variance.

**Listen for:**

- $\frac1N\sum_i \frac{y_i}{\hat p_{\text{ctr}}}\ell(z_i,\hat p_{\text{cvr}})$.
- Unbiased if propensity correct and clicking ignorable given $x$ (no unobserved confounders).
- Variance from small propensities; clipping, self-normalisation, doubly robust.
- Propensity model is itself the CTR model; its errors bias CVR.

<details markdown="1">
<summary>Model answer</summary>

Ideal risk: $R=\frac1N\sum_{i=1}^{N}\ell(z_i^\ast,\hat p_{\text{cvr}}(x_i))$ over all impressions, with $z_i^\ast$ the counterfactual conversion if clicked. We observe $z_i$ only when $y_i=1$.

$$
\hat R_{\text{IPS}}=\frac1N\sum_{i=1}^{N}\frac{y_i}{\hat p_{\text{ctr}}(x_i)}\ell\big(z_i,\hat p_{\text{cvr}}(x_i)\big).
$$

Taking expectation over $y_i$ given $x_i$ and $z_i^\ast$: $\mathbb{E}[y_i\mid x_i, z_i^\ast]=p_{\text{ctr}}(x_i)$ if clicking is independent of $z^\ast$ given $x$ (ignorability), so each term has expectation $\ell(z_i^\ast,\cdot)$ when $\hat p_{\text{ctr}}=p_{\text{ctr}}$. Hence unbiased under correct propensities and no unobserved confounding.

Variance: with CTR 1%, weights are about 100; for low-pCTR impressions that do get clicked, 1000s. Remedies: clip $\hat p_{\text{ctr}}$ from below (accept bias), self-normalised IPS (divide by $\sum_i y_i/\hat p_{\text{ctr}}$), doubly robust estimators that add an imputed error model $\hat e(x)$ for all impressions and correct it with IPS only on clicked ones, which reduces variance when imputation is decent. And the CTR model as propensity must be well calibrated: over-confident pCTR directly biases CVR.

</details>

**Follow-ups:**

- How would you test whether this helps in production? (Randomised slice or a holdout where some impressions are shown irrespective of pCTR, to evaluate CVR on non-selected regions.)

**Red flags:**

- Claims IPS removes all bias including unobserved confounding.

#### Q12.12 — Code the ESMM loss, numerically stable
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Write the training loss for an ESMM-style model in PyTorch. Inputs are CTR logits and CVR logits for a batch of impressions, a click label and a conversion label. Make it numerically stable for very small probabilities, then explain one subtle bug that commonly appears in real implementations.

**Listen for:**

- Loss = BCE(pCTR, click) + BCE(pCTR·pCVR, click·conv) over all impressions; no direct CVR loss.
- Computes the CTCVR log-probabilities in log space with `logsigmoid`, not by multiplying sigmoids then taking logs.
- Handles $\log(1-pq)$ stably, for example via `log1p(-exp(log_p + log_q))` with a clamp, or `log1mexp`.
- Notes label consistency: conversion without click must be zeroed or dropped.

<details markdown="1">
<summary>Model answer</summary>

Let $p = \sigma(z_c)$ be pCTR and $q = \sigma(z_v)$ be pCVR. ESMM supervises $p$ with the click label $y$ and $pq$ with the joint label $y\cdot c$ over the whole impression space:

$$
\mathcal{L} = -\sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big] - \sum_i \big[y_i c_i \log(p_i q_i) + (1-y_i c_i)\log(1-p_i q_i)\big].
$$

The naive implementation `bce(sigmoid(zc)*sigmoid(zv), y*c)` is unstable: with pCTR at 1e-3 and pCVR at 1e-3, the product is 1e-6, and float16 or bf16 training under- or overflows, while gradients through the clamped log become zero. Work in log space.

```python
import torch
import torch.nn.functional as F

def log1mexp(x):
    # log(1 - exp(x)) for x < 0, stable in both regimes
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))

def esmm_loss(z_ctr, z_cvr, click, conv, ctcvr_weight=1.0):
    click = click.float()
    joint = (click * conv.float())  # conversion without click is not a positive
    ctr_loss = F.binary_cross_entropy_with_logits(z_ctr, click)

    log_p = F.logsigmoid(z_ctr)
    log_q = F.logsigmoid(z_cvr)
    log_pq = log_p + log_q
    log_pq = torch.clamp(log_pq, max=-1e-7)   # keep strictly below 0
    log_1m_pq = log1mexp(log_pq)

    ctcvr_loss = -(joint * log_pq + (1 - joint) * log_1m_pq).mean()
    return ctr_loss + ctcvr_weight * ctcvr_loss
```

Why `log1mexp` has two branches: for $x$ near 0, $1-e^x$ is a small difference, so `-expm1(x)` is accurate; for very negative $x$, $e^x$ is tiny and `log1p(-exp(x))` is accurate. The switch at $\log 2$ is the standard choice.

Gradient check: with joint label $j = yc$, the CTCVR term gives $\partial \ell/\partial z_v = (pq - j)(1-q)/(1-pq)$ for both labels. On a non-clicked impression that is $pq(1-q)/(1-pq) \approx pq$, so the CVR tower does receive gradient from non-clicked traffic, but scaled by $p$; that is exactly the mechanism by which ESMM learns from the full space, and also why CVR on non-clicked traffic is only weakly identified.

Subtle bugs seen in practice:

- **Late conversions without a recorded click.** Logging joins can produce `conv=1, click=0` rows (view-through, or click deduplicated). If they are kept as joint positives, the loss demands $pq \to 1$ while $p \to 0$, which pushes $q$ above 1 in effect and blows up gradients. Mask or zero them, as above, and count them as a data-quality metric.
- **Using `mean` over different denominators.** If someone adds an auxiliary CVR loss on clicked rows only, its mean is over clicks while the others are over impressions; the effective weight changes with CTR and therefore with traffic mix. Use sums with explicit normalisation.
- **Detaching the wrong tensor.** Some implementations stop gradient into pCTR from the CTCVR term to "protect" CTR; that changes the model, so do it deliberately and say so.

</details>

**Follow-ups:**

- Extend the loss to three stages: impression to click to add-to-cart to purchase.
- How would you add label-delay correction (for example an FNW-style weight) to this loss?
- Why is CVR on non-clicked impressions weakly identified, and what does ESCM2 add?

**Red flags:**

- Supervises pCVR with BCE on all impressions using the conversion label (reintroduces bias the other way).
- Multiplies probabilities and calls `torch.log` with an epsilon, without noticing gradient death.
- Cannot write the gradient-carrying path from the CTCVR loss to the CVR tower.

#### Q12.13 — Debugging: long-consideration advertisers quietly lose delivery
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** After moving the CVR model from weekly to daily retraining, overall online metrics are neutral, but travel and automotive advertisers report a 15-25% drop in delivered conversions, while app-install advertisers are up slightly. Offline AUC improved. Find the cause and propose a fix.

**Listen for:**

- Hypothesis: label maturity. Daily retraining uses recent clicks whose conversions have not arrived; long-delay verticals are hit hardest.
- Evidence to pull: delay distribution per vertical, predicted/observed ratio by vertical computed on matured labels, and the share of training positives from the last 1-3 days.
- Why AUC hides it: ranking within a vertical is preserved; the bias is a per-vertical calibration shift, which AUC ignores.
- Why app installs win: auction share moves to verticals whose labels arrive fast.
- Fixes: delayed-feedback correction (FNW/FSIW/ES-DFM), maturity-aware training windows, per-vertical calibration on matured data.

<details markdown="1">
<summary>Model answer</summary>

The shape of the symptom says calibration, not ranking: offline AUC is up, the global metric is flat, and delivery has shifted between verticals. In an auction, a per-vertical multiplicative bias in pCVR moves budget between verticals without changing within-vertical order.

The most likely mechanism is label maturity. Let $F_v(t)$ be the fraction of eventual conversions for vertical $v$ observed $t$ days after the click. App installs convert within minutes, so $F_{\text{app}}(1)\approx 0.95$. Travel bookings can take a week or more, so perhaps $F_{\text{travel}}(1)\approx 0.4$ and $F_{\text{travel}}(3)\approx 0.7$. With weekly retraining on a window ending a week ago, most labels were mature. With daily retraining on data up to yesterday, a large share of the most recent (and, with recency weighting, most influential) clicks are labelled negative only because their conversions have not arrived. The model learns

$$
\hat q_v \approx q_v \cdot \bar F_v,
$$

where $\bar F_v$ is the maturity averaged over the training window, weighted by how much each day influences the model. For travel, $\bar F_v$ might fall from 0.95 to 0.8; for apps it stays near 1. Travel bids drop 15-20% relative to apps, and the auction gives their impressions to someone else.

How to confirm, in order:

1. Plot predicted/observed conversion ratio by vertical, evaluated on clicks at least 30 days old so labels are mature. Expect about 1.0 for apps and 0.75-0.85 for travel and autos, with the step change at the retraining switch.
2. Compute the delay CDF per vertical from conversion logs; check that the bias size matches $1-\bar F_v$.
3. Retrain once on the same data with labels frozen only for clicks older than the vertical's 95th-percentile delay; the bias should vanish.

Why AUC improved: fresher data genuinely helps ranking, and offline evaluation on the same immature labels cannot see the bias (both training and evaluation are short on the same positives).

Fixes, cheapest first:

- **Per-vertical or per-delay-bucket recalibration** on matured data. Quick and effective, but it lags.
- **Delayed-feedback weighting.** Duplicate the sample when the conversion arrives (FNW) or reweight with an estimated $P(\text{not yet converted}\mid \text{elapsed time})$ (FSIW, ES-DFM). This keeps freshness and corrects expectation.
- **Elapsed-time feature with serving at the window end.** Train with elapsed time since click as an input and serve with it set to the full window, so the model learns maturity explicitly.
- **Guardrail metric.** Add matured-label calibration by vertical to the launch checklist; a neutral global A/B test can hide a large redistribution between advertiser segments.

The thing nobody tells you: training cadence changes are label-definition changes. Any time the gap between click and training changes, the effective label changes with it.

</details>

**Follow-ups:**

- The A/B test was neutral on revenue. Why, and what metric should have caught this?
- How do you estimate the delay distribution without right-censoring bias?
- Would ESMM alone fix this? (No: it addresses selection bias, not delay.)

**Red flags:**

- Proposes rolling back to weekly training as the fix without diagnosing.
- Looks only at AUC or global calibration.
- Does not connect a pCVR bias to auction budget redistribution.

### Staff

#### Q12.14 — Designing a multi-objective value model
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** A feed ranker predicts click, like, share, comment, hide and expected watch time. Design the scoring function, explain how you choose its weights, and describe what breaks when one head becomes miscalibrated.

**Listen for:**

- Additive (exchange-rate) versus multiplicative (log-linear) fusion and their calibration sensitivity.
- Negative signals as penalties; units and normalisation of regression heads.
- Weight selection via online experiments, Bayesian optimisation, Pareto front with leadership choice.
- Monitoring each head's calibration; change management.
- Long-term metrics and proxy alignment (retention).

<details markdown="1">
<summary>Model answer</summary>

Scoring function, a common robust form:

$$
V = w_c\hat p_c + w_l\hat p_l + w_s\hat p_s + w_m\hat p_m - w_h\hat p_h + w_t\,g(\widehat{\text{watch}})
$$

where $g$ compresses watch time (e.g. $\log(1+t)$ or normalised by item duration to avoid favouring long videos). Each weight is an exchange rate in a common unit; writing it this way forces explicit decisions such as "one hide costs as much as 50 likes".

Alternative: $\log V = \sum_t \alpha_t\log\hat p_t$ (multiplicative). It is invariant to per-head constant miscalibration and naturally penalises items with near-zero probability of any positive outcome, but it is less interpretable and makes negative signals awkward (use $\log(1-\hat p_h)$).

Choosing weights: the weights trade off business metrics (time spent, sessions, creator-side metrics, negative feedback). I would (1) define a small set of online goal metrics and guardrails with leadership, (2) run a weight-sweep A/B or Bayesian optimisation over weights using a multi-arm experiment setup with many small cells, fitting a response surface for each metric, (3) present the Pareto front and let product leadership pick, (4) re-tune periodically. Offline counterfactual estimation with logged propensities helps narrow the search but is not reliable for large changes.

Miscalibration: with additive fusion, a 30% over-prediction in $\hat p_s$ is equivalent to increasing $w_s$ by 30%: the product silently changes. If it is slice-dependent (e.g. only for video), the ranking between formats shifts. Defences: per-head calibration monitoring by slice, calibration layers per head, alerting, and treating weight and calibration changes as launches requiring experiments. Multiplicative fusion is robust to global factors but still sensitive to slice-dependent ones.

Finally, proxies drift from goals: clicks are easy to raise and may hurt retention. Long-term holdouts and retention-correlated metrics keep the value model honest.

</details>

**Follow-ups:**

- How do you add a new objective (e.g. "creator diversity") without a six-month negotiation? (Small initial weight behind a flag, response-surface experiments, pre-agreed guardrails.)
- How would you learn the weights from long-term outcomes? (Regress long-term metric on short-term signals across experiments: surrogate index ideas.)

**Red flags:**

- Treats weights as hyperparameters tuned for offline AUC.
- No awareness that calibration errors change effective weights.

#### Q12.15 — Predicting purchase value with ZILN
`Level: Staff` · `Type: Math | Design` · `Time: ~15 min`

**Ask:** We want to bid on expected purchase value, not just conversion. Most users spend zero; spenders have a heavy-tailed distribution. Propose a loss, derive the point prediction, and say how you would evaluate it.

**Listen for:**

- Problems with MSE on raw and log targets.
- ZILN mixture, likelihood, $\mathbb{E}[y]=q e^{\mu+\sigma^2/2}$.
- Alternatives: two-part model (classifier plus regression on positives), Tweedie loss, quantile losses.
- Evaluation: decile calibration, normalized Gini, value-weighted metrics, per-advertiser.
- Bidding with expected value needs calibration in currency.

<details markdown="1">
<summary>Model answer</summary>

MSE on raw value: dominated by a few whales; high variance; predictions pulled toward outliers. MSE on $\log(1+y)$: predicts something like a geometric mean; $\exp$ of it underestimates the arithmetic mean, which is what a bid should use.

ZILN: outputs $q=\sigma(a)$, $\mu$, $\sigma=\text{softplus}(b)$. Likelihood

$$
p(y)=(1-q)\,\mathbb{1}[y=0] + q\,\frac{1}{y\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(\log y-\mu)^2}{2\sigma^2}\right)\mathbb{1}[y>0].
$$

Loss is the negative log-likelihood: BCE for the zero versus non-zero part plus a log-normal NLL on positives. Point prediction for expected value: $\mathbb{E}[y]=q\,\exp(\mu+\sigma^2/2)$. Note the $\sigma^2/2$ term: a model that is uncertain about a high-value segment predicts a higher mean, which is correct for risk-neutral bidding but means $\sigma$ must be well estimated (regularise it, bound it).

Alternatives: two-part (hurdle) models with separate classifier and log-normal regression trained on positives (equivalent if heads are separate, but sharing layers helps); Tweedie loss with power between 1 and 2 (compound Poisson-gamma, handles zeros natively, popular in insurance and in some ads systems).

Evaluation: decile chart of mean predicted versus mean actual value (calibration in currency), normalized Gini or a value-weighted ranking metric (how much of total value is in top-k% predictions), Spearman among spenders, and per-advertiser calibration since bids are per-advertiser. For bidding, check total predicted value versus realised value per campaign over windows.

</details>

**Follow-ups:**

- Value is delayed even more than conversion (repeat purchases over 30 days). What changes? (Survival-style or partial-observation models; early-signal features; predict 7-day then extrapolate.)
- How do outliers and fraud affect training? (Cap values or winsorise for training, monitor; fraudulent high-value conversions can hijack bids.)

**Red flags:**

- Uses $\exp(\hat\mu)$ as the mean.
- Evaluates only RMSE.

#### Q12.16 — Streaming CVR training with delayed feedback
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Design the training data pipeline and model updates for a CVR model in a continuously trained ads system. Conversions have a median delay of 2 hours, a 90th percentile of 2 days, and a 7-day attribution window. New campaigns must be optimised within hours.

**Listen for:**

- Explicit protocol choice: immediate negatives with duplication (FNW-style), short wait plus duplication (ES-DFM), real-negative duplication (DEFER).
- Importance weights or post-hoc correction consistent with the protocol.
- Matured-label calibration and evaluation on delayed windows.
- Join infrastructure, state size, exactly-once semantics.
- Per-advertiser delay heterogeneity; monitoring.

<details markdown="1">
<summary>Model answer</summary>

Protocol: wait a short window $w_0$ (e.g. 30 to 60 minutes) after the click, then emit the example with its label so far; this captures the "immediate" conversions and halves the fake-negative rate compared to zero wait. If a conversion arrives later (within 7 days), emit a duplicate positive. At window close (7 days) for clicks that never converted, emit a duplicate real negative (DEFER-style) so the long-run stream has every example with its true label and the feature distribution is preserved. Use importance weights derived for this protocol, with the auxiliary probability of conversion after $w_0$ estimated by a small delay model conditioned on advertiser, event type and vertical.

Infrastructure: a stateful stream join keyed by click ID with 7-day state (clicks per day times bytes: $10^8\times200\text{ B}\approx20$ GB per day, 140 GB total, fine for a sharded state store), with exactly-once or idempotent emission so duplicates are not themselves duplicated, and with feature snapshots logged at click time (never re-fetched at emission time).

Model: ESMM-style with CTR, CVR heads, delay head as auxiliary (also useful for pacing and reporting); continual training; weights computed with stop-gradient estimates.

Calibration and evaluation: evaluate on matured labels (clicks older than 7 days) for unbiased NE; monitor fresh calibration with a delay-corrected expected conversions curve: for clicks of age $a$, compare observed conversions with $\hat p\cdot F(a)$ where $F$ is the delay CDF. Calibration layer per event type and vertical retrained on matured plus correction.

Heterogeneity: some advertisers have very different delays (B2B leads versus app installs); the delay model must be conditional, and slow advertisers will be under-predicted by any protocol if the delay model is wrong for them. Monitor per-advertiser calibration on matured labels.

</details>

**Follow-ups:**

- How do you handle conversions that arrive via batch uploads days later? (They behave as very late positives; treat the source as a feature for delay; possibly separate pipeline.)
- What if the attribution window changes per advertiser? (Window as feature; true negative emission at the per-advertiser window close.)

**Red flags:**

- "Wait seven days, then train."
- Refetches features at label time.

#### Q12.17 — Uplift versus response modelling
`Level: Staff` · `Type: Concept | Math` · `Time: ~15 min`

**Ask:** A retailer says our conversion-optimised campaigns "find people who would have bought anyway". Explain the difference between response and uplift modelling, how you would estimate uplift, and how you would evaluate it.

**Listen for:**

- $\tau(x)$ definition; response models can target sure-things.
- Need for randomised treatment data; holdouts, ghost ads.
- S, T, X learners, transformed outcome derivation.
- Evaluation: Qini or uplift curves, no individual ground truth.
- Practical limits: small effects, variance, data volume, auction integration.

<details markdown="1">
<summary>Model answer</summary>

Response model: $P(Y=1\mid x, T=1)$, probability of converting when shown an ad. Uplift: $\tau(x)=P(Y=1\mid x,T=1)-P(Y=1\mid x,T=0)$. The classic four segments: persuadables (high $\tau$), sure things (high response, $\tau\approx0$), lost causes, and do-not-disturbs ($\tau<0$). Response-optimised campaigns over-target sure things, which look great on attributed conversions and add little incremental value.

Estimation requires randomisation: a holdout where eligible users are deliberately not shown the ad (ghost ads, where the auction is run and the would-be winner is recorded but a different ad is shown, or PSA controls). Then:

- T-learner: separate models on treated and control, subtract.
- S-learner: one model with $T$ as a feature.
- X-learner: impute effects using the opposite arm's model, then regress, combining with propensities.
- Transformed outcome: $Z=Y\big(\frac{T}{e}-\frac{1-T}{1-e}\big)$. Then $\mathbb{E}[Z\mid x]=e\cdot\frac{\mathbb{E}[Y\mid x,T=1]}{e}-(1-e)\cdot\frac{\mathbb{E}[Y\mid x,T=0]}{1-e}=\tau(x)$, so any regression on $Z$ estimates uplift (high variance).

Evaluation: rank users by predicted $\tau$, compute cumulative incremental conversions (treated minus scaled control) per decile: the uplift or Qini curve, area against random targeting.

Practical limits: incremental conversion rates are often a fraction of the baseline rate, so you need much larger samples than response models; control groups cost revenue; and integrating uplift into an auction (bidding on incremental value) changes pricing semantics and requires advertiser buy-in. A pragmatic path: use incrementality studies to calibrate per-segment multipliers on the response model, then move toward full uplift models where data supports it.

</details>

**Follow-ups:**

- Why is the T-learner often bad? (Difference of two noisy estimates; regularisation biases each separately.)
- How large a holdout? (Power analysis on incremental rate; often 5 to 10% of eligible users for weeks.)

**Red flags:**

- Thinks attributed conversions measure incrementality.

#### Q12.18 — Deep-funnel optimisation when the target event is rare
`Level: Staff` · `Type: Design | Trade-off` · `Time: ~20 min`

**Ask:** Advertisers want to optimise for "first purchase", which occurs at 0.2% of clicks and arrives with a median delay of four days. Shallow events (add-to-cart at 4%, checkout start at 1%) are dense and fast. Design the prediction and bidding approach. When do you optimise a proxy, when the deep event, and how do you handle a brand-new advertiser?

**Listen for:**

- Funnel factorisation: $P(\text{purchase}) = P(\text{ATC})\,P(\text{checkout}\mid\text{ATC})\,P(\text{purchase}\mid\text{checkout})$, each stage trained on its own denser data, ESMM-style.
- Proxy-target risk: shallow events can be gamed or decouple from purchase (Goodhart); proxy validity must be measured per advertiser.
- Data thresholds: deep optimisation needs some minimum conversions per week; fall back to a proxy or a blended target below it.
- Cold start: hierarchical priors from vertical and similar advertisers, exploration budget, and a learning phase with explicit bid dampening.
- Delay handling for the deep event.

<details markdown="1">
<summary>Model answer</summary>

**Back-of-envelope first.** An advertiser with 5,000 clicks a week gets 10 purchases a week but 200 add-to-carts. A per-advertiser purchase signal at 10 a week has a relative standard error near $1/\sqrt{10}\approx 32\%$; the add-to-cart signal at 200 has about 7%. Any design has to borrow strength.

**Factorise the funnel.** Model each conditional stage on the population where it is defined, and supervise the products over the full space as ESMM does:

$$
\hat P(\text{purchase}\mid x) = \hat p_{\text{ATC}}(x)\;\hat p_{\text{chk}\mid\text{ATC}}(x)\;\hat p_{\text{buy}\mid\text{chk}}(x).
$$

The early stages are dense and fast, so they carry most of the advertiser- and user-specific variation. The final conditional is a narrower quantity: given someone started checkout, will they pay? That depends heavily on things like price and payment friction, generalises across advertisers in a vertical, and can therefore be learned from pooled data. A shared-bottom or PLE backbone with one head per stage gives transfer; label consistency (purchase implies checkout implies ATC) should be enforced or at least monitored, because instrumentation often breaks it.

**Delay.** Purchase delay is four days median, so use a delayed-feedback method for the final stage (ES-DFM or FSIW style) while shallow stages are nearly real time. This is another reason to factorise: the freshness of the early stages is not held hostage by the slow label.

**Proxy or deep target.** Optimise the deep event directly only when two conditions hold: enough deep conversions to calibrate per advertiser (a common operating rule is about 50 per week), and the factorised model is calibrated on matured purchase labels for that advertiser. Below the threshold, bid on a blended value

$$
v = \lambda\,\hat P(\text{purchase}) + (1-\lambda)\,\kappa\,\hat P(\text{ATC}),
$$

where $\kappa$ is the advertiser's (shrunk) historical purchase-per-ATC ratio and $\lambda$ rises with data volume. Monitor proxy validity: the correlation between proxy-optimised traffic and purchases. Shallow events are easy to inflate (accidental add-to-cart, bot traffic, incentivised clicks), and an auction that pays for add-to-cart will find them.

**New advertiser.** Use hierarchical priors: the advertiser's stage rates start at the vertical and price-band means and update via Bayesian shrinkage as data arrives. Run a learning phase with a modest exploration budget and dampened bids (bid against a lower confidence bound so the winner's curse does not burn the budget). Graduate to deep-event bidding when the threshold is met, and tell the advertiser in the product why delivery is cautious at first.

**Evaluation.** Offline: per-stage calibration on matured labels, and purchase-level calibration by advertiser-size bucket. Online: advertiser-level A/B tests or budget-split experiments on cost per purchase, read after the attribution window closes, not after three days.

</details>

**Follow-ups:**

- An advertiser's add-to-cart rate doubles overnight while purchases are flat. What happened, and what does your system do automatically?
- How would you set $\lambda$ in a principled way?
- Should value (purchase amount) be added as a fourth stage? See [ZILN in this chapter](./12_cvr_and_multi_task_learning.md).

**Red flags:**

- Trains a single purchase classifier on clicks and stops there.
- Treats the proxy as a free lunch without measuring proxy validity.
- No plan for advertisers below the data threshold.

### Principal

#### Q12.19 — Governing the value model across an organisation
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Five product teams each own one or two prediction heads in the main feed ranker, and each lobbies to increase its weight in the value model. Launches are slow and contentious. Design the technical and organisational system for owning the value model.

**Listen for:**

- Separation of concerns: heads are owned by teams; the value function is owned centrally with a decision process.
- Common currency and goal metrics agreed with leadership; long-term metrics.
- Experimentation infrastructure for weight changes; Pareto reporting.
- Guardrails and calibration contracts on heads.
- Escalation and decision rights; cadence.

<details markdown="1">
<summary>Model answer</summary>

Principles: the value model encodes product strategy, so its owner must be accountable to product leadership; prediction heads are engineering artefacts with quality contracts.

Technical system:

1. **Head contracts**: every head declares its label definition, calibration target and monitoring. A head is "eligible" for the value model only when it meets calibration SLOs by slice. This stops weight fights disguised as model launches (miscalibration changes effective weights).
2. **Common currency**: express each head's contribution in a shared unit derived from a north-star metric (e.g. long-term engagement value), with exchange rates estimated from experiments (surrogate modelling of long-term outcomes from short-term signals).
3. **Weight-change experimentation**: a standing multi-cell experiment that continuously estimates the response surface of key metrics to weight changes; weight launches require Pareto evidence and guardrail compliance.
4. **Decision dashboard**: for any proposal, its position on the Pareto front with uncertainty.

Organisational system:

1. A small value-model council (product leadership plus the ranking lead) with decision rights and a fixed cadence (e.g. monthly), and published decisions with rationale.
2. Teams propose; the central team runs the experiment; the council decides. Disagreements escalate with data.
3. Long-term holdouts owned centrally to catch proxy drift.

Why: without it, every team optimises its local metric by inflating its head, the ranker drifts, and engineering velocity collapses into negotiation. With it, teams compete on head quality and evidence, which is the behaviour you want.

</details>

**Follow-ups:**

- How do you handle a head that is strategically important but has negative short-term metrics? (Explicit strategic weight with leadership sign-off and long-term measurement plan.)
- What if the long-term surrogate model is wrong? (Validate against long-term holdouts; refresh annually.)

**Red flags:**

- Purely technical answer (e.g. "use multi-objective optimisation") with no decision rights.

#### Q12.20 — Conversion signal loss
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Platform privacy changes mean that for a large share of traffic you will now receive conversions only as delayed, aggregated, noised reports with coarse values, and no user-level join. Your conversion-optimised ads business depends on pCVR. What is your multi-year technical strategy?

**Listen for:**

- Decompose: what signal remains (on-platform conversions, first-party server-side events with consent, aggregate reports).
- Learning from aggregate labels (label proportions), calibration to aggregates, modelled conversions.
- Shift toward on-platform signals and contextual and content features; transfer from consented traffic.
- Measurement: incrementality experiments and aggregate attribution; uncertainty.
- Privacy and policy compliance as a design constraint; advertiser trust.

<details markdown="1">
<summary>Model answer</summary>

First, map the new information structure: which conversions remain deterministic (on-platform purchases, consented first-party server-to-server events), which arrive as aggregates (counts per campaign and coarse bucket, delayed by a day or more, with noise added), and what is lost entirely.

Modelling strategy:

1. **Use deterministic signal where legitimate**: consented server-side events and on-platform conversions train a base pCVR model. This traffic is not representative, so treat it as a biased sample and correct.
2. **Learn from aggregates**: train with losses on aggregate counts, e.g. for a campaign-day bucket $B$ with reported count $K_B$, a Poisson or binomial likelihood on $\sum_{i\in B}\hat p_i$ (learning from label proportions). With noise of known distribution, include it in the likelihood. This supervises the model's calibration and coarse ranking across campaigns, not fine user-level ranking.
3. **Calibrate to aggregates**: a calibration layer that scales user-level predictions so campaign-level sums match aggregate reports, conditioned on campaign and context.
4. **Strengthen proxies**: invest in signals available on-platform: clicks, landing-page engagement, add-to-cart events on platform-hosted surfaces, content understanding of ads and products. Multi-task learning with these as auxiliary heads transfers to conversion.
5. **Modelled conversions for reporting**: estimate conversions for unobserved traffic with uncertainty, clearly labelled to advertisers.

Measurement: rely more on randomised incrementality experiments and aggregate geo or time-based experiments, which do not need user-level joins, to validate the system and calibrate.

Organisational: legal and privacy teams as design partners, not reviewers; transparent advertiser communication; a multi-year investment in on-platform commerce that makes conversions native. Expect a real, permanent loss in prediction quality on affected traffic; the goal is to minimise it and to keep pricing well calibrated so advertisers keep trusting the system.

</details>

**Follow-ups:**

- How do you evaluate a model trained on aggregates? (Aggregate-level NE and calibration on held-out buckets; user-level metrics only on consented traffic with bias caveats.)
- Would you build on-device models? (Possibly, with on-device attribution and federated aggregation; weigh complexity and policy.)

**Red flags:**

- Proposes fingerprinting or joining identities in ways that circumvent the privacy intent.
- Assumes nothing changes except data volume.

#### Q12.21 — Post-mortem: CVR over-prediction after a migration
`Level: Principal` · `Type: Strategy | Debugging` · `Time: ~20 min`

**Ask:** After migrating CVR training from daily batch with a 7-day wait to streaming with fake-negative weighting, revenue rose 4% in the A/B, the launch went to 100%, and two months later advertisers report cost per acquisition up 15%. Run the post-mortem.

**Listen for:**

- Over-prediction from a broken assumption in the weighting (missing duplicates, delay model wrong for some segments, attribution window mismatch).
- A/B measured revenue (which rises with over-prediction) not advertiser outcomes; matured-label evaluation missing.
- Auto-bidding feedback masks or delays detection.
- Actions: matured-label calibration monitoring, advertiser-outcome guardrails, launch criteria for pricing models.
- Organisational: who owns advertiser value metrics in ranking launches.

<details markdown="1">
<summary>Model answer</summary>

Most likely technical cause: the streaming model over-predicts pCVR for some segments. Candidates: duplicated positives are dropped for some conversion sources (batch uploads arriving after the stream's state TTL), so the weighting formula's assumptions fail; or the importance weights use a pCVR estimate that is itself biased upward, a self-reinforcing loop; or fake negatives are being downsampled while positives are not, double-counting a correction.

Why the A/B looked good: revenue rises mechanically when pCVR is inflated, because eCPM and prices go up. Without advertiser-outcome guardrails (CPA, ROAS on matured conversions), an over-predicting model wins. Matured labels arrive 7 days later, after the decision; and auto-bidders adjust bids over weeks, so damage shows up slowly as advertisers' CPA targets are missed and they react.

Detection gap: no calibration monitoring on matured labels by segment; no launch criterion requiring a matured-label readout; revenue as the primary launch metric for a pricing-affecting model.

Actions:

- Technical: matured-label calibration dashboards per advertiser segment and conversion source; daily recalibration using matured labels as a backstop; unit tests of the label pipeline (duplicate emission rates by source versus expected); simulation tests of the weighting under synthetic delays.
- Process: pricing-affecting models need advertiser-value guardrails and a matured-label hold period (e.g. 14 days at partial ramp) before full launch.
- Remediation: compute counterfactual spend with calibrated pCVR, credit affected advertisers, communicate.
- Organisational: assign an owner for advertiser value metrics in ranking launch reviews.

General lesson: in a marketplace, a model that over-predicts value looks like a revenue win in the short term; the long-term cost is trust. Launch metrics must include the counterparty's outcome.

</details>

**Follow-ups:**

- How would you have caught this before launch? (Offline replay with matured labels on a backtest month; synthetic delay injection.)

**Red flags:**

- Celebrates the revenue gain without questioning it.

## Case study / design exercise

**Prompt.** Design the conversion prediction stack for an e-commerce ads platform moving advertisers to optimised CPA bidding (advertiser sets a target cost per purchase; the platform bids per impression).

**Constraints and numbers.**

- 6B impressions per day, CTR 1.2%, post-click purchase rate 2.5% within a 7-day window.
- Delay: 50% of purchases within 1 hour, 85% within 1 day, the rest within 7 days.
- 2M active ads, 300k advertisers; long tail of small advertisers with under 10 conversions per week.
- Additional events available: add-to-cart, landing-page dwell, product views.
- Requirements: new campaigns optimised within hours; per-advertiser CPA within ±10% of target for large advertisers.

**Expected phases.**

1. Label definition and attribution.
2. Model structure (ESMM-style funnel, multi-task with auxiliary events, delay handling).
3. Training pipeline (streaming protocol, weights, calibration).
4. Sparsity strategy for small advertisers (hierarchical features, pooling across advertisers).
5. Evaluation and launch (matured labels, advertiser-level metrics, budget-split experiments).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Labels | Clear window, attribution, dedup decisions | Aligns with billing and advertiser measurement, plans for signal loss |
| Modelling | ESMM-style funnel plus auxiliary tasks with justification | Analyses bias and variance trade-offs of IPS/DR terms for this traffic |
| Delay | Streaming protocol with correct weights | Segment-aware delay models, matured-label backstop, failure analysis |
| Sparsity | Hierarchical features and shared embeddings | Explicit shrinkage design and cold-start exploration budget |
| Launch | A/B with CPA guardrails | Marketplace-aware experiments, advertiser-trust process |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Labels.** Purchase within 7 days of click, last-click attribution on platform, first purchase per click, value recorded separately. Matches billing reports.

**Volumes.** Clicks $\approx 7.2\times10^7$/day; purchases $\approx 1.8\times10^6$/day. A small advertiser gets maybe a handful per week: ID-level learning is hopeless for them.

**Model.** One network with shared embeddings and an MMoE or PLE trunk; heads: pCTR (all impressions), post-click add-to-cart, post-click purchase, chained as $\text{pCTCVR}=\text{pCTR}\cdot\text{pATC}\cdot\text{pPurchase}\mid\text{ATC}$ or simpler ESMM with ATC as auxiliary; a delay head (discrete hazard over 12 time buckets). Features: ad, advertiser, product category, price, landing-page quality, user history, context. Advertiser and product hierarchy embeddings provide shrinkage for sparse advertisers.

**Streaming protocol.** 1-hour wait captures about 50% of purchases; later conversions emitted as duplicate positives; real negatives duplicated at 7-day close; importance weights from the delay head with stop-gradient. Negative downsampling of impressions for the CTR task at 10% with logit correction; never downsample duplicates.

**Calibration.** Field-aware calibrator for pCTCVR per vertical and advertiser size, retrained daily on matured labels with a fresh correction term; per-advertiser realised CPA versus target as the operational metric (auto-bidder corrects residuals).

**Cold start.** Exploration budget for new campaigns (bid boosting with capped spend), hierarchical priors via advertiser and category features, and an early conversion proxy (ATC) whose head is denser.

**Evaluation.** Offline on matured labels: NE per head, calibration per advertiser decile. Online: budget-split experiment measuring advertiser CPA attainment, revenue, conversions per spend; staged ramp with a 14-day matured-label hold before 100%.

</details>

## Rapid-fire round

<details markdown="1">
<summary>Answers</summary>

1. **pCTCVR in terms of the towers?** $\text{pCTR}\times\text{pCVR}$, by the chain rule.
2. **Why not divide pCTCVR by pCTR?** Unstable for small pCTR and not bounded in $[0,1]$.
3. **Observed positive rate under fake-negative duplication?** $p/(1+p)$.
4. **FNW positive weight?** $1+p$.
5. **FNC inverse?** $p=b/(1-b)$.
6. **Unconverted-click likelihood in DFM?** $1-p+pe^{-\lambda e}$.
7. **Uncertainty weighting effective weight at optimum?** Proportional to $1/\mathcal{L}_t$.
8. **PCGrad projection?** $g_i-\frac{g_i^\top g_j}{\|g_j\|^2}g_j$ when $g_i^\top g_j<0$.
9. **Seesaw phenomenon?** Improving one task degrades another under shared representations; motivation for PLE.
10. **ZILN mean?** $q\,e^{\mu+\sigma^2/2}$.
11. **Which fusion is invariant to per-head constant miscalibration?** Multiplicative (log-linear).
12. **Transformed outcome for uplift?** $Y(T/e-(1-T)/(1-e))$ with $\mathbb{E}[Z\mid x]=\tau(x)$.
13. **Why do over-predicting CVR models win revenue A/Bs?** Inflated pCVR raises eCPM and prices.
14. **MMoE failure mode?** Gate collapse onto one expert.

</details>

## Preparation notes for candidates

- Before any modelling answer, state the label definition and which quantity the consumer needs (pCVR on clicks versus pCTCVR on impressions). Interviewers notice.
- Be able to derive: ESMM, the DFM likelihood, the general importance weight identity and the FNW weights, uncertainty weighting's optimum, ZILN's mean, the transformed-outcome identity. They are short and they are asked.
- Understand why revenue A/B wins can be harmful in marketplaces; practise telling a post-mortem story.
- Build: an MMoE on a public multi-task dataset (e.g. the Ali-CCP dataset released with ESMM, or census-income), then implement ESMM and a simulated delayed-feedback stream with FNW to see the bias and its correction.
- Common traps: evaluating pCVR only on clicked data, confusing loss weights with value weights, ignoring delay heterogeneity across advertisers, treating attributed conversions as incremental.
- Related chapters: [CTR prediction](./11_ctr_prediction.md), [Computational advertising](./15_computational_advertising.md), [Recommender systems end to end](./14_recommender_systems_end_to_end.md), [Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md).

## Further reading

- Ma et al., 2018, *Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate* — ESMM and the SSB and sparsity framing.
- Wang et al., 2022, *ESCM2: Entire Space Counterfactual Multi-Task Model for Post-Click Conversion Rate Estimation* — the critique of ESMM and IPS/DR regularisers.
- Chapelle, 2014, *Modeling Delayed Feedback in Display Advertising* — the DFM likelihood.
- Ktena et al., 2019, *Addressing Delayed Feedback for Continuous Training with Neural Networks in CTR prediction* — fake negative weighting and calibration.
- Yasui et al., 2020, *A Feedback Shift Correction in Predicting Conversion Rates under Delayed Feedback* — FSIW.
- Yang et al., 2021, *Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling* — ES-DFM.
- Gu et al., 2021, *Real Negatives Matter: Continuous Training with Real Negatives for Delayed Feedback Modeling* — DEFER.
- Ma et al., 2018, *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts* — MMoE.
- Tang et al., 2020, *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations* — PLE and the seesaw.
- Zhao et al., 2019, *Recommending What Video to Watch Next: A Multitask Ranking System* — MMoE plus shallow tower in production.
- Kendall et al., 2018, *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics* — uncertainty weighting.
- Chen et al., 2018, *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks*.
- Yu et al., 2020, *Gradient Surgery for Multi-Task Learning* — PCGrad.
- Sener and Koltun, 2018, *Multi-Task Learning as Multi-Objective Optimization* — MGDA and Pareto stationarity.
- Wang et al., 2019, *A Deep Probabilistic Model for Customer Lifetime Value Prediction* — ZILN.
- Künzel et al., 2019, *Metalearners for Estimating Heterogeneous Treatment Effects using Machine Learning* — S, T, X learners.
- Gutierrez and Gérardy, 2017, *Causal Inference and Uplift Modelling: A Review of the Literature* — accessible survey.
