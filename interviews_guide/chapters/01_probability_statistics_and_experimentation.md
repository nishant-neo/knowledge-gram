---
title: "01 - Probability, Statistics and Experimentation"
tags: [interviews, probability, statistics, ab-testing, experimentation, causal-inference, off-policy-evaluation, bandits]
---

# 01. Probability, statistics and experimentation

[Contents](../README.md) | [Previous: How to use this guide](./00_how_to_use_this_guide.md) | [Next: Linear algebra, optimization and information theory](./02_linear_algebra_optimization_and_information_theory.md)

> *A model you cannot measure is a rumour; a measurement you cannot trust is a rumour with a dashboard.*

## Why this matters at Staff and Principal level

Every ranking, retrieval and ads team eventually discovers that its real bottleneck is not modelling capacity but the ability to tell whether a change helped. At a few hundred million users, a 0.3% revenue lift is worth more than most teams' headcount, and it sits well inside the noise of a naive t-test. The engineer who can shrink variance by half with a pre-period covariate has effectively doubled the experimentation bandwidth of the whole organisation. That is a Staff-level contribution even though it involves no neural network.

This chapter tests whether a candidate thinks in distributions rather than point estimates. Senior candidates usually know the vocabulary: p-values, power, IPS, Thompson sampling. They plateau at the point where the textbook assumptions break: units are not independent (users generate many impressions), treatment leaks across arms (shared ad budgets, two-sided marketplaces), the logging policy is deterministic (so IPS weights are undefined), or the metric is a ratio (so the variance formula they memorised is wrong). Staff candidates recognise these failure modes before they bite. Principal candidates design the platform, the metric hierarchy and the decision process so that the organisation as a whole stops fooling itself.

The thing nobody tells you is that most experimentation disasters are not statistical subtleties; they are plumbing. A sample ratio mismatch caused by a bot filter applied after assignment, a logging change shipped inside the treatment, a cache that leaks treatment scores to control. A strong candidate treats the experiment as a system with failure modes, not as a formula.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Depth of mechanism | Computes sample size, knows CUPED exists, can define IPS | Derives CUPED and the delta method, knows when IPS variance explodes and how DR fixes it | Explains which estimator assumptions fail for a given product surface and what that does to decisions |
| Trade-off reasoning | Picks a test and runs it | Chooses unit of randomisation, metric, and duration given interference and novelty | Sets the organisation's risk posture: false discovery tolerance, guardrails, long-term holdouts |
| Scope | One experiment | A team's experimentation practice, interleaving and OPE pipelines | Company-wide experimentation platform and metric hierarchy across search, recs and ads |
| Production judgement | Trusts the dashboard | Checks SRM, logging parity, pre-period AA, novelty curves before reading results | Builds automatic trust checks into the platform and post-mortems shipped false wins |
| Influence | Reports results | Pushes back on peeking and HARKing with alternatives | Changes how leadership makes launch decisions; aligns finance, product and science on one decision framework |

## Primer: what you must own

This primer covers the probability and statistics that sit under every launch decision in search, recommendation and ads: reasoning with base rates, shrinking noisy estimates, calibrating predictions, running trustworthy A/B tests, comparing rankers with interleaving, evaluating policies from logged data, and exploring with bandits. It is organised in four parts: probability tools (Sections 1 to 5), A/B testing at scale (Sections 6 to 14), ranker-specific evaluation and bandits (Sections 15 to 18), and finally how Bayesian and frequentist thinking fit together (Section 19). Each section opens with the idea in one sentence, builds intuition with a small worked example, and only then introduces the formula, with every symbol defined where it appears. If a formula feels dense, read the plain-language explanation around it first.

### 1. Bayes' rule and base rates

**The idea in one sentence.** How much you should believe a flag depends not only on how accurate the detector is, but also on how rare the thing it detects is.

**Building intuition.** Imagine a click-fraud detector that catches 99% of fraudulent clicks (its recall) and wrongly flags only 1% of legitimate clicks (its false-positive rate). That sounds excellent. Now run it on traffic where only 0.1% of clicks are actually fraudulent.

Take one million clicks and follow them through the detector:

- 0.1% of them, 1,000 clicks, are fraudulent. The detector flags 99% of these: 990 clicks.
- The other 999,000 clicks are legitimate. The detector wrongly flags 1% of these: 9,990 clicks.
- In total 10,980 clicks are flagged, and only 990 of them are fraud.

So the chance that a flagged click is really fraud is $990 / 10{,}980 \approx 9\%$. More than nine out of ten flags are false alarms, even though the detector is "99% accurate".

The diagram below traces the same million clicks through the detector.

```mermaid
flowchart LR
    A[1,000,000 clicks] --> B[1,000 fraudulent]
    A --> C[999,000 legitimate]
    B -->|99 percent flagged| D[990 true flags]
    C -->|1 percent flagged| E[9,990 false flags]
    D --> F[10,980 flagged in total]
    E --> F
    F --> G[Only about 9 percent are fraud]
```

**The formula.** Bayes' rule writes this counting argument in general form. For a hypothesis $H$ (for example "this click is fraud") and evidence $E$ (for example "the detector flagged it"):

$$
P(H \mid E) = \frac{P(E \mid H)\,P(H)}{P(E \mid H)\,P(H) + P(E \mid \neg H)\,P(\neg H)}.
$$

Here $P(H)$ is the **prior**, how common the hypothesis is before seeing evidence; $P(E \mid H)$ is the probability of the evidence when the hypothesis is true (the recall); $P(E \mid \neg H)$ is the probability of the evidence when the hypothesis is false (the false-positive rate); $\neg H$ means "not $H$"; and $P(H \mid E)$ is the **posterior**, what we should believe after seeing the evidence.

Plugging in the fraud numbers: $P(E \mid H)\,P(H) = 0.99 \times 0.001 = 0.00099$ and $P(E \mid \neg H)\,P(\neg H) = 0.01 \times 0.999 = 0.00999$, so

$$
P(\text{fraud} \mid \text{flag}) = \frac{0.00099}{0.00099 + 0.00999} \approx 9\%.
$$

**Why it matters in practice.** In ads and trust work the prior $P(H)$ is tiny: fraud, conversions and rare intents are all uncommon events. So even an accurate classifier yields a low posterior. The lesson to say out loud in an interview is that **precision is a property of the classifier *and* the population**. The same model will show very different precision on a high-fraud traffic source than on a clean one, and a precision number quoted without the base rate is meaningless.

**A common confusion.** People often read "99% recall" as "99% of flags are right". Recall is $P(\text{flag} \mid \text{fraud})$; what the business usually wants is $P(\text{fraud} \mid \text{flag})$. Bayes' rule is the bridge between the two, and the prior is what makes them differ.

### 2. Conditional expectation and the law of total variance

**The idea in one sentence.** You can split the variation in any metric into the part explained by some grouping variable and the part left over within groups, and that split explains both variance reduction and why clustered data is noisier than it looks.

**Building intuition.** Suppose daily watch time $Y$ comes from two equally common kinds of users. Light users average 10 minutes, heavy users average 30 minutes, and within each group the variance is 4 (a standard deviation of 2 minutes).

- **Variance within groups.** Inside each group the spread is 4, so the average within-group variance is 4.
- **Variance between groups.** The group means, 10 and 30, sit 10 minutes either side of the overall mean of 20. Their variance is $10^2 = 100$.
- **Total variance.** $4 + 100 = 104$.

Almost all of the variation comes from *which kind of user* you sampled, not from day-to-day noise. If you knew each user's type, the noise left to estimate would be just 4 instead of 104.

**The formulas.** The **tower rule** (also called the law of iterated expectations) says

$$
\mathbb{E}[Y] = \mathbb{E}[\mathbb{E}[Y \mid X]].
$$

Here $X$ is any variable you can condition on (user type, country, last week's activity), $\mathbb{E}[Y \mid X]$ is the average of $Y$ within the group defined by $X$, and the outer $\mathbb{E}$ averages those group means over the distribution of $X$. In words: the overall average is the average of the group averages. In the example, $\mathbb{E}[Y] = 0.5 \times 10 + 0.5 \times 30 = 20$.

The **law of total variance** is the matching statement for spread:

$$
\mathrm{Var}(Y) = \mathbb{E}[\mathrm{Var}(Y \mid X)] + \mathrm{Var}(\mathbb{E}[Y \mid X]).
$$

Here $\mathrm{Var}(Y \mid X)$ is the variance of $Y$ inside one group, so $\mathbb{E}[\mathrm{Var}(Y \mid X)]$ is the average within-group variance (4 in the example), and $\mathrm{Var}(\mathbb{E}[Y \mid X])$ is the variance of the group means (100 in the example).

The diagram shows the split.

```mermaid
flowchart LR
    A[Total variance of Y: 104] --> B[Within-group part: 4]
    A --> C[Between-group part: 100]
    B --> D[Left to estimate after using X]
    C --> E[Removed if X is known, as in CUPED]
    C --> F[Does not shrink with more impressions per user]
```

**Why it matters in practice: variance reduction.** The second identity is the backbone of variance reduction. If a covariate $X$ explains part of $Y$, the residual $\mathbb{E}[\mathrm{Var}(Y \mid X)]$ is all that remains to be estimated. CUPED (Section 8) is exactly this idea applied to A/B tests, with last period's metric playing the role of $X$.

**Why it matters in practice: clustered data.** The same identity explains why clustered data (many impressions per user) has higher variance than the i.i.d. formula suggests. "i.i.d." means independent and identically distributed, the assumption that every row is a fresh, independent draw. Let $X$ be the user. The between-user term $\mathrm{Var}(\mathbb{E}[Y \mid \text{user}])$ does not shrink with more impressions per user: showing a heavy user a thousand more impressions tells you more about that user, but nothing about the next user. Only adding more *users* shrinks it. Section 9 turns this into the delta method.

### 3. Estimators: bias, variance and consistency

**The idea in one sentence.** A good estimator is one with small total error, and that error is the sum of a systematic part (bias squared) and a random part (variance), so a slightly biased but much steadier estimator often wins.

**Building intuition.** Think of two archers. The first aims at the bullseye on average but scatters arrows widely. The second aims a little left of centre but groups arrows tightly. Over many shots the second archer is usually closer to the bullseye.

With numbers: estimator A is unbiased with variance 0.04, so its mean squared error is $0 + 0.04 = 0.04$. Estimator B has bias 0.05 and variance 0.01, so its error is $0.05^2 + 0.01 = 0.0025 + 0.01 = 0.0125$. B is about three times more accurate despite being biased.

**The formula.** For an estimator $\hat\theta$ of a true quantity $\theta$:

$$
\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}.
$$

Here $\mathrm{MSE} = \mathbb{E}[(\hat\theta - \theta)^2]$ is the mean squared error, $\mathrm{Bias} = \mathbb{E}[\hat\theta] - \theta$ is how far off the estimator is on average, and $\mathrm{Var} = \mathbb{E}[(\hat\theta - \mathbb{E}[\hat\theta])^2]$ is how much it wobbles from sample to sample.

**Unbiasedness is overrated.** Two examples recur across this book:

- **SNIPS is biased but usually beats IPS on MSE.** Both estimate how a new policy would perform from logged data (Section 16). SNIPS accepts a small bias in exchange for much lower variance.
- **Shrunk CTR estimates are biased but rank cold items better.** Pulling a new item's click-through rate toward the category average (Section 4) introduces bias but removes the wild swings that come from tiny samples.

**Consistency versus finite-sample behaviour.** An estimator is **consistent** if it converges to the true value as the sample size $n$ grows ($n\to\infty$). Consistency matters more than finite-sample unbiasedness for estimators you run on billions of rows, because at that scale both bias that vanishes with $n$ and variance are negligible. Finite-sample variance matters more for the long tail, where $n$ is 20 and a single click swings the estimate enormously.

| Regime | Typical $n$ | What dominates error | What to prefer |
| --- | --- | --- | --- |
| Head items, global metrics | Billions of rows | Usually nothing; both terms tiny | Any consistent estimator |
| Long-tail items, rare segments | Around 20 | Variance | Shrinkage, self-normalisation, clipping |

### 4. MLE, MAP and Beta-Binomial shrinkage

**The idea in one sentence.** Maximum likelihood trusts the data alone, while maximum a posteriori blends the data with a prior belief, and for click-through rates that blend is a simple formula that tames tiny samples.

**Building intuition.** A brand-new item gets 3 clicks in 20 impressions. Taken at face value its click-through rate (CTR) is 15%, about seven times the 2% typical of its category. Would you really rank it above an established item with a 5% CTR over a million impressions? Almost certainly not: 3 clicks could easily be luck. What you want is an estimate that starts near the category average and moves toward the item's own rate only as evidence accumulates.

**MLE and MAP.** **Maximum likelihood estimation (MLE)** picks the parameter $\theta$ that makes the observed data most probable: it maximises $\log p(\mathcal{D}\mid\theta)$. **Maximum a posteriori (MAP)** estimation adds a prior: it maximises $\log p(\mathcal{D}\mid\theta) + \log p(\theta)$. Here $\mathcal{D}$ is the observed data, $p(\mathcal{D}\mid\theta)$ is the likelihood of that data under parameter $\theta$, and $p(\theta)$ is the prior, how plausible each $\theta$ was before seeing data.

This connects directly to regularisation you already know. A Gaussian prior on model weights adds a term proportional to $-\lVert\theta\rVert_2^2$ to the objective, which is **L2 regularisation**. A Laplace prior adds a term proportional to $-\lVert\theta\rVert_1$, which is **L1 regularisation**. Regularisation is MAP with a particular prior.

**The Beta-Binomial formula.** For a Bernoulli CTR (each impression is a click or not, with unknown probability $p$), the convenient prior is a Beta distribution, because it is **conjugate**: the posterior is again a Beta, so updating is just arithmetic. Start with prior $\mathrm{Beta}(\alpha,\beta)$ and observe $c$ clicks in $n$ impressions:

$$
\text{posterior} = \mathrm{Beta}(\alpha + c,\ \beta + n - c), \qquad \mathbb{E}[p \mid \mathcal{D}] = \frac{\alpha + c}{\alpha + \beta + n}.
$$

Here $\alpha$ behaves like a count of "pseudo-clicks" and $\beta$ like a count of "pseudo-non-clicks" seen before any real data. The prior mean is $\alpha/(\alpha+\beta)$, and the prior **strength** $\alpha+\beta$ says how many impressions' worth of evidence the prior is worth.

**Worked example.** Take prior mean 2% and strength $\alpha+\beta = 500$, so $\alpha=10$ and $\beta=490$.

| Item | Clicks $c$ | Impressions $n$ | MLE $c/n$ | Posterior mean $(\alpha+c)/(\alpha+\beta+n)$ |
| --- | --- | --- | --- | --- |
| New item | 3 | 20 | 15% | $13/520 = 2.5\%$ |
| Established item | 300 | 2,000 | 15% | $310/2{,}500 = 12.4\%$ |

The new item, with the same 15% raw CTR, is pulled almost all the way to the prior because 20 impressions are small next to the prior's 500. The established item keeps most of its signal because 2,000 impressions outweigh the prior. The estimate moves smoothly from prior to data as evidence grows. This is the single most useful formula in cold-start ranking.

The diagram shows how the pieces combine.

```mermaid
flowchart LR
    A[Population of items in a category] -->|fit alpha and beta| B[Prior Beta: 10, 490]
    C[Item data: 3 clicks in 20] --> D[Posterior Beta: 13, 507]
    B --> D
    D --> E[Shrunk CTR 2.5 percent used for ranking]
```

**Where the prior comes from.** You rarely know $\alpha$ and $\beta$ in advance. **Empirical Bayes** fits them from the population of items itself, either by the **method of moments** (choose $\alpha,\beta$ so the Beta's mean and variance match the observed spread of item CTRs, after removing binomial noise) or by maximising the **marginal likelihood** of all items' click counts. Ideally fit a separate prior per category, since a 2% prior suits one category and not another.

**A common confusion.** Shrinkage does not mean "the model distrusts new items forever". The prior's influence fades in proportion to $n/(\alpha+\beta+n)$, so after a few thousand impressions the data dominates.

### 5. Calibration and the downsampling correction

**The idea in one sentence.** A model is calibrated when its predicted probabilities match observed frequencies, and anything that multiplies or adds predictions (auctions, blending, pacing) needs that, not just a correct ordering.

**Building intuition.** A weather forecaster who says "70% chance of rain" on 100 days is calibrated if it rains on about 70 of them. A click model is the same: among all impressions where it predicts 3%, about 3% should be clicked.

Now consider an ad auction that ranks by bid times predicted CTR. Advertiser A bids 2 dollars with predicted CTR 4%; advertiser B bids 1 dollar with predicted CTR 6%. Expected values per impression are 0.08 and 0.06 dollars, so A wins. If the model systematically overpredicts A's kind of ad by 50% (true CTR 2.7%), A's true value is about 0.053 dollars and B should have won. The model ranked ads within each advertiser correctly, but because the auction multiplies probabilities by money, the mis-scaling changed who won and what they paid.

**The definition.** A model is calibrated if

$$
P(Y=1 \mid \hat p = q) = q.
$$

Here $\hat p$ is the model's predicted probability, $q$ is any particular value it can output, and $Y$ is the actual outcome (1 for click). In words: among examples where the model says $q$, the positive rate is $q$.

**Who needs it.** Ranking needs only order: any monotone distortion of the scores leaves the ranking unchanged. Auctions, bid shading, multi-objective blending and budget pacing need calibrated probabilities because they multiply and add them.

**How to measure it.**

- **Reliability diagram**: bucket predictions (for example 0 to 1%, 1 to 2%, and so on), and plot the mean prediction against the observed positive rate per bucket. A calibrated model lies on the diagonal.
- **Expected Calibration Error (ECE)**: the average gap between predicted and observed rate across buckets, weighted by how many examples fall in each bucket.
- **The simple ratio** $\sum \hat p / \sum y$, sliced by segment (country, device, ad format). If a segment has 1,200 predicted clicks and 1,000 actual clicks, the ratio is 1.2 and the model overpredicts there by 20%. This catches problems that a single global number hides.

**How to fix it.** Three standard post-hoc methods, all fitted on held-out data:

| Method | What it does | Strengths | Weaknesses |
| --- | --- | --- | --- |
| Platt scaling | Fits a logistic regression on the model's logit | Two parameters, stable with little data | Can only fix an S-shaped distortion |
| Isotonic regression | Fits any monotone step function from score to probability | Very flexible | Data-hungry, piecewise constant output |
| Temperature scaling | Divides the logit by one learned constant before the sigmoid or softmax | One parameter, preserves order | Fixes only over- or under-confidence |

**Negative downsampling and its correction.** Click data is mostly negatives, so pipelines often keep every positive but only a fraction $w$ of negatives. This saves compute but shifts the base rate the model learns. Keeping only a fraction $w$ of negatives multiplies the odds by $1/w$. The correction back to the true distribution is

$$
p = \frac{w\,p'}{w\,p' + 1 - p'},
$$

where $p'$ is the model's prediction on the downsampled distribution, $w$ is the fraction of negatives kept, and $p$ is the corrected probability on the original distribution.

**Where the formula comes from.** Odds are $p/(1-p)$. Downsampling multiplies the number of negatives by $w$ and leaves positives alone, so it multiplies the odds by $1/w$: the downsampled odds are $p'/(1-p') = (1/w)\,p/(1-p)$. Solve for $p$: true odds are $w\,p'/(1-p')$, and converting odds $o$ back to a probability with $p = o/(1+o)$ gives $p = w p' / (1 - p' + w p')$, the formula above.

**Worked example.** The true CTR is 1% and we keep $w = 0.1$ of negatives. Per 100 original impressions we keep 1 positive and $99 \times 0.1 = 9.9$ negatives, so the model learns $p' = 1/10.9 \approx 0.0917$. The odds went from $1/99 \approx 0.0101$ to $1/9.9 \approx 0.101$, ten times larger, as predicted. Applying the correction: $w p' = 0.00917$, and $p = 0.00917 / (0.00917 + 0.9083) \approx 0.0100$. We recover the true 1%.

The diagram shows where calibration sits in a serving pipeline.

```mermaid
flowchart LR
    A[Training data] -->|keep fraction w of negatives| B[Downsampled data]
    B --> C[Model predicts p prime]
    C --> D[Downsampling correction]
    D --> E[Calibration layer: Platt, isotonic or temperature]
    E --> F[Calibrated p]
    F --> G[Auction, blending, pacing]
```

**Why it matters in practice.** Calibration is checked per segment, not just globally. A model can be perfectly calibrated overall while overpredicting on mobile and underpredicting on desktop, and the auction will feel both errors. See [Chapter 11](./11_ctr_prediction.md) for calibration in CTR models.

### 6. The basic A/B test

**The idea in one sentence.** An A/B test compares the average metric in a randomly chosen treatment group with that in a control group, and asks whether the gap is larger than random noise would plausibly produce.

**Building intuition.** Randomly split users into two groups. Control sees the current product; treatment sees the change. Because assignment is random, the only systematic difference between the groups is the change, so any difference in average outcome beyond noise is caused by it.

Worked example: each arm has 1,000,000 users. Revenue per user has a standard deviation of 50 dollars in both arms. Treatment averages 0.15 dollars more per user. The standard error of the difference is $\sqrt{50^2/10^6 + 50^2/10^6} = \sqrt{0.005} \approx 0.0707$ dollars. The observed difference is $0.15/0.0707 \approx 2.12$ standard errors from zero, which gives a two-sided p-value of about 0.034. Under the usual 0.05 threshold, that is significant.

**The formulas.** The estimated effect is

$$
\hat\Delta = \bar Y_T - \bar Y_C,
$$

with standard error

$$
\mathrm{SE} = \sqrt{\sigma_T^2/n_T + \sigma_C^2/n_C}.
$$

Here $\bar Y_T$ and $\bar Y_C$ are the average metric in treatment and control, $\sigma_T^2$ and $\sigma_C^2$ are the variances of the metric in each arm, and $n_T$ and $n_C$ are the numbers of units in each arm. Under the null hypothesis of no effect, $\hat\Delta/\mathrm{SE}$ is approximately standard normal by the **central limit theorem (CLT)**, which says averages of many independent values are close to normally distributed whatever the shape of the individual values.

**Heavy tails are the real problem.** With billions of rows the CLT is rarely the problem; heavy tails (revenue, watch time) are. One whale spending 100,000 dollars can move a revenue average more than the treatment does, and blow up the variance. The standard fix is to **winsorise** or **cap** at a high percentile, for example replacing every value above the 99.9th percentile with that percentile, and to **pre-register the cap**: choose it before seeing results, so the cap cannot be tuned to manufacture significance.

The diagram shows the flow of one test.

```mermaid
flowchart LR
    A[Users] -->|random hash| B[Control]
    A -->|random hash| C[Treatment]
    B --> D[Metric per user, capped]
    C --> E[Metric per user, capped]
    D --> F[Difference and standard error]
    E --> F
    F --> G[z-score and p-value]
```

### 7. Power and minimum detectable effect

**The idea in one sentence.** Before running a test, compute how many users you need so that a real effect of the size you care about would very likely show up as significant.

**Building intuition.** Detecting a tiny effect in a noisy metric is like hearing a whisper in a loud room: you need many repetitions. Power analysis tells you how many. The smallest effect a test can reliably detect is its **minimum detectable effect (MDE)**.

**The formula.** With equal arms of size $n$, two-sided significance level $\alpha$ and power $1-\beta$:

$$
n = \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{\delta^2}.
$$

Here $n$ is the number of units per arm, $\sigma^2$ is the variance of the metric per unit, $\delta$ is the absolute effect you want to detect (the MDE), $\alpha$ is the false-positive rate you accept, $1-\beta$ is the probability of detecting a true effect of size $\delta$ (the power), and $z_q$ is the $q$-quantile of the standard normal distribution.

**The rule of 16.** For $\alpha = 0.05$ and power 80%, $z_{0.975} = 1.96$ and $z_{0.80} = 0.84$, so $(1.96 + 0.84)^2 \approx 7.84$ and $n \approx 16\sigma^2/\delta^2$ per arm. This is the "rule of 16", worth memorising for quick estimates in an interview.

**Worked example.** Impression-level CTR $p = 5\%$ has variance $\sigma^2 = p(1-p) = 0.0475$. A relative MDE of 1% means $\delta = 0.05 \times 0.01 = 0.0005$:

$$
n = \frac{2 \times 7.84 \times 0.0475}{0.0005^2} \approx 2.98 \times 10^6 \text{ per arm}.
$$

**Why that number is wrong in practice.** It treats impressions as independent, and they are not: the same user generates many impressions, and their clicks are correlated (Section 2). The correct unit is the user, which leads to the delta method in Section 9 and a larger required sample.

**MDE scales as $1/\sqrt{n}$.** Rearranging the formula, $\delta \propto \sigma/\sqrt{n}$. Halving the MDE requires four times the traffic: about 11.9 million per arm instead of 2.98 million in the example. Equivalently, halving the variance $\sigma^2$ halves the required traffic. That is why variance reduction is worth so much.

The levers on required sample size are shown below.

```mermaid
flowchart LR
    A[Required users per arm] --> B[Larger when variance is high]
    A --> C[Four times larger when MDE halves]
    A --> D[Larger for stricter alpha or higher power]
    B --> E[Cut variance: CUPED, capping]
    C --> F[Choose an MDE that matters to the business]
```

### 8. CUPED and CUPAC: variance reduction with pre-experiment data

**The idea in one sentence.** Subtract from each user's metric the part that was predictable from before the experiment started, and the noise drops while the treatment effect stays the same.

**Building intuition.** Some users are heavy clickers and some are light, and that difference dominates the variance of any engagement metric (Section 2). But we already know roughly who is heavy from last month's data. If a user clicked a lot last month, we expect them to click a lot this month regardless of treatment. Adjusting for that expectation removes noise that has nothing to do with the experiment.

Small example: the adjustment coefficient is $\theta = 0.8$ and the average pre-period value is 10. A user with pre-period value $X = 12$ and in-experiment value $Y = 15$ gets the adjusted value $15 - 0.8 \times (12 - 10) = 13.4$. A user with $X = 8$ and $Y = 9$ gets $9 - 0.8 \times (8 - 10) = 10.6$. The adjusted values are closer together than the raw ones because the predictable part has been removed.

**The formula.** Given a pre-experiment covariate $X$ (typically the same metric in the pre-period), define

$$
Y^{\text{cv}} = Y - \theta\,(X - \mathbb{E}[X]), \qquad \theta^{\star} = \frac{\mathrm{Cov}(Y,X)}{\mathrm{Var}(X)}.
$$

Here $Y$ is the in-experiment metric for a unit, $X$ is the same unit's pre-experiment covariate, $\mathbb{E}[X]$ is its average, $\theta$ is the adjustment coefficient, $\theta^\star$ is the variance-minimising choice (the same as the slope of regressing $Y$ on $X$), and $Y^{\text{cv}}$ is the adjusted ("control variate") metric. CUPED stands for Controlled-experiment Using Pre-Experiment Data.

**Why there is no bias.** $\mathbb{E}[Y^{\text{cv}}] = \mathbb{E}[Y]$ because the subtracted term $X - \mathbb{E}[X]$ has mean zero. Crucially, $X$ is measured before assignment, so it is independent of assignment and has the same distribution in both arms. The difference of adjusted means between arms therefore still estimates the treatment effect.

**Deriving the variance reduction step by step.**

1. Expand: $\mathrm{Var}(Y - \theta X) = \mathrm{Var}(Y) - 2\theta\,\mathrm{Cov}(Y,X) + \theta^2\,\mathrm{Var}(X)$.
2. Minimise over $\theta$ by setting the derivative to zero: $-2\,\mathrm{Cov}(Y,X) + 2\theta\,\mathrm{Var}(X) = 0$, so $\theta^\star = \mathrm{Cov}(Y,X)/\mathrm{Var}(X)$.
3. Substitute back: $\mathrm{Var}(Y) - \mathrm{Cov}(Y,X)^2/\mathrm{Var}(X)$.
4. Write $\mathrm{Cov}(Y,X)^2 = \rho^2\,\mathrm{Var}(Y)\,\mathrm{Var}(X)$, where $\rho = \mathrm{corr}(X,Y)$ is the correlation, to get

$$
\mathrm{Var}(Y^{\text{cv}}) = \mathrm{Var}(Y)(1 - \rho^2).
$$

**Worked example.** With $\rho = 0.7$, variance falls to $1 - 0.49 = 51\%$ of the original, roughly halving the required sample size. A test that needed 3 million users per arm now needs about 1.53 million, or equivalently the same traffic detects an effect about 29% smaller (since $\sqrt{0.51} \approx 0.71$).

**CUPAC.** CUPAC (control using predictions as covariates) replaces $X$ with an ML prediction of $Y$ built from pre-period features. It is just a better-correlated covariate: a model that combines many signals usually correlates with $Y$ more strongly than last month's metric alone, so $\rho$ rises and variance falls further. The only rule is that **nothing in the covariate can be affected by treatment**. A feature logged after assignment can absorb part of the treatment effect and bias the result.

The diagram contrasts the two covariate choices.

```mermaid
flowchart TD
    A[Pre-experiment period] --> B[Same metric last period]
    A --> C[Many pre-period features]
    C --> D[ML model predicts Y]
    B -->|CUPED| E[Covariate X]
    D -->|CUPAC| E
    E --> F[Adjusted metric Y minus theta times centred X]
    F --> G[Variance times 1 minus rho squared]
```

**A limitation.** New users have no pre-period, so CUPED helps least where many launches matter most (onboarding). For them the covariate is missing or constant, $\rho$ is near zero, and there is no gain.

### 9. Ratio metrics and the delta method

**The idea in one sentence.** When you randomise users but measure a per-impression ratio such as CTR, the right variance must account for the fact that each user contributes a correlated bundle of impressions, and the delta method gives that variance cheaply.

**Building intuition.** Many metrics are ratios of sums whose denominator is random: CTR = clicks/impressions with users as the randomisation unit. If you randomise users, the independent units are users, not impressions. A heavy user who sees 500 impressions and clicks often moves both the numerator and the denominator together. Treating those 500 impressions as 500 independent coin flips pretends you have far more independent evidence than you do.

**The setup.** Let user $i$ have $Y_i$ clicks and $N_i$ impressions, with $n$ users per arm. The metric is

$$
R = \bar Y/\bar N,
$$

where $\bar Y$ and $\bar N$ are the average clicks and impressions per user. Write $\mu_Y$ and $\mu_N$ for their true means, $\sigma_Y^2$ and $\sigma_N^2$ for their per-user variances, and $\sigma_{YN}$ for the per-user covariance of clicks and impressions.

**Deriving the formula.** The **delta method** approximates a smooth function of averages by its first-order Taylor expansion, then takes the variance of that linear approximation.

1. Let $g(\bar Y,\bar N) = \bar Y/\bar N$. Its partial derivatives at $(\mu_Y,\mu_N)$ are $1/\mu_N$ with respect to $\bar Y$ and $-\mu_Y/\mu_N^2 = -R/\mu_N$ with respect to $\bar N$.
2. The first-order expansion is $\hat R \approx R + \frac{1}{\mu_N}(\bar Y - \mu_Y) - \frac{R}{\mu_N}(\bar N - \mu_N)$.
3. The variance of a linear combination $a\bar Y + b\bar N$ is $a^2\mathrm{Var}(\bar Y) + 2ab\,\mathrm{Cov}(\bar Y,\bar N) + b^2\mathrm{Var}(\bar N)$, and each of these averages has variance equal to the per-user quantity divided by $n$.
4. Substituting $a = 1/\mu_N$ and $b = -R/\mu_N$:

$$
\mathrm{Var}(\hat R) \approx \frac{1}{n\,\mu_N^2}\left(\sigma_Y^2 - 2R\,\sigma_{YN} + R^2\sigma_N^2\right).
$$

**Worked example.** Users average $\mu_N = 10$ impressions and $\mu_Y = 0.5$ clicks, so $R = 5\%$. Engaged users are heterogeneous: $\sigma_N^2 = 100$, $\sigma_Y^2 = 2.5$ and $\sigma_{YN} = 12$. The bracket is $2.5 - 2 \times 0.05 \times 12 + 0.05^2 \times 100 = 2.5 - 1.2 + 0.25 = 1.55$, so $\mathrm{Var}(\hat R) \approx 1.55/(100n) = 0.0155/n$.

The naive impression-level formula treats all $10n$ impressions as independent: $p(1-p)/(10n) = 0.0475/(10n) = 0.00475/n$. The naive variance is about 3.3 times too small, so naive standard errors are about 1.8 times too narrow.

**Why it matters in practice.** Treating impressions as independent ignores the within-user correlation and typically understates the variance by a factor of 2 to 10 for engaged-user metrics, producing a flood of false positives. Tests that look significant at "p = 0.01" may really be at p = 0.2.

**Alternatives.** Bootstrap at the user level (resample whole users with replacement and recompute the ratio) is an alternative; the delta method is cheaper and exact enough at scale. It needs only five running sums per arm.

The diagram contrasts the two analyses.

```mermaid
flowchart TD
    A[Randomise by user] --> B{Analysis unit}
    B -->|impressions as independent| C[Variance too small]
    C --> D[Many false positives]
    B -->|user-level delta method or bootstrap| E[Correct variance]
    E --> F[Trustworthy p-values]
```

### 10. Sample ratio mismatch

**The idea in one sentence.** If the arms contain noticeably different numbers of users than the allocation promised, something in the pipeline is broken and the experiment cannot be trusted.

**Building intuition.** Allocation is 50/50 and you observe 1,005,000 users in treatment and 995,000 in control. A 0.5% imbalance sounds harmless. But with two million users, random assignment should put each arm within roughly a thousand users of 1,000,000 (one standard deviation of an arm's count is $\sqrt{2{,}000{,}000 \times 0.25} \approx 707$). A deviation of 5,000 is about seven standard deviations.

**The check.** Use a chi-square goodness-of-fit test:

$$
\chi^2 = \sum_{\text{arms}} \frac{(O - E)^2}{E} = \frac{5000^2}{10^6} + \frac{5000^2}{10^6} = 50.
$$

Here $O$ is the observed count in an arm and $E$ the expected count (1,000,000 each). On one degree of freedom, $\chi^2 = 50$ gives $p \approx 10^{-12}$. The experiment is invalid until explained.

**Why it is so serious.** SRM means the users who ended up in each arm are not a random split. If treatment loses users, it typically loses particular users (those on slow devices, those who crashed), so the remaining populations differ and every metric comparison is biased in an unknown direction.

**Common causes.** The diagram groups them.

```mermaid
flowchart LR
    A[Sample ratio mismatch] --> B[Treatment changes chance of being logged]
    B --> B1[Crash or latency timeout]
    B --> B2[Bot filtering keyed on behaviour]
    A --> C[Redirect-based assignment]
    A --> D[Trigger evaluated after treatment]
    A --> E[Residual effect of earlier experiment with same hash seed]
```

- Treatment changes the probability of being logged: a crash, a latency timeout, or bot filtering keyed on behaviour that treatment changes.
- Redirect-based assignment, where one arm loses users during the redirect.
- Triggering conditions evaluated after treatment, so treatment itself affects who is counted.
- Residual effects from a previous experiment with the same hash seed, so users carry the earlier experiment's effects into one arm.

**Why it matters in practice.** Run the SRM check automatically on every experiment, before anyone looks at the metrics.

### 11. Novelty and primacy effects

**The idea in one sentence.** Users react to change itself, so the effect you measure in the first days of a test can be larger or smaller than the effect that will persist.

**Building intuition.** Add a shiny new widget to a home page. In week one, curious users click it just because it is new; by week four the curiosity has faded. That is **novelty**: it inflates early treatment effects. Now move the search box. Regular users reach for the old position out of habit and are briefly slower; once retrained, they do fine. That is **primacy**: it deflates early treatment effects because users are trained on the old layout.

Example: a new widget shows +4% clicks in week one, +2% in week two, and +1% in weeks three and four. The durable effect is about +1%; reporting the two-week average of +3% would overstate it threefold.

**How to detect and handle it.**

- **Plot the daily treatment effect** rather than only the cumulative one. A trend up or down signals primacy or novelty.
- **Segment by new versus returning users.** New users have no prior habit, so their effect approximates the long-run effect without novelty or primacy.
- **Run long enough that the curve flattens.**
- **For changes intended to shift long-run behaviour**, use **long-term holdouts** (a small group kept on the old experience for months) or a **surrogate index**, which predicts the long-term outcome from a combination of short-term metrics that historically forecast it. See [Chapter 30](./30_causal_inference_beyond_ab_tests.md) for surrogates.

The diagram shows the two patterns.

```mermaid
flowchart LR
    A[Change launched] --> B[Novelty: curiosity clicks]
    A --> C[Primacy: old habits]
    B --> D[Early effect too high, then decays]
    C --> E[Early effect too low, then grows]
    D --> F[Read effect after the curve flattens]
    E --> F
```

### 12. Interference between units

**The idea in one sentence.** Standard A/B analysis assumes that one user's outcome depends only on their own assignment, and when treatment and control share resources that assumption breaks and the measured effect is usually too large.

**Building intuition.** Two ad-ranking models share one advertiser's daily budget of 100 dollars. The treatment model is more aggressive and spends 70 dollars before noon; control can only spend the remaining 30. The test shows treatment generating far more revenue than control. But if you launched treatment to everyone, the advertiser would still spend only 100 dollars. Treatment did not create value; it took budget from control. The A/B test measured a transfer, not a gain.

**The assumption.** The **stable unit treatment value assumption (SUTVA)** says one unit's outcome does not depend on others' assignments. It fails in:

- **Ads auctions with shared budgets**: the treatment model spends advertiser budget, starving control.
- **Two-sided marketplaces**: treatment buyers book inventory that control buyers would have booked.
- **Social features**: treatment users share content to control friends.
- **Shared caches or model training**: treatment data trains the control model.

**Direction of bias.** Bias is usually toward overstating the treatment effect, because treatment takes resources from control: treatment looks better and control looks worse than either would in a world where everyone had the same version.

**Remedies, in rough order of cost.**

- **Budget-split designs**: split each advertiser's budget into treatment and control halves so each arm is its own closed economy.
- **Cluster randomisation**: randomise by graph cluster, geography or market; costs power because the effective $n$ is the number of clusters. A test across 50 cities has an effective sample size near 50, not millions of users.
- **Switchback**: randomise over time slices within a market; good for dispatch and pricing; requires period length longer than the carryover and analysis that accounts for autocorrelation (drop burn-in windows, the first part of each period where the previous period's effect still lingers).
- **Two-sided randomisation**: randomise both buyers and sellers to bracket the bias.

The decision tree below summarises which design fits which situation.

```mermaid
flowchart TD
    A[Do arms share a resource?] -->|no| B[Standard user-level A/B]
    A -->|yes| C{What is shared}
    C -->|advertiser budget| D[Budget-split design]
    C -->|social graph or local market| E[Cluster randomisation]
    C -->|supply in a market over time| F[Switchback]
    C -->|both buyers and sellers| G[Two-sided randomisation]
```

**Trade-offs.** Every remedy buys lower bias with lower power or more engineering. Cluster and switchback designs reduce the effective sample size; budget splits need changes in the ad server. Choose the cheapest design that closes the main leakage channel.

### 13. Sequential testing and peeking

**The idea in one sentence.** Checking a fixed-horizon test repeatedly and stopping the first time it looks significant gives noise many chances to cross the line, so the real false-positive rate is far above 5%.

**Building intuition.** Picture an A/A test, where both arms get the same experience, so any "significant" result is a false positive. The z-statistic wanders randomly as data arrives. On any single day it has a 5% chance of being outside $\pm 1.96$. But if you look every day for 20 days and stop at the first crossing, you win if *any* of those 20 looks crosses. The looks are correlated, so it is not $1 - 0.95^{20} \approx 64\%$, but it is still far above 5%.

**The numbers.** Checking a fixed-horizon test daily and stopping at the first $p<0.05$ inflates the false positive rate:

| Number of looks | Actual false-positive rate |
| --- | --- |
| 1 | 5% |
| 5 | roughly 14% |
| 10 | about 19% |
| 20 | about 25% |

These are classical results going back to Armitage and colleagues.

**Fixes.**

- **Group-sequential designs with alpha spending.** Decide in advance how many looks you will take and how much of the 5% error budget each look may "spend". The O'Brien-Fleming boundary spends almost nothing early: early looks require an extreme z-statistic, and the final look uses a threshold close to the usual 1.96.
- **Always-valid inference**, such as the mixture sequential probability ratio test (mSPRT). It produces p-values and confidence intervals that remain valid no matter when or how often you look, at the cost of somewhat wider intervals at any fixed time.
- **A firm commitment to the fixed horizon**: compute the sample size up front (Section 7) and do not make decisions before it is reached.

The diagram contrasts the approaches.

```mermaid
flowchart TD
    A[Want to look at results early] --> B{Method}
    B -->|naive daily peeking| C[False positives up to about 25 percent]
    B -->|group-sequential, alpha spending| D[Pre-planned looks, error held at 5 percent]
    B -->|mSPRT, always-valid| E[Look any time, error held at 5 percent]
    B -->|fixed horizon| F[Decide only at planned end]
```

**A common confusion.** Bayesian monitoring is not immune. Optional stopping does not change the posterior, which is why Bayesians sometimes say peeking is harmless. But it does change the frequentist error rates of the decision rule, for example "ship when the probability that B beats A exceeds 95%", and that is what leadership cares about: how often the platform ships changes that do nothing.

### 14. Multiple testing

**The idea in one sentence.** The more metrics or variants you test, the more false "wins" you get by chance, so you either adjust thresholds or, better, decide in advance which metric makes the decision.

**Building intuition.** Twenty metrics at $\alpha=0.05$ yield one false "significant" metric per experiment on average ($20 \times 0.05 = 1$). On a dashboard with 200 metrics, about 10 will light up green or red on a change that does nothing. Someone will find a story for each.

**Two kinds of correction.**

- **Bonferroni** controls the **family-wise error rate**, the chance of even one false positive, by testing each of $m$ metrics at $\alpha/m$. It is too conservative for metric dashboards: with 200 metrics each needs $p < 0.00025$.
- **Benjamini-Hochberg (BH)** controls the **false discovery rate (FDR)**, the expected fraction of declared discoveries that are false, at a chosen level $q$. Procedure: sort p-values $p_{(1)} \le \dots \le p_{(m)}$, find the largest $k$ with $p_{(k)} \le k q/m$, reject hypotheses $1..k$.

Here $m$ is the number of tests, $p_{(k)}$ is the $k$-th smallest p-value, and $q$ is the target false discovery rate.

**Worked example.** Five metrics with $q = 0.05$ and sorted p-values 0.004, 0.012, 0.018, 0.30, 0.60.

| Rank $k$ | p-value | BH threshold $kq/m$ | Passes? |
| --- | --- | --- | --- |
| 1 | 0.004 | 0.01 | yes |
| 2 | 0.012 | 0.02 | yes |
| 3 | 0.018 | 0.03 | yes |
| 4 | 0.30 | 0.04 | no |
| 5 | 0.60 | 0.05 | no |

The largest passing $k$ is 3, so BH rejects the first three. Bonferroni tests each at $0.05/5 = 0.01$ and rejects only the first. BH finds more real effects while keeping the expected share of false discoveries at 5%.

**The better structural fix.** Statistical corrections treat the symptom. The cure is a **metric hierarchy**: one pre-declared decision metric, a small set of guardrails (metrics that must not degrade, such as latency or revenue), and everything else labelled diagnostic, used to understand the result but never to decide it. See [Chapter 36](./36_ml_product_sense_and_metric_trees.md) for metric trees.

### 15. Interleaving for rankers

**The idea in one sentence.** Instead of showing different users different rankers, show every user one merged list drawn from both rankers and see which ranker's items they click, so each user acts as their own control.

**Building intuition.** An A/B test compares one group of users on ranker A with a different group on ranker B, so the comparison has to fight through the huge differences between users (Section 2). Interleaving is like a blind taste test where each person sips both drinks: preferences between people no longer matter, only the preference within each person.

Interleaving shows each user one merged list from rankers A and B and credits clicks to the ranker that contributed the clicked item. It is a within-user comparison, so between-user variance cancels, and published industry reports (Chapelle et al. 2012; later Netflix and Airbnb write-ups) found it one to two orders of magnitude more sensitive than A/B on the same traffic. In practice that means comparable conclusions from roughly 10 to 100 times less traffic.

**Team-draft interleaving.** In each round, a coin decides which team picks first; each team adds its highest-ranked item not already in the list. It works like picking teams in a schoolyard.

**Worked example.** Ranker A returns $[a_1, a_2, a_3]$ and ranker B returns $[b_1, a_1, b_2]$; we want 4 results.

1. Round 1, the coin says A first. A adds $a_1$. B's top item $b_1$ is not yet in the list, so B adds $b_1$.
2. Round 2, the coin says B first. B's next item $a_1$ is already shown, so B adds $b_2$. A then adds $a_2$.
3. The user sees $[a_1, b_1, b_2, a_2]$, with $a_1$ and $a_2$ credited to A and $b_1$ and $b_2$ to B.

If the user clicks $b_1$ and $b_2$, B wins this impression; if they click $b_1$ and $a_2$, it is a tie. Aggregated over many impressions, the share of wins tells you which ranker users prefer.

The flow is shown below.

```mermaid
flowchart LR
    A[Ranker A list] --> C[Team-draft merge]
    B[Ranker B list] --> C
    C --> D[One list shown to user]
    D --> E[Clicks]
    E --> F[Credit each click to its team]
    F --> G[Win, loss or tie per impression]
    G --> H[Aggregate preference for A or B]
```

**Code.** The implementation below follows the description: the team with fewer picks so far goes next, and ties are broken by a coin flip.

```python
import random

def team_draft_interleave(list_a, list_b, k, rng=random):
    result, team = [], {}
    ia = ib = 0
    count_a = count_b = 0
    seen = set()
    while len(result) < k and (ia < len(list_a) or ib < len(list_b)):
        a_turn = count_a < count_b or (count_a == count_b and rng.random() < 0.5)
        if a_turn and ia >= len(list_a):
            a_turn = False
        if not a_turn and ib >= len(list_b):
            a_turn = True
        src, idx = (list_a, ia) if a_turn else (list_b, ib)
        while idx < len(src) and src[idx] in seen:
            idx += 1
        if a_turn:
            ia = idx
        else:
            ib = idx
        if idx >= len(src):
            continue
        doc = src[idx]
        result.append(doc)
        seen.add(doc)
        team[doc] = "A" if a_turn else "B"
        if a_turn:
            count_a += 1
            ia += 1
        else:
            count_b += 1
            ib += 1
    return result, team

def credit(clicked_docs, team):
    a = sum(team.get(d) == "A" for d in clicked_docs)
    b = sum(team.get(d) == "B" for d in clicked_docs)
    return (a > b) - (a < b)  # +1 A wins, -1 B wins, 0 tie
```

**Limitations.**

- It measures preference on clicks in a single list, not downstream metrics like revenue, retention, or whole-page effects.
- It cannot evaluate changes to the candidate set size, UI or latency, because both rankers share one page.
- In ads the auction makes "merging" lists semantically awkward: prices and eligibility depend on the whole set of competing ads.

**Why it matters in practice.** Use interleaving as a fast filter, A/B for the launch decision. Interleaving can screen ten candidate rankers in the time one A/B test takes, and the survivors go to a full A/B test. See [Chapter 10](./10_learning_to_rank.md) for ranking models and [Chapter 21](./21_evaluation_metrics_and_the_online_offline_gap.md) for how offline and online evaluation relate.

### 16. Counterfactual and off-policy evaluation

**The idea in one sentence.** Off-policy evaluation (OPE) estimates how a new policy would have performed using only data logged under the old policy, by reweighting the logged outcomes toward what the new policy would have chosen.

**Building intuition.** Your current recommender showed some items and logged the rewards (clicks). You want to know how a new recommender would do without launching it. The difficulty is that the log only contains rewards for actions the *old* policy took. If the new policy prefers an item the old one rarely showed, you have few observations of it, and each one must stand in for many.

**The setup.** Logged data $(x_i, a_i, r_i)$ was produced by a logging policy $\mu(a\mid x)$. Here $x_i$ is the context (user, query), $a_i$ the action taken (item shown), $r_i$ the observed reward, and $\mu(a\mid x)$ the probability the logging policy chose action $a$ in context $x$ (the **propensity**). We want the value of a target policy $\pi$:

$$
V(\pi) = \mathbb{E}_{x}\mathbb{E}_{a\sim\pi(\cdot\mid x)}[r].
$$

That is, the average reward if contexts arrive as usual but actions are chosen by $\pi$.

**Running example.** One context, two actions. The logging policy picks action 1 with probability 0.8 and action 2 with probability 0.2. The target policy always picks action 2. We have 10 logs: 7 used action 1, and 3 used action 2 with rewards 1, 0 and 0. Each action-2 log gets importance weight $w = \pi/\mu = 1/0.2 = 5$; action-1 logs get weight 0.

**The estimators.**

- **IPS** (inverse propensity scoring):

$$
\hat V_{\text{IPS}} = \frac{1}{n}\sum_i \frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)} r_i.
$$

Here $n$ is the number of logs and $w_i = \pi(a_i\mid x_i)/\mu(a_i\mid x_i)$ is the importance weight. Example: $(5 \times 1 + 5 \times 0 + 5 \times 0)/10 = 0.5$. IPS is unbiased if $\mu(a\mid x) > 0$ wherever $\pi(a\mid x)>0$ (support, also called overlap) and propensities are logged correctly. Variance grows with the weights; for slates (ranked lists of several items) the action space is combinatorial and weights explode.

- **SNIPS** (self-normalised IPS): divide by $\sum_i w_i$ instead of $n$. Example: the weights sum to 15, not 10 (by chance action 2 was logged 3 times instead of the expected 2), so SNIPS gives $5/15 \approx 0.33$, correcting for that luck. It is biased (order $1/n$), has much lower variance, and is invariant to adding a constant to rewards.

- **Clipped IPS**: cap $w_i$ at $M$; trades bias for variance. Example with $M = 3$: $(3 \times 1)/10 = 0.3$.

- **Direct method (DM)**: fit a reward model $\hat q(x,a) \approx \mathbb{E}[r\mid x,a]$, then average $\sum_a \pi(a\mid x)\hat q(x,a)$ over contexts. Example: if the model predicts $\hat q(x,2) = 0.4$, DM gives 0.4. Low variance, biased by model misspecification, and the model was trained on $\mu$'s distribution, so it is least accurate exactly where $\pi$ differs most from $\mu$.

- **Doubly robust (DR)**: start from the direct method and add an IPS-weighted correction for the model's errors:

$$
\hat V_{\text{DR}} = \frac{1}{n}\sum_i \left[\sum_a \pi(a\mid x_i)\,\hat q(x_i,a) + \frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}\big(r_i - \hat q(x_i,a_i)\big)\right].
$$

The first term is the model's prediction for the target policy; the second reweights the residuals $r_i - \hat q(x_i,a_i)$. Example: the first term averages 0.4; the residuals for action-2 logs are $0.6, -0.4, -0.4$, so the correction is $5 \times (0.6 - 0.4 - 0.4)/10 = -0.1$, and DR gives 0.3. DR is unbiased if either the propensities or the reward model are correct; variance is driven by residuals rather than raw rewards, which are usually smaller.

| Estimator | Example value | Bias | Variance | Needs |
| --- | --- | --- | --- | --- |
| IPS | 0.50 | None if overlap and correct propensities | High | Logged propensities |
| SNIPS | 0.33 | Small, order $1/n$ | Much lower | Logged propensities |
| Clipped IPS | 0.30 | Grows as $M$ falls | Bounded | Propensities and a cap $M$ |
| DM | 0.40 | From model misspecification | Low | A reward model |
| DR | 0.30 | None if either part is right | Driven by residuals | Both |

The diagram shows how the estimators relate.

```mermaid
flowchart TD
    A[Logged data with propensities] --> B[IPS: reweight rewards]
    B --> C[SNIPS: normalise by sum of weights]
    B --> D[Clipped IPS: cap weights at M]
    A --> E[Direct method: reward model]
    B --> F[Doubly robust]
    E --> F
```

**Why it matters in practice.** OPE only works if the logging policy explored and logged its propensities. A deterministic production ranker that always shows the same top item gives zero support for alternatives, and no estimator can recover from that. See [Chapter 26](./26_reinforcement_learning_for_recommendation.md) for OPE in sequential settings.

### 17. Position bias and click models

**The idea in one sentence.** A click in a ranked list means "the user looked at this item *and* liked it", so to learn relevance from clicks you must undo the effect of position on whether the item was even looked at.

**Building intuition.** Clicks in ranked lists conflate relevance with examination. The top result gets clicked partly because it is good and partly because everyone sees it. A great result at rank 8 may get few clicks simply because few users scroll that far. Training a ranker naively on clicks teaches it to keep whatever is already on top.

**The position-based model (PBM).** The PBM posits

$$
P(c=1\mid d,k) = \theta_k\,\gamma_d.
$$

Here $c$ is the click indicator, $d$ the document, $k$ its rank, $\theta_k$ the probability that a user examines rank $k$, and $\gamma_d$ the attractiveness of the document, the probability of a click given it was examined. Examination probability at rank $k$ times attractiveness.

**Worked example.** Suppose $\theta_1 = 1.0$ and $\theta_3 = 0.5$. A document with attractiveness $\gamma_d = 0.4$ is clicked with probability $0.4$ at rank 1 but only $0.5 \times 0.4 = 0.2$ at rank 3. **Unbiased learning to rank** weights each click by $1/\theta_k$: a click at rank 3 counts as $1/0.5 = 2$ clicks. Then the expected weighted clicks are $0.4$ at either rank, and the bias disappears.

**The cascade model.** The cascade model assumes users scan top-down and stop at the first click. It explains why items below a clicked result get few clicks even when relevant.

**Estimating $\theta_k$.** Estimating $\theta_k$ needs intervention, because from passive logs you cannot tell whether rank 1 is clicked more for being seen or for being good.

- **Small-scale result randomisation**: swap rank 1 with rank $k$ for a small slice of traffic. The same documents appear at both positions, so the click ratio estimates $\theta_k/\theta_1$.
- **Intervention harvesting**: exploit naturally occurring ranking variation across experiments, where the same document landed at different ranks for similar queries.
- **EM under the PBM**: treat examination as a hidden variable and alternate between estimating $\theta$ and $\gamma$ with the expectation-maximisation algorithm.

The diagram shows the pipeline.

```mermaid
flowchart LR
    A[Raw clicks] --> B[Estimate examination per rank]
    C[Swap experiments or harvested variation] --> B
    B --> D[Weight each click by 1 over theta k]
    D --> E[Unbiased learning to rank]
```

**The thing nobody tells you.** $\theta_k$ is not one curve: it differs by device, query class and layout (a carousel is not a list), and a single global curve can be worse than none. Mobile users scroll differently from desktop users; navigational queries concentrate attention on rank 1 far more than exploratory ones. Estimate per segment. See [Chapter 10](./10_learning_to_rank.md) for unbiased learning to rank.

### 18. Bandits

**The idea in one sentence.** A bandit algorithm learns which option is best while it is serving traffic, balancing exploiting the current best guess against exploring options that might be better.

**Building intuition.** You have $K$ new headlines for an article (the **arms**). Each impression, you pick one and observe a click or not. Always showing the current leader risks never discovering that a rarely-tried headline is better; showing them uniformly wastes traffic on clear losers. Bandits interpolate.

**Regret.** Performance is measured by regret after $T$ rounds:

$$
\text{Regret}(T) = \sum_{t=1}^{T} (\mu^{\star} - \mu_{a_t}).
$$

Here $\mu^\star$ is the expected reward of the best arm, $a_t$ is the arm chosen at round $t$, and $\mu_{a_t}$ is its expected reward. Example: if the best headline has CTR 10% and you show one with 6% for 200 rounds, those rounds add $200 \times 0.04 = 8$ expected clicks of regret.

**The main algorithms.**

- **$\epsilon$-greedy**: with probability $\epsilon$ pick a random arm, otherwise the best so far. Simple, linear regret if $\epsilon$ fixed (it keeps exploring forever); but it produces logged propensities for free, which is precious for OPE (Section 16).
- **UCB1**: choose $\arg\max_a \hat\mu_a + \sqrt{2\ln t / n_a}$, where $\hat\mu_a$ is arm $a$'s observed mean reward, $n_a$ the number of times it was played, and $t$ the current round. Optimism under uncertainty: arms that are rarely tried get a large bonus. $O(\log T)$ regret.
- **Thompson sampling**: sample $\tilde\mu_a$ from each arm's posterior (Beta for Bernoulli, exactly as in Section 4) and play the argmax. Also $O(\log T)$ in the Bernoulli case, empirically robust, handles delayed feedback and batching gracefully, and extends to contextual models via approximate posteriors (Laplace, bootstrap ensembles, last-layer Bayesian).
- **Contextual bandits**: choose arms using features of the user and item; LinUCB, linear Thompson, neural variants. The practical issue is maintaining calibrated uncertainty in deep models.

**Worked UCB1 example.** At round $t = 100$, arm A has been played 50 times with mean 0.10 and arm B 5 times with mean 0.06. With $2\ln 100 \approx 9.21$: A scores $0.10 + \sqrt{9.21/50} \approx 0.10 + 0.43 = 0.53$, and B scores $0.06 + \sqrt{9.21/5} \approx 0.06 + 1.36 = 1.42$. B is played next: its observed mean is lower, but it is so uncertain that it might be better.

**Thompson in words.** Arm A with 10 clicks in 100 has posterior $\mathrm{Beta}(11, 91)$ under a uniform prior: narrow, centred near 11%. Arm B with 1 click in 5 has posterior $\mathrm{Beta}(2, 5)$: wide, centred near 29%. Sampling from each and picking the larger value naturally plays B often until its posterior narrows.

The loop shared by all bandits is shown below.

```mermaid
flowchart LR
    A[Current beliefs per arm] --> B[Choose arm: explore or exploit]
    B --> C[Serve and log propensity]
    C --> D[Observe reward]
    D --> E[Update beliefs]
    E --> A
```

| Algorithm | Regret | Logs propensities easily | Notes |
| --- | --- | --- | --- |
| $\epsilon$-greedy, fixed $\epsilon$ | Linear | Yes | Simplest; great for OPE data |
| UCB1 | $O(\log T)$ | Deterministic, so no | Optimism under uncertainty |
| Thompson sampling | $O(\log T)$ for Bernoulli | Estimable by Monte Carlo sampling | Robust to delay and batching |
| Contextual: LinUCB, linear Thompson, neural | Depends on model | Varies | Needs calibrated uncertainty |

See [Chapter 26](./26_reinforcement_learning_for_recommendation.md) for bandits and reinforcement learning in recommendation.

### 19. Bayesian versus frequentist, practically

**The idea in one sentence.** Frequentist and Bayesian methods answer different questions, and mature experimentation platforms use each where it is strongest.

**Building intuition.** Frequentist tests answer "how surprising is this data if there is no effect?" and give error-rate guarantees on the procedure: run it on many experiments and at most 5% of null changes will be declared wins. Bayesian analysis answers "given a prior, how probable is it that B beats A and by how much?" and supports expected-loss decision rules, such as "ship if the expected loss from being wrong is below 0.1% of revenue".

**The winner's curse.** Among many experiments, the ones that look like big wins are disproportionately those where noise happened to push upward. So published lifts shrink toward zero when re-measured. Bayesian with informative priors from the historical distribution of effect sizes is the honest way to deal with this.

**Worked example.** Past experiments on the platform show true effects roughly normal with mean 0 and standard deviation 1%. A new test reports a lift of 2% with standard error 1%. With a normal prior and normal likelihood, the posterior mean is the observation times the shrinkage factor

$$
\frac{\tau^2}{\tau^2 + \mathrm{SE}^2} = \frac{1^2}{1^2 + 1^2} = 0.5,
$$

where $\tau$ is the prior standard deviation of true effects and $\mathrm{SE}$ the standard error of this test. The best estimate of the true lift is $2\% \times 0.5 = 1\%$, half the headline number. This is the same empirical-Bayes idea as the CTR shrinkage in Section 4, applied to experiment results.

**Trade-offs.**

| Aspect | Frequentist | Bayesian |
| --- | --- | --- |
| Question answered | How surprising is the data under no effect? | How probable is it that B beats A, and by how much? |
| Guarantee | Error rates of the procedure | Coherent beliefs given the prior |
| Strength | Easier to audit across thousands of experiments | Handles winner's curse, supports expected-loss decisions |
| Weakness | Peeking and multiplicity need explicit correction | Prior choice must be defended; optional stopping still affects error rates |

**What mature platforms do.** Many combine them: frequentist guardrails and sequential monitoring, empirical-Bayes shrinkage when reporting lift.

**The whole evaluation funnel.** The diagram ties the chapter together: cheap offline checks first, then interleaving, then a variance-reduced A/B test that must pass trust checks before anyone reads the decision metric.

```mermaid
flowchart LR
    A[Hypothesis] --> B[Offline eval and OPE]
    B --> C[Interleaving filter]
    C --> D[A/B test with CUPED]
    D --> E{Trust checks: SRM, AA, logging}
    E -->|fail| F[Debug pipeline]
    E -->|pass| G[Decision metric and guardrails]
    G --> H[Launch with long-term holdout]
```

### Key takeaways

- Precision depends on the base rate as much as on the classifier: a 99%-recall, 1%-false-positive fraud detector at 0.1% prevalence is right only about 9% of the time.
- The law of total variance explains both why variance reduction (CUPED, CUPAC) works and why user-clustered data needs user-level analysis such as the delta method.
- Biased estimators often win on mean squared error: Beta-Binomial shrinkage, $(\alpha + c)/(\alpha + \beta + n)$, is the workhorse for cold-start CTR, and SNIPS usually beats IPS.
- Ranking needs only order, but auctions, blending and pacing need calibrated probabilities; correct for negative downsampling with $p = w p'/(w p' + 1 - p')$ and check calibration per segment.
- Size tests with the rule of 16, $n \approx 16\sigma^2/\delta^2$ per arm; halving the MDE costs four times the traffic.
- Before reading any metric, check for sample ratio mismatch, and design around interference, novelty and primacy.
- Peeking and many metrics inflate false positives; use sequential methods (alpha spending, mSPRT), Benjamini-Hochberg, and above all one pre-declared decision metric with guardrails.
- Use interleaving and off-policy evaluation as fast, cheap filters, bandits to learn while serving, and A/B tests with empirical-Bayes shrinkage for the launch decision.

## Question bank

The questions escalate from mechanics a strong Senior must own, through the failure modes Staff engineers must anticipate, to organisational design decisions expected of Principals.

### Foundations

#### Q01.1 — Base rates and the precision of a rare-event detector
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** "We have a conversion-fraud classifier with 99% recall and a 1% false-positive rate. About 0.1% of conversions are fraudulent. An advertiser complains that most conversions we flag are legitimate. Are they right? What would you change?"

**Listen for:**

- Writes Bayes' rule explicitly and computes the posterior (about 9%)
- Distinguishes recall/FPR (classifier properties) from precision (depends on prevalence)
- Proposes operating-point changes, cascades, or using the score as a soft signal rather than a hard block
- Notes prevalence varies by segment, so precision does too

<details markdown="1">
<summary>Model answer</summary>

Yes, the advertiser is right. With prevalence $\pi = 0.001$:

$$
P(\text{fraud} \mid \text{flag}) = \frac{0.99 \times 0.001}{0.99 \times 0.001 + 0.01 \times 0.999} = \frac{0.00099}{0.01098} \approx 0.090.
$$

So about 91% of flags are false positives. That is not a model defect, it is arithmetic: the 1% FPR is applied to a population 1000 times larger than the positive class.

What to change:

1. **Pick the operating point from cost, not from a default threshold.** If a false block costs the advertiser $c_{FP}$ and missed fraud costs $c_{FN}$, flag when $P(\text{fraud}\mid x) > c_{FP}/(c_{FP}+c_{FN})$. That requires a calibrated posterior, not a raw score.
2. **Cascade.** Use the classifier as a cheap first stage at high recall, then a second, more expensive stage (device graph, delayed signals, human review) on the 1% flagged. The second stage sees a population with 9% prevalence, so its precision is much higher at the same FPR.
3. **Act softly.** Discount the conversion's value in bidding rather than blocking it; the expected cost of an error is then proportional to the probability, not binary.
4. **Segment.** Prevalence in an affiliate traffic source may be 5%; in logged-in app traffic 0.01%. A single threshold gives very different precision per segment; either calibrate per segment or include the segment as a feature and recompute.

Report precision and recall at the chosen operating point to the advertiser, with the prevalence assumption stated.

</details>

**Follow-ups:**

- Prevalence drifts from 0.1% to 0.5% during an attack. What happens to precision without retraining? (Rises to about 33%; calibrated posteriors shift; thresholds based on score quantiles become wrong.)
- How would you estimate prevalence if labels are only available for flagged items? (Audit a random sample of unflagged traffic; labels on flagged items alone are selection-biased.)

**Red flags:**

- Claims 99% recall means 99% of flags are correct
- Proposes retraining a "better model" without addressing prevalence

#### Q01.2 — Smoothing CTR for cold items
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** "A feature in our ranker is the historical CTR of each item. New items with 2 clicks in 5 impressions are dominating the top of the feed. Fix the feature, and justify the fix probabilistically."

**Listen for:**

- Identifies MLE variance on small $n$ and selection by max (winner's curse)
- Beta-Binomial posterior mean; explains $\alpha,\beta$ as pseudo-counts
- Fits the prior empirically, ideally per category or hierarchy
- Considers feeding the count (or posterior variance) as a separate feature, and exploration

<details markdown="1">
<summary>Model answer</summary>

The MLE $c/n$ has variance $p(1-p)/n$; for $n=5$ and $p=0.02$ the standard deviation is about 6 percentage points, three times the mean. When the ranker takes the top of many noisy estimates, it systematically selects items whose estimate is high by luck. That is the winner's curse.

Use a Beta prior $\mathrm{Beta}(\alpha,\beta)$ and the posterior mean $(\alpha+c)/(\alpha+\beta+n)$. The prior acts as $\alpha$ pseudo-clicks in $\alpha+\beta$ pseudo-impressions. With a category mean of 2% and strength 500, the item with 2/5 goes from 40% to $12/505 \approx 2.4\%$, and one with 300/10,000 goes from 3.0% to $310/10500 \approx 2.95\%$, barely moved. Shrinkage is strongest where data is weakest, exactly what we want.

Fitting the prior (empirical Bayes): method of moments on items with enough traffic. If item CTRs across the category have mean $m$ and variance $v$ (after subtracting binomial noise), then $\alpha+\beta = m(1-m)/v - 1$ and $\alpha = m(\alpha+\beta)$. Better: a hierarchy (global, category, seller) so a new item from a strong seller is shrunk toward the seller's mean.

Two further production points. First, give the model the count $n$ (log-scaled) or the posterior standard deviation as a separate feature; the network can learn how much to trust the rate. Second, shrinkage solves the estimation problem but not the exploration problem: an item shrunk to the prior may never get impressions to prove itself. Pair this with a small exploration budget, for example Thompson sampling from the posterior for new items.

Also beware position and time decay: raw CTR mixes item quality with where it was shown. A position-debiased CTR (clicks over expected clicks given positions, "COEC") is a better base quantity to shrink.

</details>

**Follow-ups:**

- How do you set the strength if items have very different traffic? (Fit by category; or use a hierarchical model with a hyperprior.)
- Why not just add a minimum-impression threshold? (Discards information, creates a discontinuity, still noisy just above threshold.)

**Red flags:**

- Laplace smoothing with $+1/+2$ and no regard to base rate (pushes CTR toward 33-50%)
- Removes cold items entirely

#### Q01.3 — Sample size, MDE and the right unit
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** "Our feed CTR is 5%. Product wants to detect a 1% relative lift with 80% power at $\alpha = 0.05$. How many impressions do we need? Now tell me why that number is wrong."

**Listen for:**

- Correct formula and roughly 3 million per arm at impression level
- Recognises randomisation is by user, so impressions are correlated
- Delta method or user-level aggregation to get the correct variance
- Suggests CUPED and reconsidering metric choice to cut sample size

<details markdown="1">
<summary>Model answer</summary>

Naive calculation, treating impressions as i.i.d. Bernoulli:

$$
n = \frac{2(1.96+0.84)^2\,p(1-p)}{\delta^2} = \frac{2 \times 7.84 \times 0.0475}{(0.0005)^2} \approx 2.98\text{M per arm}.
$$

Why it is wrong: we randomise users, not impressions. A heavy user contributes hundreds of impressions with a shared propensity to click. By the law of total variance, the variance of a user-clustered mean includes the between-user component, which does not shrink as impressions per user rise. The design effect is approximately $1 + (m-1)\,\mathrm{ICC}$, where $m$ is mean impressions per user and ICC is the intra-cluster correlation. With $m=50$ and ICC $=0.05$, the effect is 3.45: the true required sample is roughly 10M impressions per arm, or about 200k users per arm.

The correct procedure: compute per-user $(Y_i, N_i)$ on historical data, apply the delta-method variance for the ratio $\bar Y/\bar N$, and solve for the number of users. Then reduce it: CUPED with pre-period CTR (often $\rho \approx 0.5$ to $0.7$, cutting variance by 25-50%), trigger the analysis on users who actually saw the changed surface, and consider whether a per-user metric (clicks per user) is closer to the business goal and less noisy.

Finally, sanity-check with an A/A test: the empirical false positive rate of the pipeline should be about 5%. If it is 15%, the variance formula is wrong.

</details>

**Follow-ups:**

- The lift will be 1% only on the 10% of users who see the new module. What is the MDE on all users? (Diluted to 0.1%; trigger the analysis.)
- What happens if you instead pick a one-sided test? (About 21% fewer samples; only justified if you would never act on a negative result, which is rarely true.)

**Red flags:**

- Uses the impression count as $n$ without questioning independence
- Confuses relative and absolute MDE

#### Q01.4 — Calibration and why ads cares more than feeds
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** "Our CTR model's AUC went up after we added negative downsampling and a new feature, but revenue dropped. Explain how that is possible and how you'd fix it."

**Listen for:**

- AUC is rank-only; auctions and multi-objective scoring consume probability values
- Negative downsampling shifts the odds; gives the correction formula
- Calibration measurement by segment (ratio of predicted to observed), reliability diagram
- Post-hoc calibration options and their failure modes

<details markdown="1">
<summary>Model answer</summary>

In ads, the ranking score is roughly $\text{bid} \times \text{pCTR} \times \text{pCVR}$ and the price charged depends on the next ad's score. If pCTR is inflated, the auction overvalues ads with high predicted CTR relative to bid, mis-orders ads across advertisers with different bids, and mis-prices second-price charges. AUC is invariant to any monotone transform of the score, so it cannot see this.

Negative downsampling at rate $w$ (keep a fraction $w$ of negatives) multiplies the training odds by $1/w$. With $w=0.1$, a true CTR of 2% is predicted as roughly 17%. Correct with

$$
p = \frac{w\,p'}{w\,p' + 1 - p'}.
$$

Check: $p'=0.1695$, $w=0.1$: $0.01695/(0.01695+0.8305) = 0.02$.

Even after the correction, a new feature can miscalibrate segments, for instance overpredicting on a new ad format. Measure with predicted-over-observed ratios sliced by surface, position, ad format and advertiser size, plus a reliability diagram. Fixes: a final calibration layer (Platt or isotonic, fit on fresh unsampled data, per major segment), or a calibration-aware loss. Isotonic is flexible but piecewise constant and can create ties that hurt ranking within a bucket; Platt preserves order globally. In production, run calibration as a separate frequently-refreshed model, because calibration drifts faster than ranking quality.

The broader point: log-loss is a proper scoring rule and rewards calibration; AUC is not. Report both, and for ads, make calibration a launch guardrail.

</details>

**Follow-ups:**

- Calibration is perfect globally but off by 30% for small advertisers. Does it matter? (Yes: per-advertiser pricing and pacing depend on it; global calibration can hide offsetting errors.)
- How does position bias interact with calibration? (Predict at a reference position and apply a position factor at serving, or you miscalibrate counterfactual positions.)

**Red flags:**

- "Calibration doesn't matter if AUC improved"
- Calibrates on the downsampled training data

#### Q01.5 — Zero failures in 3,000 requests: the rule of three
`Level: Foundations` · `Type: Back-of-envelope` · `Time: ~5 min`

**Ask:** A new safety filter for an LLM-powered search answer box was spot-checked on 3,000 sampled responses and human raters found zero policy violations. The PM wants to report "violation rate: 0%". What upper bound can you honestly put on the true violation rate, and how many samples would you need to claim it is below 1 in 10,000?

**Listen for:**

- Recognises that zero observed events does not mean a zero rate; you need a one-sided upper confidence bound.
- Derives or recalls the rule of three: 95% upper bound $\approx 3/n$.
- Computes $3/3000 = 0.1\%$, i.e. 1 in 1,000, and $n \approx 30{,}000$ for 1 in 10,000.
- Mentions assumptions: independent samples, representative sampling, rater recall is not perfect.

<details markdown="1">
<summary>Model answer</summary>

Observing zero violations in $n$ independent trials is consistent with many non-zero rates. The question is: what is the largest rate $p$ for which seeing zero events would still be reasonably likely? Set the probability of zero events equal to $\alpha = 0.05$:

$$
(1-p)^n = \alpha \quad\Rightarrow\quad n \ln(1-p) = \ln \alpha .
$$

For small $p$, $\ln(1-p) \approx -p$, so

$$
p_{\text{upper}} \approx \frac{-\ln \alpha}{n} = \frac{\ln 20}{n} \approx \frac{3.0}{n}.
$$

That is the **rule of three**: with zero events in $n$ trials, the one-sided 95% upper bound on the rate is about $3/n$. (For 99% it is $\ln 100 / n \approx 4.6/n$.) This matches the exact Clopper–Pearson bound to within rounding when $n$ is more than a few dozen.

Applying it:

- With $n = 3{,}000$: $p_{\text{upper}} \approx 3/3000 = 0.001$, so the honest statement is "no violations observed; with 95% confidence the rate is below about 0.1%, or 1 in 1,000."
- To claim below 1 in 10,000 ($10^{-4}$): $n \approx 3 / 10^{-4} = 30{,}000$ clean samples. At 99% confidence, about 46,000.

A Bayesian view gives the same flavour. With a $\text{Beta}(1,1)$ prior and zero successes in $n$ trials, the posterior is $\text{Beta}(1, n+1)$, whose 95th percentile is $1 - 0.05^{1/(n+1)} \approx 3/(n+1)$.

What makes the bound weaker in practice:

1. **Rater recall.** If raters catch only 70% of real violations, the bound on the true rate is $3/(0.7n)$, roughly 43% higher. Measure recall with seeded known-bad examples.
2. **Non-representative sampling.** If the 3,000 came from head queries, the bound says nothing about the long tail, where violations concentrate. Stratify by traffic segment or deliberately oversample risky slices, then reweight.
3. **Correlation.** Many samples from the same few users or prompts reduce the effective $n$.
4. **Drift.** The bound holds for the traffic mix you sampled; a model or traffic change invalidates it.

The practical recommendation: report "0 of 3,000; 95% upper bound 0.1%", and if the launch bar is $10^{-4}$, budget about 30,000 rated samples or use a cheaper automated classifier as a pre-filter, rating only flagged items plus a random audit sample to estimate the classifier's miss rate.

</details>

**Follow-ups:**

- How does the bound change if you observed exactly 1 violation? (Poisson 95% upper bound for 1 event is about 4.74, so roughly $4.7/n$.)
- How would you combine an automated classifier with human audits to reach $10^{-4}$ cheaply?
- If you sample 30,000 responses but they come from only 2,000 distinct prompts, what is your effective sample size?

**Red flags:**

- Reports 0% or uses the normal-approximation interval $\hat p \pm 1.96\sqrt{\hat p(1-\hat p)/n}$, which collapses to $[0,0]$.
- Ignores rater recall and sampling representativeness.
- Thinks a two-sided interval is the right framing for a safety ceiling.

#### Q01.6 — Reading an A/A test p-value histogram
`Level: Foundations` · `Type: Debugging` · `Time: ~8 min`

**Ask:** The platform team ran 1,000 A/A tests (both arms identical) on the click-through rate of a feed, analysed per impression with a two-sample z-test at $\alpha = 0.05$. 14% came back significant and the p-value histogram has a big spike near 0. What should the histogram look like, and what is the most likely cause?

**Listen for:**

- Under the null with a correct test, p-values are uniform on $[0,1]$; about 5% fall below 0.05.
- A spike near 0 means the standard error is underestimated (anti-conservative test).
- Most likely cause: randomising by user but analysing by impression, ignoring within-user correlation.
- Fix: user-level aggregation, delta method or cluster-robust/bootstrap variance; re-run the A/A.

<details markdown="1">
<summary>Model answer</summary>

**What correct looks like.** If the test statistic has its assumed null distribution, then the p-value $P = 1 - F(T)$ is uniform: $\Pr(P \le u) = u$. So across 1,000 A/A tests, about 50 should be significant at 0.05 (binomial standard deviation $\sqrt{1000 \cdot 0.05 \cdot 0.95} \approx 6.9$, so 36–64 is normal), and the histogram should be flat. 140 significant results is about 13 standard deviations out: the test is broken, not unlucky.

**What the shape tells you.**

- *Spike near 0, depleted elsewhere*: variance underestimated; the test is anti-conservative.
- *Hump near 1, depleted near 0*: variance overestimated; the test is conservative and has lost power (common after over-correcting).
- *Spikes at specific values*: discreteness, tiny samples or a bug that produces identical results.
- *Uniform but 5% is fine, yet real experiments look odd*: the problem is not the variance estimator; look at SRM or logging.

**The usual culprit.** Randomisation is by user, but the z-test treats every impression as independent. Impressions within a user are positively correlated (heavy users click more, sessions are bursty). The true variance of the mean CTR is inflated by the design effect

$$
\text{DEFF} \approx 1 + (\bar m - 1)\rho ,
$$

where $\bar m$ is mean impressions per user and $\rho$ is the intra-user correlation. With $\bar m = 50$ and $\rho = 0.02$, $\text{DEFF} \approx 2$, so the naive standard error is too small by $\sqrt{2} \approx 1.41$. A nominal $|z| > 1.96$ is really $|z| > 1.39$ in honest units, which corresponds to a false-positive rate of about 16%. That matches the 14% observed.

**Fixes, in order of preference.**

1. Analyse at the randomisation unit: compute per-user clicks and impressions, then use the delta method for the ratio $\sum \text{clicks} / \sum \text{impressions}$ (see the ratio-metric question in this chapter).
2. Cluster-robust ("sandwich") standard errors or a user-level bootstrap.
3. Re-run the A/A suite and require the p-value histogram to be flat (a Kolmogorov–Smirnov test against uniform is a convenient automated check).

Other causes worth checking if the unit is already right: a hash function that correlates with user attributes, carry-over from a previous experiment that used the same hash seed, a metric pipeline that double-counts some events, or very heavy-tailed metrics where the normal approximation is poor at the sample size used.

The deeper lesson: an A/A suite is the cheapest integration test an experimentation platform has. Run it continuously on every metric, because a broken variance estimator silently turns every dashboard into a false-win generator.

</details>

**Follow-ups:**

- The histogram is flat, but 5.0% A/A significance hides a metric that is 20% significant in A/A. How do you catch per-metric problems?
- Why does a hump near 1 also indicate a problem, and what does it cost you?
- How would you compute $\rho$ from data to predict the design effect before running?

**Red flags:**

- Expects p-values to cluster near 0.5 or near 1 under the null.
- Attributes 14% to bad luck.
- Suggests lowering $\alpha$ to 0.01 instead of fixing the variance estimate.

### Depth

#### Q01.7 — Derive CUPED
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** "Derive the CUPED estimator, its optimal coefficient and the variance reduction. Then tell me when it fails or misleads."

**Listen for:**

- Unbiasedness argument relies on covariate being independent of assignment
- Minimises variance over $\theta$ to get $\mathrm{Cov}/\mathrm{Var}$
- Variance reduction factor $1-\rho^2$ with a numeric sense of what that buys
- Connects to regression adjustment / ANCOVA; pooled $\theta$ across arms
- Failure modes: new users, covariate contaminated by treatment, ratio metrics

<details markdown="1">
<summary>Model answer</summary>

Let $Y$ be the outcome and $X$ a pre-experiment covariate. Define $Y^{\text{cv}} = Y - \theta(X - \mu_X)$. Since $X$ is measured before assignment, its distribution is identical across arms, so $\mathbb{E}[Y^{\text{cv}}_T] - \mathbb{E}[Y^{\text{cv}}_C] = \mathbb{E}[Y_T] - \mathbb{E}[Y_C]$ for any fixed $\theta$. The estimator stays unbiased.

Variance:

$$
\mathrm{Var}(Y^{\text{cv}}) = \mathrm{Var}(Y) - 2\theta\,\mathrm{Cov}(Y,X) + \theta^2\,\mathrm{Var}(X).
$$

Setting the derivative to zero gives $\theta^{\star} = \mathrm{Cov}(Y,X)/\mathrm{Var}(X)$, the OLS slope. Substituting:

$$
\mathrm{Var}(Y^{\text{cv}}) = \mathrm{Var}(Y)\left(1 - \frac{\mathrm{Cov}(Y,X)^2}{\mathrm{Var}(Y)\mathrm{Var}(X)}\right) = \mathrm{Var}(Y)(1-\rho^2).
$$

With $\rho = 0.6$, variance drops to 64%, so the same power needs 64% of the traffic, or the MDE shrinks by a factor of 0.8 at fixed traffic.

This is regression adjustment: equivalent to regressing $Y$ on the treatment indicator and $X$. Estimate $\theta$ pooled across both arms (or include the interaction, per Lin 2013) so that $\theta$ does not depend on treatment in a way that biases results. In practice, $\mu_X$ is replaced by the sample mean, which introduces negligible $O(1/n)$ bias.

Failure modes:

- **New users** have no $X$. Use $X=0$ plus an indicator, or CUPAC with features available at assignment time (device, geo, acquisition channel).
- **Leakage**: if the covariate window overlaps the experiment start, or the covariate is a model prediction from a model retrained on treatment data, unbiasedness breaks.
- **Ratio metrics**: apply CUPED to the linearised metric from the delta method, or do it on numerator and denominator jointly.
- **Heterogeneity**: CUPED reduces variance; it does not fix noisy segment analyses with tiny $n$.
- **Misleading confidence**: CUPED narrows the CI, which makes underpowered segment slicing look more credible than it is.

</details>

**Follow-ups:**

- What if the pre-period is very different (holiday season)? (CUPED stays unbiased; $\rho$ is lower so gains shrink.)
- How does CUPAC differ, and what constraint does it impose on the predictor? (Uses ML prediction as covariate; predictor must use only pre-assignment data and must not be trained on post-assignment outcomes.)

**Red flags:**

- Believes CUPED changes the estimand or "corrects bias"
- Uses in-experiment data as the covariate

#### Q01.8 — Ratio metrics and the delta method
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** "We randomise by user and our metric is CTR, clicks over impressions. Our A/A tests show 18% false positives. Explain, derive the correct variance, and give a numeric sanity check."

**Listen for:**

- Unit of analysis mismatch; i.i.d. impression variance understated
- Taylor expansion of $\bar Y/\bar N$ around means
- Interprets the three terms; notes that the formula uses per-user moments
- Mentions user-level bootstrap as a check and A/A as the calibration test

<details markdown="1">
<summary>Model answer</summary>

The naive formula $\hat p(1-\hat p)/N_{\text{imps}}$ assumes impressions are independent Bernoulli trials. They are clustered within users, and user-level click propensities differ, so the true variance of CTR is larger. Underestimated SE means inflated $z$ statistics, which explains 18% A/A false positives.

Derivation: for users $i=1..n$ with clicks $Y_i$ and impressions $N_i$, $\hat R = \bar Y/\bar N$. Let $g(a,b)=a/b$. Then $\nabla g = (1/b, -a/b^2)$. First-order expansion around $(\mu_Y,\mu_N)$:

$$
\hat R - R \approx \frac{1}{\mu_N}(\bar Y - \mu_Y) - \frac{\mu_Y}{\mu_N^2}(\bar N - \mu_N).
$$

Taking the variance and using $\mathrm{Var}(\bar Y)=\sigma_Y^2/n$ and so on:

$$
\mathrm{Var}(\hat R) \approx \frac{1}{n\mu_N^2}\left(\sigma_Y^2 - 2R\sigma_{YN} + R^2\sigma_N^2\right).
$$

Equivalently, define the linearised per-user variable $L_i = (Y_i - R N_i)/\mu_N$; then $\mathrm{Var}(\hat R) \approx \mathrm{Var}(L)/n$. That form is convenient because CUPED can be applied to $L_i$ directly.

Numeric sanity check: suppose $n = 100{,}000$ users, $\mu_N = 40$, $R=0.05$, $\sigma_N = 60$, $\sigma_Y = 5$, $\sigma_{YN} = 210$ (correlation 0.7). Then the bracket is $25 - 2(0.05)(210) + 0.0025(3600) = 25 - 21 + 9 = 13$, and $\mathrm{Var}(\hat R) \approx 13/(10^5 \times 1600) = 8.1\times10^{-8}$, SE $\approx 2.85\times10^{-4}$. The naive formula gives $0.0475/(4\times10^6) = 1.19\times10^{-8}$, SE $\approx 1.09\times10^{-4}$. The naive SE is 2.6 times too small, so a nominal $z = 1.96$ is really $z \approx 0.75$. That produces the observed false-positive rate.

A user-level bootstrap (resample users, recompute $\hat R$) should match the delta method within a few percent at this scale and is the standard validation.

</details>

**Follow-ups:**

- When is the first-order approximation poor? (Small $n$, heavy-tailed $N_i$ such as bots with millions of impressions; cap or filter.)
- Treatment changes the number of impressions. Is CTR still a good decision metric? (Denominator is affected by treatment, so CTR can rise while clicks fall; pair with clicks-per-user.)

**Red flags:**

- "Just use more data"
- Computes variance per impression and divides by user count

#### Q01.9 — Diagnose a sample ratio mismatch
`Level: Senior` · `Type: Debugging` · `Time: ~10 min`

**Ask:** "A 50/50 test of a new ranking model shows 1,005,000 users in treatment and 995,000 in control. The treatment shows +2% engagement. Walk me through what you do."

**Listen for:**

- Computes chi-square and concludes it is not chance
- Refuses to interpret the lift until the SRM is explained
- Hypotheses tied to mechanism: logging, latency, crashes, filtering, triggering, redirects
- Slices SRM by platform, day, entry point to localise it

<details markdown="1">
<summary>Model answer</summary>

Chi-square with expected 1,000,000 per arm: $(5000^2 + 5000^2)/10^6 = 50$, $p \approx 1.5\times10^{-12}$. This is not randomness. Any SRM means the populations being compared are no longer exchangeable, so the +2% is uninterpretable: the extra 10,000 users might be the most engaged ones.

Investigation, in order of prior likelihood for a ranking change:

1. **Where are users counted?** If users are counted when a logging event fires (feed impression), and the new model is slower, control users with slow loads may abandon before logging... but here treatment has more users, so suspect the opposite: treatment *causes* more logging (more sessions, an extra impression event, a retry path).
2. **Bot and spam filtering applied post-assignment.** If a filter is keyed on behaviour (click rate, dwell), and treatment changes behaviour, it removes different numbers of users per arm.
3. **Triggering.** If analysis is restricted to "users who saw a result from the new model", and treatment changes the probability of reaching that surface, triggering is outcome-dependent.
4. **Crashes or timeouts in one arm** causing fallback to a default path that is logged differently.
5. **Assignment bugs**: hash collisions with a concurrent experiment, sticky caching of assignments, clients with old app versions not supporting the flag.

Localise by slicing the SRM: by platform, app version, country, day, and new vs returning. An SRM concentrated in one app version on day 1 points to a client bug; one growing daily points to behaviour-dependent counting.

Resolution: fix the counting to use assignment-time logging (count everyone assigned, intent-to-treat), and rerun. Do not "reweight" an SRM away; you do not know which users are missing.

</details>

**Follow-ups:**

- What SRM p-value threshold would you alert on? (Very small, such as $10^{-3}$ or lower, since you check thousands of experiments; false alarms erode trust.)
- Can there be an SRM with a perfectly balanced total but a problem anyway? (Yes, SRM within a segment, e.g., iOS imbalanced in one direction and Android the other.)

**Red flags:**

- Reports the +2% with a caveat
- Proposes to downsample treatment to 995,000

#### Q01.10 — Peeking and sequential testing
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** "Product managers look at the dashboard every day and ship when the p-value drops below 0.05. What's the actual false positive rate, and what would you build instead of telling them to stop?"

**Listen for:**

- Quantifies inflation (roughly 19% at 10 looks, higher with continuous monitoring, approaching 1 asymptotically)
- Explains why: the test statistic is a random walk that will cross any fixed boundary
- Offers group sequential (alpha spending) and always-valid methods (mSPRT)
- Discusses the power cost and practical UX: confidence sequences on the dashboard

<details markdown="1">
<summary>Model answer</summary>

Under the null, the $z$-statistic computed on accumulating data behaves like a scaled random walk. By the law of the iterated logarithm, it eventually crosses $\pm 1.96$ with probability one if you look forever. With 10 equally spaced looks, the type I error is about 19%; with daily looks over a month, around 25-30%.

What to build:

1. **Group-sequential design with alpha spending.** Pre-specify $K$ looks and a spending function. O'Brien-Fleming boundaries are very strict early (about $|z| > 4.56$ at the first of 5 looks) and close to 1.96 at the end, so the final analysis costs almost no power. Good for planned weekly reviews.
2. **Always-valid inference.** The mixture SPRT computes a likelihood ratio integrated over a prior on effect sizes; the resulting p-value is valid at any stopping time. Display confidence sequences that tighten over time. The cost is wider intervals at the fixed horizon compared with a fixed-horizon test; pick the mixture variance to match plausible effect sizes.
3. **Separate harm detection from launch decisions.** Use sequential monitoring aggressively for guardrails (crashes, revenue drops) so you can stop harmful tests early; use fixed horizons for launch decisions, with a minimum of one or two full weeks to cover weekly seasonality and novelty.

The organisational fix is a dashboard that shows only valid inference: it should be impossible to see a naive p-value before the planned horizon. Telling people to stop peeking does not work; making peeking safe does.

</details>

**Follow-ups:**

- Does going Bayesian fix this? (The posterior is valid, but a decision rule "ship when P(B>A)>95%" applied continuously still has inflated frequentist error; whether that matters depends on loss and priors.)
- How does the weekly cycle interact with early stopping? (Stopping on day 3 samples a non-representative weekday mix; effects may differ on weekends.)

**Red flags:**

- Believes peeking is fine if the sample is large
- Proposes Bonferroni by number of days without noticing correlation

#### Q01.11 — Interleaving for rankers
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** "We have twenty candidate ranking models a quarter and only enough traffic for four A/B tests. Design an evaluation funnel using interleaving. Explain team-draft, why it's more sensitive, and where it will lie to you."

**Listen for:**

- Team-draft mechanics: alternating picks, coin flip on ties, credit by contribution
- Sensitivity from within-user comparison
- Correlation with A/B direction must be validated
- Blind spots: downstream metrics, whole-page and UI effects, candidate-generation changes, position effects in short lists

<details markdown="1">
<summary>Model answer</summary>

Funnel: offline metrics (NDCG on logged and human-labelled data, plus OPE) prune twenty to about eight; interleaving on a few percent of traffic for a few days prunes to the top two to four; A/B tests on those make the launch decision.

Team-draft: build the merged list in rounds. The team with fewer picks so far chooses next (coin flip on ties) and contributes its highest-ranked item not already shown. Each item is tagged with its team. For a query, the ranker whose items received more clicks wins; aggregate wins over queries and test against 50% with a sign or binomial test (or a bootstrap over users).

Why sensitive: in A/B, each user sees only one ranker, so the comparison is between populations and absorbs between-user variance in click propensity. Interleaving shows both rankers to the same user on the same query at the same moment, cancelling user, query and time effects. Reports from several large search and streaming companies found a 10-100x sample-size reduction for detecting the same preference.

Where it lies:

- **Credit is clicks**, not revenue, conversions, dwell, satisfaction or retention. A clickbait ranker wins.
- **Whole-page and set effects**: diversity, deduplication, and the length of the list are not owned by either ranker in a merged list.
- **Candidate generation changes** where the two rankers rank different item sets interact with dedup in odd ways.
- **Ads and auctions**: merging ad lists breaks auction pricing semantics.
- **Agreement**: if the two rankers agree on the top results, the outcome is dominated by a few positions; fine for sensitivity, but magnitude does not translate to A/B lift.

Validate by running both methods on past launches and checking directional agreement (a good target is over 85-90%). Use interleaving as a filter, never as the sole launch criterion. Consider multileaving when comparing more than two rankers at once.

</details>

**Follow-ups:**

- What is the bias in balanced interleaving that team-draft fixes? (Balanced interleaving can favour a ranker when lists overlap heavily with shifted positions; team-draft credits by explicit assignment.)
- How would you convert interleaving preference into an expected A/B lift? (Calibrate on historical pairs with both measurements; treat as a learned mapping, with uncertainty.)

**Red flags:**

- Credits clicks to whichever ranker ranked the item higher
- Proposes interleaving as a replacement for A/B launch tests

#### Q01.12 — Off-policy evaluation of a new ranker
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** "We want to estimate offline how a new recommendation policy would perform, using logs from the current policy. Give me IPS, SNIPS and doubly robust, state the assumptions, and tell me what goes wrong with our deterministic production ranker."

**Listen for:**

- Writes IPS with importance weights; overlap/positivity condition
- Variance issues; SNIPS and clipping as bias-variance trade-offs
- DR formula and its double robustness property
- Deterministic logging means zero propensity on unchosen actions: IPS undefined
- Slates: combinatorial actions; pseudo-inverse or position-factorised estimators

<details markdown="1">
<summary>Model answer</summary>

Setting: logs $(x_i, a_i, r_i, \mu_i)$ where $\mu_i = \mu(a_i\mid x_i)$ is the logging propensity.

**IPS.** $\hat V = \frac1n\sum_i w_i r_i$, $w_i = \pi(a_i\mid x_i)/\mu_i$. Since $\mathbb{E}_{a\sim\mu}[\frac{\pi(a\mid x)}{\mu(a\mid x)}r] = \mathbb{E}_{a\sim\pi}[r]$, it is unbiased provided $\mu(a\mid x)>0$ wherever $\pi(a\mid x)>0$, and propensities are exactly those used at serving time. Variance scales with $\mathbb{E}[w^2]$, which explodes when $\pi$ concentrates on actions $\mu$ rarely chose.

**SNIPS.** $\hat V = \sum_i w_i r_i / \sum_i w_i$. Since $\mathbb{E}[w]=1$, the denominator is a control variate. Biased in finite samples but consistent and much lower variance. A useful diagnostic: if $\frac1n\sum w_i$ is far from 1, propensities or support are broken.

**Doubly robust.** With a reward model $\hat q$:

$$
\hat V_{\text{DR}} = \frac1n\sum_i\left[\hat q(x_i,\pi) + w_i\big(r_i - \hat q(x_i,a_i)\big)\right], \quad \hat q(x,\pi) = \sum_a \pi(a\mid x)\hat q(x,a).
$$

If propensities are correct, the correction term removes the model's bias in expectation. If $\hat q$ is correct, the correction term has mean zero regardless of the propensities. Variance depends on residuals $r-\hat q$, smaller than $r$.

**Deterministic production ranker.** $\mu(a\mid x)\in\{0,1\}$. For any action the new policy chooses that the old did not, the weight is undefined: there is no information in the logs about it. No estimator fixes missing support; DM extrapolates, which is just a model guess. Remedies:

1. Add **controlled randomisation** to serving: e.g., with probability $\epsilon$, perturb rankings (swap adjacent items, sample from a Plackett-Luce over scores at a temperature) and log the propensities. A few percent of traffic is enough to build an OPE dataset.
2. Exploit **natural randomness**: multiple concurrent A/B arms, model refreshes, and tie-breaking already create variation; harvest it with care.

**Slates.** A ranking of 10 items from 1,000 candidates has an astronomical action space; slate-level IPS weights are useless. Use estimators that factorise: item-position IPS under a position-based click model (weight each click by $\pi(d\text{ at } k)/\mu(d\text{ at }k)$), or the pseudo-inverse estimator under an additive reward assumption. These trade variance for structural assumptions, which you must validate against A/B outcomes.

</details>

**Follow-ups:**

- You see SNIPS and IPS disagree by 30%. What does it tell you? (Large weight variance or $\bar w \ne 1$; check support and propensity logging.)
- How do you choose the clipping threshold? (Minimise estimated MSE, e.g., bias bound plus empirical variance; or report sensitivity across thresholds.)
- How would you validate OPE itself? (Back-test against past A/Bs: rank correlation of OPE estimates with observed lifts.)

**Red flags:**

- Computes propensities post hoc with a model of the logging policy without acknowledging error
- Claims DR works without overlap

#### Q01.13 — Position bias and click models
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** "We train our ranker on clicks. Explain how position bias corrupts that, state the position-based model, and design a way to estimate examination probabilities without hurting users much."

**Listen for:**

- Feedback loop: top items get more clicks, ranker learns to keep them on top
- PBM factorisation and the IPW correction $1/\theta_k$
- Estimation by randomisation (swap), intervention harvesting, or EM; trade-offs
- Context dependence of $\theta_k$, trust bias, and cascade effects

<details markdown="1">
<summary>Model answer</summary>

Clicks are $c = e \cdot r$: examined and found relevant. Items shown higher are examined more, so they collect more clicks regardless of relevance. Training on clicks teaches the ranker "what we ranked highly was good", a self-reinforcing loop that freezes the incumbent ranking and starves new items.

**PBM.** $P(c=1 \mid d, k) = \theta_k\,\gamma_d$. If we knew $\theta_k$, then weighting each clicked example by $1/\theta_k$ gives an unbiased estimate of the relevance-based loss: $\mathbb{E}[c/\theta_k] = \gamma_d$. This is the IPW approach to unbiased LTR. Clip weights for deep positions where $\theta_k$ is small.

**Estimating $\theta_k$:**

- **RandPair / swap interventions**: on a small slice of traffic, swap the item at rank 1 with rank $k$. Since relevance is fixed by the swap, the ratio of click rates at the two positions estimates $\theta_k/\theta_1$. Cost: some user harm at the swapped positions; adjacent swaps are cheaper and can be chained.
- **Intervention harvesting**: different A/B arms and model versions placed the same query-document pair at different positions. Use those natural interventions without new harm; requires enough overlap and correct accounting for the selection.
- **EM under PBM** on observational data: identifiability relies on the same document appearing at multiple positions; brittle in practice.
- **Model-based**: include position as a feature during training (with dropout on it) and set it to a fixed reference at serving time. Common in industrial CTR models; works if position effects are approximately separable.

Production nuances: $\theta_k$ depends on device, query intent (navigational queries have steep curves), layout (grids, carousels), and whether there are ads above. Trust bias means users click higher items even when less relevant, so the PBM's independence of $\gamma$ and $k$ is only approximate. Cascade-style models capture that a highly relevant item at rank 1 reduces examination below it. Pick the simplest model that matches validation from swap experiments.

</details>

**Follow-ups:**

- Why does the "position as feature" trick work and when does it fail? (Separability; fails with strong interactions such as position times item type.)
- How does selection bias (unshown items have no clicks) differ from position bias? (Items never shown have $\theta=0$; IPW cannot correct; needs exploration.)

**Red flags:**

- Thinks removing position from features solves position bias
- Treats non-clicks at deep positions as strong negatives

#### Q01.14 — Triggered analysis for a change that touches 4% of queries
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** You changed the ranker only for queries containing a product model number, about 4% of query traffic. The all-user test after two weeks shows search revenue per user +0.1%, not significant. Your offline analysis predicted +3% on affected queries. How do you analyse this properly, and what can go wrong?

**Listen for:**

- Dilution: a +3% effect on 4% of traffic is about +0.12% overall, and the noise of the other 96% swamps it.
- Triggered (counterfactual-logged) analysis: restrict to users or queries where treatment *would* have differed, in both arms.
- Trigger must be computed identically in control (run both rankers or the trigger condition in control and log it).
- Variance gain scales roughly with $1/\text{trigger rate}$ in required sample size; then translate back to the global effect.
- Pitfalls: trigger depending on treatment output, SRM within the triggered population, user-level vs query-level triggering.

<details markdown="1">
<summary>Model answer</summary>

**Why the global test is underpowered.** Write the overall effect as trigger rate times triggered effect: $\Delta_{\text{all}} \approx t \cdot \Delta_{\text{trig}} = 0.04 \times 3\% = 0.12\%$. The variance of the global metric still includes the 96% of untouched traffic. Roughly, the sample size to detect an effect scales as $\sigma^2/\Delta^2$. The global analysis needs $n \propto \sigma^2/(t\Delta_{\text{trig}})^2$ users. The triggered analysis needs $\sigma_{\text{trig}}^2/\Delta_{\text{trig}}^2$ triggered users, which costs $\sigma_{\text{trig}}^2/(t\Delta_{\text{trig}}^2)$ total users because only a fraction $t$ trigger. With similar variances, total traffic drops by a factor of about $1/t$ = 25x, often more when untouched traffic is the noisiest part.

**How to do it correctly.**

1. **Counterfactual logging.** In control, evaluate the trigger condition (and ideally the treatment ranker in shadow) and log "would have been affected". In treatment, log the same condition. Only then is the triggered population defined identically in both arms.
2. **Trigger on pre-treatment information.** "Query contains a model number" is fine. "Treatment ranker produced a different top-10" is fine only if computed in both arms with both rankers (shadow). "User clicked a result from the new module" is not a trigger; it is an outcome.
3. **Choose the unit.** Usually trigger users from their first triggered query onward and analyse all their subsequent behaviour, because the change can affect later queries (learning, satisfaction). Query-level triggering is more sensitive but ignores spillover and needs clustered variance.
4. **Check SRM inside the triggered population**, not only globally. If treatment changes whether users reach a triggering query (for example, via autocomplete), the triggered groups are no longer comparable.
5. **Translate back.** Report $\Delta_{\text{trig}}$ with its interval and the implied global effect $t \cdot \Delta_{\text{trig}}$, using absolute rather than relative effects when the triggered segment's baseline differs from the global baseline. Decisions about launch cost and business impact use the global number.

**Sanity checks.**

- A/A on the trigger: control-vs-control triggered analysis should give flat p-values.
- The non-triggered complement should show no effect. If it does, the trigger is leaky (the change affects more than you think) or the trigger condition is wrong.
- Trigger rates should match between arms.

**What would make me distrust a +3% triggered win.** The trigger is computed only in treatment; the triggered segment's baseline revenue per user is very different from global and someone multiplied relative lifts naively; or the effect is concentrated in the first day (novelty) among a small high-value cohort.

A note on the 3% offline prediction: offline replay on logged data overstates gains when the new ranker promotes items the old one rarely showed. Expect the triggered online effect to be smaller; use it, not the offline number, for forecasting.

</details>

**Follow-ups:**

- The trigger is "new ranker's top-3 differs from old ranker's top-3". What infrastructure cost does that impose, and is it worth it?
- How do you combine triggered analysis with CUPED?
- Why might the triggered effect be positive while the global effect is negative?

**Red flags:**

- Filters treatment to "users who saw the new results" and compares with all control users.
- Multiplies relative lifts across segments with different baselines.
- Concludes the change does nothing because the global test is not significant.

#### Q01.15 — LLM judges plus a few human labels: prediction-powered inference
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** You evaluate a new RAG answer model. You can afford 500 human relevance ratings but can run an LLM judge on 50,000 responses. The judge is known to be somewhat lenient. Derive an unbiased estimate of the human-rated pass rate that uses both sources, and give its variance. When does it beat using the 500 human labels alone?

**Listen for:**

- Judge-only mean is biased; human-only mean is unbiased but noisy.
- Rectifier: estimate the judge's bias on the labelled set and subtract it (prediction-powered inference, Angelopoulos et al., 2023).
- Variance $\approx \text{Var}(f)/N + \text{Var}(y - f)/n$; wins when the judge is well correlated with humans.
- Labelled set must be a random sample of the same distribution; mentions a tuned weight $\lambda$ (PPI++).

<details markdown="1">
<summary>Model answer</summary>

Let $y \in \{0,1\}$ be the human verdict and $f \in [0,1]$ the judge's score. We have $n$ items with both $y_i, f_i$ and $N$ items with only $\tilde f_j$, all drawn from the same distribution. The target is $\theta = \mathbb{E}[y]$.

Decompose

$$
\theta = \mathbb{E}[f] + \mathbb{E}[y - f].
$$

The first term is estimated precisely from the large unlabelled pool; the second term, the **rectifier**, measures the judge's bias and is estimated from the labelled set:

$$
\hat\theta_{\text{PP}} = \frac{1}{N}\sum_{j=1}^{N} \tilde f_j + \frac{1}{n}\sum_{i=1}^{n} (y_i - f_i).
$$

Both terms are unbiased for their targets, so $\hat\theta_{\text{PP}}$ is unbiased regardless of how bad the judge is. With independent samples,

$$
\text{Var}(\hat\theta_{\text{PP}}) = \frac{\sigma_f^2}{N} + \frac{\sigma_{y-f}^2}{n},
\qquad
\sigma_{y-f}^2 = \sigma_y^2 + \sigma_f^2 - 2\,\text{Cov}(y,f).
$$

Compare with the human-only estimate, variance $\sigma_y^2/n$. With $N \gg n$, PPI wins when $\sigma_{y-f}^2 < \sigma_y^2$, that is when $2\,\text{Cov}(y,f) > \sigma_f^2$. A judge that is lenient but highly correlated with humans helps a lot; a judge uncorrelated with humans makes things worse.

**Numbers.** Human pass rate around 0.7, so $\sigma_y^2 = 0.21$. Suppose the judge agrees with humans on 90% of items. Then $y - f \in \{-1, 0, 1\}$ with the non-zero values on about 10% of items, so $\sigma_{y-f}^2 \approx 0.1$ (slightly less after subtracting the squared mean bias). Human-only standard error: $\sqrt{0.21/500} = 0.020$. PPI: $\sqrt{0.21/50000 + 0.10/500} \approx \sqrt{0.0000042 + 0.0002} \approx 0.0143$. That is like having about 1,000 human labels instead of 500: a 2x saving in human budget.

**Power-tuned version (PPI++).** Use $\hat\theta_\lambda = \bar y + \lambda(\bar{\tilde f}_N - \bar f_n)$, which is unbiased for any $\lambda$ and recovers the basic estimator at $\lambda = 1$. The optimal $\lambda \approx \text{Cov}(y,f)/\left(\text{Var}(f)(1 + n/N)\right)$ never does worse than human-only asymptotically. This is the same control-variate idea as CUPED, with the judge playing the role of the pre-period covariate.

**For A/B comparisons** of two models, apply the estimator to the paired difference per prompt: $y^{B}-y^{A}$ and $f^{B}-f^{A}$. Judges are often better at relative than absolute verdicts, so correlation, and the gain, is usually higher.

**What breaks it.**

1. The labelled set is not a random sample (for example, humans rated only "hard" prompts). Then the rectifier is biased for the full population; stratify and reweight.
2. The judge sees different inputs, or is a different version, on labelled and unlabelled items.
3. Judge bias that differs between the two models being compared (self-preference when the judge shares a family with one model). The paired rectifier corrects the average of this, but only if the labelled set covers both models.
4. Distribution shift between when you labelled and when you deploy.

</details>

**Follow-ups:**

- How would you allocate a fixed budget between human labels and judge calls when judge calls are not free?
- How do you build a confidence interval, and when is the normal approximation unsafe?
- How does this relate to CUPED and to doubly robust off-policy estimators?

**Red flags:**

- Reports the judge mean with a "calibration fudge factor" and no variance.
- Fits a regression from judge to human and plugs in predictions without accounting for estimation error.
- Assumes the judge must be accurate for the method to be valid (validity holds; only efficiency depends on accuracy).

### Staff

#### Q01.16 — Experimenting in an ads marketplace with budgets
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** "We're testing a new pCTR model in our ads auction. A user-level A/B shows +4% revenue. Finance doesn't believe it. Explain why they might be right and design an experiment that gives a trustworthy answer."

**Listen for:**

- Budget interference: treatment exhausts advertiser budgets faster, starving control
- Bias direction: overstates the effect; the total-market effect may be near zero
- Budget-split design; or advertiser/campaign-level randomisation and its costs
- Pacing, reserve prices and auto-bidders as further coupling paths
- Long-run advertiser response (bid changes, ROI) as a separate question

<details markdown="1">
<summary>Model answer</summary>

Advertisers have daily budgets enforced by a pacing system. If the treatment model raises pCTR for some ads, those ads win more auctions in treatment and spend their budgets faster. Since budgets are shared across arms, control sees those advertisers throttled earlier in the day. Treatment captures spend that control would have received. The user-level A/B therefore compares "treatment plus stolen budget" against "control minus stolen budget"; the measured +4% can correspond to a true global effect near zero. Auto-bidding agents add another coupling: they adjust bids based on observed cost-per-conversion, which blends both arms.

Trustworthy designs:

1. **Budget-split.** Split each campaign's budget into two halves, one used only for treatment traffic and one only for control, with users randomised 50/50. Each arm is a closed market with half the traffic and half the budget. This removes budget cannibalisation and keeps user-level power. Cost: engineering in the pacing system, and halved budgets can change pacing dynamics for small advertisers.
2. **Advertiser or campaign-level randomisation.** Removes budget leakage but not auction competition (treatment and control ads still compete in the same auctions), and power falls to the number of advertisers, dominated by a few large ones; stratify by spend.
3. **Market-level or switchback experiments** for marketplace-wide effects like reserve prices: randomise by geography or time; low power, so use for big decisions.

Also measure: spend per advertiser by arm and hour (to see throttling), budget-exhaustion time, and advertiser-side metrics (cost per conversion, ROI). A model that extracts more revenue by raising prices without improving conversions will lose advertisers over months; track that with a long-term holdout of advertisers.

Report: the budget-split estimate as the decision number, the user-level A/B as an upper bound, and the gap as a measure of interference.

</details>

**Follow-ups:**

- Under budget-split, a campaign with a 10-dollar budget now has 5 dollars per arm. What breaks? (Pacing granularity and minimum-bid effects; exclude or analyse separately.)
- How would you detect interference in an existing user-level test? (Compare outcomes vs a small holdout at different allocation ratios, e.g., 1% vs 50% treatment.)

**Red flags:**

- Suggests increasing traffic to get significance
- Does not identify the direction of the bias

#### Q01.17 — Novelty, primacy and long-term effects
`Level: Staff` · `Type: Strategy` · `Time: ~12 min`

**Ask:** "A recommendation change shows +3% clicks in week one, +1% by week three. Another shows −0.5% sessions in week one, flat by week four. How do you decide what to ship, and how would you estimate long-term effects without running every test for six months?"

**Listen for:**

- Plots daily effect curves; separates new vs returning users
- Distinguishes novelty decay from learning effects (users adapting)
- Long-term holdouts, cohort-based measurement, user-learning estimates
- Surrogate index: predicting long-term outcomes from short-term surrogates, and its assumptions
- Mentions clickbait-type changes that win short and lose long

<details markdown="1">
<summary>Model answer</summary>

First, look at the daily treatment-effect curve, not the cumulative average; the cumulative mean lags and hides decay. Fit a simple decay model such as $\Delta(t) = \Delta_\infty + (\Delta_0 - \Delta_\infty)e^{-t/\tau}$ and estimate $\Delta_\infty$ with a CI.

Segment by user tenure at assignment. New users have no habit, so their effect approximates the long-run steady state; if new users show +1% from day one, the asymptote is likely around +1%. Change one: novelty-driven; ship if +1% is real and guardrails hold. Change two: primacy (users relearning); the effect converging to zero means no harm and possibly long-term gain on other metrics; look at the steady-state engagement quality metrics.

Long-term estimation without six-month tests:

1. **Long-term holdouts**: keep 1-2% of users on the old system for a quarter across a bundle of launches; measures the cumulative effect of a programme of changes, not each one.
2. **User-learning experiments**: the approach described by Hohnhold et al. (2015): expose a cohort to treatment for weeks, then switch them back to control and compare against never-treated users. The residual difference measures how users' behaviour has been changed by exposure.
3. **Surrogate index** (Athey et al., 2019): learn a model from historical data mapping short-term metrics (week-1 engagement vector) to a long-term outcome (6-month retention). Apply it to the experiment's short-term metrics. Valid only if the treatment affects the long-term outcome entirely through the surrogates (surrogacy assumption), which fails for novel kinds of changes, so validate on launches with long-term measurements.

Decision rule: ship based on the estimated asymptote with guardrails, and maintain a long-term holdout to audit the cumulative claims. If the sum of launched short-term wins over a year is +12% but the holdout shows +3%, your short-term metrics are overstating, and your metric hierarchy needs work.

</details>

**Follow-ups:**

- Why might the holdout effect be smaller than the sum of individual launches? (Non-additivity, novelty, winner's curse, interactions, regression to the mean.)
- What's the ethical or product cost of long-term holdouts? (Users deprived of improvements; keep them small and rotate.)

**Red flags:**

- Averages the effect over the whole period and calls it done
- Assumes week-one result is the true effect

#### Q01.18 — Thompson sampling vs UCB for cold-start
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** "We onboard 50,000 new items a day into a feed. Design an exploration mechanism. Compare Thompson sampling and UCB, and tell me what breaks when you move from a textbook bandit to our system."

**Listen for:**

- Beta-Bernoulli Thompson; UCB1 bonus formula; both log regret
- Practical: batching and delayed feedback favour Thompson's randomisation
- Contextual extension: uncertainty in a neural model (last-layer Bayesian, ensembles)
- System issues: exploration budget, position bias in rewards, non-stationarity, logging propensities for OPE
- Business constraints: quality floors, creator fairness

<details markdown="1">
<summary>Model answer</summary>

Textbook: for each item, maintain $\mathrm{Beta}(\alpha_0 + c, \beta_0 + n - c)$. Thompson draws $\tilde p_i$ from each posterior and ranks by the draws. UCB ranks by $\hat p_i + \sqrt{2\ln t / n_i}$. Both achieve logarithmic regret in stationary Bernoulli bandits.

Why Thompson usually wins in production:

- **Batched, delayed feedback.** Rewards arrive minutes to hours later and thousands of decisions happen between updates. UCB is deterministic between updates, so all users see the same "optimistic" items, overexploring them. Thompson randomises across users, spreading exploration.
- **Natural propensities.** Thompson's selection probability can be estimated (by Monte Carlo) and logged, making later OPE possible.
- **Prior integration.** An informative prior from a content-based model (predicted CTR from item features, with an uncertainty) dramatically reduces exploration cost; the prior is the cold-start model.

System realities:

1. **We rank lists, not single arms.** Use the draws as one feature in the ranker or blend: score $= \text{ranker score} + \lambda\,\text{uncertainty bonus}$ only for items under some impression count. Cap exploration to fixed slots or a fraction of impressions (e.g., 5%) so cost is bounded.
2. **Rewards are position-biased.** Update with position-debiased rewards (clicks over expected examination) or explore only in fixed slots.
3. **Non-stationarity.** Items decay; use discounted counts or sliding windows so posteriors do not become overconfident.
4. **Contextual.** Item CTR depends on the user; per-item Beta ignores that. Contextual Thompson with a neural network needs posterior approximations: ensembles of heads, last-layer Bayesian linear regression, or dropout-based approximations. These are under-calibrated in practice; tune the exploration scale empirically.
5. **Objectives beyond clicks.** Exploration should be judged on whether it finds items that become long-term winners; measure "discovery yield" and creator-side metrics.

</details>

**Follow-ups:**

- How would you evaluate the exploration policy offline? (Replay or OPE using logged propensities; online, A/B with long horizon and creator-side metrics.)
- What happens with spammy items that get high early CTR? (Need quality floors and fast negative signals like hides and reports.)

**Red flags:**

- Pure $\epsilon$-greedy on the whole feed without bounding cost
- Ignores delayed and batched feedback

#### Q01.19 — Multiple testing across a metric dashboard
`Level: Staff` · `Type: Strategy` · `Time: ~10 min`

**Ask:** "Each experiment report shows 150 metrics across 12 segments. Teams cherry-pick the significant ones. How would you fix the statistics and the process?"

**Listen for:**

- Expected false positives: about 90 per report at $\alpha = 0.05$ under the null
- FWER vs FDR; Benjamini-Hochberg procedure, assumptions
- Metric hierarchy: primary decision metric, guardrails, diagnostics
- Pre-registration, holdout replication, and shrinkage for reported lifts

<details markdown="1">
<summary>Model answer</summary>

$150 \times 12 = 1800$ tests; under a global null at $\alpha=0.05$ that is about 90 "significant" results per report. Cherry-picking among them is guaranteed to find a story.

Statistics:

- **Benjamini-Hochberg** for diagnostic metrics: sort p-values and reject up to the largest $k$ with $p_{(k)} \le kq/m$. This controls the expected fraction of false discoveries at $q$ under independence or positive dependence, which is a reasonable approximation for correlated engagement metrics. Bonferroni ($\alpha/1800$) is so conservative that teams will ignore it.
- **Shrinkage** of reported lifts: empirical Bayes with a prior fit to historical effect sizes corrects the winner's curse, so the "best segment" estimate is pulled toward the overall effect.

Process:

1. **One primary decision metric** (or a pre-declared composite) per product area, agreed with leadership, tested at $\alpha$.
2. **A few guardrails** (latency, crash rate, revenue, user complaints) with non-inferiority tests and explicit margins.
3. **Everything else is diagnostic**, displayed with FDR-adjusted q-values and visually de-emphasised.
4. **Segment analyses are hypotheses, not results**: a surprising segment effect must replicate in a follow-up test before it drives a decision.
5. **Pre-registration in the platform**: the experiment config records hypothesis and primary metric before launch, and the report highlights deviations.

The cultural point is that a platform should make the honest analysis the default path of least resistance.

</details>

**Follow-ups:**

- When does BH fail? (Arbitrary negative dependence; use Benjamini-Yekutieli, more conservative.)
- A guardrail shows −0.3% revenue, not significant. Ship? (Non-inferiority test with a pre-agreed margin; absence of significance is not evidence of no harm.)

**Red flags:**

- Bonferroni everything and declare victory
- No concept of a primary metric

#### Q01.20 — The control arm learns from the treatment arm
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A new recommendation model ran in a 10% treatment arm for four weeks and showed +2.5% engagement, stable across weeks. After ramping to 100%, the long-term holdout shows only +0.8%. Both arms' models were retrained daily on the pooled logs of all traffic. Explain the mechanism, quantify the direction of the bias, and design an experiment that would have given the right answer.

**Listen for:**

- Shared training data is interference: control's model trains on data generated largely by control (90%) and vice versa; the experiment measures the treatment at 10% share, not at 100%.
- The bias can go either way; here treatment benefited from training on rich data produced by the incumbent policy, or exploration effects that vanish at 100%.
- Data-feedback loops: at 100% treatment, the training distribution changes, popularity concentrates, the model loses the diversity it was benefiting from.
- Fix: data-split experiments (each arm trains only on its own arm's logs), or arm-specific data pools at equal size, plus long-running holdouts.

<details markdown="1">
<summary>Model answer</summary>

**The mechanism.** A/B testing assumes the stable unit treatment value assumption (SUTVA): a user's outcome depends only on their own assignment. Daily retraining on pooled logs breaks it. The treatment model at 10% learns mostly from interactions generated by the control policy (90% of logs); after ramp-up it learns only from its own interactions. So the experiment estimated

$$
\mathbb{E}[Y \mid \text{treatment policy}, \text{training data mostly from control}] - \mathbb{E}[Y \mid \text{control}, \text{mostly control data}],
$$

whereas the launch decision needs the outcome when treatment trains on 100% treatment data.

**Why +2.5% shrank to +0.8%.** Several plausible, testable stories:

1. **Free exploration.** The incumbent shows a broader or different mix of items; the treatment model, which is greedier, gets labels on items it would never show itself. At 100% that coverage disappears, its estimates for tail items go stale, and diversity collapses toward a narrower set.
2. **Feature leakage of popularity.** Counters such as item CTR are computed over all traffic. Treatment pushes some items, their counters rise, and both arms benefit or suffer together, diluting or distorting the difference.
3. **Control contamination in the other direction** can *understate* a win: control's model learns from treatment's better interactions. So the bias direction is not fixed; that is why you must measure it rather than assume.

**Quantifying it.** Compare three cells if you can: treatment trained on pooled data (what you ran), treatment trained only on treatment-arm data, and control trained only on control-arm data. The gap between the first two is the data-interference bias at this allocation. A cheaper diagnostic: run a second test at 50/50; if the effect at 50% differs materially from 10%, the effect depends on allocation, which is direct evidence of interference.

**Design that gets it right: data-split experiments.**

- Each arm's model trains only on logs from users in that arm. Feature counters are also computed per arm.
- Arms must have equal data volume, otherwise the arm with more data wins for reasons unrelated to the model. With a 10/90 split, subsample control's training data to match, or run 50/50 with two dedicated data pools.
- Warm start both from the same snapshot, then run long enough for the feedback loop to reach steady state (weeks, measured by convergence of item-coverage and diversity metrics, not just engagement).
- Cost: duplicated training pipelines and smaller per-arm data, which may itself hurt both arms. Use it for high-stakes model changes, not every tweak.

**Guardrails to add.** Catalogue coverage, Gini of impressions, share of new items receiving impressions, and per-arm exploration rates. A treatment that wins engagement while collapsing coverage is a classic candidate for a feedback-loop mirage.

The general lesson for Staff candidates: in learning systems the policy and the data are coupled. Any shared mutable state, whether training logs, feature counters, caches, budgets or embeddings, is a channel for interference, and the experiment only measures what happens at the allocation you ran.

</details>

**Follow-ups:**

- How do you decide whether the duplicated pipeline cost of data-split experiments is justified for a given change?
- How would you detect this problem retroactively for past launches?
- Relate this to budget-split designs in ads marketplaces (see [the computational advertising chapter](./15_computational_advertising.md)).

**Red flags:**

- Blames the gap entirely on novelty effects without asking about training data.
- Asserts the bias always inflates treatment.
- Proposes cluster randomisation by user geography without addressing the shared training loop.

#### Q01.21 — Launching only where it wins: heterogeneous effects without fooling yourself
`Level: Staff` · `Type: Trade-off` · `Time: ~15 min`

**Ask:** A new ranking model is flat overall (+0.1%, not significant). A data scientist fits a causal forest on the experiment data and finds that for "new users on Android in emerging markets" the effect is +4%, and for "power users on iOS" it is −3%. They propose shipping the model only to segments with positive predicted effect. How do you evaluate this proposal, and what would make you approve it?

**Listen for:**

- Selecting segments on the same data used to estimate their effects inflates the gain (winner's curse); needs honest estimation: sample splitting, cross-fitting or a fresh confirmation test.
- The right object is the value of a targeting *policy*, evaluated out of sample, not per-segment effects.
- Ask whether heterogeneity is plausible and stable (mechanism), and whether segments are defined on pre-treatment covariates.
- Costs: operational complexity of maintaining two models, fairness/consistency concerns, interaction with future experiments.

<details markdown="1">
<summary>Model answer</summary>

**The core problem: selection on noise.** With dozens of segments and a flat average, some segments will show large positive and negative estimates purely by chance. If you pick the positive ones and report their in-sample effect, you are reporting the maximum of noisy estimates, which is biased upward. Causal forests use honest splitting internally, which helps the per-leaf estimates, but the *decision* to ship to the positive leaves and the *estimate of the gain* from doing so still need independent data.

**Frame it as policy evaluation.** Define the targeting policy $\pi(x) \in \{0,1\}$ (ship treatment if predicted CATE $\hat\tau(x) > c$). The quantity that matters is the policy value relative to shipping nothing:

$$
V(\pi) = \mathbb{E}\left[\pi(X)\,\tau(X)\right] .
$$

Estimate it honestly with cross-fitting: split users into $K$ folds; train $\hat\tau$ on $K-1$ folds; apply the policy on the held-out fold; estimate the held-out effect within the targeted group using the randomised assignment (a simple difference in means, or a doubly robust score). Average across folds. Because randomisation was by user, inside any pre-treatment-defined subgroup the difference in means is unbiased.

A useful diagnostic is the **rank-weighted / Qini curve**: sort held-out users by $\hat\tau$ and plot the cumulative realised effect. If the curve is indistinguishable from the diagonal, the model has no real targeting ability and the "segments" are noise.

**Numbers for intuition.** Suppose the emerging-market Android segment is 8% of users. If the overall test had 10M users per arm with per-user standard deviation such that the overall minimum detectable effect is 0.3%, the segment's MDE is about $0.3\% / \sqrt{0.08} \approx 1.1\%$. A +4% estimate in such a segment would be strong evidence *if pre-registered*, but chosen post hoc from, say, 30 candidate segments, a Bonferroni-style bar would require roughly $|z| > 3.1$ instead of 1.96.

**What I would approve.**

1. Segments defined on pre-treatment covariates (platform, market, tenure at assignment), not on behaviour during the test.
2. Out-of-sample evidence: cross-fitted policy value significantly positive, *or* a fresh confirmation experiment targeted at the proposed segments.
3. A plausible mechanism. New users on low-end Android may benefit from a model that favours lighter, more popular content; power users may lose personalisation depth. A story that predicts the sign makes me much more comfortable than a forest leaf with no explanation.
4. Accounting for the cost: two models to train, monitor and keep in sync; experiments on top of a targeted launch become harder to interpret; inconsistent experience across devices for the same user (segment on user, not session).
5. Stability: check that the per-segment effects hold in each week of the test, not just in aggregate.

Often the better outcome is not targeting at all but feeding the insight back into the model: if power users lose, add the features or capacity that the old model used for them, and ship a single model that wins everywhere.

</details>

**Follow-ups:**

- How does the winner's curse correction differ between a pre-registered segment and a data-mined one?
- Your Qini curve is above the diagonal but the confidence band overlaps it. What do you do?
- How would you handle a segment defined by "user tenure", which changes over time?

**Red flags:**

- Accepts the in-sample segment effects as the expected gain.
- Defines segments using post-treatment behaviour (for example, "users who engaged with the new carousel").
- Dismisses heterogeneity entirely; flat averages can hide real, actionable trade-offs.

### Principal

#### Q01.22 — Design the experimentation platform and decision framework
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** "You're the principal responsible for experimentation across search, recommendations and ads: about 2,000 experiments a year, hundreds of millions of users. Leadership complains that experiment results don't add up to business growth and that tests take too long. What do you build and change over the next two years?"

**Listen for:**

- Diagnoses the gap: winner's curse, novelty, interference, metric misalignment, false positives
- Platform investments ranked by ROI: trust checks, variance reduction, sequential testing, interleaving, OPE
- Metric hierarchy tied to long-term value; surrogate models; long-term holdouts as audit
- Marketplace-aware designs for ads; isolation of concurrent tests
- Organisational mechanisms: review councils, pre-registration, calibration of teams' claims

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis first.** The "results don't add up" complaint usually has five causes, and the plan should quantify each:

1. **Winner's curse and false positives.** If 2,000 tests run with typical power of 30-50% on true effects that are mostly tiny, a large fraction of reported wins are noise or overstated. Measure by replicating a random sample of shipped wins.
2. **Novelty and short-horizon metrics.** Week-one clicks overstate long-run value.
3. **Interference.** Ads budgets and marketplace effects inflate user-level results.
4. **Non-additivity.** Launches that touch the same surface cannibalise each other.
5. **Metric misalignment.** Teams optimise local proxies (CTR) that are weakly linked to the business outcome (retention, advertiser ROI).

**Platform (year one), ordered by ROI:**

- **Trust layer by default**: automated SRM detection, A/A pipeline calibration, logging-parity checks, pre-period bias checks; results are blocked from display until checks pass. This is cheap and removes the worst failures.
- **Variance reduction**: CUPED/CUPAC everywhere, correct delta-method variance for ratio metrics, triggered analysis. Typical gains are 30-60% variance reduction, equivalent to adding traffic.
- **Valid sequential monitoring**: confidence sequences for guardrails; fixed horizons for decisions. Kills peeking and lets harmful tests stop early.
- **Funnel**: offline eval and OPE (with logged randomisation), interleaving for rankers, then A/B. Throughput of ranker evaluation rises several-fold.

**Metric system (year one to two):**

- A **north-star decision metric per surface**, derived from a surrogate index for long-term value (e.g., predicted 90-day retention or advertiser lifetime value), validated against historical long-horizon data.
- **Guardrails** with explicit non-inferiority margins.
- **Empirical-Bayes shrinkage** on all reported lifts, so the sum of shipped lifts is an honest forecast.
- **Long-term holdouts** per product area, refreshed each half, as the audit of the whole programme. The reconciliation between holdout and sum of launches is a published number each quarter.

**Marketplace experimentation:** budget-split infrastructure in ads; switchback and geo designs for pricing and reserve changes; a registry of interference-prone surfaces that forces the appropriate design.

**Organisational changes:**

- An experiment review forum for high-impact launches, run by senior scientists with a written rubric; not a gate for every test.
- Pre-registration of hypotheses and primary metrics in the platform.
- Team-level "claim calibration": compare each team's predicted lifts with holdout-realised lifts; teams whose claims are consistently inflated get more scrutiny.
- Education: a short internal course and templates; the platform defaults do most of the work.

**Trade-offs I'd call out:** stricter statistics will slow the apparent launch rate and reduce headline wins in the short term; leadership must accept that in exchange for forecasts that match reality. Interleaving and OPE need serving-side randomisation, which has a small user-experience cost that must be budgeted. Surrogate indices can be gamed; refresh and validate them.

**Success measures after two years:** sum of shipped shrunk lifts within ±25% of the holdout-measured effect; median time-to-decision down by 40%; SRM incidence near zero in reported results; experiment capacity up 2-3x from variance reduction and interleaving.

</details>

**Follow-ups:**

- Build vs buy the platform? (Commercial tools cover assignment and basic stats; marketplace designs, interleaving, OPE and deep logging integration are usually built in-house; hybrid is common.)
- A VP wants to ship a launch the review forum rejected. How do you handle it? (Make the risk explicit in money terms; offer a holdout-based ship with a pre-agreed rollback criterion.)

**Red flags:**

- Pure statistics answer with no organisational mechanism
- Proposes more traffic per test as the main lever

#### Q01.23 — When can offline evaluation replace online tests?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "Our team runs offline NDCG and OPE, then A/B tests. A director proposes skipping A/B for 'small' ranking changes if OPE is positive, to triple velocity. What's your position, and what would it take to make it safe?"

**Listen for:**

- Nuanced position: conditional yes, gated by validated agreement between OPE and A/B
- Defines "small" in terms of policy divergence (weight distribution), not lines of code
- Requires serving-side randomisation and propensity logging as infrastructure
- Proposes a validation programme and a risk-based tiering
- Keeps guardrail and holdout coverage for safety

<details markdown="1">
<summary>Model answer</summary>

Position: yes for a well-defined class of changes, after a validation programme, and never without residual online monitoring.

Why it can work: OPE with good propensities estimates the same quantity as an A/B test for short-horizon metrics, without interference from the measurement itself. When the new policy is close to the logging policy, importance weights are near 1, variance is small, and estimates are reliable.

Why it often fails:

- **Support**: production rankers are near-deterministic; without randomisation, OPE extrapolates.
- **Short-horizon only**: OPE evaluates immediate rewards under the logged context distribution; it cannot see feedback loops, user learning, or creator-side responses.
- **Slate structure**: position and interaction assumptions in slate estimators may be wrong.
- **System effects**: latency, caching, and downstream components behave differently with a new model.

What it takes:

1. **Infrastructure**: serving-side randomisation on a small traffic slice (Plackett-Luce sampling at a temperature, or adjacent swaps), with exact propensities logged; the "exploration tax" should be measured and budgeted, typically a fraction of a percent of engagement.
2. **Define "small" by divergence**: effective sample size $n_{\text{eff}} = (\sum w)^2/\sum w^2$ relative to $n$, or the KL divergence between $\pi$ and $\mu$. A change qualifies only if $n_{\text{eff}}/n$ exceeds a threshold, say 0.3.
3. **Validation programme**: for two quarters, run OPE and A/B on every qualifying change. Measure the rank correlation and sign agreement between OPE and A/B estimates; require, say, 90% sign agreement and calibrated intervals (A/B estimates fall within OPE CI at nominal rates).
4. **Tiering**: Tier 1 (small divergence, no new features, same objective): OPE plus a staged rollout with guardrail monitoring. Tier 2 (new features or objective changes): interleaving plus a short A/B. Tier 3 (new candidate sources, UI, objectives): full A/B with long-term holdout.
5. **Audit**: a long-term holdout across all Tier 1 launches; if cumulative realised effect diverges from the OPE-predicted sum, tighten the tier.

The director gets more velocity, but tied to evidence and with a kill switch; that is easier to defend than either "never" or "always".

</details>

**Follow-ups:**

- How does the randomisation slice itself bias the evaluation? (It is a different policy; estimates are for the randomised traffic context, so use it only for weighting, not as the deployment target.)
- What if OPE and A/B disagree systematically in one direction? (Model or propensity bias; investigate position model and reward definition before trusting either.)

**Red flags:**

- Absolute "never skip A/B" without engaging with the cost of velocity
- Accepts OPE results from a deterministic logger

#### Q01.24 — Post-mortem of a shipped false win
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "Last year your org shipped a new retrieval model with a reported +2.1% conversion lift. Six months later, the long-term holdout shows no detectable effect. Run the post-mortem: hypotheses, how to discriminate between them, and what you change."

**Listen for:**

- Enumerates hypotheses with mechanisms: false positive, winner's curse, novelty, interference, cannibalisation by later launches, metric drift, holdout contamination
- Proposes specific discriminating analyses for each
- Distinguishes individual error from systemic process failure
- Concrete changes to process and platform, not blame

<details markdown="1">
<summary>Model answer</summary>

**Hypotheses and discriminating tests:**

1. **Statistical false positive or winner's curse.** Check the original test: power, p-value, how many variants were tried before this one, whether the primary metric was pre-declared. If it was the best of six variants at $p=0.03$, the shrunk estimate might be +0.5%, which the holdout cannot detect. Re-estimate with empirical-Bayes shrinkage using the historical effect distribution.
2. **Novelty.** Examine the daily effect curve in the original test and new vs returning users. A decaying curve with new users near zero indicates novelty.
3. **Interference or budget effects.** If conversion lift came from ads with budgets, or from inventory constraints (limited stock), user-level testing overstated it. Check spend and inventory exhaustion by arm.
4. **Cannibalisation by later launches.** Subsequent launches (a new ranker, a UI change) may capture the same conversions; non-additivity means the retrieval gain is real in isolation but redundant in the current stack. Test: an ablation that removes the retrieval model from the current stack.
5. **Holdout validity.** Is the holdout actually isolated? Caches, shared embeddings, or model training on treatment data can leak improvements into the holdout. Check whether the holdout's models are trained on data generated by treated users; that pulls the holdout toward treatment.
6. **Metric or logging drift.** Conversion attribution windows or definitions might have changed between the test and the holdout read; a pixel change can move baseline conversions by several percent.
7. **Power of the holdout.** A 1% holdout might have an MDE of 3% on conversions; "no detectable effect" may be "underpowered". Compute its CI and check whether +2.1% is actually excluded.

**Process:**

- Reconstruct the timeline of launches and config changes; collect the original analysis; run the discriminating analyses in parallel; write it up blamelessly with quantified contributions where possible (e.g., shrinkage accounts for 1.0 points, novelty 0.6, cannibalisation unclear).

**What changes:**

- Shrinkage on all reported lifts and a published "forecast vs realised" ledger.
- Minimum test duration and novelty checks for retrieval and ranking.
- Holdouts sized for adequate power and isolated from training data feedback (train holdout models only on holdout traffic, or accept and quantify the leakage).
- Ablation tests yearly for major components, to detect redundancy.
- Pre-registration and a cap on variants per test, or explicit multiple-comparison handling.

The Principal-level insight is that a single false win is rarely a person's mistake; it is the expected output of a process with known biases, and the fix is to make the process produce calibrated forecasts.

</details>

**Follow-ups:**

- Leadership asks whether to roll back the model. What do you recommend? (Depends on cost: if it is more expensive to serve and the effect is null, roll back via a proper test; otherwise keep and invest in measurement.)
- How do you communicate this without destroying trust in experimentation? (Frame as calibration improvement with a quantified forecast-accuracy metric going forward.)

**Red flags:**

- Blames the team or a single analyst
- Takes "holdout shows nothing" at face value without checking its power

#### Q01.25 — Replacing a two-week click metric with a validated long-term surrogate
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Your company decides launches on two-week engagement lifts, but leadership suspects that many shipped wins eroded 6–12 month retention and subscription revenue. You are asked to propose a multi-year plan to make experiment decisions predictive of long-term value. What do you build, how do you validate it, and how do you get 40 product teams to adopt it?

**Listen for:**

- Surrogate index: predict long-term outcome from a vector of short-term metrics, trained on historical data; use it as the decision metric (Athey et al., 2019).
- Validation across past experiments, not just across users: does the surrogate's predicted effect match the realised long-term effect in holdouts?
- Surrogacy assumption can fail when a treatment moves the long-term outcome through a channel not captured by the surrogates; guard with long-term holdouts and periodic recalibration.
- Org: phased rollout, shadow reporting, metric governance, incentives and a clear escalation path when surrogate and short-term metrics disagree.

<details markdown="1">
<summary>Model answer</summary>

**Diagnose first.** Before building anything, quantify the problem. Use existing long-running holdouts or reverse experiments on a sample of past launches: what fraction of two-week wins showed a smaller, zero or negative effect on 6-month retention? If the correlation between short-term and long-term effects *across experiments* is already 0.8, the problem is small and the fix is a better guardrail. If it is 0.3, you have a structural problem worth a multi-year investment.

**Year 1: build and validate a surrogate index.**

- Assemble a panel of short-term outcomes $S$ measured in the first two weeks: sessions, active days, satisfied-session rate, saves, subscriptions started, explicit negative feedback, notification disables, content diversity consumed.
- Train a model $g(S) \approx \mathbb{E}[Y_{\text{long}} \mid S]$ on historical users, where $Y_{\text{long}}$ is 6-month retention or revenue. The surrogate index for an experiment is the treatment-minus-control difference in $g(S)$.
- The identifying assumption is **surrogacy**: treatment affects $Y_{\text{long}}$ only through $S$. It is untestable in general, so validate empirically *at the level that matters*: across, say, 50–200 past experiments with long-term readouts, regress realised long-term effects on surrogate-predicted effects. You want slope near 1, high correlation, and sign agreement on the experiments that mattered.
- Validation pitfalls: user-level prediction accuracy says little about effect-level accuracy, because treatments move users along directions that may differ from natural variation; and selection bias, because past experiments are the ones teams chose to run.

**Year 2: make it the decision metric, safely.**

- Shadow phase (one or two quarters): report the surrogate index next to the current OEC on every experiment, without changing decision rules. Collect disagreements and review them.
- Adopt: surrogate index becomes the primary metric; short-term engagement becomes diagnostic. Keep explicit guardrails (latency, crashes, policy, revenue floors).
- Maintain a **long-term holdout program**: a small percentage of users held back from bundles of launches per quarter, measured at 6–12 months, as the ground truth that recalibrates $g$ and catches surrogacy failures.

**Year 3: make it self-correcting.** Retrain and revalidate the surrogate on a schedule; track its across-experiment calibration as a platform SLO; flag experiment classes where it fails (for example, notification changes, pricing, which act on long-term outcomes through channels outside $S$) and require longer tests or holdouts for those.

**Adoption across 40 teams.** This is the harder half.

1. Show, with their own history, which past wins the surrogate would have rejected and what the holdouts later said. Concrete reversals change minds; methodology papers do not.
2. Align incentives: team goals and performance reviews must reference the same metric, or teams will optimise the old one.
3. Make it cheap: the platform computes it automatically with variance estimates; no team writes custom pipelines.
4. Governance: a small metrics council owns the definition, versioning and change process; changes are announced with backfilled history so trends are comparable.
5. An escalation path when short-term metrics are strongly positive and the surrogate is negative, with a pre-agreed default.

**Risks I would name to leadership.** The surrogate is a model and can be gamed (teams optimising its inputs directly); it can be wrong for novel product types; and it moves slowly when the product changes. The holdout program and recalibration cadence are the insurance, and their cost, a few percent of traffic forgoing launches, should be agreed up front.

</details>

**Follow-ups:**

- How would you detect that a team is gaming one of the surrogate's inputs?
- What sample of past experiments do you need to validate effect-level calibration with useful precision?
- How does a surrogate index differ from simply choosing a better single proxy metric?

**Red flags:**

- Validates the surrogate only by user-level AUC or $R^2$.
- Proposes running every experiment for six months.
- Treats adoption as a communications problem rather than an incentives and governance problem.

#### Q01.26 — Many small tests or few big ones: allocating finite traffic
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your search org has 100M daily users and about 300 candidate ideas per quarter, now growing fast because LLM-assisted development makes ideas cheaper to build. Traffic is the binding constraint. Leadership asks: should we run many small, short experiments or fewer large, well-powered ones? Give a principled answer, the data you would use, and the policy you would set.

**Listen for:**

- The answer depends on the distribution of true effects: thin-tailed favours fewer, larger tests; fat-tailed favours many cheap screens to find rare big wins (Azevedo et al., 2020, "A/B Testing with Fat Tails").
- Estimate that distribution empirically from past experiments by deconvolving observed effects and their standard errors (empirical Bayes).
- Staged funnel: cheap offline/LLM-judge screens, interleaving, small short tests, then large confirmation tests for promising ideas.
- Shrinkage-based decisions and expected value of information, not fixed p-value thresholds; keep false-win rate and long-term holdouts in view.

<details markdown="1">
<summary>Model answer</summary>

**Reframe as a portfolio problem.** Each idea $i$ has an unknown true effect $\tau_i$ drawn from a prior $G$. Giving it $n_i$ users yields an estimate $\hat\tau_i \sim \mathcal{N}(\tau_i, \sigma^2/n_i)$. You launch if the posterior mean is positive (net of cost). The objective is total expected value of launched ideas subject to $\sum_i n_i \le N$. The optimal allocation depends almost entirely on the shape of $G$.

- **Thin tails** (most ideas have small effects of similar size): the value of an experiment comes from getting the sign right on small effects, which needs precision. Prefer fewer, larger tests.
- **Fat tails** (most ideas do nothing, a few are huge): the value comes from *finding* the rare outliers. A large outlier is detectable with a small sample, so it is better to screen many ideas cheaply and spend big traffic only on those that look promising. Running each test at full power wastes traffic on confirming tiny effects.

**Estimate $G$ from your own history.** Take the last several hundred experiments with their estimates $\hat\tau_j$ and standard errors $s_j$. Fit a prior (for example a scale mixture of normals or a nonparametric NPMLE) by maximising $\prod_j \int \mathcal{N}(\hat\tau_j; \tau, s_j^2)\, dG(\tau)$. Report: fraction of near-zero effects, tail index, and how the posterior shrinks typical "wins". In mature search and ads products the typical finding is a large spike near zero and moderately fat tails, with most observed wins shrinking by half or more.

**Back-of-envelope.** Suppose 70% of ideas have $\tau \approx 0$, 28% have $|\tau| \sim 0.1\%$, and 2% have $\tau \sim 1\%$. A test with MDE 1% needs about 1/100 the traffic of a test with MDE 0.1% (MDE scales as $1/\sqrt{n}$). So with the traffic for one 0.1%-powered test you can screen about 100 ideas at 1% MDE, expecting to find about two big wins. Unless the small effects compound to more than the big ones, screening wins.

**The policy I would set.**

1. **Funnel.** Offline metrics and LLM-judge or human side-by-side evaluation filter first (cheap, no traffic). Interleaving for ranking changes gives 10–100x sensitivity for preference direction. Then a short, small online screen. Then a well-powered confirmation test with the full metric set and guardrails for candidates passing the screen.
2. **Empirical-Bayes decisions.** Launch on shrunken posterior effects, not raw p-values; this automatically discounts noisy wins and corrects the winner's curse when forecasting impact.
3. **Traffic markets, not first-come queues.** Allocate traffic by expected value of information: ideas with large prior uncertainty and large potential upside get traffic first. Reserve a fixed share for long-term holdouts and for platform health (A/A, guardrail validation).
4. **Overlapping layers.** Run orthogonal experiments in independent layers so total capacity multiplies, with interaction checks between layers that touch the same surface.
5. **Revisit $G$ quarterly.** As LLM-assisted development floods the funnel with ideas, the prior likely shifts toward more near-zero ideas, which strengthens the case for cheap screening and raises the bar for confirmation.

**Risks.** Small screens have high false-negative rates for modest but real effects; incrementalism across many 0.1% changes can matter for mature products, so keep a lane for well-powered tests of strategically important but small changes. Screens also favour short-term-visible effects; pair with the long-term surrogate and holdouts.

</details>

**Follow-ups:**

- How would you detect that your estimated prior $G$ is distorted by teams only registering experiments they expected to win?
- How does an overlapping-layer design change effective capacity, and when do interactions invalidate it?
- What would make you go back to fewer, larger tests?

**Red flags:**

- Answers "always run fully powered tests" or "always run more tests" without reference to the effect distribution.
- Uses a fixed $p < 0.05$ rule regardless of prior and cost.
- Ignores cheap pre-online screening and interleaving.

## Case study / design exercise

**Prompt.** You own experimentation for a two-sided marketplace app (local services: buyers request jobs, providers accept them) that also runs a sponsored-listing ads product. The ranking team wants to launch a new provider-ranking model that uses a learned user embedding. Design how you will decide whether to launch it.

**Constraints and numbers.**

- 30M weekly active buyers in 400 cities; 600k active providers; providers have limited capacity (about 5 jobs a day).
- Primary business outcome: completed jobs per buyer per week (mean 0.4, standard deviation 1.1); pre-period correlation of this metric at user level is 0.55.
- Sponsored listings: 40k advertisers with daily budgets; 60% exhaust budgets before end of day.
- The ranking team claims a +1.5% lift in completed jobs from an offline replay.
- Leadership wants a decision within six weeks.

**Expected phases.**

1. **Clarify the estimand (5 min)**: marketplace-level completed jobs, not buyer-level clicks; both sides' welfare; advertiser ROI.
2. **Identify interference (10 min)**: provider capacity constraint (treatment buyers book providers control buyers would have used), ads budget sharing, city-level supply-demand balance.
3. **Choose designs (10 min)**: a buyer-level A/B for sensitivity and diagnostics; a city-level (cluster) or switchback design for the marketplace-level effect; budget-split for ads.
4. **Power and variance (5-10 min)**: compute buyer-level MDE with CUPED; recognise city-level power is much lower and plan stratification/matched pairs.
5. **Guardrails and decision rule (5 min)**: provider earnings concentration, cancellation rate, advertiser cost per lead; pre-registered decision.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Estimand | Defines marketplace-level completed jobs as the goal | Adds provider-side and advertiser-side welfare; distinguishes short- and long-run equilibrium |
| Interference | Identifies capacity and budget interference and their bias direction | Quantifies bias by comparing buyer-level and city-level estimates; proposes allocation-ratio tests |
| Design | City-level randomisation or switchback with sensible unit and period | Combines designs into a portfolio; matched-pair cities; budget-split for ads; explicit carryover handling |
| Power | Correct buyer-level sample size with CUPED | Realistic cluster-level power with stratification and the honest conclusion on detectability in six weeks |
| Decision | Pre-registered primary metric and guardrails | Decision under uncertainty with expected value, rollback plan and long-term holdout |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Buyer-level A/B (diagnostic and upper bound).** Per-arm MDE with $n$ = 15M buyers per arm, $\sigma = 1.1$, CUPED variance factor $1 - 0.55^2 = 0.70$:

$$
\delta = 2.8\sqrt{\frac{2 \times 0.70 \times 1.21}{1.5\times10^7}} \approx 2.8 \times 3.36\times10^{-4} \approx 9.4\times10^{-4},
$$

about 0.24% relative to the mean of 0.4. Plenty of power, but the estimate is biased upward because treatment buyers take scarce provider capacity from control buyers in the same city.

**City-level cluster experiment (decision metric).** Randomise 400 cities into matched pairs (by size, supply-demand ratio, pre-period trends), 200 pairs. The effective sample is 200 pairs; with pre-period adjustment on city-level weekly completed jobs, city-level noise in percentage terms is perhaps 3-5% per week; averaged over 4 weeks and 200 pairs, the MDE is roughly 0.8-1.2% relative. A true +1.5% is detectable; a realistic shrunk +0.7% is likely not. Say so to leadership.

**Switchback alternative.** Alternate treatment and control per city in 2-hour or daily windows. Capacity carryover (jobs booked in one window performed in the next) means discarding a burn-in at each switch. Higher power than city-level clustering because each city serves as its own control, but captures only short-run equilibrium.

**Ads.** Budget-split all sponsored listings: half budget for each arm in the buyer-level test. In the city-level test, ads are naturally separated by city if budgets are city-scoped; otherwise budget-split by city arm.

**Guardrails.** Provider earnings Gini (the model might concentrate jobs on top providers), cancellation and no-show rate, buyer complaints, advertiser cost per lead with non-inferiority margins.

**Decision.** Primary: city-level completed jobs per buyer, CUPED-adjusted, matched-pair analysis. Report buyer-level estimate as the upper bound and the gap as measured interference. If city-level is positive and significant or the posterior probability of a positive effect exceeds a pre-agreed threshold with guardrails intact, launch to 90% with a 10% city-level holdout for a quarter. If inconclusive, extend or launch with holdout, depending on serving cost.

</details>

## Rapid-fire round

1. What is the "rule of 16"?
2. Why does CUPED not introduce bias?
3. How does the posterior variance of a Beta-Binomial CTR estimate scale as impressions $n$ grow?
4. What does SNIPS normalise by?
5. Name three causes of SRM.
6. Why does a one-sided test require fewer samples, and why is it usually wrong to use one?
7. What does the design effect $1 + (m-1)\,\mathrm{ICC}$ measure?
8. When is interleaving the wrong tool?
9. Thompson sampling or UCB under batched delayed feedback?
10. What does the doubly robust estimator need to be correct?
11. What does Benjamini-Hochberg control?
12. Why is AUC blind to calibration?
13. What is the correction for negative downsampling?
14. In a switchback experiment, what determines the period length?
15. Why do new users help diagnose novelty effects?

<details markdown="1">
<summary>Answers</summary>

1. With $\alpha=0.05$ two-sided and 80% power, $n \approx 16\sigma^2/\delta^2$ per arm.
2. The covariate is measured before assignment, so its expectation is the same in both arms and the adjustment cancels in the difference.
3. It shrinks roughly as $p(1-p)/n$; the prior's influence vanishes as data accumulates.
4. The sum of importance weights, $\sum_i w_i$, instead of $n$.
5. Treatment-dependent logging or crashes, post-assignment filtering (bots), outcome-dependent triggering, assignment or caching bugs, redirects.
6. All of $\alpha$ is placed in one tail, so the critical value is 1.645 instead of 1.96; it is wrong when you would act on a harmful result, which you nearly always should.
7. The variance inflation from clustering $m$ correlated observations per randomisation unit.
8. When the change affects whole-page layout, candidate sets, latency, auctions, or non-click outcomes like revenue and retention.
9. Thompson; its randomisation spreads exploration across users between updates.
10. Either correct propensities or a correct reward model (plus overlap for the IPS part).
11. The expected proportion of false discoveries among rejected hypotheses.
12. It depends only on the ordering of scores; any monotone transform leaves it unchanged.
13. $p = wp'/(wp' + 1 - p')$ with $w$ the negative keep rate.
14. It must exceed the carryover time of the system (e.g., time for supply to rebalance), while being short enough to get many periods.
15. They have no habits formed under the old experience, so their effect approximates the steady-state effect.

</details>

## Preparation notes for candidates

- Derive, do not memorise: practise CUPED, the delta method, IPS unbiasedness, and the Beta posterior on paper until each takes under three minutes.
- Do numbers in your head: sample sizes, chi-square for SRM, posterior means. Interviewers notice candidates who reach for intuition with arithmetic.
- For every method, know the assumption that breaks first in production: independence (clustering), SUTVA (interference), overlap (deterministic logging), stationarity (novelty).
- Build something: simulate an A/A test with clustered users and see the naive test's false-positive rate; implement team-draft interleaving and SNIPS on a public click log.
- Common traps: reading cumulative-average effect plots, reporting the best segment, ignoring SRM, treating p-values as effect sizes, and forgetting that ads budgets couple arms.
- At Staff and Principal level, always end with the decision: what you would ship, the risk you accept, and how you would know if you were wrong.

## Further reading

- Kohavi, Tang and Xu, 2020, *Trustworthy Online Controlled Experiments* — the practitioner's reference for A/B testing pitfalls, SRM and metrics.
- Deng et al., 2013, *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data* — the CUPED paper.
- Deng, Knoblich and Lu, 2018, *Applying the Delta Method in Metric Analytics* — ratio metrics done right.
- Johari et al., 2017, *Peeking at A/B Tests: Why It Matters, and What to Do About It* — always-valid p-values and mSPRT.
- Benjamini and Hochberg, 1995, *Controlling the False Discovery Rate* — the FDR procedure.
- Chapelle et al., 2012, *Large-Scale Validation and Analysis of Interleaved Search Evaluation* — interleaving sensitivity and agreement with A/B.
- Dudík, Langford and Li, 2011, *Doubly Robust Policy Evaluation and Learning* — DR estimator.
- Swaminathan and Joachims, 2015, *The Self-Normalized Estimator for Counterfactual Learning* — SNIPS.
- Joachims, Swaminathan and Schnabel, 2017, *Unbiased Learning-to-Rank with Biased Feedback* — IPW for position bias.
- Wang et al., 2018, *Position Bias Estimation for Unbiased Learning to Rank in Personal Search* — estimating examination with EM and randomisation.
- Hohnhold, O'Brien and Tang, 2015, *Focusing on the Long-term: It's Good for Users and Business* — measuring user learning effects.
- Athey, Chetty, Imbens and Kang, 2019, *The Surrogate Index* — long-term effects from short-term surrogates.
- Liu et al., 2021, *Trustworthy Online Marketplace Experimentation with Budget-split Design* — ads interference.
- Russo et al., 2018, *A Tutorial on Thompson Sampling* — bandits in practice.
- He et al., 2014, *Practical Lessons from Predicting Clicks on Ads at Facebook* — calibration and negative downsampling correction.
