---
title: "34 - Forecasting for Marketplaces and Ads"
tags: [interviews, forecasting, time-series, ads, marketplaces, capacity-planning, anomaly-detection, probabilistic-forecasting]
---

# 34. Forecasting for marketplaces and ads

[Contents](../README.md) | [Previous: Responsible AI, fairness and LLM security](./33_responsible_ai_fairness_and_llm_security.md) | [Next: Recsys training infrastructure](./35_recsys_training_infrastructure.md)

> *A forecast is a promise about the future priced in someone else's money; say which quantile you are promising.*

## Why this matters at Staff and Principal level

Ranking teams tend to think forecasting is someone else's problem, the finance team's spreadsheet or the supply-chain group's ARIMA. In practice forecasting sits underneath almost every commitment a search, recommendation or ads business makes. A guaranteed-delivery contract sells impressions that do not exist yet. A campaign-setup tool tells an advertiser "estimated 40k to 60k daily reach" before a single auction is run. A marketplace sets fees and seller incentives against projected demand. The infrastructure team buys GPUs nine months before the model that needs them is trained. The on-call engineer is paged because a KPI fell outside a band that is itself a forecast. When these forecasts are wrong the damage is asymmetric and very visible: make-goods to angry advertisers, stock-outs, idle clusters, alert fatigue that hides the real outage.

At Staff level the bar is that a candidate treats a forecast as a *distribution feeding a decision*, not a number feeding a dashboard. They should derive why pinball loss recovers a quantile, choose which quantile from the cost asymmetry (the newsvendor argument), evaluate with scale-free metrics under a rolling-origin backtest without leakage, reconcile a hierarchy of forecasts so that regions add up to the total, and know when a gradient-boosted global model beats a per-series ETS. At Principal level the questions become organisational and economic: should the company build a forecasting platform or let every team roll its own, what is the forecast contract between the ads sales organisation and the ad server, how do you forecast through interventions the business itself causes, and how do you communicate uncertainty to executives who want one number.

Where senior candidates plateau: they reach for an LSTM, report MAPE on a random split, produce point forecasts with no intervals, and cannot connect the forecast to the decision it drives. They forget that the business's own actions (a promotion, a ranking launch, a price change) change the series they are predicting, so a model trained on history is forecasting a counterfactual nobody will observe. And they treat anomaly detection as "three sigma" without noticing that ten thousand metrics checked every five minutes at three sigma is several thousand pages a day.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Methods | Fits ETS, ARIMA or Prophet; knows seasonality and trend | Chooses between local statistical, global GBDT and deep models with reasons; handles intermittency and hierarchy | Sets a portfolio strategy: baselines, global models, foundation models, and when each earns its cost |
| Uncertainty | Reports a point forecast and maybe an interval | Trains quantile or distributional models; evaluates with pinball and CRPS; checks calibration | Designs uncertainty contracts with consumers (sales, finance, infra) and how they are priced |
| Evaluation | MAPE on a holdout | Rolling-origin backtests, MASE and WAPE, leakage audit, slice by horizon and segment | Ties forecast error to decision cost; forecast value added versus naive at the org level |
| Decisions | Hands the forecast to someone else | Derives the newsvendor quantile, safety stock and overbooking level | Owns the end-to-end decision system: forecast, allocation, risk policy, feedback |
| Interventions | Ignores them or adds a holiday dummy | Models promotions and launches as covariates; separates baseline from lift | Builds causal forecasting with experiments and counterfactual baselines across teams |

## Primer: what you must own

This primer covers forecasting as it is actually used in ads and marketplaces: predicting impressions, demand, traffic, compute and business metrics so that someone can make a decision. It starts with where forecasts are consumed, then builds up the classical methods, hierarchies, intermittent demand and probabilistic forecasts, then moves to global machine-learning models and how to evaluate them honestly. The second half turns forecasts into decisions: interventions, the newsvendor and guaranteed contracts, reach planning with sketches, anomaly detection, capacity planning and communicating uncertainty. Each section opens with the idea in one sentence and a small worked example before any formula.

### 1. Where forecasting shows up

**The idea in one sentence.** Almost every forecast in an ads or marketplace company is consumed by an optimiser or a person who has a cost function, and that cost function decides what a "good" forecast is.

**Building intuition.** Picture a sales rep who wants to sell "5M impressions to women 25-34 in Germany on mobile in March". Nobody keeps a separate history for that exact slice, because there are millions of possible slices. Instead the system forecasts total German traffic for March, say 100M impressions, and then looks at a sample of recent impression logs. If 6% of the sampled impressions match the targeting, the estimated supply is $0.06 \times 100\text{M} = 6\text{M}$. But other contracts may already claim some of those same impressions, so the rep can safely sell less than 6M. That small story contains most of the chapter: a traffic forecast, a sample-based segment estimate, an allocation problem, and a decision about how conservative to be.

The diagram below shows how one pool of historical logs feeds many forecasting problems, each with its own downstream consumer.

```mermaid
flowchart LR
    A[Historical logs] --> B[Forecast models]
    B --> C[Ad inventory and reach]
    B --> D[Budget delivery estimates]
    B --> E[Marketplace demand and supply]
    B --> F[Traffic and GPU capacity]
    B --> G[KPI baselines and anomaly bands]
    C --> H[Guaranteed contracts and pricing]
    D --> I[Advertiser setup and pacing]
    E --> J[Inventory incentives and fees]
    F --> K[Procurement and autoscaling]
    G --> L[Alerting and planning]
```

**The recurring use cases, with what makes each hard.**

- **Ad inventory (impression) forecasting for guaranteed delivery.** Sell "5M impressions to women 25-34 in Germany on mobile in March". The targeting space is combinatorial (the number of possible slices explodes as you combine dimensions), so you cannot keep one series per segment. Instead you forecast aggregate traffic and use sampled impression logs to estimate the fraction matching any boolean targeting expression. Contracts overlap, so supply must be *allocated*, not merely counted (Section 14).
- **Reach and frequency planning.** How many *unique* users will a campaign reach at a given budget, and how often will each see it? This requires distinct counting (sketches such as HyperLogLog) and a model of the frequency distribution (Section 15).
- **Budget delivery forecasting.** For an auction campaign with a bid, budget and targeting, estimate daily impressions, clicks, conversions and spend. This is usually done by replaying sampled historical auctions with the new campaign inserted, combined with a traffic forecast for the future period.
- **Marketplace demand and supply.** Units sold per item-location, seller or creator supply (new listings, new videos), driver or host availability. Many series are intermittent (mostly zeros, Section 6), and the hierarchy (item, category, region) matters (Section 5).
- **Query volume trends.** Seasonal and emerging queries, used for index freshness, caching, ad keyword pricing and merchandising.
- **Traffic and capacity planning.** Peak QPS per service, GPU hours for training and inference, storage growth. Lead times are long and costs are asymmetric (Section 17).
- **KPI forecasting.** Planning targets ("what revenue will we do next quarter without new launches") and seasonal baselines for anomaly detection (Section 16).

**The thing nobody tells you.** In most of these problems, the forecast is consumed by an optimiser or a human with a cost function. If you do not know that cost function, you do not know which quantile to produce, which horizon matters, or which errors to minimise. A GPU buyer who loses nine times more from a shortage than from idle hardware needs a high quantile, not the mean; a finance team reconciling to a quarterly total cares about bias over 90 days, not daily noise. Always ask "who consumes this, and what does a mistake cost them?" before choosing a model or a metric.

### 2. Decomposition, STL and the seasonal naive baseline

**The idea in one sentence.** Most business series are a slow-moving trend plus repeating seasonal patterns plus holiday effects plus noise, and separating those pieces is the first step to both forecasting and anomaly detection.

**Building intuition.** Think of daily traffic to a shopping app. There is a long-run trend (the app is growing), a weekly pattern (weekends are busier), a yearly pattern (November and December spike), one-off holiday and event effects (Black Friday), and leftover noise. Often there are several seasonalities at once: daily, weekly and yearly.

Now suppose weekends run 20% above weekdays. When the weekday level is 1,000 visits, weekends are 1,200, a swing of 200. A year later the weekday level has doubled to 2,000, and weekends are 2,400, a swing of 400. The *size* of the weekly swing grew with the level. That is the signature of a multiplicative series.

**The formulas.** The two standard forms are

$$
y_t = T_t + S_t + R_t \qquad \text{and} \qquad y_t = T_t \, S_t \, R_t .
$$

Here $y_t$ is the observed value at time $t$, $T_t$ is the trend, $S_t$ the seasonal component and $R_t$ the remainder (noise). The multiplicative form becomes additive after taking a log, because $\log y_t = \log T_t + \log S_t + \log R_t$. Multiplicative (or additive-on-log) is usually the right choice for traffic and revenue, where the weekly swing scales with the level, as in the example above.

**STL.** STL stands for Seasonal-Trend decomposition using Loess (Cleveland et al., 1990). Loess is local weighted regression: a smooth curve fitted by many small weighted regressions. STL alternates two smoothing steps:

1. Smooth each seasonal sub-series with loess (for example all Mondays together, all Tuesdays together) to estimate the seasonal component.
2. Remove that seasonal component and smooth the deseasonalised series with loess to estimate the trend.

An optional robustness loop downweights outliers so a single outage does not bend the trend.

STL is the workhorse for anomaly-detection baselines because it is robust and handles any seasonal period. But it is a *decomposition*, not a forecaster: to forecast you still need to extrapolate the trend and seasonal components with some other method. MSTL extends STL to multiple seasonal periods (for example daily and weekly together).

**The seasonal naive baseline.** The simplest seasonal forecast is "same hour last week":

$$
\hat y_{t+h} = y_{t+h-m} .
$$

Here $\hat y_{t+h}$ is the forecast $h$ steps after the last observed time $t$, and $m$ is the seasonal period (for hourly data with weekly seasonality, $m = 168$). If last Monday at 9am the service handled 5,000 QPS, the seasonal naive forecast for next Monday at 9am is 5,000 QPS.

**Why it matters in practice.** Seasonal naive is the baseline every model must beat, and it is surprisingly hard to beat at short horizons on strongly weekly traffic. If a sophisticated model cannot beat it in a backtest (Section 11), the model is not ready.

### 3. Exponential smoothing (ETS)

**The idea in one sentence.** Exponential smoothing keeps a running estimate of the level (and optionally trend and season) that it nudges towards each new observation, so recent data counts more than old data.

**Building intuition.** Suppose your current estimate of daily orders is 100 and today you observe 130. With a smoothing weight $\alpha = 0.3$, the new level is $0.3 \times 130 + 0.7 \times 100 = 39 + 70 = 109$. You moved 30% of the way towards the surprise. Unrolled over time, today's observation gets weight 0.3, yesterday's $0.3 \times 0.7 = 0.21$, the day before $0.3 \times 0.7^2 = 0.147$, and so on: weights that decay exponentially, hence the name.

**Simple exponential smoothing (SES).**

$$
\ell_t = \alpha y_t + (1-\alpha)\ell_{t-1}, \qquad \hat y_{t+h \mid t} = \ell_t .
$$

Here $\ell_t$ is the level after seeing $y_t$, $\alpha \in (0,1)$ is the smoothing weight, and $\hat y_{t+h \mid t}$ is the forecast for $h$ steps ahead made at time $t$. The forecast is flat: every horizon gets the current level. This is an exponentially weighted average with weights $\alpha(1-\alpha)^k$ on the observation $k$ steps back.

**Holt and Holt-Winters.** Holt adds a trend state $b_t$ (the per-step slope). Holt-Winters further adds a seasonal state $s_t$ with period $m$:

$$
\begin{aligned}
\ell_t &= \alpha (y_t - s_{t-m}) + (1-\alpha)(\ell_{t-1} + b_{t-1}), \\
b_t &= \beta (\ell_t - \ell_{t-1}) + (1-\beta) b_{t-1}, \\
s_t &= \gamma (y_t - \ell_{t-1} - b_{t-1}) + (1-\gamma) s_{t-m}, \\
\hat y_{t+h \mid t} &= \ell_t + h b_t + s_{t+h-m(k+1)}, \quad k = \lfloor (h-1)/m \rfloor .
\end{aligned}
$$

Read it line by line:

- **Level.** Remove last season's effect $s_{t-m}$ from the new observation, then blend it with where the previous level plus slope said we would be.
- **Trend.** Blend the latest change in level with the previous slope, using weight $\beta$.
- **Season.** Blend what this observation says about the seasonal effect (observation minus the predicted level) with the seasonal estimate from one period ago, using weight $\gamma$.
- **Forecast.** Current level, plus $h$ steps of slope, plus the most recent seasonal estimate for the same position in the cycle. The index $k = \lfloor (h-1)/m \rfloor$ just picks that most recent estimate. With $m = 7$: for $h = 3$, $k = 0$ and we use $s_{t-4}$; for $h = 10$, $k = 1$ and we again use $s_{t+10-14} = s_{t-4}$, the same weekday.

**The ETS framework.** Hyndman et al. (2008) write these methods as state-space models with three components, Error, Trend and Seasonal, each None, Additive or Multiplicative (plus a damped trend option). Because they are proper statistical models, you get a likelihood, prediction intervals and AIC-based model selection (AIC, the Akaike information criterion, trades fit against number of parameters).

**Damped trend is the most useful default for long horizons.** An undamped linear trend extrapolates absurdly: a slope of 2 orders per day becomes +730 a year out. A damped trend multiplies the slope by a factor $\phi < 1$ at each further step, so the total added trend levels off. With slope 2 and $\phi = 0.9$, the added trend approaches $2 \times 0.9 / (1 - 0.9) = 18$ orders no matter how far ahead you look.

### 4. ARIMA and Prophet-style models

**The idea in one sentence.** ARIMA models how today's value depends on recent values and recent surprises after differencing away the level, while Prophet fits a smooth curve of trend plus seasonality plus holidays to time itself.

**Building intuition for ARIMA.** Daily orders of 100, 104, 107, 112 are not stationary (their level keeps moving), but the day-to-day changes 4, 3, 5 hover around a stable value. Differencing turns a wandering series into one whose statistical properties do not drift, which is what autoregressive models need. The backshift operator $B$ is just notation for "one step back": $B y_t = y_{t-1}$, so $(1 - B) y_t = y_t - y_{t-1}$ is the first difference.

**The ARIMA formula.** An ARIMA(p,d,q) model differences the series $d$ times and models the result as

$$
\phi(B)(1-B)^d y_t = \theta(B)\varepsilon_t .
$$

Here $\phi(B) = 1 - \phi_1 B - \dots - \phi_p B^p$ is the autoregressive (AR) polynomial of degree $p$ (dependence on past values), $\theta(B) = 1 + \theta_1 B + \dots + \theta_q B^q$ is the moving-average (MA) polynomial of degree $q$ (dependence on past shocks), and $\varepsilon_t$ is white noise. Seasonal ARIMA multiplies in extra polynomials in $B^m$ to capture dependence on the same season last cycle.

Model selection uses unit-root tests to choose $d$ (how many differences are needed for stationarity) and information criteria to choose $p$ and $q$, as in an auto.arima-style search.

**Key equivalence.** SES is ARIMA(0,1,1). Writing ARIMA(0,1,1) out gives $y_t - y_{t-1} = \varepsilon_t + \theta_1 \varepsilon_{t-1}$, and this produces exactly the SES forecasts with $\theta_1 = \alpha - 1$. More generally, differencing removes the level. ETS and ARIMA overlap on linear models, but ETS has no stationary counterpart and ARIMA has many models with no ETS form, so neither family contains the other.

**Prophet-style models.** Prophet (Taylor and Letham, 2018) fits a curve, not a dynamic model:

$$
y(t) = g(t) + s(t) + h(t) + \varepsilon_t .
$$

Here $g(t)$ is a piecewise-linear (or logistic) trend with sparse changepoints (places where the slope is allowed to change), $s(t)$ is a Fourier series (a sum of sines and cosines) for each seasonal period, $h(t)$ is a set of holiday indicators, and $\varepsilon_t$ is noise.

- **Strengths.** Analyst-friendly, robust to missing data, holidays are explicit and easy to add.
- **Weaknesses.** There is no autoregressive structure, so it ignores recent residuals: if the last three days were all 10% above the curve, Prophet does not carry that forward. Trend extrapolation from the last changepoint can also be poor.

Benchmarks often show Prophet losing to ETS and to tuned GBDTs. Treat it as a reasonable baseline for daily business series with strong calendars, not a default.

### 5. Hierarchical forecasting and reconciliation

**The idea in one sentence.** When series add up (cities to a country), forecasting each one separately gives numbers that do not add up, and reconciliation adjusts them so they do, usually making every level more accurate.

**Building intuition.** Business series form hierarchies (country, region, city) and groupings (country by device by surface). Take the smallest possible case: a country with two cities, A and B. Three independent models produce base forecasts of 1,000 for the country, 600 for A and 450 for B. But $600 + 450 = 1{,}050 \ne 1{,}000$. These forecasts are *incoherent*: a finance team and an ops team using different levels would plan for different totals.

You could trust the cities and say the country is 1,050 (bottom-up), or trust the country and split 1,000 by historical shares (top-down). A middle path spreads the disagreement of 50 across all three numbers. As computed below, plain least-squares reconciliation gives country 1,016.7, A 583.3 and B 433.3: each node moved by 16.7 and the result now adds up.

**The notation.** Let $\mathbf b_t \in \mathbb R^{n_b}$ be the bottom-level series and $\mathbf y_t = \mathbf S \mathbf b_t$ the vector of all series, where $\mathbf S$ is the $n \times n_b$ summing matrix. In the example, $\mathbf b_t = (A, B)$ and

$$
\mathbf S = \begin{pmatrix} 1 & 1 \\ 1 & 0 \\ 0 & 1 \end{pmatrix},
$$

whose rows produce the country, A and B. Given base forecasts $\hat{\mathbf y}$ for all $n$ nodes, linear reconciliation produces

$$
\tilde{\mathbf y} = \mathbf S \mathbf G \hat{\mathbf y},
$$

for some $n_b \times n$ matrix $\mathbf G$. Read it right to left: $\mathbf G$ maps all base forecasts to a bottom-level estimate, and $\mathbf S$ adds that back up, so the result is coherent by construction.

- **Bottom-up:** $\mathbf G = [\mathbf 0 \; \mathbf I]$, which ignores the aggregate forecasts and keeps the bottom ones.
- **Top-down:** split the total by historical proportions.

**MinT.** MinT (Wickramasuriya, Athanasopoulos and Hyndman, 2019) chooses $\mathbf G$ to minimise the trace (total variance) of the reconciled error covariance, subject to unbiasedness, $\mathbf S \mathbf G \mathbf S = \mathbf S$ (if the base forecasts are already coherent and unbiased, reconciliation leaves them unchanged). The solution is

$$
\mathbf G = (\mathbf S^\top \mathbf W^{-1} \mathbf S)^{-1} \mathbf S^\top \mathbf W^{-1} .
$$

Here $\mathbf W$ is the covariance matrix of the base forecast errors. This is generalised least squares: it projects the incoherent forecasts onto the coherent subspace using the $\mathbf W^{-1}$ metric, so nodes with noisy forecasts get adjusted more and nodes with reliable forecasts less.

**Checking the worked example with $\mathbf W = \mathbf I$.** $\mathbf S^\top \mathbf S = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$, whose inverse is $\tfrac13 \begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$. And $\mathbf S^\top \hat{\mathbf y} = (1000 + 600, \; 1000 + 450) = (1600, 1450)$. So the reconciled bottom level is $\tfrac13 (2 \cdot 1600 - 1450, \; -1600 + 2 \cdot 1450) = (583.3, 433.3)$, and the country is their sum, 1,016.7.

**Choices for $\mathbf W$.** $\mathbf W = \mathbf I$ gives OLS reconciliation; diagonal $\mathbf W$ with in-sample error variances gives WLS (noisy nodes absorb more adjustment); a shrinkage estimator of the full covariance gives MinT-shrink, the usual practical winner.

The diagram shows the pipeline.

```mermaid
flowchart LR
    A[Base forecast per node] --> B[Estimate error covariance W]
    A --> C[Reconcile with G]
    B --> C
    C --> D[Bottom-level estimates]
    D --> E[Sum up with S]
    E --> F[Coherent forecasts at every level]
```

**Why it matters in practice.** Reconciliation typically improves accuracy at *every* level, not just coherence. Aggregate forecasts are smoother and capture the big picture; bottom forecasts carry local detail; combining them uses both.

### 6. Intermittent demand

**The idea in one sentence.** Long-tail items sell zero most days, so instead of smoothing the raw series you smooth "how big is a sale when it happens" and "how long between sales" separately.

**Building intuition.** An item's daily sales look like 0, 0, 4, 0, 0, 0, 2. Ordinary exponential smoothing drags the level towards zero after every empty day and jumps after every sale, which is neither stable nor meaningful. Croston's idea: a sale of size 4 occurred after a gap of 3 days, then a sale of size 2 after a gap of 4 days. Track the typical size and the typical gap.

Start with size estimate $\hat z = 4$ and interval estimate $\hat p = 3$. With $\alpha = 0.2$, the next sale (size 2, gap 4) updates them to $\hat z = 0.2 \times 2 + 0.8 \times 4 = 3.6$ and $\hat p = 0.2 \times 4 + 0.8 \times 3 = 3.2$. The demand rate forecast is $3.6 / 3.2 = 1.125$ units per day. On the zero days in between, nothing is updated.

**Croston's method (1972).**

$$
\hat z \leftarrow \alpha z_t + (1-\alpha)\hat z, \qquad \hat p \leftarrow \alpha q_t + (1-\alpha)\hat p, \qquad \hat y = \hat z / \hat p .
$$

Here $z_t$ is the non-zero demand size when demand occurs, $q_t$ is the number of periods since the last demand, $\hat z$ and $\hat p$ are their smoothed estimates, and $\hat y$ is the forecast demand per period. Updates happen only in periods with demand.

**The bias and its fix.** Croston is biased upwards. The reason is Jensen's inequality: because $1/x$ is convex, $\mathbb E[1/\hat p] > 1/\mathbb E[\hat p]$, so dividing by a noisy interval estimate inflates the forecast on average. The Syntetos-Boylan approximation (SBA) multiplies the forecast by $(1 - \alpha/2)$. In the example, $1.125 \times (1 - 0.1) = 1.0125$.

**A common confusion: point metrics misbehave.** If an item sells zero on 70% of days, the median daily demand is zero, so the forecast that minimises MAE is zero, which is useless for stocking. For intermittent series, evaluate with scaled metrics (MASE, Section 10) or probabilistic metrics (Section 7), and in global models prefer count likelihoods such as the negative binomial or zero-inflated distributions (which add an explicit probability of a structural zero).

### 7. Probabilistic forecasting: quantiles, pinball loss and CRPS

**The idea in one sentence.** Decisions depend on the whole forecast distribution, not its mean, and pinball loss is the training and scoring rule that makes a model output a chosen quantile.

**Building intuition.** Every decision in this chapter depends on the forecast distribution. A capacity planner wants the level demand will stay below 90% of the time (the P90). To train a model to output a P90, penalise it asymmetrically: when the actual comes in *above* the forecast, charge 0.9 per unit; when it comes in *below*, charge only 0.1 per unit. Take a forecast of 100. If the actual is 120, the loss is $0.9 \times 20 = 18$. If the actual is 80, the loss is $0.1 \times 20 = 2$. Under-forecasting is nine times as expensive, so the model learns to aim high, exactly at the point where it is below the actual only 10% of the time.

There are two ways to get a distribution:

- **Parametric.** Predict the parameters of a Gaussian, Student-t, negative binomial or Tweedie distribution and train by likelihood.
- **Nonparametric.** Predict a set of quantiles directly with pinball loss.

**Pinball (quantile) loss.** For quantile level $\tau \in (0,1)$, prediction $q$ and outcome $y$:

$$
L_\tau(y, q) = \max\big(\tau (y - q), \; (\tau - 1)(y - q)\big) =
\begin{cases}
\tau (y - q) & y \ge q \\
(1-\tau)(q - y) & y < q .
\end{cases}
$$

**Why it recovers the quantile.** Let $Y$ have a continuous distribution with CDF $F$ and density $f$. The expected loss of predicting $q$ is

$$
R(q) = \tau \int_{q}^{\infty} (y - q)\, dF(y) + (1-\tau) \int_{-\infty}^{q} (q - y)\, dF(y) .
$$

Differentiate under the integral using the Leibniz rule. The boundary terms vanish because both integrands are zero at $y = q$. The first integral contributes $-\tau$ times the probability above $q$, and the second contributes $(1-\tau)$ times the probability below $q$:

$$
R'(q) = -\tau\,(1 - F(q)) + (1-\tau)\,F(q) = F(q) - \tau .
$$

Setting $R'(q) = 0$ gives $F(q) = \tau$, and $R''(q) = f(q) \ge 0$ confirms a minimum. So the minimiser is the $\tau$-quantile. At $\tau = 0.5$ the loss is half the absolute error, recovering the median.

Under-prediction costs $\tau$ per unit and over-prediction costs $1-\tau$. That is exactly the newsvendor asymmetry of Section 13, which is why quantile forecasts plug straight into decisions.

**Practical notes.**

- Train several quantiles jointly with a shared network, or one GBDT per quantile.
- Enforce monotonicity (P10 below P50 below P90) by sorting the outputs or predicting positive increments. Quantile crossing is common at the tails where data is scarce.
- Extreme quantiles (P99) are poorly estimated from limited history; extrapolate with a parametric tail when needed.

**CRPS.** The continuous ranked probability score evaluates a whole predictive CDF $F$ against an outcome $y$:

$$
\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty} \big(F(z) - \mathbf 1\{y \le z\}\big)^2\, dz = \mathbb E_F\lvert X - y\rvert - \tfrac{1}{2}\mathbb E_F\lvert X - X'\rvert = 2\int_0^1 L_\tau\big(y, F^{-1}(\tau)\big)\, d\tau .
$$

Here $\mathbf 1\{y \le z\}$ is the step-function CDF of the outcome, $X$ and $X'$ are independent draws from $F$, and $F^{-1}(\tau)$ is the predicted $\tau$-quantile. The three forms say the same thing in three ways: the squared gap between the predicted CDF and the realised step; the expected distance from the outcome minus a credit for spread; and twice the average pinball loss over all quantile levels.

Properties worth knowing:

- It is a strictly proper scoring rule (it is minimised in expectation only by reporting your true belief) and is in the units of $y$.
- For a point forecast $x$ it reduces to the absolute error $\lvert x - y\rvert$, so it compares fairly with MAE.
- Averaging pinball loss over a grid of quantiles approximates it.
- For forecasts given as sample paths (DeepAR or Chronos), use the energy form (the middle expression) with sample estimates.

**Calibration and sharpness.** Calibration is checked separately. The fraction of outcomes below the predicted $\tau$-quantile should be $\tau$: of 100 days, about 90 actuals should fall below the P90. Equivalently, a PIT histogram (the histogram of $F(y)$ over many forecasts) should be flat, and the 80% interval should cover 80%. Measure this per horizon and per segment, since a model can be calibrated overall and badly off for small sellers or long horizons. The goal is sharpness subject to calibration (Gneiting and Raftery, 2007): intervals as narrow as possible while still covering what they claim.

### 8. Global models and feature-based GBDT

**The idea in one sentence.** Instead of fitting one small model per series, fit one model across thousands or millions of related series so that each series borrows statistical strength from the others.

**Building intuition.** A *local* model fits one set of parameters per series. A new phone case with three weeks of history cannot learn a December peak on its own. A *global* model trained on every phone case, and every other product, has seen many Decembers and can apply that shape to the newcomer. Global models dominate when series are many, short, related and covariate-rich, which describes almost every marketplace and ads problem.

The competition record agrees. The M5 competition (Walmart sales, 2020) was won by gradient-boosted trees (LightGBM) with Tweedie or similar losses. M4 was won by a hybrid of exponential smoothing and an RNN (Smyl). Both confirm the same lesson: cross-learning plus sensible per-series normalisation beats pure local fitting at scale.

**Feature-based GBDT: forecasting as tabular regression.** For a target $y_{i,t+h}$ (series $i$, $h$ steps after the forecast origin $t$), each training row carries features such as:

- **Lags** $y_{i,t-k}$ for $k \ge 0$, relative to the forecast origin $t$, never inside the horizon.
- **Rolling statistics:** rolling means and quantiles over several windows.
- **Same period last year.**
- **Calendar:** day of week, distance to the next holiday.
- **Known-future covariates:** planned promotions, price, marketing calendar.
- **Static attributes:** category, region, seller tier.
- **The series' scale.**

**Multi-step horizons.**

- **Recursive:** a one-step model is fed its own predictions as lags. Errors compound with horizon.
- **Direct:** one model per horizon, or the horizon as a feature. More models (or a larger training set), but no compounding.

**Practical recipe.**

- Normalise targets per series (divide by a recent mean) so the trees learn shapes, not levels. Without this, a tree splits on "is this a big series" before anything else.
- Use Tweedie or Poisson objectives for non-negative counts with many zeros. (Tweedie is a family that puts a point mass at zero plus a continuous positive part.)
- Use quantile objectives for intervals (Section 7).

### 9. Deep global models and time-series foundation models

**The idea in one sentence.** Deep global models learn forecasting directly from many series with neural networks, and foundation models go further by pretraining on huge mixed corpora so they can forecast new series with no training at all.

**Building intuition: why sample paths matter.** Suppose an advertiser's two-day flight has daily impressions with mean 100 and P90 110 each day. Adding the per-day P90s gives 220. But if the two days are independent, the P90 of the *total* is about 214 (the per-day standard deviation is $10/1.2816 \approx 7.8$, the two-day standard deviation is $7.8\sqrt2 \approx 11.0$, and $200 + 1.2816 \times 11.0 \approx 214$). If the days are perfectly correlated, 220 is right. Summing per-step quantiles is wrong in general because it ignores how errors move together. A model that generates whole sample paths lets you compute the total for each path and read off any quantile of the sum, with whatever correlation the model learned.

**DeepAR** (Salinas et al., 2020). An autoregressive RNN shared across all series, conditioned on lagged values and covariates. At each step it outputs likelihood parameters: Gaussian for real values, negative binomial for counts. Inputs are divided by a per-series scale $\nu_i$ (the mean of the context window) and outputs are rescaled, so one network serves series of very different sizes. Forecasts are generated by ancestral sampling (sample step 1, feed it in, sample step 2, and so on), producing coherent sample paths. These matter whenever the decision depends on sums over the horizon, such as total impressions in a campaign flight.

**N-BEATS** (Oreshkin et al., 2020). Stacks of fully connected blocks. Each block emits a *backcast*, which is subtracted from its input (the "doubly residual" design: each block explains part of the history and passes on the rest), and a partial *forecast*, which is added to the running total. An interpretable variant constrains blocks to polynomial trend and Fourier seasonality bases. It achieves strong univariate accuracy without any time-series-specific engineering. N-HiTS extends it with multi-rate pooling for long horizons.

**Temporal Fusion Transformer (TFT)** (Lim et al., 2021). Designed for three kinds of inputs: static covariates, observed past inputs, and known future inputs. It uses variable selection networks (learned gates that choose relevant inputs), an LSTM encoder-decoder for local processing, and interpretable multi-head attention over time, trained with a multi-quantile loss. It is a good fit for ads and marketplace problems, where known-future covariates (planned campaigns, holidays, price) carry much of the signal.

**Time-series foundation models.** These are pretrained on large corpora of heterogeneous series and used zero-shot or fine-tuned.

- **TimesFM** (Das et al., 2024, *A decoder-only foundation model for time-series forecasting*) patches the input series into tokens (each token is a short window of values) and trains a decoder-only transformer to predict future patches.
- **Chronos** (Ansari et al., 2024, *Chronos: Learning the Language of Time Series*) mean-scales each series, quantises values into a fixed vocabulary of bins, and trains a language-model architecture with cross-entropy, sampling tokens to produce probabilistic forecasts.
- Others include **Moirai** and **Lag-Llama**.

**Trade-offs.**

- **Strengths:** strong zero-shot baselines, good for cold-start series with short history, no per-series tuning.
- **Limits:** they do not know your interventions, contracts or business calendar unless covariates are supported. Inference cost is far above ETS for millions of series. Their published wins are on benchmark corpora that may not resemble your data.
- **Open question:** whether they beat a well-featured GBDT on a covariate-rich business problem is an open, debated empirical question. Benchmark them as one candidate; do not assume.

| Model | Probabilistic output | Uses known-future covariates | Best fit |
| --- | --- | --- | --- |
| GBDT with lags | Via quantile objectives | Yes, as features | Covariate-rich tabular problems |
| DeepAR | Sample paths from likelihood | Yes | Many related series, sums over horizon |
| N-BEATS, N-HiTS | Point by default | Limited | Univariate accuracy, long horizons |
| TFT | Multi-quantile | Yes, first-class | Planned campaigns, price, holidays |
| Foundation models | Samples or quantiles | Varies by model | Cold start, zero-shot baselines |

### 10. Point error metrics and bias

**The idea in one sentence.** Each error metric silently rewards a particular kind of forecast, so pick the one whose optimum matches the decision the forecast feeds.

**Building intuition.** Take two items. Item 1 sold 100 and you forecast 90; item 2 sold 10 and you forecast 20. Both are off by 10 units. MAPE averages the percentage errors, 10% and 100%, giving 55%: the small item dominates. WAPE divides total error by total volume, $20 / 110 = 18.2\%$: the big item dominates. Neither is "right"; they answer different questions.

**The metrics.** For $n$ forecasts with errors $e_t = y_t - \hat y_t$:

- **MAPE** $= \frac{100}{n}\sum \lvert e_t\rvert / \lvert y_t\rvert$. Undefined at zero, explodes near zero, and asymmetric: under-forecasts are bounded at 100% (you cannot forecast below zero) while over-forecasts are unbounded. Its minimiser is a weighted median with weights $1/y$, so it systematically rewards low forecasts.
- **sMAPE** $= \frac{100}{n}\sum 2\lvert e_t\rvert / (\lvert y_t\rvert + \lvert \hat y_t\rvert)$. Bounded in $[0, 200]$ but, despite the name, not symmetric. For $y = 100$, forecasting 150 scores $2 \times 50 / 250 = 40\%$ while forecasting 50 scores $2 \times 50 / 150 = 67\%$.
- **WAPE** $= \sum \lvert e_t\rvert / \sum \lvert y_t\rvert$, the total absolute error relative to total volume. Robust to zeros in individual series, weights big series heavily, and maps to the business question "what fraction of volume did we misplace". The standard choice for ops reporting.
- **MASE** (Hyndman and Koehler, 2006) $= \mathrm{MAE} / \mathrm{MAE}_{\text{snaive, in-sample}}$, where the denominator is $\frac{1}{T-m}\sum_{t=m+1}^{T}\lvert y_t - y_{t-m}\rvert$ on the training data. Here $T$ is the training length and $m$ the seasonal period. It is scale-free, defined with zeros (unless the series is constant), and interpretable: below 1 means better than the in-sample seasonal naive. If the seasonal naive's in-sample MAE is 8 and your model's test MAE is 6, MASE is 0.75. RMSSE (used in M5) is its squared analogue.

| Metric | Handles zeros | Weights | Optimal point forecast | Typical use |
| --- | --- | --- | --- | --- |
| MAPE | No | Small actuals dominate | Weighted median, biased low | Avoid for decisions |
| sMAPE | Partly | Asymmetric | Unclear | Legacy benchmarks |
| WAPE | Yes, in aggregate | Big series dominate | Median, like MAE | Ops reporting |
| MASE, RMSSE | Yes | Scale-free per series | Median, or mean for RMSSE | Comparing across series |

**Match the metric to the decision.** A metric optimised by the median (MAE, WAPE) and a decision needing the 90th percentile are mismatched; use pinball loss at the right $\tau$ instead (Section 7).

**Always report bias.** Report bias (mean signed error, or total forecast divided by total actual) alongside accuracy. A systematic 5% over-forecast can be more damaging than larger symmetric noise, because errors that point the same way accumulate in every downstream total, while symmetric errors partly cancel.

### 11. Rolling-origin backtesting and leakage

**The idea in one sentence.** Evaluate a forecaster by replaying history exactly as production would have seen it, origin after origin, using only data that was really available at each moment.

**Building intuition.** Never random-split time series. If you train on a random 80% of days and test on the rest, the model sees Tuesday and Thursday when predicting Wednesday, which it will never have in production. Instead, stand at a past date, pretend it is "today", train on everything up to that date, forecast the next few weeks, and score the result. Then move the date forward and repeat.

**The procedure.** Pick origins $T_1 < T_2 < \dots < T_K$. For each origin, train on data available at $T_k$ and forecast horizons $1..H$. Aggregate errors by horizon. The diagram shows three origins with expanding windows.

```mermaid
flowchart TD
    A[Origin 1: train on weeks 1 to 10] --> B[Forecast weeks 11 to 14]
    C[Origin 2: train on weeks 1 to 14] --> D[Forecast weeks 15 to 18]
    E[Origin 3: train on weeks 1 to 18] --> F[Forecast weeks 19 to 22]
    B --> G[Error by horizon and segment]
    D --> G
    F --> G
    G --> H[Compare with seasonal naive at every horizon]
```

- **Expanding windows** (train on everything so far) mimic production retraining.
- **Sliding windows** (train on a fixed-length recent window) test robustness to regime change.
- Include origins that straddle known hard periods: holiday peaks, past launches.
- Report error as a function of horizon, by segment (head versus tail series, new versus mature), and compare with the seasonal naive at every horizon.

The code below implements this for one daily series, reporting MASE with the in-sample seasonal-naive scale and the relative bias of the total.

```python
import numpy as np
import pandas as pd

def rolling_origin_backtest(y: pd.Series, fit_predict, origins, horizon, season=7):
    """y: daily series indexed by date. fit_predict(train, h) -> array of length h.
    Returns per-origin MASE using the in-sample seasonal-naive scale."""
    rows = []
    for origin in origins:
        train = y[y.index <= origin]
        test = y[(y.index > origin)].iloc[:horizon]
        if len(test) < horizon:
            continue
        scale = np.mean(np.abs(train.values[season:] - train.values[:-season]))
        pred = np.asarray(fit_predict(train, horizon))
        mae = np.mean(np.abs(test.values - pred))
        rows.append({"origin": origin, "mase": mae / scale,
                     "bias": (pred.sum() - test.values.sum()) / test.values.sum()})
    return pd.DataFrame(rows)
```

**Leakage.** Leakage is the most common reason a forecasting model looks great offline and fails in production. The usual sources:

- **Features computed on the full series:** centred moving averages (which use future values), STL or scaling fitted on all data, target encoding over the whole period.
- **Covariates known only ex post treated as known in advance:** actual weather instead of the forecast weather, actual promotion spend instead of the plan, realised competitor prices.
- **Data revisions:** late-arriving conversions, de-duplicated or fraud-filtered impressions. The training row for day $t$ must use data *as of* the forecast origin, not as of today. Keep point-in-time snapshots.
- **Ignoring data latency:** if day $t$ is only complete at $t+2$, the forecast for $t+1$ cannot use lag 1. Insert a gap equal to the pipeline latency.
- **Cross-sectional leakage in global models:** training on other series' values from the test period.
- **Hyperparameter search on the final test window.**

**Forecast value added (FVA).** For every stage of the pipeline (seasonal naive, statistical model, ML model, human override), record the error on the same backtest. A typical report might read: seasonal naive WAPE 18%, ETS 14%, GBDT 11%, after human overrides 12.5%. In many organisations the human overrides destroy value on average; the report makes that visible without an argument.

**The leakage canary.** Retrain the model with the target shifted forward by one extra period, a deliberately harder task. If accuracy barely changes, the original model was not using the information you thought it was. And if accuracy on the original task is implausibly better than every published benchmark on similar data, look for a leak before celebrating.

### 12. Forecasting under interventions

**The idea in one sentence.** History reflects the policies in force when it was generated, so a forecast must say whether it assumes those policies, no new policies, or a specific new one.

**Building intuition.** The business keeps changing its policies: promotions, price changes, a new ranking model, a reserve-price change, a marketing push, a UI redesign. Suppose a retailer always runs promotions in the week before a holiday. In history, promotion weeks sell 50% more than normal weeks. A naive regression on a promotion dummy reports "+50% lift". But holiday weeks would have sold about 30% more anyway, so the true promotion effect is closer to $1.5 / 1.3 - 1 \approx 15\%$. The model confused the promotion with the season, because promotions are scheduled *because* demand is expected to be high.

**Three questions that get conflated.**

1. **Unconditional forecast:** what will happen, given whatever the business will actually do. Needed for capacity and finance, and it must include planned interventions.
2. **Baseline (counterfactual) forecast:** what would happen if nothing new were done. Needed to measure lift and to set "business as usual" plans.
3. **Conditional (scenario) forecast:** what will happen if we do X. Needed for decisions: should we run the promotion, launch the model, raise the reserve.

A model trained on observational history answers (1) only if future interventions resemble past ones, and answers (3) only if the intervention variable varied exogenously (for reasons unrelated to expected demand) in the history. This is the time-series face of the confounding problems in [Causal inference beyond A/B tests](./30_causal_inference_beyond_ab_tests.md).

**Practical toolkit.**

- **Decompose into baseline times lift.** $\hat y_t = \hat b_t \cdot (1 + \hat\ell_t)$. Here $\hat b_t$ is the baseline from a model trained on periods (or series) without the intervention, and $\hat\ell_t$ is the lift from causal evidence: A/B tests, geo experiments, or a library of past interventions with measured effects. A baseline of 1,000 units with a measured 15% lift gives 1,150. Keeping the two parts separate lets each be validated on its own terms.
- **Known-future covariates with exogenous variation.** If experiments or geo holdouts exist, they provide the exogenous variation that makes the covariate's coefficient causal. Feed planned promotion depth, price and marketing spend as known-future inputs (TFT-style), and evaluate on held-out interventions, not only held-out time.
- **Counterfactual baselines from controls.** For a past launch, synthetic control or Bayesian structural time series (Brodersen et al., 2015, *Inferring causal impact using Bayesian structural time-series models*) forecast the treated series from untreated control series; the gap is the effect. The same machinery, run forward, is a baseline forecast.
- **Intervention flags and masking in training.** Mark periods affected by outages, bot attacks, launches or one-off events. Either model them with indicator covariates or exclude them from the loss so they do not distort the baseline.
- **Ranking and pricing launches shift the series permanently.** A new CTR model that raises click-through by 3% is a level shift in every downstream series (clicks, revenue, spend pacing). Forecasting pipelines must be told about launches. The cheapest mechanism is a shared launch calendar that the forecasting platform consumes as a covariate and that the experimentation platform populates with measured effects.

**The thing nobody tells you: in ads, the forecast is itself an intervention.** The loop below shows how.

```mermaid
flowchart LR
    A[Publish lower inventory forecast] --> B[Sales sell less]
    B --> C[Less delivery pressure]
    C --> D[Pacing changes]
    D --> E[Realised impressions on non-guaranteed campaigns change]
    E --> F[New history for the next forecast]
    F --> A
```

Feedback loops between forecast and outcome mean that backtest accuracy, measured on history generated under the old forecast, is optimistic about how the new forecast will behave once it is acted on.

### 13. The newsvendor and safety stock

**The idea in one sentence.** When you must commit before demand is known, the best commitment is the quantile of demand set by the ratio of the cost of having too little to the total cost of a mistake.

**Building intuition.** You are buying GPUs for next quarter. Each GPU you are short costs 9 units of value (blocked launches, emergency cloud capacity); each idle GPU costs 1 unit (depreciation). Should you buy the mean forecast? No. At the mean you are short half the time, and being short is nine times worse. You should keep buying until the chance of one more GPU being needed equals the cost ratio: buy up to the level demand stays below $9/(9+1) = 90\%$ of the time, the P90.

If demand is Gaussian with mean 1,000 and standard deviation 100, the P90 is $1{,}000 + 1.2816 \times 100 \approx 1{,}128$ GPUs. If better forecasting halves the standard deviation to 50, the answer becomes about 1,064: 64 fewer GPUs bought as buffer. That is how you put a price on forecast accuracy.

**The newsvendor model.** You must commit a quantity $q$ (impressions sold, GPUs bought, units stocked) before demand $D \sim F$ is realised. Each unit of shortfall costs $c_u$ (underage: lost margin, make-good penalty, degraded service); each unit of excess costs $c_o$ (overage: idle capacity, unsold inventory, remnant value lost). Expected cost:

$$
C(q) = c_u\, \mathbb E[(D - q)^+] + c_o\, \mathbb E[(q - D)^+] .
$$

Here $(x)^+ = \max(x, 0)$, so $(D-q)^+$ is the shortfall and $(q-D)^+$ the excess. This is pinball loss scaled by $c_u + c_o$, with $\tau = c_u/(c_u + c_o)$.

**Derivation.** Raising $q$ by one unit reduces expected shortfall whenever demand exceeds $q$, and increases expected excess whenever demand is below $q$:

$$
\frac{d}{dq}\mathbb E[(D-q)^+] = -(1 - F(q)), \qquad \frac{d}{dq}\mathbb E[(q-D)^+] = F(q) .
$$

So

$$
C'(q) = -c_u (1 - F(q)) + c_o F(q) = 0 \quad\Longrightarrow\quad F(q^\star) = \frac{c_u}{c_u + c_o} .
$$

The optimal commitment is the *critical-ratio quantile* of the demand distribution. If a GPU shortage costs nine times what an idle GPU costs, buy at the P90 of demand.

**Two consequences that interviewers probe.**

- The mean forecast is optimal only when costs are symmetric.
- A point forecast without a distribution cannot support this decision at all.

When demand is Gaussian, $q^\star = \mu + z_{\tau}\sigma$, where $\mu$ is the mean, $\sigma$ the standard deviation and $z_\tau$ the standard normal $\tau$-quantile. The cost of uncertainty is linear in $\sigma$: halving forecast error halves the buffer.

**Safety stock and lead times.** For replenished resources (warehouse units, servers), let per-period demand have mean $\mu$ and standard deviation $\sigma$, and let the lead time be $L$ periods (the delay between ordering and receiving). Demand over the lead time has mean $L\mu$ and, if independent across periods, standard deviation $\sigma\sqrt L$. The reorder point (the stock level at which you place an order) is

$$
R = L\mu + z_\tau\, \sigma \sqrt{L},
$$

with $z_\tau\sigma\sqrt L$ the safety stock. Example: $\mu = 100$ per day, $\sigma = 20$, $L = 9$ days and a 95% service level ($z = 1.645$). Then $R = 900 + 1.645 \times 20 \times 3 \approx 999$ units, of which about 99 is safety stock.

**Two corrections that matter in practice.**

- **Autocorrelated errors.** Demand errors are positively autocorrelated (a bad day tends to be followed by another), so the $\sqrt L$ scaling understates risk. Use the empirical distribution of the forecast error *summed* over the lead time from backtests, or sample paths from a model like DeepAR (Section 9).
- **Uncertain lead time.** With lead-time variance $\sigma_L^2$, the variance of lead-time demand becomes $L\sigma^2 + \mu^2\sigma_L^2$. In the example, a lead-time standard deviation of just 2 days gives $9 \times 400 + 100^2 \times 4 = 3{,}600 + 40{,}000 = 43{,}600$, a standard deviation of about 209 and a safety stock of about $1.645 \times 209 \approx 344$, more than three times the previous 99. For hardware procurement, the lead-time term often dominates.

### 14. Guaranteed contracts and overbooking

**The idea in one sentence.** Guaranteed delivery is a newsvendor problem on top of an allocation problem: forecast supply per segment, subtract what overlapping contracts already need, and sell against a conservative quantile of what is left.

**Building intuition.** A guaranteed contract promises $N$ impressions to a targeting segment over a flight, with a penalty (make-good impressions, refunds) for under-delivery. Contracts overlap. Take a sample of 1,000 impression opportunities, each standing for 10,000 real ones:

- 200 are women on desktop, 300 are women on mobile, 300 are men on mobile, 200 are neither.
- Existing contract A ("women") needs 400 sample units. Existing contract B ("mobile users") needs 400.

A new request arrives for "women on mobile". A naive count says 300 sample units (3M impressions) match. But A can only be served from the 500 women units and B from the 600 mobile units. If A takes all 200 desktop-women units plus 200 of the women-on-mobile units, and B takes the 300 men-on-mobile units plus the remaining 100 women-on-mobile units, then both contracts are exactly satisfied and *zero* women-on-mobile units remain. In fact the two contracts together need 800 units and only 800 units are women or mobile, so every feasible allocation leaves nothing. Availability is what is left after existing contracts are satisfied, not the raw match count.

**Standard architecture.** The diagram shows the booking pipeline.

```mermaid
flowchart LR
    A[Aggregate traffic forecast with distribution] --> C[Reweight sample to flight period]
    B[Sample of impression opportunities with attributes] --> C
    C --> D[Bipartite graph: supply to contracts]
    E[Existing contracts] --> D
    F[New booking request] --> D
    D --> G[Leftover flow for new request]
    G --> H[Sell against a low quantile]
```

- **Forecast aggregate traffic** by time and coarse dimensions (country, device, surface), producing a distribution.
- **Maintain a sample** of recent impression opportunities with all their targeting attributes (a few million rows). The fraction matching any targeting expression estimates its share of supply. Reweight the sample to the forecast traffic for the flight period.
- **Model allocation as a bipartite graph.** Supply nodes (sample impressions, each representing many real ones) connect to demand nodes (contracts) via eligibility edges. Availability for the new contract is the max-flow left over after existing contracts are satisfied. Production systems use fast approximations rather than exact flow at query time. The allocation served by the ad server (for example the HWM-style heuristic, or the optimal-allocation formulations of Vee, Vassilvitskii and Shanmugasundaram, 2010, *Optimal online assignment with forecasts*) should be consistent with the one used for booking, or the booking promise and the delivery reality drift apart.
- **Sell against a quantile, not the mean.** If under-delivery costs the contract price plus a goodwill penalty, and an unsold guaranteed impression still earns a remnant auction price, the critical ratio tells you how conservative to be. Typical practice is booking against a P10 to P25 of segment supply, with tighter quantiles for small segments whose relative variance is large.

**A worked critical ratio.** Here the uncertain quantity is supply, and you choose how much to sell. Suppose a guaranteed impression sells for 10 units of currency and an unsold one still earns 6 in the remnant auction, so under-selling by one impression loses $10 - 6 = 4$. Over-selling by one impression costs a refund of 10 plus a goodwill penalty of 8, so 18. The optimal sale level is the supply quantile at $4 / (4 + 18) \approx 0.18$, a P18, inside the typical range.

**Overbooking** runs the other way. When some contracts will be cancelled or will not use their full commitment (common in reservation-style ad products), the seller books beyond expected capacity, exactly as airlines do. The decision is again newsvendor-shaped: the expected cost of bumping (make-goods) against the expected revenue of the extra booking, with the cancellation distribution as the uncertain quantity.

### 15. Reach and frequency with HyperLogLog

**The idea in one sentence.** Impressions add up but unique users do not, so reach planning relies on small mergeable sketches that estimate distinct counts, plus a model of how impressions concentrate on heavy users.

**Building intuition.** Advertisers buying awareness care about *unique* users reached and how many times each saw the ad. If Monday reaches 1M users and Tuesday reaches 1M users, the two-day reach is somewhere between 1M and 2M, depending on overlap. Counting distinct users exactly across every possible targeting segment and date range is infeasible, so planning systems rely on mergeable sketches.

The trick behind HyperLogLog is a coin-flipping argument. Hash each user to a random bit string. A string starting with 0 happens half the time; one starting with 00000 happens 1 time in 32. If the longest run of leading zeros you have seen is 5, you have probably seen around $2^5 = 32$ distinct users. One such estimate is very noisy, so HLL keeps many of them and averages.

**HyperLogLog** (Flajolet et al., 2007).

1. Hash each user id to a uniform bit string.
2. Use the first $p$ bits to choose one of $m = 2^p$ registers.
3. In the remaining bits, find the position $\rho$ of the leftmost 1.
4. Each register stores the maximum $\rho$ it has seen, $M_j$.

Observing a run of $k$ leading zeros suggests about $2^{k}$ distinct items. The registers are combined with a harmonic mean, which is less sensitive to one unusually large register:

$$
\hat N = \alpha_m\, m^2 \Big(\sum_{j=1}^{m} 2^{-M_j}\Big)^{-1} .
$$

Here $\hat N$ is the estimated number of distinct users, $M_j$ is the value in register $j$, and $\alpha_m \approx 0.7213/(1 + 1.079/m)$ for large $m$ is a bias-correction constant.

**Accuracy and size.** The relative standard error is about $1.04/\sqrt m$. With $m = 2^{14} = 16{,}384$ registers at 6 bits each, the sketch takes $16{,}384 \times 6 / 8 = 12{,}288$ bytes (12 KB) and the error is $1.04 / 128 \approx 0.8\%$. Small cardinalities need linear counting (estimate from the number of empty registers) and large ones need bias correction, as in HyperLogLog++ (Heule et al., 2013).

**Mergeability is what makes HLL the backbone of reach planning.** The sketch of a union is the register-wise max of the sketches. Store one sketch per (day, fine segment) cell; the reach of any union of segments and days is a merge followed by an estimate.

**What HLL does not do well.**

- **Intersections.** Via inclusion-exclusion, $\lvert A \cap B\rvert = \lvert A\rvert + \lvert B\rvert - \lvert A \cup B\rvert$, the absolute error is of the order of the union's error. If $A$ and $B$ each have 10M users and share 10,000, the union is about 20M with a standard error of about 160,000, which swamps the 10,000 you want. Small intersections of large sets are hopeless. Boolean targeting ("women AND mobile AND NOT existing customers") is usually answered by a user-level sample instead, or by sketches that support set operations better (theta sketches with a fixed sampling threshold, at some loss of accuracy).
- **Frequency.** HLL counts distinct items, not how often each appeared.
- **Privacy.** Registers leak information about membership for small segments; production systems enforce minimum audience thresholds and sometimes add noise.

**Reach curves.** A campaign with impression budget $I$ on an audience of size $N$ does not reach $I$ people, because impressions concentrate on heavy users. A common model treats exposure as heterogeneous. If user $i$'s impression count is Poisson with rate $\lambda_i I / N$, and $\lambda_i$ is Gamma-distributed across users with shape $k$ and mean 1, then exposures are negative binomial, and

$$
\mathrm{Reach}(I) = N\Big(1 - \big(1 + \tfrac{I}{kN}\big)^{-k}\Big) .
$$

Here $\lambda_i$ is user $i$'s relative activity (1 is average), and $k$ controls how unequal activity is: small $k$ means a few heavy users absorb most impressions.

**Worked example.** Audience $N = 1\text{M}$, budget $I = 2\text{M}$ impressions (an average frequency of 2).

| Usage heterogeneity | Formula | Reach |
| --- | --- | --- |
| Homogeneous, k very large | $1 - e^{-2} \approx 0.865$ | about 865k |
| k = 1 | $1 - 3^{-1} \approx 0.667$ | about 667k |
| k = 0.5 | $1 - 5^{-0.5} \approx 0.553$ | about 553k |

Reach is concave in $I$, saturating at $N$; a smaller $k$ (more heterogeneous usage) saturates more slowly. The frequency distribution follows from the same negative binomial.

**In production.** Fit $k$ (or a nonparametric curve) per segment from historical campaigns, or simulate by replaying a user-level sample of opportunity logs with the campaign's pacing and frequency cap. Frequency caps truncate the distribution and push reach up for a fixed budget; any reach forecast that ignores the cap will be wrong in exactly the cases advertisers care most about.

Forecast the inputs (audience size, per-user opportunity rates) for the future flight, apply the reach model, and expose the result as a range. Small-segment and long-flight estimates are the least reliable: user churn and cookie or device-id turnover inflate apparent unique counts over long windows, which is a measurement bias, not sampling noise.

### 16. Time-series anomaly detection for metric monitoring

**The idea in one sentence.** Metric monitoring is forecasting with an alarm attached: predict what the metric should be, compare with what it is, and alert when the gap is surprising, while keeping the number of false pages tolerable.

**Building intuition.** The forecasting is the easy half; the hard half is the multiple-testing and organisational problem. The pipeline below shows the stages, and most of the leverage sits in the later boxes.

```mermaid
flowchart LR
    A[Metric stream] --> B[Seasonal or forecast baseline]
    B --> C[Residual and robust scale]
    C --> D[Detector: threshold, CUSUM, change point]
    D --> E[Persistence and FDR control]
    E --> F[Group by hierarchy into incidents]
    F --> G[Rank by business impact]
    G --> H[Page on-call]
```

**Baselines.** For each metric, build an expected value and a scale.

- **Seasonal baseline:** STL or MSTL on a trailing window (Section 2), or "same time last week" medians over several prior weeks, which is robust to a single bad week.
- **Forecast-based:** a one-step-ahead ETS or GBDT forecast with a predictive quantile band. Exclude previously flagged anomalies from the training window, or the baseline learns the outage.
- **Robust scale:** the median absolute deviation (MAD) of residuals, $\hat\sigma = 1.4826 \cdot \mathrm{MAD}$, rather than the standard deviation, which is inflated by the very anomalies you want to find. (The factor 1.4826 makes the MAD match the standard deviation for Gaussian data.)

**Why the robust scale matters, with numbers.** Residuals over six periods are $-2, -1, 0, 1, 2, 30$. The standard deviation is about 11.3, so the 30 has a z-score of about 2.2 and might not be flagged. The median is 0.5, the absolute deviations from it are 2.5, 1.5, 0.5, 0.5, 1.5, 29.5, and their median is 1.5, giving $\hat\sigma = 1.4826 \times 1.5 \approx 2.2$. Now the 30 scores about 13: clearly anomalous.

Score each point as $z_t = (y_t - \hat y_t)/\hat\sigma_t$, where $\hat y_t$ is the baseline and $\hat\sigma_t$ the robust scale, or, better, use the predictive tail probability under the forecast distribution.

**Detectors for different anomaly shapes.**

- *Spikes and drops:* thresholds on $z_t$.
- *Small persistent shifts:* CUSUM accumulates evidence, $S_t = \max(0, S_{t-1} + z_t - k)$, alarming when $S_t > h$. Here $k$ is a slack (how much drift is tolerated per period) and $h$ the alarm threshold. With $k = 0.5$ and $h = 2$, a persistent 1-sigma level shift adds about 0.5 per period and crosses the threshold after about five periods on average, where a 3-sigma threshold would almost never fire. EWMA control charts are a smoother alternative.
- *Change points:* offline segmentation (PELT, binary segmentation) or Bayesian online change-point detection, useful for distinguishing a new level after a launch from a transient blip.
- *Ratio metrics* (CTR, conversion rate): monitor numerator and denominator separately as well as the ratio. A CTR spike caused by a collapse in impressions is a different incident from a spike in clicks. Use binomial or beta-binomial variance so low-traffic slices are not flagged on noise.

**Alert fatigue is arithmetic.** Monitor 10,000 metric slices every 5 minutes (288 checks per day) with a two-sided 3-sigma Gaussian threshold, a false-positive rate of about 0.27% per check:

$$
10{,}000 \times 288 \times 0.0027 \approx 7{,}800 \text{ false alerts per day} .
$$

Residuals are also heavier-tailed than Gaussian, so the real number is worse. Mitigations, roughly in order of leverage:

1. **Monitor fewer things directly.** Alert on a small set of top-level business and health metrics; use the long tail of slices for *diagnosis* (root-cause drill-down) once a top-level alert fires, not for paging.
2. **Require persistence.** Fire only if $k$ of the last $n$ points are anomalous, or use CUSUM. This trades a few minutes of detection delay for orders of magnitude fewer false alarms.
3. **Control the false discovery rate across slices**, for example Benjamini-Hochberg on per-slice p-values at each check, instead of a per-slice threshold.
4. **Use hierarchy.** If a country drops, do not also page for every city in it; group correlated alerts into one incident.
5. **Calibrate thresholds to a page budget.** Decide that the on-call can absorb a few non-actionable pages per week, and set thresholds from backtests on labelled incident history to hit that budget, measuring recall on past real incidents.
6. **Severity by impact.** Weight by business impact (lost revenue per minute), not by statistical surprise. A 40% drop in a metric worth nothing is not a page.

**The thing nobody tells you.** The precision of an alerting system is a social quantity. Once engineers learn that most pages are noise, they acknowledge without looking, and the effective recall of the system on real incidents drops towards zero no matter what the detector's offline recall is. Track the fraction of pages that led to an action, and treat its decline as an incident in itself.

### 17. Capacity and GPU planning

**The idea in one sentence.** Capacity demand is traffic you can forecast multiplied by compute per request that the roadmap decides, so capacity planning is part forecasting and part asking the right people the right questions.

**Building intuition.** Capacity planning is the forecasting problem with the longest lead times and the least history. Serving demand is driven by traffic (forecastable from history) multiplied by compute per request (driven by the model roadmap, not by history). Training demand is a step function driven by the roadmap and by headcount: a new team of twenty researchers consumes GPUs that no trend line predicted.

**A workable decomposition for serving.**

$$
\text{GPU}_{\text{serve}}(t) = \frac{\text{peak QPS}(t) \times \text{FLOPs per request}(t)}{\text{achieved FLOPs per GPU}(t)} \times (1 + \text{headroom}) .
$$

Each factor has its own owner and its own uncertainty:

- **Peak QPS** comes from a traffic forecast plus a peak-to-mean ratio. Peaks, not averages, size the fleet; holiday and live-event peaks can be several times normal.
- **FLOPs per request** comes from the ranking and retrieval roadmap. A planned move from a 2-tower model to a sequence model, or a larger candidate set, is a step change you must ask for, not forecast.
- **Achieved FLOPs per GPU** improves with hardware generations, kernel work, quantisation and batching (see [Efficient inference and serving](./20_efficient_inference_and_serving.md)), and its forecast is usually too optimistic.
- **Headroom** covers failure domains (N+1 regions), deploy surges and noise.

**Worked example.** Peak QPS 50,000, 1 TFLOP ($10^{12}$ FLOPs) per request, $10^{14}$ achieved FLOPs per second per GPU, 30% headroom:

$$
\frac{50{,}000 \times 10^{12}}{10^{14}} \times 1.3 = 500 \times 1.3 = 650 \text{ GPUs} .
$$

If the roadmap ships a sequence ranker that triples FLOPs per request, the answer jumps to 1,950 GPUs, a change no traffic model would have seen coming. If kernel work raises achieved throughput by 25% instead of the planned 50%, the fleet is short by about 17% (a factor of $1.5/1.25 = 1.2$ more GPUs needed than planned).

**Training demand as a portfolio.** Committed baseline retraining (forecastable), roadmap experiments (scenario-based), and exploratory research (a budgeted pool, allocated by priority rather than forecast).

**Decision structure.**

- **Lead times are long and procurement is lumpy.** Reserved or purchased capacity arrives quarters later in large blocks. Apply the newsvendor (Section 13) with costs that reflect reality. The underage cost (blocked launches, degraded models, emergency cloud capacity at on-demand prices) is typically several times the overage cost (idle depreciating hardware), which argues for a high quantile. But the overage is visible on a finance report and the underage is not, which pushes organisations to under-buy.
- **Layer the supply.** Owned or reserved capacity for the P50 to P70 of demand, on-demand or preemptible cloud for the tail, and an explicit priority order for what gets throttled first (exploratory training before production retraining before serving).
- **Scenarios over single forecasts.** Present low, base and high cases tied to named assumptions ("high case: the sequence ranker ships in Q2 and traffic grows 25%"). When an assumption resolves, the plan moves to the matching branch; this is far more robust than re-forecasting from scratch every month.
- **Measure utilisation honestly.** Allocated is not used. A fleet at 90% allocation and 35% achieved FLOPs utilisation needs efficiency work and quota policy, not more GPUs.

### 18. Communicating uncertainty

**The idea in one sentence.** Give people the number their decision needs, say plainly how likely it is to be wrong, and keep forecasts, targets and plans apart.

**Building intuition.** Executives, sales teams and advertisers ask for one number. Giving them one number without its uncertainty transfers the risk to them silently; giving them a density plot transfers nothing at all.

**What works.**

- **Lead with the decision-relevant quantile and name it.** "We can safely sell 4.2M impressions; that is the level we expect to exceed nine times in ten." The P50 is then context, not the headline.
- **Fan charts and ranges with plain-language frequencies.** "1 in 10 chance it is below X" is understood; "90% prediction interval" often is not. Avoid false precision: report 4.2M, not 4,213,877.
- **Scenarios tied to drivers.** Uncertainty that comes from a business decision (will we launch in Japan) belongs in a scenario, not in a wider interval, because it is controllable and resolvable.
- **Show the track record.** Publish calibration: of the last forty quarterly forecasts, how many actuals fell inside the stated P10 to P90 range (about 32 is what a calibrated team should see). A team with a visible track record earns the right to give wide intervals; a team without one is pressured into narrow ones.
- **Separate forecast from target from plan.** A forecast is what we think will happen; a target is what we want; a plan is what we commit to. When targets are written into the forecast, the forecast stops being informative and every downstream system inherits the optimism.
- **Version and freeze.** Consumers need to know which forecast a decision was based on. Store each published forecast with its origin date, so post-mortems can separate "the forecast was wrong" from "the decision ignored the forecast".

### Key takeaways

- Start from the consumer's cost function: it decides the quantile, the horizon and the metric. The newsvendor critical ratio $c_u/(c_u + c_o)$ turns asymmetric costs into the quantile to forecast, and pinball loss trains a model to produce it.
- Always beat the seasonal naive first. ETS with damped trend, ARIMA and STL remain strong, cheap baselines; Prophet is a calendar-friendly baseline, not a default.
- At marketplace scale, global models (GBDT with lags and known-future covariates, DeepAR, TFT) beat local fitting; foundation models such as TimesFM and Chronos are candidates to benchmark, not assumptions.
- Reconcile hierarchies (MinT-shrink in practice), handle intermittent demand with Croston-style or count-likelihood models, and use sample paths whenever a decision depends on sums over the horizon.
- Evaluate with rolling-origin backtests, point-in-time data and scale-aware metrics (WAPE, MASE, pinball, CRPS); report bias and calibration, and hunt leakage before celebrating.
- Separate unconditional, baseline and scenario forecasts; model interventions as baseline times causally measured lift, and remember that in ads the forecast itself changes the outcome.
- Guaranteed delivery is allocation plus a conservative quantile; reach needs mergeable HLL sketches and a heterogeneous exposure model; capacity is traffic times roadmap-driven compute, planned with scenarios and layered supply.
- Alert fatigue is arithmetic and precision is social: monitor few top-level metrics, require persistence, control FDR, and communicate every forecast as a named quantile with a visible track record.

## Question bank

Seventeen questions, ordered from mechanism to strategy. Foundations questions should be answered crisply by any strong Senior; Staff candidates should treat them as warm-ups and volunteer the production caveats unprompted.

### Foundations

#### Q34.1 — ETS, ARIMA and STL: what each one is for
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** You have three years of daily orders for a marketplace category, with weekly and yearly seasonality and a growth trend. Explain what STL, ETS and ARIMA would each do with this series, how they relate, and which you would use for a 90-day forecast.

**Listen for:**

- STL is a decomposition, not a forecaster; it needs an extrapolation step for trend and seasonality.
- ETS as weighted averaging of level, trend and season with a state-space likelihood; damped trend for long horizons.
- ARIMA as modelling autocorrelation after differencing; SES equals ARIMA(0,1,1).
- Handling multiple seasonalities (weekly plus yearly on daily data) and the log transform for multiplicative seasonality.
- Benchmarking against seasonal naive and choosing by rolling-origin backtest, not by in-sample fit.

<details markdown="1">
<summary>Model answer</summary>

**STL** splits the series into trend, seasonal and remainder by iterated loess smoothing: it smooths each seasonal sub-series (all Mondays, all Tuesdays) to get the seasonal component, then smooths the deseasonalised series to get the trend, and repeats; a robustness loop downweights outliers such as Black Friday. It answers "what is the shape of this series" and gives a clean remainder for anomaly detection. It does not forecast; to forecast you extrapolate the trend (with ETS or a damped linear model) and repeat the last seasonal cycle. MSTL handles weekly and yearly seasonality together.

**ETS** models the series as unobserved states (level, trend, seasonal) updated by exponential smoothing. With additive error, damped additive trend and multiplicative seasonality, each update blends the new observation with the previous state; the smoothing parameters $\alpha, \beta, \gamma$ and damping $\phi$ are fitted by maximum likelihood, giving prediction intervals and AIC-based choice among the component combinations. Classic Holt-Winters supports one seasonal period, so on daily data with weekly and yearly patterns I would either model the yearly effect via a deseasonalisation step (STL then ETS on the seasonally adjusted series, adding back the seasonal) or use a model with Fourier terms.

**ARIMA** differences to stationarity (first difference for the trend, seasonal difference at lag 7 for the weekly pattern) and models the remaining autocorrelation with AR and MA terms. Yearly seasonality at lag 365 is impractical inside SARIMA; the usual approach is regression with ARIMA errors, using Fourier terms for the yearly cycle and holiday dummies as regressors. ETS and ARIMA overlap on linear models: SES is ARIMA(0,1,1), additive Holt is ARIMA(0,2,2). Neither is strictly more general.

**For a 90-day horizon**, the most important choices are: log transform (orders' weekly swing scales with the level), a *damped* trend (an undamped trend extrapolated 90 days from a recent growth spurt is the classic failure), explicit holidays and promotions, and yearly seasonality from at least two full cycles. I would run seasonal naive, STL plus damped ETS, and regression with ARIMA errors on a rolling-origin backtest with origins covering the previous holiday season, compare MASE by horizon bucket, and likely ensemble the top two, since simple combinations of ETS and ARIMA are a well-known robust improvement. If this is one of thousands of category series, I would also try a global GBDT across categories, which usually wins once covariates (promotions, prices) matter.

</details>

**Follow-ups:**

- Why does the log transform create a bias when you back-transform, and how do you fix it? Exponentiating the mean of logs gives the median; add a variance correction $\exp(\mu + \sigma^2/2)$ for the mean, or forecast the quantile you need, which transforms exactly.
- When does ETS beat ARIMA on real data? Short, noisy, strongly seasonal series where parsimonious smoothing generalises better.
- How would you handle a structural break from a pandemic year? Intervention dummies or exclude it from the fit; check whether the post-break level is the new normal.

**Red flags:**

- Calling STL a forecasting model or Prophet "the standard".
- Undamped linear trend extrapolated for a quarter without comment.
- Model selection by in-sample error.

#### Q34.2 — Why your MAPE is lying to you
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** A team reports that their new demand model improved MAPE from 38% to 24% across 200,000 item-store series. Before you believe it, what would you check, and which metric would you rather they had used?

**Listen for:**

- MAPE is undefined or exploding on zero and near-zero actuals, which dominate long-tail series.
- MAPE's asymmetry and its bias towards under-forecasting; a model can "improve" MAPE by forecasting lower.
- sMAPE is not actually symmetric.
- WAPE for volume-weighted ops reporting; MASE for scale-free comparison; bias reported alongside.
- Aggregation choice (mean over series lets tiny series dominate) and evaluation protocol (rolling origin, same series set).

<details markdown="1">
<summary>Model answer</summary>

First, mechanical issues. Item-store data is intermittent; many actuals are 0 or 1. MAPE divides by $y_t$, so zeros must have been dropped or clipped (which changes the evaluation set between models if any filtering depends on predictions) and actuals of 1 contribute errors of hundreds of percent. A mean over 200,000 series lets these tiny series dominate the headline, while the business cares about volume.

Second, MAPE rewards under-forecasting. For a single actual $y$, the absolute percentage error of forecast $\hat y$ is $\lvert y - \hat y\rvert/y$. Across many outcomes from the same distribution, the MAPE-minimising point forecast is the median of the distribution reweighted by $1/y$, which lies below the true median. Under-forecasts are capped at 100% error, over-forecasts are not. So a model that simply shrinks forecasts toward zero can improve MAPE while causing stock-outs. I would ask for the total-forecast-over-total-actual bias of both models; if the new model is 10% low in aggregate, the "improvement" is the metric being gamed.

sMAPE, $2\lvert e\rvert/(\lvert y\rvert + \lvert \hat y\rvert)$, fixes the zero problem only partly (0 actual and 0 forecast is 0/0) and is asymmetric in the opposite direction: for $y = 100$, forecasting 150 scores 40% and forecasting 50 scores 67%, so it penalises under-forecasts more.

What I would want instead:

- **WAPE** $= \sum\lvert e\rvert / \sum y$ over all series and periods for the operational headline: robust to zeros, volume-weighted, interpretable as the fraction of units misallocated.
- **MASE** (or RMSSE) for comparing accuracy across series of different scales, averaged per series, so a value below 1 means beating seasonal naive.
- **Bias** as a separate line.
- If the forecast drives replenishment, **pinball loss at the service-level quantile** plus coverage, because that is the decision's loss.

And the protocol: the same series, same horizons, same rolling origins for both models; results split by volume decile and by horizon. A real improvement shows up in WAPE on the head, MASE across the tail, and no new bias.

</details>

**Follow-ups:**

- Show that MAPE prefers a lower forecast with a two-point example. Outcomes 50 and 150 equally likely: forecasting 50 gives mean APE $(0 + 100/150)/2 = 33\%$; forecasting 100 gives $(50/50 + 50/150)/2 = 67\%$.
- When would you still report MAPE? To stakeholders on high-volume aggregates where it is stable and familiar, alongside WAPE.
- What is the WAPE-optimal forecast? WAPE is a scaled MAE, so the median.

**Red flags:**

- Accepting the improvement without asking about bias or zeros.
- Recommending RMSE across series of different scales.

#### Q34.3 — Derive pinball loss and connect it to CRPS
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** Write down the pinball loss for quantile level $\tau$, prove that its expected value is minimised at the $\tau$-quantile, and explain how it relates to CRPS.

**Listen for:**

- Correct piecewise definition with weights $\tau$ and $1-\tau$ on the right sides.
- First-order condition $F(q) = \tau$, and convexity via $f(q) \ge 0$.
- The case of discrete or flat CDFs (set of minimisers).
- CRPS as the integral of pinball loss over all $\tau$ (times two), and as a proper scoring rule for the full distribution.
- Practical points: quantile crossing, and that pinball loss alone does not measure calibration.

<details markdown="1">
<summary>Model answer</summary>

Definition, with $u = y - q$:

$$
L_\tau(y, q) = u\,(\tau - \mathbf 1\{u < 0\}) .
$$

So under-prediction ($y > q$) costs $\tau u$ and over-prediction costs $(1-\tau)(-u)$.

Expected loss under $Y \sim F$:

$$
R(q) = \tau \int_q^\infty (y - q)\, dF(y) + (1 - \tau)\int_{-\infty}^q (q - y)\, dF(y) .
$$

Differentiate. The first integral's derivative is $-\tau \int_q^\infty dF = -\tau(1 - F(q))$ (the boundary term is $(q - q) = 0$). The second gives $(1-\tau)F(q)$. Hence $R'(q) = F(q) - \tau$, which is non-decreasing in $q$, so $R$ is convex and minimised where $F(q) = \tau$. Without assuming a density, the same argument with subgradients shows the minimisers are exactly the set $\{q : F(q^-) \le \tau \le F(q)\}$, which is the $\tau$-quantile (an interval if $F$ is flat at level $\tau$). At $\tau = 0.5$ the loss is $\tfrac12\lvert y - q\rvert$, so the median minimises absolute error.

Intuition: moving $q$ up by $\delta$ saves $\tau\delta$ on every outcome above $q$ (probability $1-F$) and costs $(1-\tau)\delta$ on every outcome below (probability $F$). Balance when $\tau(1-F) = (1-\tau)F$, i.e. $F = \tau$.

**CRPS.** For a predictive CDF $F$, $\mathrm{CRPS}(F, y) = \int (F(z) - \mathbf 1\{y \le z\})^2 dz$. A change of variables from thresholds $z$ to quantile levels gives $\mathrm{CRPS}(F, y) = 2\int_0^1 L_\tau(y, F^{-1}(\tau))\,d\tau$. So training a model on the average pinball loss over a dense grid of quantiles is (up to a constant) minimising an approximation to CRPS, which is why multi-quantile training in TFT and quantile GBDTs is a principled distributional method. CRPS is strictly proper: its expectation is uniquely minimised by reporting the true distribution, and it collapses to absolute error for a point mass, so point and probabilistic forecasts can be compared on one scale.

What pinball loss does not tell you: whether the quantiles are calibrated in aggregate. A model can have good average pinball loss while its P90 covers only 82% on the slices that matter. Check empirical coverage by horizon and segment, and enforce non-crossing (sort predicted quantiles or parameterise them as cumulative positive increments).

</details>

**Follow-ups:**

- Which quantile minimises expected cost if under-delivery costs 4 per unit and over-delivery 1? $\tau = 4/5 = 0.8$.
- Why is summing per-step P90 forecasts over a 30-day flight not the P90 of the 30-day total? Quantiles are not additive. For roughly Gaussian errors, the sum of daily P90s equals the P90 of the total only if days are perfectly correlated; under independence the spread of the total grows like $\sqrt{n}$, not $n$. Real errors sit in between, so you need sample paths or the joint distribution.
- How would you get a P99 with three years of daily data? Not empirically; fit a parametric tail (for example a generalised Pareto on exceedances) or a likelihood model and check its calibration on the P90 to P95 where data exists.

**Red flags:**

- Swapping $\tau$ and $1 - \tau$ and not noticing the solution is then the $(1-\tau)$-quantile.
- Believing low pinball loss implies calibrated intervals.

#### Q34.4 — Forecasting the long tail: intermittent demand
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Most of a marketplace's two million SKUs sell zero on most days. How do you forecast them, how do you evaluate the forecasts, and what goes wrong with standard methods?

**Listen for:**

- Croston's method: separate smoothing of demand size and interval; upward bias and the SBA correction.
- MAE-optimal forecasts of zero; why point metrics mislead on intermittent series.
- Count distributions (Poisson, negative binomial, zero-inflated, Tweedie) and global models pooling across SKUs.
- Aggregation (temporal to weekly, or hierarchical up to category) as a tool.
- Decision framing: what matters is usually the probability of at least $k$ sales over the lead time.

<details markdown="1">
<summary>Model answer</summary>

**Why standard methods fail.** SES on a 0, 0, 3, 0, 0, 0, 1 series decays towards zero between sales and jumps after each one, giving a forecast that is always out of phase. ARIMA's Gaussian errors put mass on negative values. And the median of most days' demand is zero, so any MAE-trained model rationally predicts zero everywhere, scoring well and being useless.

**Croston.** Track two smoothed quantities updated only on demand periods: non-zero size $\hat z$ and inter-arrival interval $\hat p$, forecasting the rate $\hat z/\hat p$ per period. It is the expected demand per period, not a prediction of when the next sale occurs. It is biased upward because $\mathbb E[1/\hat p] \ge 1/\mathbb E[\hat p]$; Syntetos-Boylan multiplies by $1 - \alpha/2$. TSB (Teunter-Syntetos-Babai) instead smooths the probability of demand every period, which lets the forecast decay for items that become obsolete, a real problem Croston cannot detect since it never updates without a sale.

**What I would actually do at two million SKUs**: a global model. A LightGBM with a Tweedie objective (a compound Poisson-Gamma that has a point mass at zero and a continuous positive part), features for recent sales rates over several windows, days since last sale, price and promotion, item and category attributes, and calendar. Or DeepAR with a negative binomial likelihood, which yields sample paths. Pooling lets an item with three sales in a year borrow the seasonal shape of its category. For new items with no history, attribute-based cold start (category, price, seller) or a foundation model's zero-shot forecast.

**Aggregation.** Many decisions do not need daily item-level point forecasts. Forecasting weekly totals (temporal aggregation) or category-level demand and disaggregating by historical shares is more accurate, and reconciliation (MinT) can blend both levels.

**Evaluation.** Use metrics that do not reward zero: MASE or RMSSE (M5 used weighted RMSSE), pinball loss at the service quantile, and calibration of $P(D_{\text{lead time}} \ge k)$. For replenishment, simulate the inventory policy on the backtest and report service level and inventory cost; that is the metric the business recognises.

</details>

**Follow-ups:**

- Why does Tweedie with power between 1 and 2 suit this data? It is compound Poisson-Gamma: a Poisson number of Gamma-sized purchases, exact zeros with positive probability.
- How do you handle stock-outs in the history? Zero sales while out of stock is censored demand, not zero demand; mask those days or model censoring.
- An item's rate collapses because it was delisted by most stores. Which method notices? TSB and global models with recency features; Croston does not.

**Red flags:**

- Training on stock-out zeros as true demand.
- Reporting MAPE on intermittent series.

#### Q34.5 — Which number does the decision need: mean, median or quantile?
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** A capacity team wants "the forecast" for tomorrow's peak QPS, a finance team wants "the forecast" for next quarter's ad revenue, and a sales team wants "the forecast" for impressions they can safely guarantee. Explain why these are three different numbers, which loss function produces each one, and what goes wrong if you train one model with MSE and hand the same output to all three.

**Listen for:**

- MSE is minimised by the conditional mean, MAE by the conditional median, pinball loss at level $\tau$ by the $\tau$-quantile.
- Revenue roll-ups are additive, so finance wants means; medians do not sum.
- Guarantees and capacity are asymmetric-cost decisions and want a low or high quantile, not a central estimate.
- Recognises that for skewed, heavy-tailed series the mean and median can differ by a lot.

<details markdown="1">
<summary>Model answer</summary>

"The forecast" is not a well-defined object until you name the loss. For a predictive distribution of $Y$ given features, different losses pick different functionals:

$$
\arg\min_c \mathbb{E}[(Y-c)^2] = \mathbb{E}[Y], \qquad \arg\min_c \mathbb{E}\lvert Y-c\rvert = \operatorname{median}(Y), \qquad \arg\min_c \mathbb{E}[\rho_\tau(Y-c)] = F_Y^{-1}(\tau).
$$

The proof of the quantile case is one line: the derivative of the expected pinball loss with respect to $c$ is $F_Y(c) - \tau$, which is zero at the $\tau$-quantile. MAE is the special case $\tau = 0.5$.

Now map the three consumers:

- **Finance, quarterly revenue.** They will sum forecasts across products, regions and weeks. Expectations are linear, so the sum of means is the mean of the sum. Medians are not: the sum of 1,000 per-advertiser medians systematically understates total revenue when per-advertiser spend is right-skewed (a few whales). Train on MSE or a Tweedie/Poisson likelihood and report the mean, with an interval for the total computed from the joint distribution, not by summing per-row intervals.
- **Capacity, peak QPS.** Under-provisioning causes an outage; over-provisioning costs some idle machines. The cost is asymmetric, so the right target is a high quantile such as $q_{0.99}$ of the daily peak, set by the newsvendor ratio of under- to over-provisioning cost. A mean forecast will be exceeded roughly half the time on a symmetric distribution and more often on a right-skewed one.
- **Sales, guaranteed impressions.** The penalty for under-delivery (make-goods, credits, trust) dwarfs the opportunity cost of unsold inventory, so they want a low quantile such as $q_{0.05}$ of available supply.

What breaks with one MSE model handed to everybody:

1. Capacity plans on the mean and pages on every busy evening.
2. Sales books against the mean and under-delivers on roughly half of contracts, worse on campaigns with narrow targeting where variance is large relative to the mean.
3. Someone "fixes" it by multiplying by a fudge factor such as 0.8, which is a quantile estimate with no calibration behind it and is wrong for every segment whose coefficient of variation differs from the one it was tuned on.

Back-of-envelope on skew: for a log-normal with $\sigma = 1$ on the log scale, mean over median is $e^{\sigma^2/2} \approx 1.65$. A daily-spend series per advertiser easily has that much dispersion, so "median vs mean" is a 65 % gap, not a rounding error.

The practical answer is a single probabilistic model that emits a distribution, or a set of quantiles plus the mean, and a thin decision layer per consumer that picks the functional its cost structure requires. The model is shared; the number is not.

</details>

**Follow-ups:**

- Finance asks for the 90 % interval on the quarterly total. Why can you not just add up the per-advertiser 5th and 95th percentiles?
- How would you choose $\tau$ for capacity given a cost per outage-minute and a cost per idle GPU-hour?
- When would you prefer a Tweedie loss over MSE for a mean forecast?

**Red flags:**

- Says "use the mean, it is unbiased" without asking what the decision is.
- Believes medians add up across a hierarchy.
- Proposes a fixed haircut multiplier as the guaranteed-supply forecast.

#### Q34.6 — Hourly data, three seasonalities: Fourier terms on a napkin
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** You forecast hourly ad requests for a market. The series has a daily cycle, a weekly cycle and a yearly cycle, plus holidays. Explain why a seasonal ARIMA or classic Holt-Winters struggles here, how Fourier terms fix it, and roughly how many parameters you need. How much history do you need before the yearly component is trustworthy?

**Listen for:**

- Seasonal ARIMA and Holt-Winters handle one seasonal period well; period 8,766 hours for yearly is impractical as a lag structure.
- Fourier pairs $\sin(2\pi k t / P), \cos(2\pi k t / P)$ represent each seasonality with a handful of harmonics.
- Parameter count scales with harmonics, not with the period length.
- At least two full years to separate yearly seasonality from trend; holidays as explicit regressors because they move.

<details markdown="1">
<summary>Model answer</summary>

**Why the classics struggle.** Holt-Winters keeps one seasonal state per position in the cycle: a weekly cycle at hourly granularity needs 168 states, a yearly one 8,766. Each state is updated once per cycle, so the yearly states see one observation per year and are pure noise. Seasonal ARIMA needs a seasonal lag of 8,766, which is computationally miserable and still only models one seasonality cleanly. Neither handles non-integer periods (365.25 days) or moving holidays.

**Fourier terms.** Represent a smooth periodic function of period $P$ by its first $K$ harmonics:

$$
s_P(t) = \sum_{k=1}^{K} \left[ a_k \sin\!\left(\frac{2\pi k t}{P}\right) + b_k \cos\!\left(\frac{2\pi k t}{P}\right) \right].
$$

This is linear in $a_k, b_k$, so it drops into regression with ARIMA errors (dynamic harmonic regression), into a Prophet-style additive model, or in as features to a GBDT or neural model. Non-integer periods are free.

**Napkin parameter count.**

| Seasonality | Period in hours | Typical $K$ | Parameters $2K$ |
|---|---|---|---|
| Daily | 24 | 6 to 10 | 12 to 20 |
| Weekly | 168 | 3 to 5 | 6 to 10 |
| Yearly | 8,766 | 8 to 12 | 16 to 24 |

Roughly 35 to 55 coefficients versus about 9,000 seasonal states for an explicit approach. Choose $K$ by AIC or backtest error; too high a $K$ on the yearly term fits last year's noise.

Two caveats nobody tells you:

1. **Interactions matter.** The daily shape on Sunday is not the daily shape on Tuesday (later morning ramp, flatter afternoon). A pure additive sum of daily and weekly Fourier terms cannot represent that. Either add day-of-week-by-hour interaction terms, fit separate daily profiles for weekday and weekend, or let a tree model learn the interaction from hour and day-of-week features. Ad traffic usually also needs a multiplicative model, so fit on log requests.
2. **Holidays are not seasonality.** Easter, Diwali, Ramadan and Black Friday move across the Gregorian calendar, so a yearly Fourier term smears them. Add holiday indicator windows (for example, minus 3 to plus 2 days) as explicit regressors, per market.

**History needed.** To estimate a yearly component you must see it at least twice, otherwise trend and yearly seasonality are confounded: a rise from January to December could be either. Two years is the minimum, three is comfortable. With less, borrow strength: pool the yearly shape across similar markets in a global model, or use a hierarchical prior where a new market's yearly profile shrinks toward its region's. Daily and weekly components stabilise in a few weeks of hourly data, so a new market can ship with good intra-week forecasts long before its yearly forecast is credible, and the interval width should say so.

</details>

**Follow-ups:**

- How do you detect that $K$ for the yearly term is too high?
- How would you handle a market moving to a different weekend (for example Friday-Saturday to Saturday-Sunday)?
- Where does a 5-minute granularity change this design?

**Red flags:**

- Proposes a seasonal lag of 8,766 without noticing the cost.
- Treats Black Friday or Ramadan as captured by yearly seasonality.
- Claims one year of data is enough to model yearly seasonality.

### Depth

#### Q34.7 — Hierarchical reconciliation with MinT
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** We forecast ad impressions at country, region and city level with separate models, and finance complains the cities do not add up to the country. Formalise the problem, derive a reconciliation method, and tell me which one you would ship.

**Listen for:**

- Summing matrix $\mathbf S$, coherent subspace, reconciled forecast $\mathbf S\mathbf G\hat{\mathbf y}$.
- Bottom-up and top-down as special cases, and their weaknesses.
- MinT as GLS projection with the error covariance $\mathbf W$; the unbiasedness constraint $\mathbf S\mathbf G\mathbf S = \mathbf S$.
- Practical estimation of $\mathbf W$: OLS, WLS (variance scaling), shrinkage.
- Probabilistic reconciliation and non-negativity as real-world complications.

<details markdown="1">
<summary>Model answer</summary>

Let $\mathbf b_t$ be the $n_b$ city series. Every series in the hierarchy is a linear combination, $\mathbf y_t = \mathbf S\mathbf b_t$, where $\mathbf S$ stacks a row of ones for the country, indicator rows for each region, and the identity for cities. Coherent forecasts lie in the column space of $\mathbf S$. Independent base forecasts $\hat{\mathbf y}$ generally do not.

A linear reconciliation maps base forecasts to bottom-level forecasts and re-aggregates: $\tilde{\mathbf y} = \mathbf S\mathbf G\hat{\mathbf y}$. Bottom-up, $\mathbf G = [\mathbf 0 \;\; \mathbf I_{n_b}]$, ignores the higher-level forecasts, which are usually more accurate because aggregation averages out noise. Top-down splits the country forecast by historical proportions, discarding city-specific dynamics, and is biased whenever proportions shift.

If base forecasts are unbiased, the reconciled ones remain unbiased iff $\mathbf S\mathbf G\mathbf S = \mathbf S$. The reconciled error covariance is $\mathbf S\mathbf G\mathbf W\mathbf G^\top\mathbf S^\top$ where $\mathbf W = \mathrm{Var}(\mathbf y - \hat{\mathbf y})$. Minimising its trace subject to the constraint (Wickramasuriya et al., 2019) gives

$$
\mathbf G = (\mathbf S^\top\mathbf W^{-1}\mathbf S)^{-1}\mathbf S^\top\mathbf W^{-1},
$$

which is generalised least squares: regress the base forecasts onto $\mathbf S$ with weight matrix $\mathbf W^{-1}$, then re-aggregate. Nodes with noisy base forecasts get less weight. Because $\tilde{\mathbf y}$ is the GLS projection, it is a minimum-variance unbiased combination of all levels.

Estimating $\mathbf W$ is the practical issue: with hundreds of cities the full covariance of in-sample one-step errors is singular or noisy. Choices: identity (OLS, ignores scale so big nodes dominate badly); diagonal with each node's error variance (WLS-var, robust and cheap); a structural diagonal proportional to the number of bottom series under each node (needs no error estimates); shrinkage of the full sample covariance toward its diagonal (MinT-shrink), usually the most accurate. I would ship WLS-var or MinT-shrink, evaluated on a rolling backtest at every level, since the selling point of reconciliation is that it often improves accuracy at all levels, not merely restores additivity.

Complications. Reconciled forecasts can go negative for small cities; set-negative-to-zero breaks coherence, so either use a non-negative constrained least-squares solve or reconcile in a way that preserves non-negativity. For probabilistic forecasts, reconcile sample paths (apply $\mathbf S\mathbf G$ to each joint sample) rather than quantiles. For grouped structures (country by device by surface), $\mathbf S$ simply has more aggregation rows; the formula is unchanged, though the dimension grows quickly.

</details>

**Follow-ups:**

- Show that OLS reconciliation is an orthogonal projection and give its matrix. $\mathbf P = \mathbf S(\mathbf S^\top\mathbf S)^{-1}\mathbf S^\top$; idempotent and symmetric.
- What if the base forecasts are biased (the country model is 3% low)? MinT assumes unbiasedness; correct bias first or the error is spread over all nodes.
- How would you reconcile a deep global model's outputs? Either as a post-processing projection or by building coherence into the output layer.

**Red flags:**

- "Just scale the cities to match the country" with no thought about which level is more accurate.
- Not knowing that aggregation tends to improve accuracy.

#### Q34.8 — Build a GBDT forecaster without leaking the future
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Write the feature construction for a global LightGBM model that forecasts daily sales $h = 1..14$ days ahead for 50,000 item-store series. Data arrives with a two-day latency. Show me where leakage would creep in and how your code prevents it.

**Listen for:**

- Features anchored at the forecast origin, not at the target date; direct strategy with horizon as a feature or per-horizon models.
- Lags at least latency plus horizon in effect: nothing after origin minus latency.
- Known-future covariates (calendar, planned promotions, price plan) distinguished from observed covariates.
- Per-series scaling and a count-appropriate objective (Tweedie or Poisson).
- Time-based validation with a gap.

<details markdown="1">
<summary>Model answer</summary>

Use the direct strategy: each training row is (series, origin $o$, horizon $h$), target $y_{o+h}$, and every observed feature is computed only from data available at $o$, which with a two-day latency means dates $\le o - 2$. Horizon is a feature, so one model covers all 14 horizons without recursive error compounding.

```python
import numpy as np
import pandas as pd

LATENCY = 2
HORIZONS = range(1, 15)

def build_rows(df: pd.DataFrame, origins, promo_plan: pd.DataFrame) -> pd.DataFrame:
    """df: columns [series_id, date, sales], one row per series-day, no gaps.
    promo_plan: [series_id, date, planned_discount], known in advance.
    Returns one row per (series, origin, horizon)."""
    df = df.sort_values(["series_id", "date"])
    out = []
    for o in origins:
        last_obs = o - pd.Timedelta(days=LATENCY)
        hist = df[df["date"] <= last_obs]
        g = hist.groupby("series_id")["sales"]
        feats = pd.DataFrame({
            "lag_0": g.last(),
            "mean_7": g.apply(lambda s: s.iloc[-7:].mean()),
            "mean_28": g.apply(lambda s: s.iloc[-28:].mean()),
            "std_28": g.apply(lambda s: s.iloc[-28:].std()),
            "zero_frac_28": g.apply(lambda s: (s.iloc[-28:] == 0).mean()),
        })
        scale = feats["mean_28"].clip(lower=0.1)
        for h in HORIZONS:
            target_date = o + pd.Timedelta(days=h)
            rows = feats.copy()
            rows["horizon"] = h
            rows["dow"] = target_date.dayofweek
            rows["origin"] = o
            rows["target_date"] = target_date
            rows["scale"] = scale
            for c in ["lag_0", "mean_7", "mean_28", "std_28"]:
                rows[c] = rows[c] / scale
            out.append(rows.reset_index())
    X = pd.concat(out, ignore_index=True)
    X = X.merge(promo_plan.rename(columns={"date": "target_date"}),
                on=["series_id", "target_date"], how="left")
    X["planned_discount"] = X["planned_discount"].fillna(0.0)
    y = df.rename(columns={"date": "target_date", "sales": "y"})
    X = X.merge(y, on=["series_id", "target_date"], how="left")
    X["y_scaled"] = X["y"] / X["scale"]
    return X
```

The target is scaled by the series' own recent level so trees learn shapes across items of very different volume; predictions are multiplied back by `scale`. With scaling, a Tweedie objective is still reasonable for the zero-heavy tail; alternatively leave the target unscaled, pass `log(scale)` as a feature, and use Tweedie directly, which is closer to what M5 winners did.

Where leakage creeps in, and how the code avoids it:

- **Rolling features computed with a centred or forward window**, or computed once on the full table and then joined by target date. Here every aggregate is computed from `hist`, truncated at `o - LATENCY`.
- **Ignoring latency.** A lag-1 feature looks wonderful in backtest and is unavailable in production.
- **Covariates known only ex post.** `planned_discount` must come from the promotion plan as it existed at $o$; using realised discounts (including emergency markdowns decided later) leaks the response to demand.
- **Revised data.** Sales after returns and fraud filtering are revised for weeks; snapshot the table as of each origin, or at least train on the same revision lag you will face in production.
- **Validation.** Train on origins before a cutoff and validate on origins after it, with a gap of at least the maximum horizon so that training targets do not overlap validation feature windows.

For quantiles, train one model per $\tau$ with the quantile objective, or a single Tweedie model plus an empirical residual distribution per horizon from the backtest.

</details>

**Follow-ups:**

- The `groupby.apply` loop is slow at 50,000 series by 365 origins. How would you scale it? Compute rolling features once with lagged windows shifted by latency in a vectorised pass, then join by origin; or use a feature store with as-of joins.
- Why might recursive forecasting still be preferred? Sample paths for the joint distribution and fewer training rows; at the cost of error compounding.
- How would you add a new-store cold start? Static attributes and category-level aggregates as features; zero-history rows in training via synthetic truncation.

**Red flags:**

- Random train-test split of rows.
- Using `shift(1)` on the target-date index rather than the origin.

#### Q34.9 — DeepAR, N-BEATS, TFT or a foundation model?
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** A team proposes replacing our per-series ETS for 3 million advertiser-level spend series with a deep model. Walk me through DeepAR, N-BEATS, the Temporal Fusion Transformer and a pretrained time-series foundation model: what each does, what it buys you here, and how you would decide.

**Listen for:**

- DeepAR: autoregressive RNN, global, likelihood output, scaling, sample paths.
- N-BEATS: backcast/forecast residual MLP stacks; univariate; interpretable basis variant.
- TFT: static, past-observed and known-future inputs; variable selection; quantile outputs.
- Foundation models (TimesFM, Chronos): patching or tokenisation, zero-shot strength on short histories, limited covariate handling, inference cost.
- Decision by backtest against seasonal naive, ETS and a GBDT on decision-relevant metrics; cost and operability.

<details markdown="1">
<summary>Model answer</summary>

**DeepAR** trains one autoregressive RNN across all series. At each step it consumes the previous value (scaled by a per-series factor $\nu_i$), covariates and an item embedding, and outputs parameters of a likelihood (negative binomial suits spend in micro-units or counts; a Student-t or Gaussian on log spend also works). Training maximises the likelihood with teacher forcing; prediction samples paths ancestrally. What it buys: cross-learning for short series (new advertisers), a calibrated distribution, and joint sample paths, so "total spend over the remaining flight" has a proper distribution.

**N-BEATS** is a deep stack of fully connected blocks. Each block reads the residual input window, emits a backcast that is subtracted from it and a partial forecast that is added to the output. It is univariate in its original form (no covariates), point-forecasting by default, and very strong on benchmark accuracy. Here its lack of covariates is limiting: advertiser spend is driven by budget changes and campaign launches, which are known-future inputs.

**TFT** is designed for exactly the mixed-input case: static covariates (vertical, region, account tier) condition the network; variable selection networks weight past-observed inputs (past spend, impressions, CPC) and known-future inputs (budget schedule, flight dates, holidays); an LSTM encoder-decoder handles local patterns and interpretable attention handles long-range ones; output is a set of quantiles trained with pinball loss. It is the most natural fit here, but also the most expensive to train and tune.

**Foundation models** (TimesFM, Chronos, Moirai and similar) are pretrained on large heterogeneous corpora. TimesFM patches the context and decodes future patches with a decoder-only transformer; Chronos scales and quantises values into tokens and trains a language model on them, sampling for probabilistic forecasts. Their strength is zero-shot accuracy on series with little history and no tuning; their weakness here is that the dominant signal (an advertiser's planned budget change) is a covariate they handle partially or not at all, and inference over 3 million series daily is far costlier than ETS or GBDT. Whether they beat a covariate-rich supervised model on business data is not settled; treat published zero-shot benchmark results as a prior, not a verdict.

**How I would decide.** A rolling-origin backtest over at least a year of origins, including the Q4 peak, with candidates: seasonal naive, current ETS, a LightGBM global model with budget-plan features, TFT or DeepAR, and a foundation model zero-shot and fine-tuned. Metrics: WAPE on total spend (finance cares), MASE per series (fairness across small advertisers), pinball loss and coverage at the quantiles consumers use, broken down by history length and by "budget changed in horizon" versus not. Then cost: training and inference compute, retraining cadence, debuggability when an advertiser asks why their estimate moved. My prior, from experience and from M5: the GBDT with good covariates is hard to beat on accuracy per unit of cost; deep models earn their place where sample paths or many interacting covariates matter; the foundation model is the best cold-start baseline. The likely outcome is a hybrid: GBDT or TFT for established advertisers, a foundation model for those with under a few weeks of history, chosen by backtest per segment.

</details>

**Follow-ups:**

- How does DeepAR handle series whose scales differ by six orders of magnitude? Divides inputs by $\nu_i$, multiplies outputs back, and samples training windows proportionally to scale so large series are not drowned out.
- Why does N-BEATS' doubly residual design help? Each block explains part of the signal, later blocks fit what remains; it eases optimisation like ResNets.
- How would you fine-tune a foundation model on our data without destroying its zero-shot strength? Low learning rate or adapters, and validate on held-out cold-start series as well as mature ones.

**Red flags:**

- "Transformers are state of the art, so we should use one" with no baseline.
- Ignoring that the key drivers are known-future covariates.

#### Q34.10 — The backtest that was too good
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A new daily revenue forecast shows a MASE of 0.31 in backtest, three times better than the incumbent. Two weeks after launch, live MASE is 1.1, worse than seasonal naive. Diagnose.

**Listen for:**

- Structured leakage hunt: feature timing, latency, revised data, ex post covariates, full-sample preprocessing, hyperparameters tuned on test.
- Checking whether the backtest simulated the production schedule (origin, horizon, data availability).
- Regime change as an alternative explanation and how to distinguish it.
- Reproducing production conditions: replay the live pipeline on historical origins.
- Process fix: point-in-time feature store and a standing backtest harness.

<details markdown="1">
<summary>Model answer</summary>

A MASE of 0.31 on daily revenue is implausibly good; few real business series are that predictable at multi-day horizons. Combined with live MASE above 1, the prior is overwhelmingly leakage, not regime change. I would check, in order of frequency:

1. **Latency.** Does the backtest use lag 1 when production data for yesterday arrives at noon tomorrow? Compare the feature values the model saw in backtest for a given origin with what the production pipeline logged for the same date.
2. **Revised data.** Revenue includes late conversions, refunds and fraud reversals that land over days or weeks. The backtest trained and evaluated on today's fully revised table; production sees preliminary numbers. Both features and targets differ. Fix with point-in-time snapshots, or at least by applying the empirical revision pattern.
3. **Ex post covariates.** Is a feature like "marketing spend" or "number of active campaigns" the realised value rather than the plan? Realised values encode demand.
4. **Full-sample preprocessing.** Normalisation, STL decomposition, outlier clipping or target encoding fitted on the whole history, including test periods. A centred moving average is a classic: it literally averages future values.
5. **Evaluation alignment.** Is the backtest's horizon-1 actually horizon 1 relative to the production run time? Off-by-one-day joins between UTC and local time dates are common.
6. **Selection.** Were features and hyperparameters chosen by repeatedly checking the same test window? With enough trials you overfit the backtest.

To confirm, run the production pipeline itself, unchanged, on historical origins (a "shadow replay"), feeding it the snapshot data available at each origin. If replayed error matches live error, the original backtest was wrong. If replay is good but live is bad, look for a genuine regime change: did something launch two weeks ago (a pricing change, a new ranker) that shifted the level? Then the model is fine but uninformed, and the fix is a launch calendar feed.

Process fix: a shared backtest harness that only accepts features from a point-in-time feature store with as-of joins and latency metadata, plus a leakage canary (train with an extra artificial delay; if accuracy does not degrade, something is wrong). Report backtest results as distributions over many origins, not one window.

</details>

**Follow-ups:**

- How would you build "as-of" data cheaply if no snapshots exist? Log the production feature vectors going forward; for history, estimate revision curves and degrade the data synthetically.
- Live MASE is 1.1 only on Mondays. What now? Weekend data latency or batch delay; the Monday forecast is missing Sunday.
- How long must you run live before trusting the comparison? Enough origins to cover a weekly cycle several times; compare against the incumbent run in parallel.

**Red flags:**

- Immediately blaming "concept drift" without checking leakage.
- Proposing to retrain more often as the fix.

#### Q34.11 — Your 90 % intervals cover 71 %: fix it without retraining
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** A quantile model produces 90 % prediction intervals for daily impressions per ad placement. In the last eight weeks the realised coverage is 71 %, and it is worse on new placements and after a recent traffic shift. Retraining takes two weeks. Diagnose the likely causes and propose a way to restore calibrated coverage this week. Explain split conformal prediction and why plain split conformal is not enough for time series.

**Listen for:**

- Measures coverage by segment and horizon before acting; checks for quantile crossing and for the interval being evaluated at the wrong horizon.
- Causes: distribution shift, under-dispersed model, pinball loss trained on too-stable history, cold-start segments.
- Split conformal: calibrate on held-out residual scores, take the finite-sample-corrected quantile.
- Exchangeability fails under drift; uses adaptive conformal inference or rolling recalibration with recency weighting.
- Knows conformal fixes marginal coverage, not conditional coverage, so calibrates per segment.

<details markdown="1">
<summary>Model answer</summary>

**Diagnose first.** Slice coverage by horizon (day 1 vs day 14), by placement age, by traffic tier and by week. Common findings:

- Coverage was fine until the traffic shift, then dropped: the model has not seen the new regime and its quantiles are too narrow.
- New placements cover 50 %: the model's quantile heads were trained mostly on stable mature placements, so it is over-confident where it has least data.
- Long horizons under-cover: a recursive model's error compounds but the quantile heads were trained on one-step residuals.
- Check the boring bugs too: lower and upper quantiles crossing, evaluating a 7-day-ahead interval against the 1-day realised value, or a timezone shift in the actuals.

**Split conformal, the stationary version.** Hold out a calibration set of $n$ points. Define a conformity score, for conformalised quantile regression (CQR):

$$
s_i = \max\big(\hat q_{\text{lo}}(x_i) - y_i,\; y_i - \hat q_{\text{hi}}(x_i)\big).
$$

Take $\hat c$ as the $\lceil (n+1)(1-\alpha) \rceil / n$ empirical quantile of $s_i$ and widen every new interval to $[\hat q_{\text{lo}} - \hat c,\, \hat q_{\text{hi}} + \hat c]$. If calibration and test points are exchangeable, coverage is at least $1-\alpha$ in finite samples, regardless of how bad the model is. That is the attraction: no retraining, a one-number post-hoc correction.

**Why it breaks for time series.** Exchangeability is exactly what a traffic shift violates. Calibrating on the last year treats pre-shift residuals as representative and under-corrects.

**What to ship this week.**

1. **Rolling, recency-weighted calibration.** Recompute $\hat c$ daily over the last 4 to 8 weeks only, optionally with exponential weights on scores. Weighted conformal gives approximate guarantees with a coverage gap bounded by how much the weights put on stale data.
2. **Adaptive conformal inference (ACI).** Treat the miscoverage level as a control variable. After each realised outcome, update

$$
\alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \mathrm{err}_t), \qquad \mathrm{err}_t = \mathbf{1}[y_t \notin \hat C_t],
$$

so misses shrink $\alpha_t$ and widen the next interval. Long-run average coverage converges to $1-\alpha$ under arbitrary distribution shift, which is precisely the guarantee you want. $\gamma$ around 0.005 to 0.05 trades responsiveness against jitter; later variants aggregate several $\gamma$ values online.

3. **Per-segment calibration.** Conformal guarantees are marginal: 90 % on average can be 98 % on mature placements and 60 % on new ones. Run separate calibrators for placement-age buckets and traffic tiers (Mondrian conformal), with enough points per bucket, at least a few hundred.
4. **Per-horizon calibration.** Separate $\hat c_h$ per horizon $h$, because residual scale grows with horizon.

**Then fix the model.** Conformal is a patch. In the retrain, add the regime indicator, weight recent data, and train quantile heads on direct multi-horizon targets. Monitor the conformal correction size $\hat c$ as a drift signal: when it doubles, the base model is stale.

</details>

**Follow-ups:**

- Why does conformal coverage at the leaf level not imply coverage for the aggregated total?
- Downstream, a sales tool books against the 5th percentile. What happens to fill rate when ACI suddenly widens intervals?
- How would you choose $\gamma$ without hindsight?

**Red flags:**

- Multiplies all intervals by a constant tuned on the whole history.
- Assumes split conformal guarantees hold under drift.
- Reports one global coverage number and declares victory.

### Staff

#### Q34.12 — Inventory forecasting for guaranteed delivery
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Sales wants a tool that answers, in under a second, "how many impressions can I still sell to this targeting segment between these dates?" Targeting is any boolean combination of about 40 attributes. Design the forecasting and availability system.

**Listen for:**

- Separation of aggregate traffic forecast from segment share estimation via impression sampling.
- Contention between overlapping contracts; availability as leftover supply after allocation, not raw supply.
- Consistency between the booking-time allocation model and the serving-time allocation.
- Selling against a conservative quantile, with per-segment uncertainty that grows as segments shrink.
- Feedback: under-delivery monitoring, make-good accounting, forecast recalibration.

<details markdown="1">
<summary>Model answer</summary>

**Why not one series per segment.** Forty attributes with several values each give a combinatorial number of segments; most would have no history and the sales request is arbitrary. So split the problem.

**Aggregate forecast.** Forecast total impression opportunities per day (or hour) by a small set of coarse dimensions that drive seasonality differently: country, device, surface. A global GBDT or ETS per coarse cell, reconciled hierarchically, produces quantiles for each future day, including known events.

**Segment share by sampling.** Keep a uniform sample of recent impression opportunities (a small fraction of the last 28 days, typically millions of rows) with every targeting attribute. For a request, evaluate the targeting expression against the sample to estimate the matching fraction within each coarse cell, then multiply by that cell's forecast. Align the sample to the flight's calendar by reweighting day-of-week and hour, and adjust for known trends in attribute mix (for example, mobile share growing). Uncertainty has two sources: traffic forecast error and sampling error, roughly $\sqrt{np(1-p)}$ on matched counts in the sample, which dominates for small segments. Combine them and refuse or flag requests whose matched sample is too small.

**Contention.** The sample impressions also match existing contracts. Model supply (sample rows, each representing many real impressions) and demand (booked contracts plus the new request) as a bipartite eligibility graph. The availability for the new request is the amount it can receive in a feasible allocation where all existing contracts are still fully served, a max-flow question. Exact max flow per query is too slow at scale, so production systems precompute an allocation plan for existing contracts and answer queries with a fast approximation, then verify bookings in a slower batch. Critically, the ad server must deliver using the same allocation logic (for example a compact per-contract serving rate derived from the plan), or booking promises and delivery drift.

**Which quantile.** Under-delivery costs the contract value plus goodwill; unsold guaranteed impressions fall to the auction and earn remnant revenue. The newsvendor ratio $c_u/(c_u + c_o)$ is then typically high on the "safe" side: book against something like the P10 to P20 of supply. Small segments get proportionally larger buffers because their relative uncertainty is larger.

**Feedback.** Monitor delivery pacing per contract daily; contracts behind pace get priority boosts; persistent under-delivery triggers make-goods and is logged as a forecast error by segment, which recalibrates the quantile buffers. Track the fraction of contracts fully delivered (target well above 95%) and the share of guaranteed supply left unsold; the trade-off between the two is the dial the business owns.

```mermaid
flowchart LR
    A[Impression logs] --> B[Traffic forecast by coarse cell]
    A --> C[Attribute sample]
    B --> D[Segment supply estimate]
    C --> D
    E[Booked contracts] --> F[Allocation plan]
    D --> F
    F --> G[Availability answer]
    F --> H[Ad server delivery]
    H --> I[Pacing and make-good monitor]
    I --> B
```

</details>

**Follow-ups:**

- An advertiser books a segment that is 0.01% of traffic for a one-day flight. What do you do? Matched sample is tiny; widen to a longer sampling window, use a parametric model, or require a buffer or refuse.
- Why can availability for segment A drop when someone books disjoint-looking segment B? B overlaps A through shared impressions and contention propagates through the graph.
- How does the auction side interact? Guaranteed contracts take supply that auctions would have priced; the opportunity cost of an impression should inform the floor price for guaranteed sales.

**Red flags:**

- Counting raw supply per segment and ignoring overlap with existing contracts.
- Selling against the mean forecast.

#### Q34.13 — Budget delivery estimates for auction campaigns
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** At campaign setup the advertiser enters targeting, bid and daily budget; we show "estimated 8k to 12k clicks per week". How do you produce that estimate, and how do you know it is any good?

**Listen for:**

- Auction replay (simulation) on sampled logs with the new campaign inserted, rather than a pure time-series model.
- Combining a traffic forecast for the future period with per-auction win and click probabilities.
- Budget pacing and capping, competitor response, and the reserve price.
- Calibration of the range against realised delivery for new campaigns; selection bias.
- Advertiser-facing considerations: stability of the estimate, monotonicity in bid and budget.

<details markdown="1">
<summary>Model answer</summary>

A campaign that does not exist has no history, so this is a simulation problem fed by forecasts. The standard approach:

1. **Opportunity sample.** Take a sample of recent auctions where the targeting matches, with the competing bids, quality scores and predicted CTR available at the time. Reweight to the forecast traffic for the next week (seasonality, trend) by coarse cell.
2. **Replay.** For each sampled auction, insert the new campaign with its bid and a predicted CTR and CVR from the production models (using the ad's features or a category prior for a new creative). Rerun the auction mechanics, including reserve prices and the ranking function, to determine win, position and price. Expected clicks are the sum of predicted CTR over won auctions; spend is the sum of prices times click probability for CPC.
3. **Budget and pacing.** Sort the simulated wins by time and apply the pacing algorithm: the campaign spends until the budget caps it, and smooth pacing throttles participation. Many estimates are wrong because they ignore that budget binds before bid does.
4. **Uncertainty.** Bootstrap over the auction sample, add traffic forecast quantiles and model uncertainty in CTR for new ads (which is large), and report a P20 to P80 range.

Competitor response is the main structural bias: the replay holds other advertisers' bids fixed. For small campaigns this is fine; for large ones, the new campaign raises clearing prices and others' pacing reacts. Some systems shade estimates for large campaigns using empirical elasticity from past launches.

**Validation.** Log every estimate shown along with the campaign configuration; when campaigns launch unchanged, compare realised first-week delivery to the estimate. Report coverage of the stated range, bias, and error by vertical and campaign size. Watch for selection effects: advertisers who see low estimates raise bids or abandon, so realised outcomes exist only for configurations that were accepted, and the evaluation set is biased toward optimistic estimates. Products also need monotonicity (raising budget or bid never lowers the estimate) and stability (refreshing the page should not move it 30%), which argues for smoothing and a fixed sample per day.

This connects directly to the auction and pacing mechanics of [Computational advertising](./15_computational_advertising.md); the forecast is only as good as the auction simulator's fidelity to production.

</details>

**Follow-ups:**

- The estimate is systematically 25% high for new advertisers. Why? New creatives get CTR priors from average ads, but new advertisers have below-average quality; also learning-phase exploration throttles delivery.
- How do you make it fast enough for an interactive UI? Precompute bid landscapes per segment (win rate and cost as functions of bid), then combine analytically at query time.
- Can the estimate become a self-fulfilling prophecy? Yes, low estimates cause higher bids; document it as an intervention on the market.

**Red flags:**

- A per-campaign ARIMA for a campaign with no history.
- Ignoring the budget constraint.

#### Q34.14 — Newsvendor and overbooking for ad commitments
`Level: Staff` · `Type: Math` · `Time: ~12 min`

**Ask:** We sell a premium homepage placement as guaranteed impressions at a CPM of 20. Unsold impressions go to the auction at an average CPM of 6. If we under-deliver, we refund the shortfall and give a make-good worth an extra 50% of its value. Forecast supply next month is roughly Normal with mean 100M and standard deviation 8M. How many impressions should we sell? Then: 10% of bookings are typically cancelled before the flight; how does that change things?

**Listen for:**

- Correct identification of underage and overage costs from the business terms.
- Critical ratio and the corresponding quantile with numbers.
- Recognition that the decision variable direction matters: here selling too much is the costly error.
- Overbooking with cancellations as a second newsvendor on the cancellation distribution.
- Caveats: forecast calibration, correlation across placements, non-linear goodwill costs.

<details markdown="1">
<summary>Model answer</summary>

Let $q$ be the guaranteed impressions sold and $S$ the realised supply. Measure costs per thousand impressions relative to the guaranteed price.

- If $S > q$ (we sold too little), each unsold-guaranteed impression goes to auction at 6 instead of 20: the cost of selling one fewer unit than we could have is $c_u = 20 - 6 = 14$.
- If $S < q$ (we sold too much), each shortfall impression is refunded (we lose the 20 we would have earned, which we had counted) plus a make-good of 50% of 20, i.e. 10, and those impressions would otherwise have earned nothing extra since supply is exhausted. Relative to not having sold that unit, the marginal oversold unit earns nothing and costs 10: $c_o = 10$. A more careful accounting also gives back the auction revenue the unit displaced; here supply is exhausted, so none.

Here "underage" means selling less than supply. Expected cost is minimised where $P(S \le q) = c_u/(c_u + c_o)$:

$$
P(S \le q^\star) = \frac{14}{14 + 10} \approx 0.583 \quad\Rightarrow\quad q^\star = 100 + 0.21 \times 8 \approx 101.7\text{M} .
$$

So with these terms it is optimal to sell slightly *above* the median supply, because the guaranteed margin over auction is large and the penalty is modest. If the make-good were 200% (goodwill matters), $c_o = 40$, ratio $14/54 \approx 0.26$, $z \approx -0.64$, $q^\star \approx 94.8$M. The answer is dominated by the cost terms, which is why the conversation with sales about what under-delivery really costs (churned advertisers) is more important than another decimal of forecast accuracy.

**Cancellations.** If each booking independently cancels with probability 0.1 before the flight, selling $b$ yields realised commitments $q = 0.9b$ on average with binomial noise, plus correlated cancellation shocks (an economic downturn cancels many at once). The decision variable is now bookings $b$; the uncertain quantity is $S - \text{realised commitments}$. With large books and independent cancellations, a first approximation sells $b \approx q^\star/0.9 \approx 113$M, then re-solves including the variance of cancellations (which widens the distribution and pulls the optimum toward the safe side). Model the cancellation rate by advertiser segment and lead time, because last-minute cancellations are rarer and correlated with macro conditions.

**Caveats.** The Normal assumption understates tail risk around events; use the backtested empirical error distribution at this horizon. Multiple placements share traffic, so their shortfalls are correlated and a portfolio buffer is cheaper than independent buffers. And goodwill cost is non-linear: one badly under-delivered flagship advertiser costs more than many slightly under-delivered ones, which argues for prioritised delivery rather than uniform shortfall.

</details>

**Follow-ups:**

- How would you estimate $c_o$ empirically when it includes churn? Compare renewal rates of advertisers who received make-goods with matched ones who did not.
- What changes if supply forecast error is 15% instead of 8%? The buffer from the median scales with $\sigma$; at a ratio near 0.5 the impact on $q^\star$ is small, but expected cost rises linearly with $\sigma$.
- Should the quantile vary by advertiser? Yes if under-delivery costs differ by advertiser tier; then the allocation problem has per-contract penalties.

**Red flags:**

- Selling the mean or a fixed P10 without deriving it from costs.
- Mixing up which side is underage.

#### Q34.15 — Ten thousand metrics, three thousand pages a day
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Our metric monitoring checks about 10,000 metric-slices every five minutes with a 3-sigma rule against a weekly-seasonal baseline. On-call engineers say almost every page is noise, and last month a 20% drop in checkout conversion on Android went unnoticed for six hours. Redesign it.

**Listen for:**

- The multiple-testing arithmetic, quantified.
- Better baselines and robust scale; seasonality handling; exclusion of past anomalies.
- Detectors for persistent small shifts (CUSUM) versus spikes.
- Hierarchical alerting, FDR control, page budgets, severity by business impact.
- Measuring the alerting system itself: precision of pages, recall on labelled incidents, time to detect.

<details markdown="1">
<summary>Model answer</summary>

**Diagnose with arithmetic.** A two-sided 3-sigma rule has a nominal false-positive rate of 0.27% per check. $10{,}000 \times 288 \times 0.0027 \approx 7{,}800$ false alarms per day under ideal Gaussian residuals; heavier tails and misfit seasonality make it worse. Some dedup and suppression reduce it, which is presumably how the team gets to "only" thousands. With that noise floor, people ignore pages, so the Android drop being missed is a direct consequence, not bad luck.

**Restructure what pages.** Pick 20 to 50 top-level metrics with clear owners and business impact (checkout conversion by platform, revenue per minute, ad serving success rate, latency SLOs). Only these page. The other 10,000 slices remain monitored but feed a drill-down: when a top metric fires, rank slices by their contribution to the deviation (for example, the decomposition of the change into slice-level contributions) to point the on-call at the cause.

**Better baselines.** Per metric, baseline from the median of the same 5-minute slot over the last 4 to 8 weeks (robust to one bad week), or an STL or forecast model with holiday handling. Scale from MAD of residuals at that time of day, since variance differs between 3 a.m. and peak. For ratio metrics such as conversion rate, use binomial variance given the denominator so low-traffic periods do not alarm on noise. Exclude previously confirmed incidents from baseline windows.

**Detectors matched to failure shapes.** A 20% conversion drop on Android might be a 2-sigma deviation per 5-minute window, never crossing 3 sigma, yet sustained. CUSUM on the standardised residual, $S_t = \max(0, S_{t-1} + z_t - k)$ with $k \approx 0.5$ and threshold $h$ set for an average run length to false alarm of weeks, catches a sustained 1-sigma shift within tens of minutes. Keep a fast spike rule for catastrophic drops (for example below 50% of baseline).

**Control the false alarm budget.** Agree a budget, say fewer than three non-actionable pages per on-call week. Tune thresholds on a labelled incident history by replaying detectors over past months and measuring recall on real incidents and false pages per week, choosing the operating point that meets the budget. Group correlated alerts (all metrics in one region) into one incident. Use Benjamini-Hochberg across slices for non-paging "investigate" tickets.

**Measure the monitor.** Track page precision (fraction leading to an action), time-to-detect on incidents found other ways, and recall on post-mortem incidents. Treat a falling precision trend as a defect. Every post-mortem should ask "should monitoring have caught this, and why did it not?" and add a labelled example.

</details>

**Follow-ups:**

- How do you avoid paging during a planned launch that shifts metrics? Ingest the launch calendar; widen bands or mute affected metrics for a window; but never mute the top-level health metrics.
- How do you detect a slow decline over weeks? Compare against year-over-year or longer baselines; it is a planning signal, not a page.
- Would an ML anomaly detector (autoencoder, isolation forest) help? Rarely as the paging layer, because explainability and threshold calibration matter more than detector sophistication; useful for multivariate triage.

**Red flags:**

- "Raise the threshold to 4 sigma" as the whole answer, which also kills recall.
- Not quantifying the false alarm volume.

#### Q34.16 — Reach and frequency planning with sketches
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Brand advertisers want a planner: choose an audience, a flight and a budget, see estimated unique reach and average frequency, with a frequency cap option. Design the data structures and the model. Explain why you cannot just divide impressions by average frequency.

**Listen for:**

- HyperLogLog mechanics, error $\approx 1.04/\sqrt m$, mergeability via register max.
- Weakness on intersections; use of user-level samples or theta sketches for boolean targeting.
- Reach as a concave function of impressions from heterogeneous exposure; negative binomial reach curve or simulation.
- Frequency caps and pacing in the simulation.
- Measurement biases: identifier churn, cross-device duplication, minimum audience thresholds for privacy.

<details markdown="1">
<summary>Model answer</summary>

**Audience size.** Precompute HyperLogLog sketches of active user ids per (day, fine attribute cell). With $m = 2^{14}$ registers per sketch the relative error is under 1%, and the union over days and cells is a register-wise max, so "unique users matching country = DE, device = mobile over the last 28 days" is a fast merge. For boolean expressions with AND and NOT across attributes, HLL inclusion-exclusion is too noisy for small intersections, so I would answer targeting with a user-level sample: a consistent hash-based sample of, say, 1% of users with all their attributes and per-day opportunity counts. Evaluating the expression on the sample gives audience size (scaled by 100) and, crucially, each user's opportunity rate, which drives frequency.

**Why impressions over frequency is circular.** Average frequency is an output, not an input: it depends on how impressions distribute across users with very different activity levels. Heavy users see many ads, light users none, so reach grows sublinearly.

**Model.** Two options:

- *Parametric*: if a user's impressions are Poisson with a Gamma-distributed rate across users (shape $k$), exposures are negative binomial and $\mathrm{Reach}(I) = N(1 - (1 + I/(kN))^{-k})$, with $N$ the audience size and $I$ impressions bought. Fit $k$ per segment from past campaigns. Fast, smooth, and monotone.
- *Simulation*: replay the user sample's forecast opportunity streams for the flight dates, allocate the campaign's impressions with the production pacing rule and the frequency cap, and count users with at least one, two, three impressions. Accurate with caps and pacing, more costly; usually computed on the sample and scaled.

Frequency caps truncate heavy users' exposure; for a fixed budget the impressions go to more users until the reachable audience is exhausted, at which point the campaign cannot spend. The planner should show that ceiling.

**Forecasting the inputs.** Audience size and opportunity rates for a future flight need the traffic forecast (seasonality, growth), applied to the sample by reweighting days.

**Biases and guardrails.** Cookie and device-id churn inflate unique counts over long windows; logged-in identity reduces but does not remove it, and cross-device users are double counted without identity resolution. Calibrate against panel or logged-in measurement. Enforce minimum audience thresholds before showing numbers, both for accuracy and privacy. Validate by comparing planned reach to measured reach on completed campaigns, by segment and flight length.

</details>

**Follow-ups:**

- Two HLL sketches with different $m$: can you merge them? Fold the larger to the smaller precision first; precision is lost.
- What does a smaller $k$ in the reach curve mean? More heterogeneous exposure, slower saturation, lower reach per impression.
- How would you report uncertainty? Bootstrap the user sample and propagate traffic forecast quantiles; show a range.

**Red flags:**

- Summing unique counts across days.
- Using HLL intersections for small segments without noting the error.

#### Q34.17 — Forecasting through your own launches
`Level: Staff` · `Type: Strategy` · `Time: ~15 min`

**Ask:** Each quarter, finance asks us for a revenue forecast. Every quarter our ads ranking team ships two or three launches that each move revenue by 1 to 3%, plus there is a holiday promotion programme. The forecast keeps missing by 4 to 6%. How do you fix the forecasting process?

**Listen for:**

- Distinguishing unconditional, baseline and scenario forecasts.
- Baseline-times-lift decomposition, with lift from experiments, not regression on history.
- Handling past launches in history (they are level shifts embedded in the training data).
- Launch calendar as a shared contract between experimentation and forecasting.
- Adjusting experiment lifts for known biases (novelty, interference, winner's curse).

<details markdown="1">
<summary>Model answer</summary>

The miss is predictable: the model extrapolates a trend that historically included roughly the same launch cadence, but launches vary in timing and size, and promotions are scheduled into high-demand periods, so the historical model confounds them with seasonality.

**Separate the forecast into parts.**

$$
\hat R_t = \hat B_t \times \prod_j (1 + \hat\ell_{j,t}) \times (1 + \hat p_t),
$$

with $\hat B_t$ the baseline revenue without new launches, $\hat\ell_{j,t}$ the ramp-weighted lift of launch $j$ active at $t$, and $\hat p_t$ the promotion effect.

- **Baseline.** Train on history with past launches *removed*: estimate each past launch's effect from its experiment, deflate the subsequent series by it, and forecast the deflated series. Otherwise the trend silently includes an average launch rate.
- **Launch lifts.** Use A/B results, ramp schedules and launch dates from the experimentation platform. Discount for known biases: experiment winners are selected on noisy estimates, so their measured lift overstates the true effect (winner's curse), and novelty effects decay. It is common to find realised lift well below the sum of experiment estimates, sometimes only half; measure your own ratio by holding back a long-term holdout (see [Causal inference beyond A/B tests](./30_causal_inference_beyond_ab_tests.md)).
- **Promotions.** Use geo experiments or past promotions with matched controls to estimate lift, and include the promotion calendar as a known-future input.

**Scenario layer.** Launches not yet certain go into scenarios: base case includes launches past their experiment with positive readouts; upside includes those in experiment; downside assumes slips. Finance gets a P50 with a range and a named list of assumptions.

**Process.** The launch calendar becomes a shared data product: experimentation writes effect estimates, forecasting reads them, finance sees the bridge from last quarter's forecast to actuals decomposed into baseline error, launch delta, and macro. That bridge is what stops the quarterly argument: when the miss is "launch X slipped" rather than "the model was wrong", the forecast is doing its job.

Finally, check the residual miss after the decomposition; if it remains systematically high, examine macro covariates (advertiser budgets follow their own seasonality and economic conditions) that no amount of launch accounting will capture.

</details>

**Follow-ups:**

- Two launches each measured +2% in isolated tests. Do they combine to +4.04%? Not necessarily; they may overlap in mechanism. Use interaction experiments or discount.
- How do you forecast lift for a launch with no experiment yet? Reference class of past similar launches, with a wide interval.
- What if launches cannibalise each other's experiment control groups? Interference; flag and use longer-term holdouts.

**Red flags:**

- Adding a "launch dummy" to ARIMA and calling it done.
- Taking experiment lifts at face value.

### Principal

#### Q34.18 — A forecasting platform, or forty forecasting teams?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Across the company, roughly forty teams build their own forecasts: ads inventory, budget estimates, marketplace demand, capacity, finance, anomaly baselines. Quality varies wildly, two incidents last year came from forecast errors, and leadership asks you whether to build a central forecasting platform. What is your recommendation and the multi-year plan?

**Listen for:**

- Separating what should be shared (data, backtesting, evaluation, serving, uncertainty contracts) from what should stay local (problem framing, decision logic, domain covariates).
- Build versus buy analysis with concrete criteria.
- Adoption strategy: start where pain and leverage are highest; avoid mandates without value.
- Organisational design: platform team size, ownership boundaries, governance of published forecasts.
- Measurable success criteria: forecast value added, decision cost, incident reduction.

<details markdown="1">
<summary>Model answer</summary>

My recommendation is a **thin, opinionated platform for the shared mechanics, not a central forecasting team that owns everyone's forecasts**. The failures I see in such organisations are rarely model choice; they are leakage, missing baselines, uncalibrated intervals and forecasts disconnected from decisions. Those are platform-solvable. Domain framing (what is the decision, which quantile, which covariates) is not.

**What the platform provides.**

1. **Point-in-time data access.** As-of joins over a feature store with latency metadata; snapshots of revised tables. This alone removes the most common source of offline-online gaps.
2. **A standard backtest harness.** Rolling origins, horizon-by-horizon reporting, mandatory seasonal-naive and ETS baselines, MASE, WAPE, bias, pinball loss and coverage, sliced by segment. Every forecast that is published has a backtest report attached.
3. **A model zoo with sensible defaults.** Statistical (ETS, ARIMA, Croston, TSB), a global GBDT template, one deep model (DeepAR or TFT), and a foundation-model zero-shot baseline, all behind one interface. Hierarchical reconciliation as a library.
4. **Serving and versioning.** Scheduled runs, published forecasts as versioned, immutable artefacts with origin dates and quantiles; consumers read through an API that records which version a decision used.
5. **Monitoring.** Live error tracking against the backtest expectation, calibration drift alerts, and a forecast value added dashboard by team.
6. **Shared event and launch calendar.** Holidays, promotions, product launches with measured effects, outages; maintained once.

**Build versus buy.** Open-source libraries cover the model zoo well; managed cloud forecasting services cover small-scale use. What is not buyable is integration with internal data, point-in-time semantics and the launch calendar. So: buy or adopt libraries for models, build the data, harness and governance layers. Revisit for foundation models: hosting one shared pretrained model (fine-tuned on internal series) is a reasonable platform bet once the harness shows it wins on enough teams' backtests.

**Adoption sequence.** Year one: the harness, point-in-time data and baselines, onboarding the three highest-stakes consumers (ads inventory, capacity, finance revenue) with a dedicated embedded engineer each. Deliverable: their forecasts with backtest reports and calibrated intervals; at least one incident class eliminated. Year two: the model zoo and reconciliation, self-service onboarding, monitoring; publish forecast value added league tables (gently). Year three: shared foundation or global models where they win, and decision-integration patterns (newsvendor tooling, scenario management) for planning.

**Organisation.** A platform team of perhaps six to ten engineers and scientists, with domain teams keeping ownership of their forecasts and decisions. A light review process for forecasts that feed external commitments (advertisers, finance guidance): backtest attached, quantile chosen from a documented cost asymmetry, owner named.

**Success metrics.** Not "number of teams onboarded" alone: reduction in decision cost where measurable (make-goods paid, emergency capacity spend, stock-outs), forecast-caused incidents, calibration coverage, and engineer time per new forecast. If after a year the top consumers have not improved on these, the platform has the wrong shape.

**Risks.** A platform that becomes a bottleneck (every model change requires central approval); one that standardises on a model class that suits half the problems; and the political risk of exposing teams whose forecasts underperform naive. Frame the value-added reporting as a tool for teams, shared with them first.

</details>

**Follow-ups:**

- A team insists their deep model is better but will not use the harness. What do you do? Offer to run their model in the harness; make the harness the only path to publishing externally-committed forecasts.
- Finance wants a single company forecast that is consistent with all team forecasts. How? Hierarchical reconciliation across the published forecasts, with explicit ownership of each node.
- How do you fund the platform? Tie year one to the incident and make-good costs it removes; show the bill.

**Red flags:**

- "Centralise all forecasting in one team" without addressing domain knowledge.
- Choosing a model before the evaluation and data layers.

#### Q34.19 — The three-year GPU plan
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** You are asked to produce the three-year accelerator capacity plan for recommendation and ads: training and serving. Hardware lead times are two to three quarters, contracts lock in for years, and the modelling roadmap has big uncertain bets (sequence models, generative retrieval, LLM-based ranking features). How do you build the plan and how do you keep it honest?

**Listen for:**

- Decomposition of demand into traffic, compute per request, efficiency, and roadmap-driven steps; training versus serving.
- Scenarios with explicit assumptions and decision points rather than a single forecast.
- Newsvendor framing with real underage and overage costs; layered supply (owned, reserved, on-demand, preemptible).
- Efficiency as a first-class lever and the honest measurement of utilisation.
- Governance: quarterly re-planning, allocation policy, and accountability for forecast accuracy.

<details markdown="1">
<summary>Model answer</summary>

**Decompose.** Serving demand $=$ peak QPS $\times$ FLOPs per request $\div$ achieved FLOPs per accelerator $\times$ (1 + headroom), per major model family (retrieval, ranking, ads CTR and CVR, LLM features). Traffic is forecastable with intervals from history. FLOPs per request is a roadmap quantity: I would ask each modelling team for planned architectures by half-year with probability of shipping, and price each in FLOPs and memory. Achieved efficiency comes from the inference team's plan (quantisation, batching, kernel work, next hardware generation), discounted by its historical delivery rate, because efficiency roadmaps are chronically optimistic. Training demand: baseline retraining (frequency times cost per run, forecastable), experiments (scales with researcher headcount times compute per researcher, a policy choice), and big bets (discrete, scenario-driven).

**Scenarios, not a point.** Build low, base and high cases from combinations of traffic quantile, roadmap adoption and efficiency delivery. Make the big bets explicit branches: "generative retrieval adopted in serving by year two adds X accelerators". Identify decision points: dates when an experiment readout or a hardware announcement resolves a branch, and tie procurement options to them.

**Decide quantities with costs.** Underage costs: delayed launches (estimate their revenue impact from the experiment-measured lifts and their delay), degraded serving (fallback to smaller models), on-demand cloud premium. Overage costs: depreciation and power of idle hardware, partly recoverable by redirecting to training and research. Typically underage per unit is several times overage for serving, less so for exploratory training. So commit owned or long-term reserved capacity near the P50 to P70 of base-case demand, keep options and on-demand burst agreements for the tail, and maintain a preemptible tier for research that absorbs slack. Diversify across hardware generations and vendors to reduce lead-time and supply risk.

**Keep it honest.**

- Quarterly re-forecast with a bridge: actual versus plan decomposed into traffic, roadmap, efficiency and allocation changes.
- Measure utilisation as achieved FLOPs and memory bandwidth, not allocation. Low utilisation is an efficiency problem before it is a capacity problem.
- Allocation policy: quotas by organisation, with a clear priority order under shortage (serving SLOs, then production retraining, then roadmap experiments, then exploration).
- Hold roadmap owners accountable for their demand requests: if a team asks for 2,000 accelerators for a launch that slips, that is visible.
- Track the calibration of the capacity forecast itself over years; a plan whose actuals keep landing in the top decile of its range is systematically under-forecasting.

**Strategic judgement.** The biggest error in my experience is not the forecast; it is failing to plan for the efficiency side. One year of serious inference optimisation often frees more capacity than a procurement cycle buys, and it is cheaper. A good plan funds that work explicitly and counts its delivery against demand.

</details>

**Follow-ups:**

- A new LLM-based ranking feature could 5x serving compute if it ships. How do you plan for it? Option-style reservation with a decision date; parallel investment in distillation to cap compute per request.
- Finance wants to cut the plan by 20%. What do you trade? Show which launches and research move out under each cut, priced by expected revenue impact.
- How would you forecast peak QPS for a new market launch with no history? Analogous markets scaled by user base, wide interval, fast reallocation from other regions.

**Red flags:**

- Extrapolating historical accelerator usage as a trend.
- No distinction between allocation and utilisation.

#### Q34.20 — Post-mortem: the holiday under-delivery
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Last holiday season, our guaranteed-delivery business under-delivered on 18% of contracts, paying large make-goods; meanwhile auction revenue beat plan. The inventory forecast had been accurate in every backtest. The sales leader says "the forecast was wrong", the forecasting team says "sales oversold". Run the post-mortem: what do you investigate, what do you conclude, and what changes do you make for next year?

**Listen for:**

- Separating forecast error, allocation and serving inconsistency, and booking policy; using versioned forecasts to attribute.
- Recognising that backtest accuracy on average does not cover tail periods or the segments sold.
- Interaction between guaranteed and auction demand (auction pressure at peak, priority rules).
- Organisational fixes: the forecast contract, explicit quantile policy, shared ownership of the trade-off.
- Communicating uncertainty and accountability without blame.

<details markdown="1">
<summary>Model answer</summary>

**Establish facts with the versioned record.** For every under-delivered contract, retrieve the forecast version and the availability answer at booking time, the realised supply in the contract's segment, the allocation the server actually executed, and the delivery curve. Decompose each contract's shortfall into: (a) supply forecast error for its segment (forecast available versus realised eligible supply), (b) contention (supply existed but went to other contracts), (c) serving inconsistency (supply existed and was allocated in the plan but the server delivered it to auctions or failed to pace), and (d) booking policy (booked above the availability answer, via overrides).

**Likely findings, from experience of this pattern.**

- *Average-accurate, tail-wrong forecast.* The backtest reported WAPE over all origins and segments; the holiday weeks were a handful of origins and the sold segments were disproportionately small, high-demand ones (premium placements, retail-intent audiences). Segment-level error at peak was far larger than the headline.
- *Interference from the auction.* Auction revenue beating plan is a clue: at peak, auction bid density surged, and if the serving system lets high-priced auction demand pre-empt guaranteed impressions when pacing is behind, or if the allocation plan assumed off-peak competition, guaranteed delivery suffers precisely when auction is strong. That is not a forecast error; it is a priority rule.
- *Overrides.* Sales booking over availability with approval, concentrated in peak weeks because demand from advertisers peaked too.
- *Quantile policy.* Bookings against the P50 of supply for the season, set years ago when make-goods were cheap, never revisited as penalties grew.

**Conclusions** should be stated as a decomposition with numbers, for example "40% of shortfall from segment forecast error at peak, 35% from auction pre-emption, 25% from overrides", rather than a verdict on which team was wrong. Both statements in the prompt are partly true, and the systemic cause is that no one owned the trade-off between guaranteed risk and auction revenue.

**Changes.**

1. **Evaluate what you sell.** Backtests weighted by booked volume and sliced by peak periods and segment size; acceptance criteria for peak-period calibration.
2. **Explicit quantile policy** from current costs: compute the critical ratio with real make-good and churn costs, apply larger buffers for small segments and peak weeks, and review it annually with sales and finance.
3. **Consistency between booking and serving.** The server's allocation must honour the plan used for booking; define guaranteed priority rules at peak and monitor delivery pace hourly with automatic boosts.
4. **Override governance.** Overrides allowed, but priced: they draw on a risk budget owned by the sales leader, and their outcomes are reported.
5. **Communicate uncertainty in the sales tool.** Show availability as "safe", "at risk" and "likely unavailable" bands, not one number, so sales see the risk they are taking.
6. **A forecast contract.** A written agreement between forecasting, ad serving and sales: what the forecast promises (quantile, segments, horizon), its tracked calibration, and who decides on booking policy.

**Leadership note.** Run the post-mortem blamelessly and with the decomposition shared before the meeting. The goal is a system where the next shortfall is a conscious, priced risk rather than a surprise.

</details>

**Follow-ups:**

- How would you price auction pre-emption? Compare the auction revenue gained on pre-empted impressions with the make-good cost incurred; set the priority rule by which is larger at the margin.
- The sales leader wants the buffer removed for their largest advertiser. Respond. Offer a priced exception from the risk budget with explicit expected make-good cost.
- How would you detect a repeat in-flight next year? Pacing forecasts per contract by day, alerting when projected delivery falls below 100% with high probability.

**Red flags:**

- Assigning blame to one team without decomposition.
- Proposing a better model as the only fix.

## Case study / design exercise

**Prompt (read aloud).** You lead forecasting for a video platform's ads business. The company is launching a guaranteed "brand takeover" product: advertisers book impressions in targeting segments for flights of one to four weeks, up to six months ahead. The same inventory is sold through the auction. Design the end-to-end system: supply forecasting, availability and booking, delivery, and the feedback loop. You have 40 minutes.

**Constraints and numbers.**

- About 8 billion ad opportunities per day globally, strong weekly and yearly seasonality, a 2x peak in the November-December period, and step changes when new surfaces launch.
- Targeting: country, age band, gender, device, interest categories (about 300), content category; any boolean combination.
- Booking tool must answer in under 2 seconds. Up to 2,000 concurrent guaranteed contracts.
- Guaranteed price is about 4x the average auction CPM; under-delivery requires make-goods; the business wants at least 97% of contracts fully delivered.
- Data latency: impression logs complete within 6 hours; revenue and fraud adjustments within 7 days.

**Expected phases.**

1. *Clarify the decision and costs* (5 min): what is sold, penalty structure, target delivery rate, what the auction loses.
2. *Supply forecast* (10 min): coarse-cell traffic forecast with quantiles for up to six months, event handling, reconciliation, attribute sampling for segment shares.
3. *Availability and allocation* (10 min): contention, the bipartite graph, approximation for interactive queries, consistency with serving.
4. *Booking policy and uncertainty* (5 min): quantile from costs, segment-size buffers, communicating availability.
5. *Delivery and feedback* (5 min): pacing, priority versus auction, monitoring, recalibration.
6. *Evaluation and rollout* (5 min): backtesting the whole booking-delivery loop, launching with conservative buffers.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Problem framing | Identifies cost asymmetry and target delivery rate | Prices auction displacement and long-term advertiser churn; sets the quantile policy with sales and finance |
| Forecasting | Hierarchical traffic forecast with quantiles; sampling for segment shares | Long-horizon uncertainty growth, surface launches via launch calendar, sample-path simulation for flight totals |
| Allocation | Recognises overlap; uses an allocation plan | Booking and serving share one allocation model; analyses failure modes at peak; fast approximation with batch verification |
| Evaluation | Rolling-origin backtest of supply by segment | Simulates the full booking-delivery loop on history, including overrides and auction pressure |
| Organisation | Names owners for forecast and delivery | Defines the forecast contract, override risk budget and review cadence |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Costs.** At 4x auction CPM, a guaranteed impression earns 3 auction-CPM units of margin over auction; a shortfall impression costs its price back plus a make-good and goodwill. The 97% full-delivery target is a constraint layered on top: it implies a per-contract probability of shortfall of at most 3%, which for an average contract is a much more conservative quantile than the pure newsvendor ratio would suggest. State this tension and propose to meet the target with buffers plus in-flight pacing rather than with buffers alone.

**Supply forecast.** Forecast daily opportunities by country by device by surface (a few thousand cells), with a global GBDT using calendar, holiday, launch-calendar covariates and per-cell scaling, plus a statistical baseline (damped ETS on log traffic) for robustness; reconcile with MinT-shrink to the global total. Produce sample paths (via a residual bootstrap across days with block structure) so flight totals have proper quantiles. Six-month horizons: widen intervals using backtested error growth by horizon, and treat surface launches as scenarios until they ship.

**Segment shares.** Keep a user-and-opportunity sample from the last several weeks with all attributes, refreshed daily. For a targeting expression, compute the matching share per coarse cell and multiply by the cell's forecast paths. Add sampling variance. For flights months ahead, adjust shares for drifts in attribute mix (trend in device mix, interest taxonomy changes).

**Availability.** Represent sample opportunities and contracts as a bipartite graph. Maintain a precomputed allocation plan for booked contracts (solved in batch every few hours with a convex objective that spreads contracts across eligible supply to keep it representative and leaves maximal room). For a new request, compute remaining supply on its eligible sample rows given the plan, with a fast greedy re-allocation to free contended supply; accept bookings provisionally and confirm via the batch solver. The ad server delivers using per-contract serving rates derived from the same plan.

**Booking policy.** Availability shown is the quantile from the cost and target analysis, with buffers larger for small segments, long horizons and peak periods. The tool displays bands (safe, at risk, unavailable). Overrides require approval and draw on a risk budget.

**Delivery.** Guaranteed contracts get priority over auction up to their paced rate; when behind pace, boost the rate; near the end of the flight, allow pre-emption of high-bid auction impressions if the expected make-good exceeds the auction revenue forgone. Monitor projected delivery per contract daily with a forecast of remaining eligible supply; alert sales when a contract's probability of full delivery falls below threshold.

**Feedback and evaluation.** Store every booking's forecast version. Monthly, compare booked-time availability with realised eligible supply by segment size and horizon; recalibrate buffers. Before launch, replay the last year: simulate bookings from historical demand for similar products, run the allocation and delivery on actual logs, and measure delivery rate and auction displacement under candidate buffer policies. Launch with conservative buffers and relax as calibration evidence accumulates.

</details>

## Rapid-fire round

1. What ARIMA model is simple exponential smoothing equivalent to?
2. Why prefer a damped trend for long horizons?
3. What does pinball loss at $\tau = 0.9$ penalise more heavily, under- or over-prediction?
4. Name one reason MAPE favours low forecasts.
5. What does a MASE of 1.2 mean?
6. Why is Croston's method biased, and what is the standard correction?
7. In MinT, what does the matrix $\mathbf W$ represent?
8. Why can't you sum daily P90 forecasts to get the P90 of a monthly total?
9. What is the newsvendor critical ratio?
10. What is HyperLogLog's approximate relative standard error with $m$ registers?
11. How do you merge two HyperLogLog sketches?
12. Why does a 3-sigma rule produce thousands of false alerts at scale?
13. Which detector catches a small persistent level shift faster than a threshold rule?
14. Name two common sources of leakage in forecasting backtests.
15. What is forecast value added?

<details markdown="1">
<summary>Answers</summary>

1. ARIMA(0,1,1).
2. Undamped trends extrapolate linearly forever; damping flattens the trend, which matches how growth usually behaves and wins in competitions.
3. Under-prediction: it costs 0.9 per unit versus 0.1 for over-prediction.
4. Under-forecasts are bounded at 100% error while over-forecasts are unbounded; its minimiser is a $1/y$-weighted median, below the median.
5. The forecast's MAE is 20% worse than the in-sample seasonal naive MAE.
6. $\mathbb E[1/\hat p] > 1/\mathbb E[\hat p]$ by Jensen's inequality; multiply by $1 - \alpha/2$ (Syntetos-Boylan approximation).
7. The covariance matrix of base forecast errors across all nodes of the hierarchy.
8. Quantiles are not additive; the result is only correct under perfect correlation across days. Use sample paths or the joint distribution.
9. $c_u / (c_u + c_o)$: the optimal commitment is that quantile of demand.
10. About $1.04/\sqrt m$.
11. Take the register-wise maximum.
12. Per-check false-positive rate of about 0.27% times tens of thousands of slices times hundreds of checks per day, plus heavy tails.
13. CUSUM (or EWMA control charts).
14. Any two of: features using data after the origin (centred windows, full-sample scaling), ignoring data latency, ex post covariates such as realised promotions, revised data used as if available at the time, tuning on the test window.
15. The improvement in error contributed by each stage of the forecasting process (model, overrides) relative to the previous stage or a naive baseline.

</details>

## Preparation notes for candidates

- **Derive three things cold:** pinball loss recovers the quantile, the newsvendor critical ratio, and MinT as a GLS projection. These carry most of the mathematical weight in loops for ads and marketplace roles.
- **Practise with real data.** Take a public multi-series dataset (M5 is ideal), build seasonal naive, ETS, a global LightGBM with Tweedie loss, and a quantile version; run a rolling-origin backtest with MASE, WAPE, bias and coverage. Then deliberately introduce a leak and see how much it flatters the result.
- **Connect every forecast to a decision.** When asked any forecasting question, state the consumer, their cost asymmetry, the horizon and the quantile before choosing a model. Interviewers are listening for this more than for model names.
- **Know the ads-specific systems:** inventory sampling for guaranteed delivery, allocation and contention, auction replay for budget estimates, reach curves and sketches. These are rarely in textbooks and are where Staff candidates differentiate. Revisit pacing and auctions in [Computational advertising](./15_computational_advertising.md).
- **Common traps:** MAPE on intermittent data, random splits, point forecasts for asymmetric decisions, treating your own launches as noise, 3-sigma alerting at scale, and confident claims that deep or foundation models always win.
- **For Principal loops,** prepare a story about a forecast that drove a costly decision, what went wrong or right, and how you changed the process (contracts, quantile policy, platform), with numbers.

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice* (3rd ed., 2021) — the standard practical text on ETS, ARIMA, hierarchical forecasting and evaluation; freely available online.
- Hyndman, Koehler, Ord and Snyder, 2008, *Forecasting with Exponential Smoothing: The State Space Approach* — the ETS framework and its likelihood.
- Cleveland, Cleveland, McRae and Terpenning, 1990, *STL: A Seasonal-Trend Decomposition Procedure Based on Loess* — the decomposition behind most anomaly baselines.
- Taylor and Letham, 2018, *Forecasting at Scale* — Prophet's design and its analyst-in-the-loop philosophy.
- Wickramasuriya, Athanasopoulos and Hyndman, 2019, *Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization* — MinT.
- Croston, 1972, *Forecasting and Stock Control for Intermittent Demands*; Syntetos and Boylan, 2005, *The accuracy of intermittent demand estimates* — intermittent demand and its bias correction.
- Hyndman and Koehler, 2006, *Another look at measures of forecast accuracy* — the case against MAPE and for MASE.
- Gneiting and Raftery, 2007, *Strictly Proper Scoring Rules, Prediction, and Estimation* — CRPS and the calibration-sharpness principle.
- Salinas, Flunkert, Gasthaus and Januschowski, 2020, *DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks* — the global probabilistic deep model.
- Oreshkin, Carpov, Chapados and Bengio, 2020, *N-BEATS: Neural basis expansion analysis for interpretable time series forecasting* — strong pure deep univariate forecasting.
- Lim, Arik, Loeff and Pfister, 2021, *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting* — mixed covariates and multi-quantile outputs.
- Das, Kong, Sen and Zhou, 2024, *A decoder-only foundation model for time-series forecasting*; Ansari et al., 2024, *Chronos: Learning the Language of Time Series* — the two clearest designs for time-series foundation models.
- Makridakis, Spiliotis and Assimakopoulos, 2022, *M5 accuracy competition: Results, findings, and conclusions* — evidence on global GBDT models for retail demand.
- Flajolet, Fusy, Gandouet and Meunier, 2007, *HyperLogLog: the analysis of a near-optimal cardinality estimation algorithm*; Heule, Nunkesser and Hall, 2013, *HyperLogLog in Practice* — distinct counting for reach.
- Vee, Vassilvitskii and Shanmugasundaram, 2010, *Optimal Online Assignment with Forecasts* — the allocation theory behind guaranteed delivery.
- Brodersen et al., 2015, *Inferring causal impact using Bayesian structural time-series models* — counterfactual forecasting for measuring interventions.
- Page, 1954, *Continuous Inspection Schemes* — the original CUSUM; still the right tool for persistent shifts.
