---
title: "31 - Uncertainty, Robustness and Continual Learning"
tags: [interviews, uncertainty, calibration, conformal-prediction, distribution-shift, ood-detection, continual-learning, robustness, llm]
---

# 31. Uncertainty, robustness and continual learning

[Contents](../README.md) | [Previous: Causal inference beyond A/B tests](./30_causal_inference_beyond_ab_tests.md) | [Next: Data-centric ML and labelling](./32_data_centric_ml_and_labelling.md)

> *A model that cannot say "I don't know" will eventually say something expensive with great confidence.*

## Why this matters at Staff and Principal level

Every production model is trained on yesterday and served on tomorrow. Search, recommendation and ads are among the least stationary environments in machine learning: the catalogue turns over daily, users change behaviour around holidays, advertisers change bids and creatives hourly, spammers probe the ranker continuously, and the model itself changes the data it will next be trained on. Uncertainty, calibration, shift detection and continual learning are not academic side topics here. They decide whether an auction charges the right price, whether a cold-start item ever gets a chance, whether a retrained ranker quietly forgets the long tail, and whether an LLM answer box says something wrong to a hundred million users.

At Staff level the bar is mechanism plus quantification. A strong candidate can decompose predictive uncertainty into its aleatoric and epistemic parts, explain why a log-loss-trained CTR model is calibrated in-distribution and why it stops being calibrated after a sampling change, derive the split conformal coverage guarantee in five lines, compute an effective sample size for importance weights, and reason about forgetting in a continuously trained ranker with concrete learning-rate and replay choices. At Principal level the questions become organisational and economic: what retraining cadence is worth its compute, how to build a shift-monitoring programme that pages the right person and not everyone, where abstention belongs in an LLM product, and how to make a decade-old continuous training pipeline robust to the next holiday season.

Where senior candidates plateau: they know the words (MC dropout, ECE, conformal, EWC) but cannot say what each guarantees and what it does not. They report ECE without knowing that it depends on binning, treat softmax probabilities as epistemic uncertainty, assume conformal coverage is conditional on the input, and propose "retrain more often" without a cost model. The thing nobody tells you is that most production uncertainty failures are not exotic Bayesian problems; they are calibration breaks from a pipeline change, a shift nobody monitored, or a model that was warm-started for two years and has silently lost the ability to learn anything new.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Uncertainty mechanics | Knows ensembles and MC dropout exist; reads softmax as confidence | Decomposes total, aleatoric and epistemic uncertainty; knows what each approximation captures and costs | Chooses where uncertainty is worth computing given latency, and ties it to decisions such as exploration, bidding and abstention |
| Calibration | Applies Platt or isotonic scaling | Proper scoring rules, ECE pitfalls, calibration under sampling and label shift, per-slice calibration | Calibration as a contract between models in an auction or cascade; owns monitoring and remediation programmes |
| Shift and robustness | Notices metric drops | Taxonomy, detectors with known power, importance weighting with ESS, OOD scores, group DRO | Org-wide shift monitoring with alerting economics; adversarial threat models for search and ads |
| Continual learning | Retrains daily from scratch | Warm-start versus scratch, replay, EWC intuition, LR schedules, freshness versus staleness curves | Retraining cadence and architecture decisions over years; post-mortems of silent decay |
| LLM uncertainty | Uses log-probabilities | Semantic entropy, verbalised confidence, selective prediction with risk-coverage curves | Abstention and fallback policy across a product with legal and trust constraints |

## Primer: what you must own

This primer covers how a production model knows what it does not know, and what to do about it. It starts with the two kinds of uncertainty and the practical ways to estimate them, moves to calibration and conformal prediction (turning scores into trustworthy probabilities and sets), then to distribution shift (how to name it, detect it and correct for it), and ends with continual learning, robust training, adversarial pressure and uncertainty in LLMs. Each section opens with the idea in one sentence, builds intuition with a small worked example, and only then gives the formulas, with every symbol defined.

### 1. Two kinds of uncertainty

**The idea in one sentence.** Some uncertainty is randomness in the world that no model can remove (aleatoric), and some is ignorance in the model that more data would remove (epistemic), and the two call for different actions.

**Building intuition.** **Aleatoric** uncertainty is noise in the data-generating process: given a perfectly known model, the outcome is still random. Whether a user clicks an ad is aleatoric to a large extent; a CTR of 2% means 98% of identical impressions do not click, and no amount of data removes that.

**Epistemic** uncertainty is uncertainty about the model itself, from limited data; it shrinks as data grows. A new advertiser with 300 impressions has large epistemic uncertainty about its CTR; a head advertiser with 300 million has almost none, even though both have the same aleatoric noise.

Put numbers on it. Suppose both advertisers truly have a 2% CTR. The standard error of an observed click rate is $\sqrt{p(1-p)/n}$:

- New advertiser, $n = 300$: $\sqrt{0.02 \times 0.98 / 300} \approx 0.0081$. The estimate is "2% plus or minus 0.8 points", about 40% relative error. That is epistemic.
- Head advertiser, $n = 300{,}000{,}000$: $\sqrt{0.0196 / 3 \times 10^{8}} \approx 0.000008$. The estimate is essentially exact.

Yet for both, any single impression is a coin flip that lands "click" 2% of the time. That part is aleatoric and identical.

**The decision consequences differ.** Aleatoric uncertainty should be predicted (the probability itself is the answer) and priced in. Epistemic uncertainty should be reduced: explore, collect labels, abstain, or fall back to a prior.

The diagram below shows the two branches.

```mermaid
flowchart LR
    A[Uncertain prediction] --> B[Which kind]
    B -->|aleatoric: noise in outcome| C[Predict the probability and price it in]
    B -->|epistemic: too little data| D[Reduce it]
    D --> E[Explore or collect labels]
    D --> F[Abstain or fall back to a prior]
```

**The formula: splitting total uncertainty.** Suppose we have a posterior, or any distribution, over parameters $p(\theta \mid \mathcal{D})$. Here $\theta$ are the model parameters and $\mathcal{D}$ is the training data. In practice "a distribution over parameters" can simply mean "the members of an ensemble". The predictive distribution averages the predictions of every plausible model:

$$
p(y \mid x) = \mathbb{E}_{\theta}[p(y \mid x, \theta)]
$$

Here $x$ is the input, $y$ the label, and $\mathbb{E}_\theta$ an average over parameter draws. Its entropy (a measure of spread, written $\mathcal{H}$) decomposes exactly:

$$
\underbrace{\mathcal{H}\big[\mathbb{E}_{\theta} p(y \mid x,\theta)\big]}_{\text{total}} = \underbrace{\mathbb{E}_{\theta}\, \mathcal{H}\big[p(y \mid x,\theta)\big]}_{\text{aleatoric}} + \underbrace{\mathcal{I}(y; \theta \mid x, \mathcal{D})}_{\text{epistemic}}.
$$

The left side is the entropy of the averaged prediction. The first term on the right is the average entropy of each individual model, which is the noise every model agrees on. The second term, $\mathcal{I}$, is the mutual information between the label and the parameters: how much learning the true $\theta$ would tell you about $y$.

**Worked example.** Take a click model and a two-member ensemble. Entropies are in nats (natural log); a fair coin has entropy $\ln 2 \approx 0.693$.

| Case | Member predictions | Averaged prediction | Total | Aleatoric | Epistemic |
|---|---|---|---|---|---|
| Agree, both unsure | 0.5, 0.5 | 0.5 | 0.693 | 0.693 | 0 |
| Disagree, both confident | 0.95, 0.05 | 0.5 | 0.693 | 0.199 | 0.494 |

Both cases output the same averaged probability, 0.5, and the same total entropy. But in the second case each member is confident: $\mathcal{H}(0.95) = -0.95\ln 0.95 - 0.05 \ln 0.05 \approx 0.049 + 0.150 = 0.199$. The rest of the total, $0.693 - 0.199 = 0.494$, is disagreement, which is epistemic. This is exactly what the mutual information term detects. It is known as the **"BALD" score** of Houlsby et al., 2011, and it is large when ensemble members or posterior samples are individually confident but disagree.

**The regression analogue.** For regression with Gaussian heads, where each model $\theta$ predicts a mean $\mu_\theta(x)$ and a variance $\sigma^2_\theta(x)$, the law of total variance gives the analogue:

$$
\operatorname{Var}[y] = \mathbb{E}_\theta[\sigma^2_\theta(x)] + \operatorname{Var}_\theta[\mu_\theta(x)]
$$

The first term is the average predicted noise (aleatoric); the second is how much the members' means disagree (epistemic). For example, three members predicting means 1, 2 and 3, each with noise variance 0.5, give aleatoric $0.5$, epistemic $\tfrac{1}{3}(1 + 0 + 1) \approx 0.667$, and total $\approx 1.167$.

**A common confusion.** A single softmax output is total uncertainty under one point estimate; it contains no epistemic term. There is only one model, so there is nothing to disagree. Worse, a ReLU network can be arbitrarily confident far from the training data, because its logits grow linearly along rays away from the data (Hein et al., 2019). Walk far enough in any direction and one logit dominates, so softmax approaches 1. This is why "max softmax probability" is a weak out-of-distribution (OOD) signal on its own.

### 2. Approximate Bayesian deep learning

**The idea in one sentence.** Since we cannot compute an exact posterior over millions of weights, we use cheap stand-ins (dropout sampling, ensembles, a Gaussian around the trained weights, or an exact Bayesian model on the last layer) to get a usable epistemic signal.

**Building intuition.** Section 1 needed "a distribution over parameters". Exact posteriors over millions of weights are intractable. Each practical method below answers the question "what are some other plausible models?" in a different way: randomly switch off neurons, train several networks, bend a Gaussian around the one we have, or stay exact but only on the last layer.

**MC dropout** (Gal and Ghahramani, 2016). Keep dropout on at inference and average $T$ stochastic passes. Each pass drops a different random set of neurons, so each pass is a slightly different model. It is interpretable as variational inference with a particular Bernoulli family. It is cheap to add, but the posterior is crude: the uncertainty scale is tied to the dropout rate chosen for regularisation, and it often underestimates epistemic uncertainty off-distribution. It costs $T$ forward passes.

**Deep ensembles** (Lakshminarayanan et al., 2017). Train $M$ (typically 3 to 10) networks from different random initialisations and data orders; average predictions. They are not formally Bayesian, but empirically they are the strongest baseline for both calibration and shift robustness (Ovadia et al., 2019). The reason: different initialisations land in different modes of the loss landscape (different valleys that fit the data equally well), which local approximations cannot capture. They cost $M\times$ training and serving. Cheaper variants are BatchEnsemble (rank-one perturbations of shared weights), multi-head ensembles sharing a trunk, and snapshot ensembles from a cyclic learning rate (save a checkpoint at each low point of the cycle).

**Laplace approximation** (MacKay, 1992; Daxberger et al., 2021). Fit a Gaussian at the MAP estimate (the trained weights $\theta^*$) with precision (inverse covariance) equal to the Hessian of the negative log posterior:

$$
p(\theta \mid \mathcal{D}) \approx \mathcal{N}(\theta^*, H^{-1}), \qquad H = \nabla^2_\theta\big[-\log p(\mathcal{D} \mid \theta) - \log p(\theta)\big]_{\theta^*}
$$

Here $H$ measures the curvature of the loss at $\theta^*$. A sharply curved direction means the data pins that weight down tightly, so the Gaussian is narrow there; a flat direction means the weight could move freely, so the Gaussian is wide. The method is post hoc: no retraining. In practice use the generalised Gauss-Newton or Fisher matrix in place of the Hessian, in a Kronecker-factored or diagonal form, and often only on the last layer.

**Last-layer Bayesian, or "neural linear"** (Riquelme et al., 2018; Snoek et al., 2015). Freeze the network as a feature extractor $\phi(x)$ and put an exact Bayesian linear (or GLM with Laplace) model on top. For Bayesian linear regression with prior $\mathcal{N}(0, \lambda^{-1} I)$ and noise $\sigma^2$:

$$
A = \lambda I + \sigma^{-2}\sum_i \phi_i \phi_i^\top, \qquad \mu_w = \sigma^{-2} A^{-1}\sum_i \phi_i y_i, \qquad \operatorname{Var}[f(x)] = \phi(x)^\top A^{-1} \phi(x).
$$

Here $\phi_i = \phi(x_i)$ is the feature vector of training example $i$, $y_i$ its label, $\lambda$ the prior precision (how strongly weights are pulled to zero), $A$ the posterior precision matrix, $\mu_w$ the posterior mean of the last-layer weights, and $\operatorname{Var}[f(x)]$ the epistemic variance of the prediction at a new input.

*Worked example.* Take 2-dimensional features, $\lambda = 1$, $\sigma^2 = 1$, and 100 training points, all with $\phi = (1, 0)$. Then $A = \operatorname{diag}(1 + 100, 1) = \operatorname{diag}(101, 1)$. For a new input with $\phi = (1, 0)$, the variance is $1/101 \approx 0.01$: well covered, confident. For a new input with $\phi = (0, 1)$, the variance is $1/1 = 1$: a direction the data never explored, so the model is as uncertain as its prior. This is the sense in which neural linear captures epistemic uncertainty in the directions of feature space the data has not covered.

This is the same quantity LinUCB uses as its exploration bonus. It is cheap ($d \times d$ with $d$ of a few hundred), updatable online with rank-one updates (each new example adds $\phi\phi^\top$ to $A$), and captures uncovered directions well. Its limitation is that it misses uncertainty in the representation itself: if $\phi$ maps a novel input onto familiar features, the last layer cannot tell.

**Epistemic neural networks** (Osband et al., 2023) generalise the idea. A network $f_\theta(x, z)$ takes an epistemic index $z$ sampled from a reference distribution, and the joint predictions across inputs for a fixed $z$ express epistemic uncertainty. Ensembles are the case where $z$ selects a member. The **epinet** is a small additive network on top of a frozen base that takes $z$ and the base features, giving ensemble-quality joint predictions at a fraction of the cost.

The key insight is that marginal calibration is not enough for decision-making. What matters for exploration is the quality of **joint** predictions: how beliefs about one item change after observing another. For example, if two ads share a creative style, a click on one should raise beliefs about the other; a model with good per-item probabilities but no joint structure cannot express that. They evaluate this with joint log-loss.

**Comparing the methods.**

| Method | Training cost | Serving cost | Captures multimodality | Typical use |
|---|---|---|---|---|
| MC dropout | 1x | T passes | No | Quick prototype |
| Deep ensemble | Mx | M passes | Yes | Gold standard offline, shift robustness |
| Laplace, last-layer | ~1x plus Hessian | ~1x | No | Post hoc on an existing model |
| Neural linear | ~1x | ~1x plus a d-by-d product | No | Contextual bandits, exploration |
| Epinet | ~1x plus small head | ~1x plus small head | Partially | Exploration at scale |

The decision flow below is a reasonable default for picking one.

```mermaid
flowchart TD
    A[Need epistemic uncertainty] --> B[Can you afford M times training and serving]
    B -->|yes| C[Deep ensemble]
    B -->|no| D[Is the model already trained and frozen]
    D -->|yes| E[Last-layer Laplace]
    D -->|no| F[Is the use exploration or bandits]
    F -->|yes, small budget| G[Neural linear]
    F -->|yes, at scale| H[Epinet]
    F -->|no, quick test| I[MC dropout]
```

### 3. Calibration and proper scoring rules

**The idea in one sentence.** A calibrated model's "30%" really happens 30% of the time, and proper scoring rules are the losses that reward a model for reporting its true belief.

**Building intuition.** A probabilistic classifier is **calibrated** if

$$
P(y = 1 \mid \hat p(x) = p) = p \quad \text{for all } p
$$

Here $\hat p(x)$ is the model's predicted probability. In words: among all impressions where the model said 0.3, 30% should click. Calibration is not accuracy: a model that always predicts the base rate is perfectly calibrated and useless. What we want is calibration plus **sharpness** (resolution): predictions that are both honest and spread out, separating likely clickers from unlikely ones.

**Proper scoring rules.** A scoring rule $S(\hat p, y)$ is **proper** if the expected score under the true distribution $q$ is optimised by reporting $\hat p = q$, and strictly proper if uniquely so. Log loss $-y\log\hat p - (1-y)\log(1-\hat p)$ and the Brier score $(\hat p - y)^2$ are strictly proper. For Brier:

$$
\mathbb{E}_{y\sim q}[(\hat p - y)^2] = (\hat p - q)^2 + q(1-q)
$$

which is minimised at $\hat p = q$. For example, if the true rate is $q = 0.3$, reporting 0.3 scores $0 + 0.21 = 0.21$, while reporting 0.5 scores $0.04 + 0.21 = 0.25$. Lying costs you. Accuracy and AUC are not proper: AUC is invariant to any monotone transform, so it is blind to calibration. Squaring every prediction leaves AUC unchanged and wrecks calibration.

**The Murphy decomposition.** Binning the Brier score by predicted value makes the trade-off explicit:

$$
\text{Brier} = \underbrace{\sum_b \tfrac{n_b}{N}(\bar p_b - \bar y_b)^2}_{\text{reliability (lower better)}} - \underbrace{\sum_b \tfrac{n_b}{N}(\bar y_b - \bar y)^2}_{\text{resolution (higher better)}} + \underbrace{\bar y(1-\bar y)}_{\text{uncertainty}}.
$$

Here $b$ indexes bins, $n_b$ is the count in bin $b$, $N$ the total, $\bar p_b$ the mean prediction in the bin, $\bar y_b$ the observed rate in the bin and $\bar y$ the overall rate. Reliability is miscalibration; resolution is how far the bins' outcomes spread from the base rate; uncertainty is fixed by the data.

*Worked example.* 100 impressions. Bin 1: 80 predicted at 0.1, 4 clicks ($\bar y_1 = 0.05$). Bin 2: 20 predicted at 0.6, 14 clicks ($\bar y_2 = 0.7$). Overall $\bar y = 0.18$.

- Reliability: $0.8 \times 0.05^2 + 0.2 \times 0.1^2 = 0.002 + 0.002 = 0.004$.
- Resolution: $0.8 \times 0.13^2 + 0.2 \times 0.52^2 = 0.0135 + 0.0541 = 0.0676$.
- Uncertainty: $0.18 \times 0.82 = 0.1476$.
- Brier: $0.004 - 0.0676 + 0.1476 = 0.084$, matching the direct computation $(4 \times 0.81 + 76 \times 0.01 + 14 \times 0.16 + 6 \times 0.36)/100 = 0.084$.

Log loss admits the analogous decomposition into a calibration term and a refinement term. This is why minimising log loss on held-out data gives calibration "for free" in distribution, and why CTR models trained with log loss on unbiased samples are usually well calibrated in aggregate.

**Expected calibration error.** ECE bins predictions into $B$ bins and computes

$$
\text{ECE} = \sum_b \frac{n_b}{N}\lvert \bar y_b - \bar p_b \rvert
$$

In the example above, $\text{ECE} = 0.8 \times 0.05 + 0.2 \times 0.1 = 0.06$. Pitfalls that a Staff candidate should list unprompted:

- It is binning-dependent; equal-width bins on a CTR model put 99% of the mass in the first bin. Use equal-mass (adaptive) bins.
- It is biased upward for small bins (estimation noise looks like miscalibration) and can be gamed: predicting the base rate gives ECE near zero.
- It is not a proper score, so do not select models by ECE alone. Pair it with log loss or Brier.
- Top-label ECE for multiclass hides miscalibration in non-argmax classes; classwise ECE is stricter.
- Aggregate calibration hides slice miscalibration. In ads, the auction cares about calibration per advertiser, per placement and per bid range, and errors cancel in aggregate.

**The ads metric.** For ads the standard metric is the **calibration ratio** $\sum_i \hat p_i / \sum_i y_i$ (predicted over observed clicks), reported per slice, with a target band such as 0.95 to 1.05. In the example, predicted clicks are $80 \times 0.1 + 20 \times 0.6 = 20$ against 18 observed, a ratio of 1.11: over-predicting, outside the band. Because the auction charges on predicted CTR, an 11% over-prediction means systematically overbidding for these impressions.

### 4. Recalibration, and calibration under shift

**The idea in one sentence.** A small monotone map fitted after training can fix a model's confidence without touching its ranking, but that fix only holds on the distribution it was fitted on, except for a few shifts with exact closed-form corrections.

**Post hoc recalibration methods.**

- **Platt scaling** fits $\sigma(a z + b)$ on logits $z$ over a held-out set, where $\sigma$ is the sigmoid and $a, b$ are two learned scalars.
- **Temperature scaling** (Guo et al., 2017) is the one-parameter multiclass version, $\operatorname{softmax}(z/T)$, fitted by minimising NLL on a validation set. It does not change the argmax or any ranking, only confidence. Modern deep nets trained to near-zero training loss are typically overconfident, so $T > 1$. Example: logits $(3, 1, 0)$ give top probability $0.84$ at $T = 1$ and $0.63$ at $T = 2$; the top class is unchanged.
- **Isotonic regression** is non-parametric and monotone; flexible but overfits with little data and creates flat steps (ties) that hurt ranking within a step.
- **Histogram binning and beta calibration** sit in between.

In production ranking, a calibration layer is often a small piecewise-linear or isotonic map per slice, trained on the most recent hours of data.

**Calibration under shift.** Post hoc calibration is fitted on one distribution and does not transfer. Ovadia et al. (2019) showed that temperature-scaled models degrade in calibration under covariate shift, while ensembles degrade more gracefully. Two shifts have closed-form corrections.

**Negative downsampling.** If negatives are kept with rate $w$ during training, the model learns odds inflated by $1/w$. The correction is

$$
p = \frac{q}{q + (1-q)/w},
$$

where $q$ is the model output and $p$ the corrected probability. Example: with $w = 0.1$ (keep 10% of non-clicks), a raw output $q = 0.5$ means odds of 1 in the training data, which is odds of 0.1 in reality, so $p = 0.5 / (0.5 + 5) \approx 0.091$. Forgetting this after changing $w$ is one of the most common calibration incidents in ads.

**Label (prior) shift.** If $p(x \mid y)$ is fixed and the class prior moves from $\pi_s$ to $\pi_t$, then

$$
p_t(y \mid x) \propto p_s(y \mid x)\,\frac{\pi_t(y)}{\pi_s(y)}
$$

For binary, multiply the odds by $\frac{\pi_t/(1-\pi_t)}{\pi_s/(1-\pi_s)}$, which is a bias shift on the logit. Example: spam prevalence doubles from 1% to 2%. The odds multiplier is $(0.02/0.98)/(0.01/0.99) \approx 2.02$, a logit shift of $\ln 2.02 \approx 0.70$. A message the model scored at 0.10 (odds 0.111) becomes odds 0.224, probability about 0.18.

The pipeline below shows where these corrections sit in a typical ads stack.

```mermaid
flowchart LR
    A[Model trained on downsampled data] --> B[Raw score q]
    B --> C[Downsampling correction with rate w]
    C --> D[Prior shift logit offset if needed]
    D --> E[Per-slice isotonic or piecewise-linear map]
    E --> F[Calibrated pCTR to auction]
    F --> G[Monitor calibration ratio per slice]
    G -->|refit on recent hours| E
```

### 5. Conformal prediction

**The idea in one sentence.** Conformal prediction wraps any model so it outputs a set or interval that contains the truth with a guaranteed probability, using only a held-out calibration set and no assumptions about the model or the data distribution.

**Building intuition.** Imagine you score 99 held-out examples by how "surprised" the model was by the true label. If you draw a line at the 90th most surprising score, then a new example, exchangeable with the others, has at least a 90% chance of falling below that line. Every label that would fall below the line goes into the prediction set. That is the whole method; the formal version is split conformal (Vovk et al., 2005; Lei et al., 2018; Angelopoulos and Bates, 2021, *A Gentle Introduction to Conformal Prediction*):

1. Train the model on one split.
2. On a calibration split of $n$ exchangeable points, compute non-conformity scores $s_i = s(x_i, y_i)$, for example $1 - \hat p(y_i \mid x_i)$ for classification or $\lvert y_i - \hat\mu(x_i)\rvert$ for regression.
3. Let $\hat q$ be the $\lceil (n+1)(1-\alpha) \rceil$-th smallest score.
4. Output $C(x) = \{y : s(x, y) \le \hat q\}$.

Here $\alpha$ is the allowed miscoverage (0.1 for 90% coverage), $\hat p(y \mid x)$ is the model's class probability, $\hat\mu(x)$ its regression prediction, and "exchangeable" means the order of the points carries no information (i.i.d. is a special case).

The flow below shows the split.

```mermaid
flowchart LR
    A[Training split] --> B[Fit any model]
    B --> C[Score calibration split]
    C --> D[Non-conformity scores]
    D --> E[Take the quantile q-hat]
    E --> F[New input]
    F --> G[Prediction set: all labels with score at most q-hat]
```

*Worked example.* With $n = 99$ and $\alpha = 0.1$, $\lceil 100 \times 0.9 \rceil = 90$, so $\hat q$ is the 90th smallest score. Suppose it is 0.75. For classification with $s = 1 - \hat p$, a label is in the set if $\hat p \ge 0.25$. An input with probabilities $(0.6, 0.3, 0.1)$ gets the set {A, B}; an input with $(0.95, 0.03, 0.02)$ gets {A}. Ambiguous inputs get bigger sets automatically.

**The guarantee.**

$$
1 - \alpha \le P\big(y_{n+1} \in C(x_{n+1})\big) \le 1 - \alpha + \frac{1}{n+1}
$$

The upper bound holds when scores have no ties. In the example, coverage is between 90% and 91%. The proof is an exchangeability argument: the test score $s_{n+1}$ is equally likely to occupy any of the $n+1$ ranks among $\{s_1, \dots, s_{n+1}\}$, so $P(s_{n+1} \le \text{the } k\text{-th smallest of the calibration scores}) \ge k/(n+1)$; choosing $k = \lceil (n+1)(1-\alpha)\rceil$ gives at least $1-\alpha$.

**What the guarantee is not.** It is **marginal**, averaged over $x$ and over the calibration draw, not conditional on $x$. A model can over-cover easy inputs and under-cover a minority slice while meeting $1-\alpha$ overall. Exact conditional coverage is impossible in general without assumptions. Practical remedies are group-conditional (Mondrian) conformal, which calibrates separately per slice, and adaptive scores such as APS (Romano et al., 2020), which accumulate sorted class probabilities so sets grow for ambiguous inputs. Set size, not coverage, is the efficiency metric: a bad model gets the same coverage with larger sets.

**Conformal for ranking and retrieval.** The natural object is "how deep do we need to retrieve so that the relevant item is included with probability $1-\alpha$", or "which score threshold keeps recall above $1-\alpha$". Conformal risk control (Angelopoulos et al., 2022) generalises the quantile step to any bounded loss monotone in a threshold $\lambda$ (such as false negative rate of a retrieved set): choose

$$
\hat\lambda = \inf\Big\{\lambda : \tfrac{n}{n+1}\hat R_n(\lambda) + \tfrac{B}{n+1} \le \alpha \Big\},
$$

where $\hat R_n$ is the empirical risk on calibration queries and $B$ the loss upper bound. Then $\mathbb{E}[L_{n+1}(\hat\lambda)] \le \alpha$, where $L_{n+1}$ is the loss on a new query. For example, with $n = 99$ queries, $B = 1$ and $\alpha = 0.1$, we need $0.99\,\hat R_n + 0.01 \le 0.1$, so the empirical miss rate must be at most about 9.1%. Applied to retrieval: per-query adaptive depth (retrieve until the score falls below $\hat\lambda$), or a RAG system that passes a variable number of passages so that the answer-bearing passage is included with 90% probability.

**Adaptive conformal under drift.** Exchangeability breaks under shift. Adaptive conformal inference (Gibbs and Candès, 2021) adjusts the miscoverage level online. With $\text{err}_t = 1$ if $y_t \notin C_t(x_t)$ and 0 otherwise,

$$
\alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \text{err}_t).
$$

Here $\alpha$ is the target, $\alpha_t$ the level actually used at step $t$, and $\gamma$ a step size. With $\alpha = 0.1$ and $\gamma = 0.01$, a miss lowers $\alpha_t$ by 0.009 (bigger sets next time) and a hit raises it by 0.001; these balance exactly when misses occur 10% of the time. It guarantees long-run average miscoverage

$$
\left\lvert \frac{1}{T}\sum_t \text{err}_t - \alpha \right\rvert \le \frac{\max(\alpha_1, 1-\alpha_1) + \gamma}{\gamma T}
$$

for any sequence, adversarial included. With $\alpha_1 = 0.1$, $\gamma = 0.01$ and $T = 10{,}000$, the bound is $0.91 / 100 \approx 0.009$. The step size $\gamma$ trades adaptation speed against volatility of set size. Weighted conformal (Tibshirani et al., 2019) handles known covariate shift by reweighting calibration scores with $w(x) = p_t(x)/p_s(x)$.

### 6. Distribution shift: taxonomy

**The idea in one sentence.** Shift means serving data no longer looks like training data, and naming which part of the joint distribution moved tells you which fix can work.

**Building intuition.** Write the joint as $p(x, y)$, with source $s$ (training) and target $t$ (serving). The joint factors two ways, $p(x)\,p(y \mid x)$ or $p(y)\,p(x \mid y)$, and each named shift holds one factor fixed while the other moves.

- **Covariate shift:** $p_t(x) \ne p_s(x)$ but $p_t(y \mid x) = p_s(y \mid x)$. New traffic mix: a marketing campaign brings new-user traffic; a new country launches. A well-specified model is still right where it has data; the problem is regions with little data and the training loss weighting.
- **Label or prior shift:** $p_t(y) \ne p_s(y)$ but $p_t(x \mid y) = p_s(x \mid y)$. Spam prevalence doubles during an attack; fraud base rate moves. Correctable with the prior-ratio formula of Section 4 if the new prior is estimated, for example by black-box shift estimation (BBSE; Lipton et al., 2018).
- **Concept shift:** $p_t(y \mid x) \ne p_s(y \mid x)$. The meaning of the label changes: "Black Friday" queries change intent; a policy change redefines what counts as a conversion; a UI change moves where clicks land. Only new labels fix this.

**How BBSE estimates the new prior.** We do not have target labels, but we can see the target distribution of *predictions*, $\hat\mu_t$. Under label shift, the classifier's confusion behaviour per true class is unchanged, so predictions are a known mixture of the classes. With $C_{ij} = P_s(\hat y = i \mid y = j)$, the column-normalised confusion matrix, BBSE solves $\hat\mu_t = C\,\pi_t$ for $\pi_t$. (Equivalently, with the joint confusion matrix $C_{ij} = P_s(\hat y = i, y = j)$ one solves $\hat\mu_t = C\,w$ for the weights $w_j = \pi_t(j)/\pi_s(j)$, as in Lipton et al.)

*Worked example.* A spam classifier has recall $P(\hat y = 1 \mid y = 1) = 0.9$ and false positive rate $P(\hat y = 1 \mid y = 0) = 0.1$, measured on source data where spam was 10%. In production it now flags 26% of messages. Solve $0.9\,\pi + 0.1\,(1 - \pi) = 0.26$, giving $0.1 + 0.8\pi = 0.26$ and $\pi = 0.2$. Spam prevalence has doubled to 20%, and the Section 4 odds correction can now be applied.

**Two others matter in practice.** **Feedback-loop shift**: the model's own ranking changes the exposure distribution and therefore future training data (see [Production ML systems](./22_production_ml_systems.md)). **Pipeline shift**: a feature's semantics change upstream (a unit change, a default value flipped, a logging bug). The last one causes more incidents than all statistical shifts combined.

The diagram below is a triage tree for "the metrics moved".

```mermaid
flowchart TD
    A[Metrics moved] --> B[Did a feature definition or pipeline change]
    B -->|yes| C[Pipeline shift: fix the data, roll back]
    B -->|no| D[Did the input mix change]
    D -->|yes, same meaning of labels| E[Covariate shift: reweight, collect data in thin regions]
    D -->|no| F[Did the base rate change]
    F -->|yes| G[Label shift: estimate prior with BBSE, shift logit]
    F -->|no| H[Did the meaning of the label change]
    H -->|yes| I[Concept shift: need new labels]
    H -->|no| J[Check feedback loop from own ranking]
```

### 7. Detecting shift

**The idea in one sentence.** Compare the serving data to a reference window with tests that are cheap, interpretable and tuned to business impact, because with millions of rows everything is statistically different.

**Population stability index.** On a binned feature or score:

$$
\text{PSI} = \sum_b (t_b - s_b)\ln(t_b/s_b)
$$

Here $s_b$ and $t_b$ are the fractions of source and target rows in bin $b$. It is the symmetrised KL divergence on bins. Rules of thumb: below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 significant. *Example:* source bins $(0.5, 0.3, 0.2)$, target $(0.4, 0.3, 0.3)$. PSI $= (-0.1)\ln 0.8 + 0 + 0.1 \ln 1.5 = 0.022 + 0.041 = 0.063$: stable. PSI is cheap and interpretable per feature, but binning-dependent, univariate, and with millions of rows almost every feature is "statistically" shifted; thresholds must be tuned to impact, not significance.

**Univariate tests.** Kolmogorov-Smirnov for continuous, chi-squared for categorical. With large $n$, they reject on trivial differences; use effect sizes.

**Maximum mean discrepancy** (Gretton et al., 2012) is a distance between kernel mean embeddings, that is, between the average "kernel fingerprints" of the two samples:

$$
\text{MMD}^2 = \mathbb{E}[k(x, x')] + \mathbb{E}[k(z, z')] - 2\,\mathbb{E}[k(x, z)], \qquad x, x' \sim p_s,\ z, z' \sim p_t.
$$

Here $k$ is a kernel (a similarity function such as a Gaussian). If the two samples come from the same distribution, within-sample and cross-sample similarities match and MMD is zero. It has an unbiased estimate in $O(n^2)$ (linear-time variants exist); calibrate the null by permutation. It is multivariate and works well on embeddings after dimensionality reduction (Rabanser et al., 2019, *Failing Loudly*, found reduce-then-test with MMD or univariate tests on a classifier's softmax among the strongest).

**Classifier two-sample test.** Label source rows 0 and target rows 1, train a classifier, and check whether held-out AUC exceeds 0.5 (null distribution by permutation or a binomial test on accuracy). A bonus: the classifier's odds estimate the density ratio,

$$
\frac{p_t(x)}{p_s(x)} = \frac{P(1 \mid x)}{P(0 \mid x)}\cdot\frac{n_s}{n_t}
$$

where $n_s, n_t$ are the sample sizes. With equal sizes and $P(1 \mid x) = 0.75$, the point is 3 times more common in serving than in training. This feeds directly into importance weighting (Section 8), and the classifier's feature importances say *what* shifted.

**Label-free performance proxies.** Prediction-distribution drift, mean predicted CTR versus realised CTR (once labels arrive), ensemble disagreement, and average confidence.

**The operational lesson.** Monitor model outputs and a handful of high-importance features with impact-calibrated thresholds, and run multivariate tests for diagnosis, not paging.

```mermaid
flowchart LR
    subgraph Paging
        A[Prediction distribution] --> C[Impact-calibrated alert]
        B[Top features PSI] --> C
    end
    subgraph Diagnosis
        D[MMD on embeddings]
        E[Classifier two-sample test]
        E --> F[Feature importances: what shifted]
        E --> G[Density ratio for reweighting]
    end
    C --> D
    C --> E
```

### 8. Importance weighting and domain adaptation

**The idea in one sentence.** Under covariate shift you can estimate target performance from source data by upweighting examples that are common in the target, but heavy weights burn your effective sample size.

**Building intuition.** If new users are 10% of training traffic but 40% of serving traffic, each new-user training example should count 4 times as much. Formally, the target risk is a reweighted source risk:

$$
R_t(f) = \mathbb{E}_{p_t}[\ell(f(x), y)] = \mathbb{E}_{p_s}\big[w(x)\,\ell(f(x), y)\big], \qquad w(x) = \frac{p_t(x)}{p_s(x)}.
$$

Here $f$ is the model, $\ell$ the loss and $w(x)$ the density ratio. The identity holds because $p(y \mid x)$ is the same in both domains. The weights come from a domain classifier (Section 7), KMM (kernel mean matching) or KLIEP (a KL-based density-ratio fit).

**The price is variance.** With normalised weights, the **effective sample size** is

$$
n_{\text{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2},
$$

which collapses when a few source points carry most of the target mass. *Worked example.* If 1% of source points have weight 50 and the rest weight 0.5, then per unit of $n$: $\sum w = 0.5 + 0.495 = 0.995$ and $\sum w^2 = 25 + 0.2475 = 25.25$, so $n_{\text{eff}} \approx 0.99/25.25 \approx 0.04\,n$, roughly a twenty-fifth of $n$. Your 1 million rows behave like 40,000.

**Remedies.** Clip or temper weights ($w^\beta$ with $\beta \in (0,1)$), self-normalise (divide by $\sum w_i$), and accept some bias. Tempering with $\beta = 0.5$ in the example turns weights into about 7.07 and 0.71 and lifts $n_{\text{eff}}$ to about $0.6\,n$, at the cost of only partly correcting the shift.

**When reweighting matters.** For well-specified high-capacity models, reweighting matters less for the optimum (the model fits $p(y \mid x)$ everywhere it has data) and mostly matters for model selection and evaluation; Shimodaira (2000) made this point for misspecified models, where reweighting does change the optimum.

**Representation-level adaptation.** DANN (Ganin et al., 2016) adds a gradient-reversal adversary that tries to tell domains apart from the features, which pushes features to become domain-invariant. It can help when label-relevant information survives, but invariance can destroy information when the label prior differs across domains. In recommendation, practical "domain adaptation" is usually multi-domain training with shared and domain-specific towers (see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)) plus fine-tuning, not adversarial invariance.

### 9. Out-of-distribution detection

**The idea in one sentence.** Give each input a "how familiar is this?" score, set a threshold on in-distribution validation data, and route unfamiliar inputs to a safe fallback.

**Building intuition.** Score each input; flag the ones beyond a threshold set on in-distribution validation data at, say, 95% true positive rate (95% of normal inputs pass). The common comparison metric is the false positive rate at that threshold (FPR at 95% TPR): how many OOD inputs slip through.

- **Max softmax probability** (Hendrycks and Gimpel, 2017): $\max_k \operatorname{softmax}(f(x))_k$, where $f_k(x)$ is the logit for class $k$. A baseline that works surprisingly often, but overconfident far from data (Section 1).
- **Energy score** (Liu et al., 2020): $E(x) = -T \log\sum_k \exp(f_k(x)/T)$. Lower energy means more in-distribution. It is proportional to the log of the unnormalised density $\log p(x)$ under the classifier-as-energy-model view and, unlike MSP, does not discard logit magnitude through the softmax normalisation. Same cost, usually better FPR at 95% TPR.
- **Mahalanobis** (Lee et al., 2018): fit class-conditional Gaussians on penultimate features $h(x)$ with class means $\mu_k$ and a shared covariance $\Sigma$; score $\min_k (h(x) - \mu_k)^\top\Sigma^{-1}(h(x) - \mu_k)$. Works well on embeddings from pretrained encoders; a single-Gaussian version (no classes) is a natural OOD score for retrieval query embeddings. kNN distance in embedding space (Sun et al., 2022) is a strong non-parametric alternative.
- **Epistemic measures from ensembles** (mutual information, Section 1) are principled but expensive.

*Worked example: why energy beats MSP.* Two inputs with logits $(10, 8)$ and $(3, 1)$. Both have the same gap, so the same MSP: $1/(1 + e^{-2}) \approx 0.88$. Their energies at $T = 1$ are $-(10 + \ln(1 + e^{-2})) \approx -10.13$ and $-(3 + 0.13) \approx -3.13$. Energy says the first input, with large logits, looks much more like training data; MSP cannot tell them apart.

**In search and recommendation**, "OOD" is usually a new query type, a new market, a new item category, or garbage input (bot traffic, injection strings). The decision is a fallback: lexical retrieval, a popularity prior, a conservative bid, or an abstention.

### 10. Uncertainty for exploration

**The idea in one sentence.** Thompson sampling explores by acting on a plausible model drawn from the posterior, so uncertain items get shown in proportion to the chance they are actually best.

**Building intuition.** Thompson sampling chooses an action by sampling a model from the posterior and acting greedily on the sample. Suppose ad A has a well-known CTR of 2.0%, and new ad B has a posterior mean of 1.5% with standard deviation 1.0 point. B's sampled CTR beats 2.0% when a standard normal exceeds $(2.0 - 1.5)/1.0 = 0.5$, which happens about 31% of the time. So B gets about 31% of the traffic at first. As data arrives, B's posterior narrows and its share moves toward 0% or 100%.

With neural models the posterior is approximated:

- **Ensembles or bootstrapped heads** (Osband et al., 2016, *Bootstrapped DQN*): pick a random member per request or per session.
- **Neural linear:** sample $w \sim \mathcal{N}(\mu_w, \sigma^2 A^{-1})$ on the last layer (Section 2); cheap, updatable in real time.
- **Epinets:** sample $z$, score all candidates with the same $z$ to keep the joint consistent within a request.

**Two production truths.** First, consistency: sample once per request (or session), not per candidate, or the "exploration" is noise that does not commit to hypotheses. Second, budget: exploration has a measurable cost in short-term revenue; it should be targeted at items where epistemic uncertainty is high and the upside is large, and its value measured via long-term holdouts (see [Recommender systems end to end](./14_recommender_systems_end_to_end.md)). [Chapter 26](./26_reinforcement_learning_for_recommendation.md) covers bandits and reinforcement learning in more depth.

### 11. Continual and online learning for rankers

**The idea in one sentence.** Industrial rankers are updated continuously from the newest data, which keeps them fresh but risks forgetting older patterns, so production loops mix new data, replayed old data and periodic full retrains.

**Building intuition.** Industrial CTR and ranking models are rarely trained once. The loop below shows a typical production cycle: logs become labelled examples, the model warm-starts from its last checkpoint, passes gates, gets recalibrated and ships, and the new model's traffic produces the next logs.

```mermaid
flowchart LR
    A[Logged impressions and labels] --> B[Label join with attribution window]
    B --> C[Streaming or hourly batches]
    C --> D[Incremental training from last checkpoint]
    D --> E[Offline gates on recent holdout]
    E --> F[Calibration refresh]
    F --> G[Canary and push to serving]
    G --> A
    H[Replay buffer of older data] --> D
    I[Periodic retrain from scratch] --> E
```

**The common regimes.**

| Regime | How | Latency | Strengths and costs |
|---|---|---|---|
| Retrain from scratch | Sliding window, for example the last 30 to 90 days, on a schedule | Hours to days | Clean, reproducible, expensive, freshness-limited by training time |
| Warm-start incremental | Start from the previous checkpoint, train on the newest data only, hourly or continuously | Minutes to hours | Cheap and fresh; what most large ads and feed rankers do for dense and embedding parameters, with a periodic full retrain to reset accumulated drift |
| True online learning | FTRL-Proximal for logistic models (McMahan et al., 2013); streaming updates of embedding tables | Seconds to minutes | Used for the parts that most need freshness, such as ID embeddings of new items and ads |

**Catastrophic forgetting** is the loss of performance on older distributions when training on new ones, because gradient updates on the new data overwrite parameters important for the old. In rankers it shows up as: weekend behaviour forgotten by Thursday, the tail of the catalogue degraded after a burst of head-heavy traffic, and holiday patterns that must be relearned every year. Remedies:

**Replay.** Mix a fraction of older data into each incremental batch (reservoir sampling for a uniform sample of history, or stratified by segment or by season). A 10% to 30% replay fraction is a typical starting point. Replay is boring, robust and usually the right answer.

**Regularisation toward the old solution.** Elastic weight consolidation (EWC; Kirkpatrick et al., 2017) adds a quadratic penalty weighted by the diagonal Fisher information of the old task:

$$
\mathcal{L}(\theta) = \mathcal{L}_{\text{new}}(\theta) + \frac{\lambda}{2}\sum_i F_i\,(\theta_i - \theta^*_{\text{old},i})^2.
$$

Here $\mathcal{L}_{\text{new}}$ is the loss on new data, $\theta^*_{\text{old}}$ the old weights, $F_i$ the Fisher information of parameter $i$ (how sharply the old loss curved along it), and $\lambda$ the penalty strength. The intuition is a Laplace approximation (Section 2): the old posterior is approximately Gaussian at $\theta^*_{\text{old}}$ with precision $F$, so this is Bayesian updating with the old posterior as the new prior. Parameters the old data pinned down tightly are expensive to move; uninformative ones are free.

*Example.* With $\lambda = 1$, moving a parameter with $F = 100$ by 0.1 costs $\tfrac{1}{2} \times 100 \times 0.01 = 0.5$, while moving one with $F = 0.01$ by the same amount costs $0.00005$. The new task is steered into the second kind of parameter.

In recommendation, EWC is rarely used as is (sparse embeddings, non-stationary targets where forgetting old behaviour is partly *desired*), but the intuition is useful: penalise movement in proportion to confidence. Knowledge distillation from the previous model (LwF, Li and Hoiem, 2017) is the functional-space analogue: keep the new model's *outputs* close to the old model's, rather than its weights.

**Architecture.** Separate fast-moving parameters (ID embeddings, bias terms, a calibration layer) from slow-moving ones (the dense interaction network), and give them different learning rates.

### 12. Learning rates and loss of plasticity in continuous training

**The idea in one sentence.** Optimisers and schedules designed for finite runs slowly freeze a model that trains forever, so continuous training needs non-decaying rates and occasional resets.

**Building intuition.** A cosine or linear decay schedule assumes a finite run; continuous training has no end. Adaptive optimisers with monotonically growing accumulators (AdaGrad, FTRL's per-coordinate $\sum g^2$) give effective rates

$$
\eta_{\text{eff}} = \frac{\eta}{\sqrt{\sum_t g_t^2}}
$$

where $\eta$ is the base rate and $g_t$ the gradient of a parameter at step $t$. These decay toward zero for frequently updated parameters. *Example:* a head-item embedding that receives a unit-size gradient every step has an effective rate of $\eta/100$ after 10,000 updates and $\eta/1000$ after a million. After months of warm-starting, head embeddings effectively stop learning, exactly the items where behaviour changes matter most.

**Fixes.** Use a constant or slowly decaying base rate with Adam-style exponential moving averages (which forget old gradients instead of summing them forever), periodic accumulator resets or caps, and learning-rate warmup after any distribution break.

**Loss of plasticity.** The deeper problem is that networks trained for long on a non-stationary stream lose the ability to fit new targets (dormant ReLU units that never activate, growing weight norms; Ash and Adams, 2020; Dohare et al., 2024). Remedies include:

- **Shrink-and-perturb:** scale weights by $\lambda < 1$ and add small noise before continuing.
- **Weight decay**, which keeps norms in check.
- **Resetting dormant units.**
- **Periodic from-scratch retrains distilled from the incremental model**, so the fresh model inherits the knowledge without the frozen state.

### 13. Staleness versus freshness

**The idea in one sentence.** Model quality decays with age, and the right retraining frequency balances that decay against retraining cost, which gives a square-root law.

**Measure the decay curve directly.** Take a model trained up to day $0$ and evaluate it on days $1, 2, \dots, k$ against a model retrained daily. A typical CTR model loses something like 0.1% to 0.5% relative log loss per day of staleness in a fast-moving feed, more for ads with high creative churn, much less for a stable search relevance model.

**A simple cost model.** If excess loss grows linearly at rate $a$ (in business-value units per day) and each retrain costs $c$, retraining every $T$ days costs on average

$$
J(T) = \frac{c}{T} + \frac{aT}{2} \quad\Longrightarrow\quad T^* = \sqrt{\frac{2c}{a}}, \qquad J(T^*) = \sqrt{2ac}.
$$

The first term is retrain cost spread over the cycle; the second is the average staleness loss, since the model's age averages $T/2$ over a cycle. Setting the derivative $-c/T^2 + a/2$ to zero gives $T^*$.

*Worked example.* With $c = 2$ units per retrain and $a = 1$ unit per day, $T^* = \sqrt{4} = 2$ days and $J = 1 + 1 = 2$ units per day. Halve the retrain cost to $c = 1$: $T^* \approx 1.41$ days and $J \approx 1.41$, only a 29% cut.

The square-root law says halving retrain cost buys only a 29% cut in total cost, and that freshness value and compute cost must be measured in the same unit. Real decay curves are concave (fast early decay as new items and ads appear, then a plateau), which favours a hybrid: frequent cheap incremental updates for the fast part (embeddings, calibration) and infrequent expensive retrains for the slow part.

### 14. Non-stationarity and seasonality

**The idea in one sentence.** Predictable rhythms should be modelled with features and data, while unpredictable shocks need detection and fast recalibration.

**Building intuition.** Recurring patterns (time of day, day of week, paydays, holidays, sporting events) are partly predictable. A model that has never seen a December will misjudge the first one; a model that knows "days to holiday" will not. Handle them by:

1. **Features:** hour, day of week, days-to-holiday, event indicators, recent-trend features computed in real time.
2. **Data:** training windows that include last year's equivalent period, or seasonal replay.
3. **Calibration:** a fast-updating calibration layer that absorbs level shifts in CTR within hours.
4. **Guardrails:** freeze or slow automated retraining during known anomalous windows, or conversely speed it up.

Unpredictable events (outages, news shocks) need detection plus fast recalibration, not features. The forecasting chapter of this book, [Forecasting for marketplaces and ads](./34_forecasting_for_marketplaces_and_ads.md), covers seasonality modelling in depth.

### 15. Robust training: DRO and group DRO

**The idea in one sentence.** Instead of minimising the average loss, distributionally robust optimisation minimises the loss under the worst plausible reweighting of the data, which protects tail segments.

**Building intuition.** Empirical risk minimisation optimises the average; tail segments (new users, small markets, rare languages, long-tail queries) get whatever is left. A model with 0.30 loss on head users (95% of data) and 0.90 on a small market (5%) averages 0.33 and looks fine. **Distributionally robust optimisation** minimises the worst-case risk over an uncertainty set $\mathcal{Q}$ around the training distribution:

$$
\min_\theta \max_{Q \in \mathcal{Q}} \mathbb{E}_{Q}[\ell(\theta; x, y)].
$$

Here $Q$ is any distribution in the set $\mathcal{Q}$ and $\ell$ the per-example loss. With a KL ball the inner max has a closed form that up-weights high-loss examples exponentially; with a CVaR set it averages the worst $\alpha$ fraction of losses.

**Group DRO** (Sagawa et al., 2020) uses known groups $g \in \{1..G\}$ and minimises $\max_g R_g(\theta)$, implemented with an online mirror-ascent update on group weights $q$:

$$
q_g \leftarrow \frac{q_g \exp(\eta\, \hat R_g)}{\sum_{g'} q_{g'}\exp(\eta\, \hat R_{g'})}, \qquad \theta \leftarrow \theta - \eta_\theta \nabla_\theta \sum_g q_g \hat R_g.
$$

Here $\hat R_g$ is the current loss of group $g$, $q_g$ its weight in the training objective, $\eta$ the step size for the weights and $\eta_\theta$ the learning rate for the model.

*Worked example.* Three groups start with equal weights $1/3$ and losses $(0.3, 0.3, 0.9)$, with $\eta = 1$. The multipliers are $e^{0.3} \approx 1.35$ and $e^{0.9} \approx 2.46$, so the new weights are $1.35/5.16 \approx 0.26$, $0.26$ and $2.46/5.16 \approx 0.48$. The struggling group now gets nearly half the gradient.

**Two caveats.** First, overparameterised networks drive training loss of every group to zero, so group DRO needs strong regularisation (weight decay, early stopping) to matter. Second, the worst group may be worst because of irreducible noise (aleatoric, Section 1), in which case DRO spends capacity chasing noise. Use excess loss over a per-group baseline, or loss-level-adjusted objectives, to target reducible error.

### 16. Adversarial and spam robustness in search and ads

**The idea in one sentence.** In search and ads the adversary is an economically motivated human who adapts, so defence is layered and itself a continual-learning problem.

**Who the adversaries are.** They are not pixel-level perturbers; they are economically motivated: SEO spammers stuffing keywords or generating LLM content farms, click-fraud bots, advertisers cloaking landing pages (showing reviewers one page and users another), sellers manipulating reviews, and prompt injection against LLM-based rankers (covered in the responsible AI and LLM security chapter, [Responsible AI, fairness and LLM security](./33_responsible_ai_fairness_and_llm_security.md)).

**Layered defences.**

- **Robust features that are costly to fake:** long-term engagement, account age, verified identity, link graph signals.
- **Adversarial training data** from red-teaming and caught spam.
- **Ensembles of independently trained detectors**, so one bypass does not open everything.
- **Rate-limiting of feedback signals:** cap per-user influence on popularity features.
- **Delayed and noised feedback** to slow probing (an attacker who sees results instantly can search for a bypass quickly).
- **Monitoring of score distributions** for sudden mass migrations.

Adversaries adapt, so the defence is continual learning on adversarial labels with short turnaround. The cycle below shows why.

```mermaid
flowchart LR
    A[Attacker probes system] --> B[Finds a bypass]
    B --> C[Spam volume rises]
    C --> D[Score distribution monitor fires]
    D --> E[Label caught spam]
    E --> F[Retrain detectors quickly]
    F --> G[Bypass closed]
    G --> A
```

### 17. Selective prediction and uncertainty in LLMs

**The idea in one sentence.** A system that can say "I am not sure" needs a confidence score that ranks its own errors well, and for LLMs the best such scores measure agreement in meaning across samples rather than token probabilities.

**Selective prediction.** Pair a predictor with a confidence score $g(x)$ and abstain when $g(x) < \tau$, a threshold. The **risk-coverage curve** plots error on accepted inputs against the fraction accepted (coverage); area under it (AURC) summarises how well $g$ ranks errors. For example, a model with 10% error overall might reach 3% error when it answers only the 70% of questions it is most confident about. The best confidence score for abstention is one that ranks *errors* well, which is a discrimination property, distinct from calibration. A calibrated score can still be useless for abstention if it gives every input the same value.

**Confidence signals for LLMs.**

- **Token log-probabilities** of the answer (sequence likelihood, length-normalised). These conflate lexical form with meaning: "Paris" and "The capital is Paris" split probability mass.
- **Semantic entropy** (Kuhn et al., 2023; Farquhar et al., 2024): sample $N$ answers (for example 5 to 10), cluster them by bidirectional entailment with an NLI model (two answers share a cluster if each implies the other), and compute entropy over clusters, $-\sum_c p(c)\log p(c)$, where $p(c)$ is the fraction of samples in cluster $c$. High semantic entropy flags confabulation. It costs $N$ generations plus pairwise NLI.
- **Verbalised confidence:** ask the model for a probability. Instruction-tuned and RLHF models are often overconfident in verbalised form, and RLHF tends to hurt token-level calibration relative to the base model; verbalised scores can be recalibrated with a small held-out set.
- **Self-consistency** agreement rate, **P(True)** self-evaluation, and **trained probes** on hidden states.
- **Retrieval-side signals** for RAG: the calibrated relevance of the best retrieved passage. A cross-encoder reranker outputs scores trained for ranking (pairwise or listwise loss), which are not probabilities; calibrate them with Platt or isotonic on graded labels per query class before thresholding on them, and remember that thresholds do not transfer across reranker versions.

*Worked example: semantic entropy.* Ask "What is the capital of France?" ten times. Answers "Paris", "It's Paris" and "The capital is Paris" all entail each other, so all ten land in one cluster: entropy 0, confident. Ask a question the model does not know and get 6 answers meaning "Lyon" and 4 meaning "Marseille": entropy $-0.6\ln 0.6 - 0.4 \ln 0.4 \approx 0.31 + 0.37 = 0.67$ nats, a confabulation warning. Token probabilities would have penalised the Paris case for its varied wording; semantic entropy does not.

**The fallback ladder in a product.** Answer, answer with hedging and citations, show retrieved results without a generated answer, or decline. See [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).

```mermaid
flowchart TD
    A[Query] --> B[Generate answer and confidence]
    B -->|high confidence| C[Answer]
    B -->|medium| D[Answer with hedging and citations]
    B -->|low, good retrieval| E[Show retrieved results only]
    B -->|low, poor retrieval| F[Decline]
```

### Key takeaways

- Separate aleatoric uncertainty (predict and price it) from epistemic uncertainty (reduce it by exploring, collecting labels, abstaining or falling back); a single softmax only gives total uncertainty and is overconfident far from data.
- Deep ensembles are the empirical gold standard for calibration and shift robustness; neural linear and epinets give cheap epistemic signals for exploration, and joint predictions matter more than marginal calibration for decisions.
- Calibration is not accuracy: judge models with proper scores (log loss, Brier), report the calibration ratio per slice, and treat ECE as a binning-sensitive diagnostic, not a selection metric.
- Recalibration fitted on one distribution does not transfer; negative downsampling and label shift have exact corrections, and forgetting the downsampling correction is a classic ads incident.
- Conformal prediction gives distribution-free marginal coverage; use Mondrian or adaptive scores for slices, conformal risk control for retrieval depth, and adaptive conformal under drift.
- Name the shift (covariate, label, concept, feedback-loop, pipeline) before fixing it; pipeline shift causes the most incidents, and monitoring should page on impact, not statistical significance.
- Continual training needs replay, separate fast and slow parameters, non-decaying learning rates and periodic full retrains to fight forgetting and loss of plasticity; retrain frequency follows a square-root law.
- For tails, adversaries and LLMs, plan the fallback: group DRO with regularisation for weak segments, layered and fast-updating spam defences, and confidence signals such as semantic entropy that rank errors well.

## Question bank

Eighteen questions, ordered from foundations to principal-level strategy. Interviewers should pick two or three per loop and escalate with the follow-ups rather than cover breadth.

### Foundations

#### Q31.1 — Aleatoric versus epistemic
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Our CTR model predicts 2% for an ad from a brand-new advertiser and 2% for an ad from an advertiser with years of history. Are these the same prediction? How would you separate the two kinds of uncertainty, and why should the ad system care?

**Listen for:**

- Aleatoric (irreducible click noise) versus epistemic (model ignorance from limited data)
- The entropy or variance decomposition with mutual information as the epistemic term
- A point-estimate softmax contains no epistemic information
- Concrete decision consequences: exploration, bid shading, reserve prices, fallbacks

<details markdown="1">
<summary>Model answer</summary>

Same point prediction, very different beliefs. For the established advertiser, the posterior over its true CTR is tight around 2%: the residual uncertainty is aleatoric (any single impression clicks with probability 0.02 and nothing will make that more predictable without new features). For the new advertiser, 2% is mostly the model's prior (falling back to category and creative features); the true CTR might be 0.5% or 6%. That is epistemic uncertainty and it shrinks with data.

Formally, with a distribution over parameters, predictive entropy splits into expected entropy (aleatoric) plus the mutual information between the label and parameters (epistemic). With an ensemble of $M$ models outputting $p_m$, total uncertainty is $\mathcal{H}[\bar p]$ with $\bar p = \frac{1}{M}\sum_m p_m$, aleatoric is $\frac{1}{M}\sum_m \mathcal{H}[p_m]$, and the gap is the epistemic part. For binary CTR it is simpler to use the variance of $p_m$ across members, or a Beta posterior per advertiser: after 300 impressions and 6 clicks with a weak prior, a Beta(7, 295) has a standard deviation of about 0.8 percentage points, a 40% relative uncertainty; after 300M impressions the standard deviation is about 0.0008 percentage points.

Why the system cares: (1) **Exploration**: the new advertiser's upside is uncertain; a Thompson or UCB policy gives it impressions to resolve the uncertainty, which grows the advertiser base. (2) **Pricing**: in a second-price-like auction, overestimating CTR overcharges advertisers or wastes inventory; the asymmetric cost of errors may justify shrinking uncertain predictions toward a prior. (3) **Guardrails**: high epistemic uncertainty triggers conservative pacing or human review. A single softmax cannot provide any of this, because it is one point on the simplex; the network can be equally confident for both ads.

</details>

**Follow-ups:**

- How would you get an epistemic estimate without serving an ensemble? (Last-layer Bayesian or per-entity Beta posterior from counts; distil ensemble variance into a head.)
- Can aleatoric uncertainty be reduced? (Only by adding features that explain the noise, which is really redefining the problem.)
- What happens to the epistemic term if all ensemble members share the same pretrained trunk? (Underestimated; members agree for shared reasons.)

**Red flags:**

- Treats the predicted probability's distance from 0.5 as the model's "confidence" about the new advertiser.
- Says more data reduces aleatoric uncertainty.

#### Q31.2 — Proper scoring rules and ECE
`Level: Foundations` · `Type: Math` · `Time: ~12 min`

**Ask:** Show that the Brier score is a proper scoring rule. Then tell me what is wrong with selecting our CTR calibration layer by expected calibration error.

**Listen for:**

- Expected Brier is minimised at the true probability; the bias-variance-style derivation
- AUC and accuracy are not proper
- ECE is binning-dependent, biased with small bins, gameable by predicting the base rate
- Pair calibration metrics with log loss and per-slice calibration ratio

<details markdown="1">
<summary>Model answer</summary>

Let the true click probability at $x$ be $q$ and the report $\hat p$. Then

$$
\mathbb{E}_{y \sim \text{Bern}(q)}[(\hat p - y)^2] = q(1-\hat p)^2 + (1-q)\hat p^2 = (\hat p - q)^2 + q(1-q).
$$

The second term does not depend on $\hat p$, so the expectation is uniquely minimised at $\hat p = q$: strictly proper. Same argument for log loss: $-q\log\hat p - (1-q)\log(1-\hat p)$ has derivative zero at $\hat p = q$ and is the cross-entropy, equal to $\mathcal{H}(q) + \text{KL}(q \,\Vert\, \hat p)$.

ECE problems for a CTR model:

1. **Binning.** With predictions concentrated near 1% to 3%, equal-width bins put nearly all mass in one bin and the metric becomes "is the global mean right". Equal-mass bins fix the resolution but the number of bins still changes the value.
2. **Estimation bias.** With $n_b$ samples in a bin, $\lvert\bar y_b - \bar p_b\rvert$ is biased upward by sampling noise of order $\sqrt{\bar p_b(1-\bar p_b)/n_b}$. At $\bar p = 0.02$ and $n_b = 10{,}000$, that is 0.0014, which is 7% relative; small slices look miscalibrated by noise alone.
3. **Gameable and improper.** A constant prediction of the base rate has ECE close to zero. Selecting by ECE can pick a calibration map that flattens the scores, destroying resolution (the Murphy decomposition's resolution term) and hurting the auction.
4. **Cancellation.** Aggregate ECE hides opposite errors across slices. For ads, the auction cares about calibration per advertiser and per placement.

What to do instead: select by held-out log loss (proper; rewards both calibration and resolution), report calibration ratio $\sum\hat p/\sum y$ per important slice with confidence intervals, inspect reliability diagrams with equal-mass bins, and require that the calibration map is monotone so it never changes ranking within a slice.

</details>

**Follow-ups:**

- Is AUC proper? (No; invariant to monotone transforms, so blind to calibration. Fine for ranking, useless for bidding.)
- Decompose log loss into calibration and refinement terms. (Analogous to Murphy; refinement is the loss of the recalibrated model.)
- Why do ads teams use normalised cross-entropy? (Log loss divided by the entropy of the base rate, comparable across slices with different CTR.)

**Red flags:**

- Thinks a model with lower ECE is always better.
- Cannot produce the two-line Brier derivation.

#### Q31.3 — Temperature scaling
`Level: Foundations` · `Type: Coding` · `Time: ~10 min`

**Ask:** Implement temperature scaling for a multiclass classifier on a validation set. Explain what it can and cannot fix, and whether it changes accuracy or nDCG.

**Listen for:**

- Single scalar fitted by NLL on held-out data, optimised in log space for positivity
- Argmax and rankings unchanged, so accuracy and nDCG unchanged
- Fixes global over- or under-confidence; cannot fix per-class or per-slice miscalibration
- Does not transfer under shift

<details markdown="1">
<summary>Model answer</summary>

```python
import torch
import torch.nn.functional as F

def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, iters: int = 200) -> float:
    # logits: [N, K] from a held-out validation set; labels: [N] int64
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())

# usage: T = fit_temperature(val_logits, val_labels); probs = (test_logits / T).softmax(-1)
```

Parametrising $T = e^{s}$ keeps it positive. NLL is convex in $1/T$ for fixed logits, so optimisation is easy and fast.

What it fixes: global overconfidence typical of large networks trained to near-zero training loss (fitted $T$ often 1.5 to 3). Because dividing logits by a positive scalar preserves their order, argmax, accuracy, AUC, nDCG and any ranking are unchanged; only the confidence of each prediction changes. That makes it safe to bolt on.

What it cannot fix: miscalibration that differs by class or region (overconfident on some classes, underconfident on others), which needs vector or matrix scaling, Dirichlet calibration, or per-slice maps; and calibration under shift, because $T$ is fitted on the validation distribution. It also cannot add epistemic uncertainty: a confidently wrong OOD input stays relatively confident. For a binary CTR model, the equivalent is Platt scaling with both slope and intercept; the intercept matters because sampling and prior changes shift the logit.

</details>

**Follow-ups:**

- Why fit on a separate split and not on training data? (Training logits are overconfident by construction; $T$ would be underestimated.)
- When would you prefer isotonic? (Lots of calibration data and non-sigmoid miscalibration; beware ties that destroy within-step ranking.)
- Does temperature scaling of an LLM's token distribution relate? (Same operation, different purpose: sampling diversity, not calibration, unless fitted by NLL on held-out answers.)

**Red flags:**

- Claims temperature scaling improves accuracy.
- Fits $T$ by grid search on accuracy.

#### Q31.4 — Shift taxonomy and detection
`Level: Foundations` · `Type: Concept` · `Time: ~12 min`

**Ask:** Name the kinds of distribution shift, give a search or ads example of each, and tell me how you would detect each one in production before labels arrive.

**Listen for:**

- Covariate, label/prior and concept shift defined via the factorisation of the joint
- Concept shift is undetectable from inputs alone; needs labels or proxies
- Concrete detectors: PSI on features and scores, MMD or classifier two-sample tests on embeddings, BBSE for label shift
- Awareness that big-$n$ tests reject everything; thresholds by impact

<details markdown="1">
<summary>Model answer</summary>

- **Covariate shift**: $p(x)$ moves, $p(y \mid x)$ stable. Example: a TV campaign floods search with new users typing short navigational queries. Detect from inputs: PSI per feature, PSI on the model's score distribution, MMD or a domain classifier on query embeddings comparing today with the training window.
- **Label (prior) shift**: $p(y)$ moves, $p(x \mid y)$ stable. Example: a spam wave doubles the fraction of spam listings; the spam looks like old spam but there is more of it. Detect without labels by BBSE: estimate the source confusion matrix on validation, observe the distribution of predicted labels on the target, solve for the target prior. The mean predicted score shifting with no input feature shift is a hint.
- **Concept shift**: $p(y \mid x)$ moves. Example: the query "masks" changing intent overnight; a change to the conversion definition; a new UI that makes position 1 receive more accidental clicks. Inputs look the same, so input-side detectors cannot see it. Detect with fast labels (clicks within minutes), calibration ratio drift once labels land, and a small stream of human-labelled relevance judgments.

Plus pipeline shift (a feature's semantics change), detected by schema and range checks, null-rate monitors and training-serving skew comparisons, which find more real incidents than any statistical test.

Practicalities: with millions of rows a KS test rejects for a 0.1% change; use effect sizes (PSI, AUC of the domain classifier, MMD magnitude) and thresholds calibrated against past incidents, so alerts correlate with metric impact. Run multivariate tests for diagnosis; page on model-output and top-feature monitors.

</details>

**Follow-ups:**

- Give a case where covariate shift does not hurt a well-specified model. (If $p(y \mid x)$ is fit correctly everywhere, only regions without data matter.)
- Why can a domain classifier's AUC of 0.99 be benign? (A timestamp-correlated feature such as an ID range trivially separates periods; exclude such features or check impact.)

**Red flags:**

- Believes input monitoring can detect concept shift.
- Proposes a KS test at p below 0.05 as a pager threshold on billion-row data.

#### Q31.5 — Recalibrating after negative downsampling
`Level: Foundations` · `Type: Math` · `Time: ~6 min`

**Ask:** Your CTR model is trained on data where negatives were downsampled at rate $w = 0.05$ (keep 5% of non-clicks, all clicks). True CTR is around 1%. The model outputs 0.17 for an ad. What is the calibrated probability? Derive the correction, and tell me what goes wrong in the auction if someone forgets it.

**Listen for:**

- Derives the correction from odds: downsampling multiplies the odds by $1/w$.
- Gets the number roughly right (about 1%).
- Knows the correction is exact only if sampling is independent of features, and that calibration should still be checked on unsampled data.
- Explains that miscalibrated pCTR distorts bids and reserve prices, overcharging or overspending.

<details markdown="1">
<summary>Model answer</summary>

Keep every positive and a fraction $w$ of negatives. By Bayes, for any feature vector $x$, the sampled data have

$$
\frac{q(x)}{1-q(x)} = \frac{p(x)}{w\,(1-p(x))},
$$

where $p$ is the true click probability and $q$ the probability under the sampled distribution, which is what a well-fit model learns. Solving for $p$:

$$
p = \frac{w\,q}{w\,q + 1 - q} = \frac{q}{q + (1-q)/w}.
$$

With $q = 0.17$ and $w = 0.05$: $p = \frac{0.0085}{0.0085 + 0.83} = 0.0101$, about 1.0%. Sanity check: at a base CTR of 1%, sampling negatives at 5% raises the sampled positive rate to $0.01/(0.01 + 0.99 \times 0.05) \approx 17\%$, so a prediction of 0.17 is an average ad.

In logit space the correction is a constant shift: $\text{logit}(p) = \text{logit}(q) + \log w$, here $\log 0.05 \approx -3.0$. That is why some teams simply add $\log w$ to the bias term.

**What goes wrong if you forget.** In a cost-per-click auction ranked by $\text{bid} \times \text{pCTR}$, a uniform 17-fold inflation does not change the ranking among CPC ads, but it breaks everything that compares pCTR to an absolute quantity:

- Mixed auctions: CPC ads (value $\text{bid} \times \text{pCTR}$) compete with CPM ads (value is the bid itself). Inflated pCTR makes CPC ads win slots they should lose, and with second-price pricing the charged CPC is computed from the next ad's eCPM divided by the winner's pCTR, so prices are wrong too.
- Reserve prices and quality thresholds tuned on absolute pCTR are effectively disabled.
- Budget pacing and advertiser forecasts ("you will get 10,000 clicks") are off by an order of magnitude.

**Caveats.** The derivation assumes negatives were sampled uniformly at random. If sampling is stratified (e.g. heavier downsampling for low-position impressions), the correction differs per stratum and must use each stratum's rate. And it assumes the model learned $q$ well; models with heavy regularisation or a different loss are rarely perfectly calibrated even on the sampled distribution. Always verify with a reliability diagram on unsampled held-out traffic, and apply a small isotonic or Platt layer after the analytic correction if needed.

</details>

**Follow-ups:**

- How does the correction change if positives were also downsampled?
- Why does the logit shift leave AUC unchanged but change log loss?
- If you train with a pairwise ranking loss instead of log loss, is there any analytic correction?

**Red flags:**

- Multiplies the prediction by $w$ (gives 0.0085, close here but wrong in general and at high $q$).
- Says calibration does not matter because ranking is unchanged.
- Never checks calibration on unsampled traffic.

#### Q31.6 — Adjusting a classifier for a change in prevalence
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** A spam classifier for search listings was trained and calibrated when 1% of new listings were spam. A spam wave has raised prevalence to about 5%, but the spammers' content looks the same as before. The model outputs 0.30 for a listing. What is the corrected probability, why does the threshold need to move, and how would you estimate the new prevalence without fresh labels?

**Listen for:**

- Identifies this as label (prior) shift: $p(x \mid y)$ fixed, $p(y)$ changed.
- Applies the Bayes odds correction correctly.
- Explains that a fixed threshold on the old scores now under-flags.
- Estimates the new prior with a confusion-matrix (black-box shift estimation) or EM approach.
- Notes when the assumption fails (adversaries change content, which is concept or covariate shift).

<details markdown="1">
<summary>Model answer</summary>

Under label shift, the class-conditional $p(x \mid y)$ is unchanged and only the prior $\pi = p(y=1)$ moves. A calibrated model gives $p_{\text{old}}(y=1 \mid x)$. By Bayes, posterior odds are prior odds times the likelihood ratio, and the likelihood ratio is unchanged, so

$$
\text{odds}_{\text{new}}(x) = \text{odds}_{\text{old}}(x)\cdot \frac{\pi_{\text{new}}/(1-\pi_{\text{new}})}{\pi_{\text{old}}/(1-\pi_{\text{old}})}.
$$

Numbers: the prior odds ratio is $(0.05/0.95)/(0.01/0.99) = 0.0526/0.0101 \approx 5.21$. The listing's old odds are $0.30/0.70 = 0.429$, new odds $0.429 \times 5.21 = 2.23$, so $p_{\text{new}} = 2.23/3.23 \approx 0.69$. A listing that looked "probably fine" is now probably spam.

**Thresholds.** If the action threshold was 0.5 on calibrated probability (cost-neutral), every listing with old score between roughly $0.16$ and $0.5$ should now be flagged: solve $\text{odds}_{\text{old}} \times 5.21 = 1$, giving $\text{odds}_{\text{old}} = 0.19$, $p_{\text{old}} \approx 0.16$. Keeping the old threshold silently lets through a large band of spam exactly when volume spikes. Equivalently, shift the logit by $\log 5.21 \approx 1.65$.

**Estimating $\pi_{\text{new}}$ without labels.** Two standard approaches:

- *Black-box shift estimation.* On old labelled validation data, compute the confusion matrix $C_{ij} = p_{\text{old}}(\hat{y}=i, y=j)$ of a fixed hard classifier. On new unlabelled data, measure the predicted-label distribution $\mu_i = p_{\text{new}}(\hat{y}=i)$. Under label shift, $\mu = C\,r$ where $r_j = p_{\text{new}}(y=j)/p_{\text{old}}(y=j)$; solve the small linear system $r = C^{-1}\mu$ and read off $\pi_{\text{new}} = r_1 \pi_{\text{old}}$. Works with any classifier, needs only that $C$ is invertible.
- *EM on posteriors (Saerens-style).* Iterate: adjust posteriors with the current prior estimate, set the new prior to the mean adjusted posterior, repeat until convergence. Needs a well-calibrated model.

Either gives a prevalence estimate within days of the wave starting; confirm with a small labelled sample stratified by score.

**When the assumption breaks.** The question stipulated that spam looks the same. In practice, waves often come with new templates, so $p(x \mid y)$ also shifts and the model's scores on the new spam are lower than they should be. Diagnostic: the score distribution for confirmed new spam (from a small labelled sample) should match that of old spam. If it does not, prior correction is insufficient and you need retraining on fresh examples, with the prior correction as a stopgap.

</details>

**Follow-ups:**

- How would you set the threshold if a false positive (removing a legitimate listing) costs ten times a false negative?
- Why does the EM approach fail if the model is overconfident?
- How would you detect label shift automatically in production?

**Red flags:**

- Retrains from scratch as the only answer.
- Keeps the threshold fixed because "the model has not changed".
- Cannot distinguish label shift from covariate or concept shift.

### Depth

#### Q31.7 — Derive the split conformal guarantee
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Derive the coverage guarantee of split conformal prediction. Then tell me exactly what it promises a single user who receives a prediction set, and what it does not.

**Listen for:**

- Exchangeability and the rank argument, with the $(n+1)$ correction
- Correct quantile index $\lceil (n+1)(1-\alpha) \rceil$
- Upper bound $1-\alpha+1/(n+1)$ without ties
- Marginal, not conditional; also marginal over the calibration draw
- Set size as the efficiency measure; remedies for conditional coverage

<details markdown="1">
<summary>Model answer</summary>

Setup: calibration scores $s_1,\dots,s_n$ and test score $s_{n+1}$, with $(x_i, y_i)$ for $i = 1..n+1$ exchangeable and the score function fixed (trained on separate data). Exchangeability implies the rank of $s_{n+1}$ among all $n+1$ scores is uniform on $\{1,\dots,n+1\}$ (break ties at random). Let $k = \lceil (n+1)(1-\alpha)\rceil$ and $\hat q = s_{(k)}$, the $k$-th smallest calibration score. The event $s_{n+1} \le s_{(k)}$ holds whenever the rank of $s_{n+1}$ among all $n+1$ scores is at most $k$, which has probability $k/(n+1)$. Hence

$$
P\big(y_{n+1} \in C(x_{n+1})\big) = P(s_{n+1} \le \hat q) \ge \frac{\lceil (n+1)(1-\alpha)\rceil}{n+1} \ge 1-\alpha,
$$

and with continuous scores (no ties) it is at most $\frac{k}{n+1} < 1 - \alpha + \frac{1}{n+1}$. If $k > n$ (for example $n = 9$, $\alpha = 0.05$), $\hat q = \infty$ and the set is everything: the method honestly refuses to promise coverage it cannot back.

What it promises: averaged over the random calibration set *and* over test points from the same distribution, at least $1-\alpha$ of sets contain the truth. For a fixed calibration set, coverage is random with a Beta distribution, $\text{Beta}(k, n+1-k)$; with $n = 1000$ and $\alpha = 0.1$ the realised coverage is within about $\pm 2$ percentage points with high probability, so use $n$ in the thousands.

What it does not promise: coverage for *this* user's $x$. A model can cover 99% of head queries and 60% of tail queries and still be "valid". Conditional coverage $P(y \in C(x) \mid x) \ge 1-\alpha$ is impossible distribution-free with finite sets in general (Vovk, 2012; Foygel Barber et al., 2021). Remedies: group-conditional (Mondrian) calibration for known slices, adaptive scores (APS, or normalised residuals $\lvert y - \hat\mu(x)\rvert/\hat\sigma(x)$ for regression) that make set size track difficulty, and conformalised quantile regression. And of course no guarantee under shift without reweighting or online adaptation.

</details>

**Follow-ups:**

- How does the guarantee change under known covariate shift? (Weighted conformal: weight calibration scores by $w(x_i)$ and the test point by $w(x_{n+1})$, take the weighted quantile.)
- Why does a better model give smaller sets but the same coverage? (Coverage is enforced by the quantile; model quality shows up in score separation.)
- Full conformal versus split? (Full uses all data but requires refitting per candidate label; jackknife+ and CV+ are middle grounds.)

**Red flags:**

- Uses the $(1-\alpha)$ empirical quantile without the finite-sample correction and cannot say why it matters.
- Says conformal guarantees 90% coverage for every input.

#### Q31.8 — Choosing a Bayesian approximation
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** You need epistemic uncertainty from a deep ranking model serving 200k queries per second at a 20 ms p99 budget. Compare MC dropout, deep ensembles, a Laplace approximation and a last-layer Bayesian head. Which would you ship and why?

**Listen for:**

- What each approximation captures (single mode versus multiple modes; representation versus head)
- Serving cost multipliers made concrete
- Empirical evidence that ensembles are strongest under shift
- A cost-aware choice, possibly distilling ensemble uncertainty or using last-layer methods

<details markdown="1">
<summary>Model answer</summary>

- **MC dropout**: $T$ stochastic passes (typically 10 to 50). Uncertainty magnitude is coupled to the dropout rate set for regularisation, and it underestimates uncertainty under shift. Many production rankers do not even use dropout. At $T = 10$ it is a 10x compute multiplier; not shippable here.
- **Deep ensembles**: $M$ independently trained members (3 to 5 is typical). Captures disagreement across modes of the loss landscape, which is why it is the most robust under dataset shift in the Ovadia et al. benchmark. Cost: $M\times$ training (and $M$ continuous training pipelines to keep fresh) and $M\times$ serving. Sharing embedding tables and ensembling only the dense tower cuts this, but members then share the representation's errors.
- **Laplace**: post hoc Gaussian at the MAP using GGN or Fisher curvature. Full-network Laplace needs Kronecker factorisation and the linearised predictive to work well; captures only local (single-mode) uncertainty. Last-layer Laplace is cheap and surprisingly competitive.
- **Last-layer Bayesian (neural linear)**: exact Gaussian over the final linear layer, $\operatorname{Var}[f(x)] = \phi(x)^\top A^{-1}\phi(x)$. With $d = 256$, that is a $256 \times 256$ matrix-vector product per candidate, about 65k multiply-adds, negligible next to the network. Updatable online with Sherman-Morrison rank-one updates. Misses uncertainty in $\phi$ itself: a novel item that maps onto a well-covered region of feature space looks certain.

What I would ship: last-layer Bayesian (or an epinet-style small head) in serving, because the decision that consumes the uncertainty (exploration bonus, bid shading) needs it per candidate at negligible cost. Offline, train a small deep ensemble as the reference and check that the cheap estimate ranks examples similarly (Spearman correlation of uncertainties, and whether high-uncertainty buckets have higher realised error). If the gap is large on cold-start slices, add features that make novelty visible to $\phi$ (item age, impression count), or distil ensemble variance into a dedicated head trained to predict the ensemble's disagreement.

</details>

**Follow-ups:**

- How do you evaluate uncertainty quality without ground truth uncertainty? (Error-uncertainty correlation, risk-coverage curves, NLL under shifted test sets, downstream bandit regret.)
- Why might a "multi-head ensemble" on a shared trunk underestimate epistemic uncertainty? (Shared representation errors; heads agree for shared reasons.)

**Red flags:**

- Proposes a 10-member ensemble at serving without discussing cost.
- Believes MC dropout gives a calibrated posterior.

#### Q31.9 — Importance weighting and effective sample size
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** We are launching search in a new market and only have training data from the existing market. A domain classifier separates the two with AUC 0.85. How would you use importance weighting, what is the variance cost, and when would you not bother?

**Listen for:**

- Density ratio from classifier odds, corrected for sample sizes
- Effective sample size formula and a worked number
- Clipping, tempering, self-normalisation; bias-variance trade-off
- Reweighting matters more for misspecified models and for evaluation than for well-specified high-capacity models
- If $p(y \mid x)$ differs (concept shift), weighting cannot help

<details markdown="1">
<summary>Model answer</summary>

Under covariate shift the target risk is $\mathbb{E}_s[w(x)\ell]$ with $w = p_t/p_s$. Train a domain classifier $c(x) = P(\text{target} \mid x)$ on pooled data, then

$$
\hat w(x) = \frac{c(x)}{1 - c(x)}\cdot\frac{n_s}{n_t}.
$$

Calibrate $c$ first (a miscalibrated classifier gives wrong ratios). AUC 0.85 means substantial but not total separation: many source points have small weight, a minority have large weights.

Variance cost: the weighted estimate behaves like an unweighted one with $n_{\text{eff}} = (\sum w)^2/\sum w^2$ samples. Worked example: 1M source rows; 90% have weight 0.3 and 10% have weight 7.3 (mean weight 1.0). Then $\sum w^2 / n = 0.9 \cdot 0.09 + 0.1 \cdot 53.3 \approx 5.41$, so $n_{\text{eff}} \approx n/5.41 \approx 185\text{k}$. The weighted model and weighted evaluation are effectively trained and measured on a fifth of the data, concentrated on the 100k source rows that look like the new market.

Mitigations: clip weights at a percentile (bias for variance), temper $w^\beta$ with $\beta$ around 0.5, self-normalise, and combine with whatever small labelled target sample exists (fine-tune, or use it to select $\beta$).

When not to bother: if the model is high capacity and well specified, the minimiser of the unweighted loss already approximates $p(y \mid x)$ in regions with source data, and weighting mainly adds variance; the real problem is target regions with no source support (weights infinite), where nothing but target data helps. Weighting is most valuable for **evaluation** (estimating target-market metrics from source labels) and for misspecified or capacity-limited models that must trade errors between regions. And if the markets differ in $p(y \mid x)$ (different intent for the same query string, different language nuance), it is concept shift and weighting is the wrong tool: collect target labels, even a few thousand judged queries, and invest there.

</details>

**Follow-ups:**

- How would you handle label shift instead? (BBSE to estimate target priors, then adjust logits by the log prior ratio.)
- How does this relate to off-policy evaluation? (Same estimator; the "domain" is the logging policy; see the inverse propensity estimators in [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).)

**Red flags:**

- Uses raw classifier probabilities as weights without the odds transform.
- Never mentions variance or support mismatch.

#### Q31.10 — OOD scores for a query classifier
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Our query-intent classifier routes queries to verticals. Write the max-softmax, energy and Mahalanobis OOD scores, and tell me which you would deploy to send unfamiliar queries to a generic fallback.

**Listen for:**

- Correct energy formula with logsumexp and sign convention
- Shared-covariance Mahalanobis on penultimate features, with shrinkage
- Threshold chosen on in-distribution data at a target TPR, evaluated with FPR at 95% TPR or AUROC on a curated OOD set
- Awareness that "OOD" in production is mostly new intents, which needs a curated or synthetic OOD validation set

<details markdown="1">
<summary>Model answer</summary>

```python
import torch

def msp_score(logits: torch.Tensor) -> torch.Tensor:
    # higher = more in-distribution
    return logits.softmax(-1).max(-1).values

def energy_score(logits: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    # energy E(x) = -T * logsumexp(f/T); return -E so higher = more in-distribution
    return T * torch.logsumexp(logits / T, dim=-1)

class Mahalanobis:
    def __init__(self, feats: torch.Tensor, labels: torch.Tensor, shrink: float = 1e-3):
        # feats: [N, d] penultimate features of in-distribution training data
        classes = labels.unique()
        self.mu = torch.stack([feats[labels == c].mean(0) for c in classes])  # [K, d]
        centered = feats - self.mu[torch.searchsorted(classes, labels)]
        cov = centered.T @ centered / feats.shape[0]
        cov = cov + shrink * torch.eye(cov.shape[0])
        self.prec = torch.linalg.inv(cov)

    def score(self, h: torch.Tensor) -> torch.Tensor:
        # negative min squared Mahalanobis distance; higher = more in-distribution
        diff = h[:, None, :] - self.mu[None, :, :]                # [B, K, d]
        d2 = torch.einsum("bkd,de,bke->bk", diff, self.prec, diff)
        return -d2.min(-1).values

def threshold_at_tpr(in_dist_scores: torch.Tensor, tpr: float = 0.95) -> float:
    return float(torch.quantile(in_dist_scores, 1 - tpr))
```

Why energy over MSP: the softmax normalisation discards the overall logit magnitude, which carries density information; two inputs with logits $(10, 0)$ and $(2, -8)$ have the same MSP but very different energies. Energy is a drop-in with the same cost and typically lowers FPR at 95% TPR noticeably on standard benchmarks.

Mahalanobis uses feature geometry rather than the classifier head, so it can flag inputs that land far from all class clusters even if the head happens to be confident. It needs the covariance to be well-conditioned (shrinkage), and works best with good pretrained encoders.

What I would deploy for query routing: Mahalanobis (or kNN distance) on the query encoder's embedding combined with energy, both thresholded on in-distribution validation at 95% TPR, evaluated on a curated set of genuinely novel intents collected from recent logs (queries from new product launches, new slang) plus synthetic gibberish and injection strings. The deciding metric is the business one: what fraction of fallback-routed queries would have been misrouted, and how much worse is the generic experience for the in-distribution queries wrongly sent there. Monitor the fallback rate as a shift signal.

</details>

**Follow-ups:**

- Your OOD detector flags 4% of queries after a launch, versus 1% before. Is that a detector problem or a model problem? (Inspect flagged queries; usually new intent, meaning retrain with new labels.)
- How does outlier exposure work? (Train with an auxiliary OOD set pushing low confidence or high energy; strong but sensitive to the choice of auxiliary data.)

**Red flags:**

- Gets the energy sign wrong and cannot reason about which direction is OOD.
- Evaluates OOD detection only on a toy far-OOD dataset unrelated to the product.

#### Q31.11 — Thompson sampling with a neural ranker
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** We want a principled exploration policy for new items in a deep recommendation ranker. Design Thompson sampling with neural uncertainty: where the posterior comes from, how it is sampled at serving time, and how you would know it works.

**Listen for:**

- Posterior approximations that fit serving: last-layer Bayesian, ensembles or bootstrapped heads, epinets
- Sample once per request or session for consistent joint predictions
- Prior choice and online updates for cold-start items
- Evaluation via long-term holdouts, not short-term CTR; budget for exploration cost

<details markdown="1">
<summary>Model answer</summary>

Posterior. Three viable options, in increasing cost:

1. **Last-layer Bayesian.** Keep the deep ranker as $\phi(x, i)$; maintain a Gaussian posterior $\mathcal{N}(\mu, \Sigma)$ over the final layer, updated from streaming feedback (Laplace-approximate logistic updates or Bayesian linear regression on the logit). For per-item uncertainty that the shared layer cannot express, add a per-item bias with its own Gaussian posterior whose variance shrinks with impressions: with prior variance $\sigma_0^2$ and roughly Fisher information $n\,p(1-p)$ after $n$ impressions, posterior variance on the logit is about $1/(\sigma_0^{-2} + n\,p(1-p))$.
2. **Bootstrapped heads.** $M$ heads on a shared trunk, each trained on a Poisson(1) bootstrap of the data stream (a per-example per-head mask). Sample a head per request.
3. **Epinet.** A small network taking the base features and an index $z$; train with randomised priors so joint predictions are coherent.

Serving. Sample $\tilde w$ (or $z$, or head index) once per request, score all candidates with it, rank by sampled score (or by sampled score inside the usual value model, for example sampled pCTR times bid). Sampling once per request keeps beliefs consistent across candidates; per-candidate independent samples behave like noise and over-explore lists. For sessions, consider sampling once per session so the user does not see incoherent pages.

Scope. Apply sampling only in the ranking stage with a cap on exploratory slots (for example at most 1 of the top 10 can be promoted by more than some margin by the sample), so worst-case quality loss is bounded. Cold-start items also need retrieval coverage; a ranker cannot explore what retrieval never returns.

Validation. Offline: replay or simulator regret curves, and calibration of the posterior (do 90% credible intervals for item CTR cover realised CTR 90% of the time after the fact?). Online: a long-running holdout without exploration; compare not only CTR in week one (exploration usually costs 0.5% to 2%) but catalogue coverage, new-item success rate, creator retention and engagement at week 8. The value of exploration is in the future, so short A/B tests systematically underrate it (see [Recommender systems end to end](./14_recommender_systems_end_to_end.md)).

</details>

**Follow-ups:**

- Why is Thompson often preferred to UCB in production? (Randomisation is robust to delayed feedback and batched updates; UCB is deterministic and all servers make the same choice between updates.)
- How do delayed conversions interact with the posterior? (Censored labels; model the delay or update only on matured windows.)
- What breaks if the posterior is overconfident? (Exploration stops early; items die before evidence accumulates.)

**Red flags:**

- Adds Gaussian noise of arbitrary scale to scores and calls it Thompson sampling.
- Evaluates exploration by next-day CTR alone.

#### Q31.12 — Conformalised quantile regression for delivery-time promises
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** A marketplace shows "arrives in 25-40 minutes" on every restaurant card in the ranked feed. Product wants the interval to contain the real delivery time 90% of the time, and to be narrow when the system is confident. Write conformalised quantile regression (CQR) for this, explain why plain split conformal on absolute residuals is worse here, and say how you keep coverage during a Friday-night surge.

**Listen for:**

- Trains lower and upper quantile models, then calibrates with a conformity score on a held-out set.
- Correct finite-sample quantile index $\lceil (n+1)(1-\alpha) \rceil$.
- Explains adaptivity: residual-based intervals have constant width, CQR widths vary with $x$.
- Knows coverage is marginal, not conditional; proposes per-segment (Mondrian) calibration for surge or city.
- Mentions adaptive conformal inference or a rolling calibration window for drift.

<details markdown="1">
<summary>Model answer</summary>

Split conformal with score $|y - \hat{y}(x)|$ gives intervals $\hat{y}(x) \pm \hat{q}$ of the same width everywhere. Delivery times are heteroscedastic: a café 1 km away at 3pm is predictable; a busy restaurant at 8pm on Friday in rain is not. Constant width is too wide for the first and still too narrow for the second, while hitting 90% only on average. CQR starts from quantile models that already adapt, then fixes their coverage.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

def fit_cqr(X_tr, y_tr, X_cal, y_cal, alpha=0.1):
    lo = HGB(loss="quantile", quantile=alpha / 2).fit(X_tr, y_tr)
    hi = HGB(loss="quantile", quantile=1 - alpha / 2).fit(X_tr, y_tr)
    q_lo, q_hi = lo.predict(X_cal), hi.predict(X_cal)
    # Positive when y falls outside the band, negative when inside.
    scores = np.maximum(q_lo - y_cal, y_cal - q_hi)
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    qhat = np.sort(scores)[min(k, n) - 1]
    return lo, hi, qhat

def predict_cqr(lo, hi, qhat, X):
    return lo.predict(X) - qhat, hi.predict(X) + qhat
```

The score $E_i = \max(\hat{q}_{\text{lo}}(x_i) - y_i,\; y_i - \hat{q}_{\text{hi}}(x_i))$ measures how far outside the raw band the truth fell. If the quantile models are already well calibrated, $\hat{q} \approx 0$; if they under-cover, $\hat{q} > 0$ widens the band uniformly; if they over-cover, $\hat{q} < 0$ shrinks it. By exchangeability of calibration and test points,

$$
\Pr\big(y \in [\hat{q}_{\text{lo}}(x) - \hat{q},\; \hat{q}_{\text{hi}}(x) + \hat{q}]\big) \ge 1 - \alpha,
$$

regardless of how good the quantile models are. Width still varies with $x$ because the base band does.

With $n = 5{,}000$ calibration orders and $\alpha = 0.1$, $k = \lceil 5001 \times 0.9 \rceil = 4501$, i.e. roughly the 90th percentile of scores.

**Marginal versus conditional.** The guarantee is averaged over all orders. A model could cover 97% of afternoon orders and 70% of surge orders and still report 90%. Customers who were promised 40 minutes on Friday night and waited 55 remember. Fix: Mondrian conformal, i.e. compute a separate $\hat{q}_g$ for each group $g$ (surge versus normal, city, weather), each with its own guarantee. Needs enough calibration points per group, a few hundred at least.

**Drift.** Exchangeability breaks when conditions change faster than the calibration set refreshes. Two layers:

- Rolling calibration: recompute $\hat{q}$ every hour from the last few thousand completed deliveries.
- Adaptive conformal inference: maintain a running $\alpha_t$ and update after each observed outcome, $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$, where $\text{err}_t = 1$ if the last order fell outside its interval. Misses push $\alpha_t$ down and widen intervals; long-run miss rate converges to $\alpha$ even under arbitrary drift. Choose $\gamma$ around 0.005 to 0.02; too large makes intervals jittery.

Outcomes arrive with a delay of 30-60 minutes, so ACI reacts with that lag; for known surges, feed the surge indicator into the quantile models and a Mondrian group, so you are not relying on feedback alone.

</details>

**Follow-ups:**

- Why does the quantile index use $n+1$ and not $n$?
- How would you communicate the interval if the lower bound is less informative to users than the upper?
- What happens to coverage if you use the same orders to train the quantile models and to calibrate?

**Red flags:**

- Uses the empirical 90th percentile of residuals on the training set.
- Claims the guarantee holds per restaurant or per time slot.
- Has no plan for drift beyond "retrain weekly".

#### Q31.13 — Drift monitors that cry wolf
`Level: Senior` · `Type: Debugging` · `Time: ~12 min`

**Ask:** Your team monitors 1,200 ranking features with a daily two-sample Kolmogorov-Smirnov test, comparing today's 50 million impressions to a 7-day reference, at $p < 0.01$. Every day about 400 features alert, on-call has stopped looking, and last month a genuinely broken feature (a join that started returning defaults for 8% of users) went unnoticed for nine days. Diagnose the monitoring design and redesign it.

**Listen for:**

- Recognises that with huge samples every tiny shift is significant; p-values measure sample size, not importance.
- Multiple-testing arithmetic: even with no shift, 12 false alarms a day at 0.01.
- Switches to effect-size metrics (PSI, Jensen-Shannon, Wasserstein, quantile shifts) with thresholds calibrated on historical variability.
- Adds targeted data-quality checks (null/default rate, cardinality, freshness) that would have caught the actual bug.
- Ranks alerts by model impact (feature importance, prediction shift) and routes them by owner.

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis 1: significance at scale.** The KS statistic's null standard error scales like $\sqrt{(n+m)/(nm)}$. With $n$ = 50 million and $m$ = 350 million, the critical value at $p = 0.01$ is around

$$
D_{\text{crit}} \approx 1.63\sqrt{\frac{n+m}{nm}} \approx 1.63 \times 1.5\times 10^{-4} \approx 2.4 \times 10^{-4}.
$$

A maximum CDF difference of 0.02%. Day-of-week effects, a marketing email or a small client release all exceed that. The test correctly says "the distributions are not identical", which was never in doubt. Real traffic is not i.i.d. either: impressions cluster by user and session, so the effective sample size is much smaller than 50 million and the nominal p-values are wildly overconfident.

**Diagnosis 2: multiplicity.** 1,200 tests at 0.01 give 12 false alarms a day even under no shift at all. Together with diagnosis 1 that is how you get 400.

**Diagnosis 3: wrong instrument for the failure.** The real bug replaced 8% of values with a default. On a feature with a wide distribution, this creates a spike at the default value. KS is sensitive to it, but the alert was drowned in 400 others. A simple "share of rows equal to the default or null" check would have jumped from about 0.5% to 8.5%, a 17-fold change, impossible to miss.

**Redesign.**

1. *Data-quality contracts first.* Per feature: null rate, default-value rate, distinct-count, min/max, freshness of the source table, join hit rate. Thresholds relative to a trailing baseline, e.g. alert if the default rate exceeds three times its 28-day p99. These catch most real incidents, which are pipeline bugs, not organic drift.
2. *Effect size, not p-value.* For distributional drift use PSI or Jensen-Shannon on fixed bins, or Wasserstein on standardised values. Calibrate each feature's threshold from its own history: compute the daily metric over the past 90 days against a same-weekday reference and alert above, say, the 99.5th percentile. This adapts to features that are naturally volatile.
3. *Seasonality-aware reference.* Compare Monday to previous Mondays, not to the last 7 days, or regress out day-of-week first.
4. *Impact weighting.* Multiply drift by feature importance (or measure directly: shift in model output distribution and in calibration on recent labelled data). A large drift in a feature with near-zero attribution is a ticket, not a page.
5. *Aggregate before paging.* Page on model-level symptoms (prediction mean shift, calibration ratio, online metric drop) and use feature-level drift to *explain* the page. Feature drift alone creates tickets ranked by impact score.
6. *Budget.* Target fewer than one page per week per model. Track precision of alerts (share that led to action) as a monitored metric of the monitoring system.

With this design, last month's bug fires the default-rate contract on day one and the calibration-ratio page within a day or two.

</details>

**Follow-ups:**

- How would you set thresholds for a brand-new feature with no history?
- What is the right way to monitor drift in a 256-dimensional embedding feature?
- How would you use a domain classifier (train to distinguish reference from current traffic) and what are its pitfalls?

**Red flags:**

- Proposes lowering the p-value threshold to $10^{-6}$ as the fix.
- Treats every distribution change as a problem regardless of model impact.
- Does not mention data-quality checks for nulls and defaults.

### Staff

#### Q31.14 — Continuous training without forgetting
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Our feed ranker has been warm-started hourly from the previous checkpoint for eighteen months. It still beats a from-scratch retrain on yesterday's data by a small margin, but new-item metrics are slowly declining and it seems to "forget" weekend behaviour by midweek. Diagnose and redesign the training regime.

**Listen for:**

- Two distinct pathologies: forgetting of periodic patterns, and loss of plasticity or vanishing effective learning rate
- Optimiser accumulator analysis (AdaGrad or FTRL sums growing without bound)
- Replay with a concrete mixing ratio; seasonal stratification
- Periodic from-scratch retrain, possibly distilled, with gates
- Separate learning rates for fast and slow parameters

<details markdown="1">
<summary>Model answer</summary>

Two problems that look like one.

**Forgetting weekend behaviour.** Each hourly increment trains only on the newest hour; after four weekdays the gradient signal has pushed shared parameters toward weekday behaviour. That is classic catastrophic forgetting on a periodic stream. Fixes: (1) **replay**: each incremental batch mixes in, say, 20% data sampled from the last 7 to 14 days, stratified by day of week and hour, so every update sees the full weekly cycle; (2) **features**: day-of-week and hour features crossed with key user and item features, so the model can represent the difference instead of oscillating between two solutions; (3) for the most periodic signals, a fast calibration layer per daypart.

**Declining new-item performance.** Likely loss of plasticity. Check the optimiser state: with AdaGrad-style accumulators, the effective learning rate for a parameter after $t$ updates is $\eta/\sqrt{\sum g^2}$; for dense weights and head embeddings touched every step for eighteen months, this has decayed by orders of magnitude. The model can barely move, so it fits new patterns only through new embedding rows, which get large updates but interact with a frozen dense network. Also check weight norms and the fraction of dead units in the MLP; both tend to grow over long non-stationary training.

Redesign:

- Optimiser: Adam or AdaGrad with decayed accumulators (exponential moving average, which is effectively RMSProp or Adam), constant base rate tuned for the incremental regime; reset or cap accumulators when changing data mixes.
- Parameter groups: embeddings and biases with higher rates; dense tower lower; calibration layer updated most frequently.
- Monthly **from-scratch retrain** on 60 to 90 days with seasonal replay, optionally distilled from the current incremental model on recent data to avoid regressions, then resume warm-starting from the new checkpoint. Shrink-and-perturb is a cheaper alternative to full reset.
- **Gates**: before each push, evaluate on the last hour and on a frozen "weekend" and "new item" slice; block pushes that regress slices even if global log loss improves.
- **Measurement**: track new-item log loss and CTR as a first-class metric, and run a standing comparison between the incremental model and a fresh-from-scratch baseline trained on the same window so drift in the gap is visible.

</details>

**Follow-ups:**

- Would you use EWC here? (Mostly not. Sparse embeddings and a desire to partially forget make Fisher penalties awkward; replay and distillation are more robust. The intuition, penalise moving confident parameters, still guides parameter-group learning rates.)
- How large should the replay fraction be? (Tune: too little forgets, too much slows adaptation; measure on lagged slices.)
- What is the risk of the distillation step? (Inheriting the incremental model's biases; keep a hard-label term.)

**Red flags:**

- Proposes "retrain from scratch every hour" without cost or freshness analysis.
- Does not consider the optimiser state at all.

#### Q31.15 — Quantify staleness versus freshness
`Level: Staff` · `Type: Math` · `Time: ~15 min`

**Ask:** Leadership asks whether moving our ads CTR model from daily to hourly refresh is worth it. Retraining infra costs scale roughly linearly with frequency. How do you answer with numbers?

**Listen for:**

- Measure the decay curve empirically with a backtest of model age versus loss
- Convert loss to business value via an established log-loss-to-revenue elasticity from past experiments
- Optimal interval from a cost model; square-root law
- Decompose what goes stale (new ads and embeddings versus dense weights) and propose a hybrid

<details markdown="1">
<summary>Model answer</summary>

Step 1, measure decay. Freeze models trained up to day $D$ and evaluate them on hours $D+1 \dots D+72$, alongside a model refreshed every hour. Repeat across a few weeks to average out events. Plot relative normalised cross-entropy versus age. Typical shape: steep for the first few hours (new ads, new campaigns, budget exhaustion), then a slow linear drift. Break it down by slice: new ads (age below 24 hours) usually account for most of the gap.

Step 2, translate to money. Use the historical relationship between offline NE improvement and online revenue from past launches (for example, 0.1% NE improvement has averaged 0.3% revenue in this system, with a confidence interval). Suppose daily refresh means average model age 12 hours plus 4 hours of pipeline latency, and the decay curve says hourly refresh (average age 0.5 hours plus 1 hour latency) would reduce NE by 0.15% averaged over traffic. That maps to around 0.45% revenue.

Step 3, cost model. If daily costs $c$ per retrain and value decays at rate $a$, the average cost rate is $c/T + aT/2$ with optimum $T^* = \sqrt{2c/a}$. Plug in: if a retrain costs the equivalent of 2,000 dollars of compute and engineering-on-call burden, and each additional hour of model age costs 100 dollars of revenue per hour of serving, then $T^* = \sqrt{2 \cdot 2000 / 100} \approx 6.3$ hours. The decay is not linear, so evaluate $J(T)$ numerically on the measured curve, but the square-root intuition says the answer is rarely "maximally fresh" or "daily".

Step 4, hybrid. Most staleness lives in parameters that are cheap to update: new-ad ID embeddings, per-campaign biases, the calibration layer. Update those online every few minutes; refresh the dense network every few hours; retrain from scratch weekly. This usually captures most of the hourly-refresh value at a fraction of the cost.

Step 5, risk. Faster refresh means less time for validation gates and more exposure to poisoned or broken data. Budget for automated gates and rollback; the cost model should include expected incident cost.

</details>

**Follow-ups:**

- Your backtest shows a model aged 6 hours beats a 1-hour-old model on some hours. Why? (Noise, label delay making recent training data incomplete, or a bad batch; check label maturation.)
- How does conversion delay change the picture for a CVR model? (Fresh data has censored labels; freshness gains are partly illusory without delay modelling; see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md).)

**Red flags:**

- Answers "fresher is always better".
- Has no way to convert offline loss into value.

#### Q31.16 — The calibration incident
`Level: Staff` · `Type: Debugging` · `Time: ~20 min`

**Ask:** On the Monday after Black Friday, the ads calibration ratio (predicted clicks over actual clicks) is 1.25 globally, 1.6 on mobile app placements and 1.02 on desktop search. Advertisers are complaining about overspend. The model code did not change. Walk me through your investigation and remediation.

**Listen for:**

- Systematic decomposition by slice and time, and by pipeline component
- Hypotheses covering sampling-rate changes, label delay or logging, prior shift after the holiday, feature freshness, and the calibration layer itself
- Knowledge of the downsampling correction and the prior-shift logit adjustment
- Immediate mitigation separate from root-cause fix
- Prevention: per-slice calibration monitors, fast recalibration, holiday playbooks

<details markdown="1">
<summary>Model answer</summary>

Triage first. A ratio of 1.25 means the model predicts 25% more clicks than happen; in a pay-per-click auction with eCPM ranking, that inflates the ranking scores and pacing estimates, and with any CPM or oCPM pricing it overcharges. Mitigation now: apply a temporary multiplicative correction per placement (an intercept shift in logit space fitted on the last few hours), which is monotone, so it does not change within-slice rankings, and alert billing. Then root-cause.

Hypotheses, ordered by prior probability:

1. **Prior shift after the event.** Over the holiday, CTR was elevated (high intent, deals); the continuously trained model and especially the calibration layer absorbed a higher base rate. On Monday, intent drops back and the model lags. Signature: overprediction decaying over hours to days, stronger on placements with bigger holiday lift (app shopping placements). Fix: logit shift by the log of the prior odds ratio, $\log\frac{\pi_t/(1-\pi_t)}{\pi_s/(1-\pi_s)}$, estimated from the last few hours; faster calibration refresh.
2. **Sampling-rate change.** Someone raised negative downsampling (from keeping 10% to 5% of negatives) to fit holiday volume into training budget, and the serving correction $p = q/(q + (1-q)/w)$ still uses $w = 0.1$. Signature: a step change at a deploy time, uniform in logit space across slices with the changed rate. Check the training config history.
3. **Label pipeline.** Click logging loss on the mobile app (a new SDK release, a deduplication bug, a bot-filter update that now filters more real clicks). The model is right; the denominator is wrong. Signature: placement-specific, step change aligned with a client release; compare with independent click counts from billing or the client.
4. **Feature staleness or skew.** A real-time feature (recent CTR of the ad) stopped updating, so serving sees holiday-era values. Signature: specific to ads with large recent-CTR changes; training-serving skew monitor on that feature.
5. **Composition shift with miscalibrated slices.** Traffic mix shifted toward segments where the model was already overpredicting. Signature: within-segment calibration unchanged, aggregate changed.

The mobile 1.6 versus desktop 1.02 split argues for 1, 3 or 4 rather than 2 (unless sampling is per placement). I would plot the ratio per placement per hour across the week, overlay deploys and client releases, and compare model-predicted clicks with billing-side click counts.

Prevention: per-slice calibration monitors (placement, device, advertiser vertical, bid bucket) with alerts on the ratio leaving 0.9 to 1.1 for more than an hour; a calibration layer refitted every 15 to 60 minutes on matured labels; config assertions that bind the sampling rate in training metadata to the serving correction; a holiday playbook (shorter calibration windows, staffed on-call, pre-computed seasonal priors from last year).

</details>

**Follow-ups:**

- Why not just refit isotonic regression hourly on everything? (Label delay makes the latest hour look under-clicked; flat steps create ties; per-slice data is thin. Prefer parametric intercept shifts with maturity-aware windows.)
- How do you make advertisers whole? (Billing-side credits based on the corrected model; a finance and trust problem, not only ML.)

**Red flags:**

- Retrains the model as the first action.
- Does not separate mitigation from root cause.

#### Q31.17 — Group DRO for tail segments
`Level: Staff` · `Type: Math` · `Time: ~15 min`

**Ask:** New users and small markets have much worse ranking quality than head users. A colleague proposes group DRO over (market, user tenure) groups. Explain the objective and update rule, when it helps, and when it backfires.

**Listen for:**

- Minimax objective over groups and the exponentiated-gradient weight update
- Need for regularisation in overparameterised models
- Distinguishing irreducible (aleatoric) from reducible group error
- Alternatives: reweighting, group-specific capacity, data collection
- Measuring the trade-off on average metrics

<details markdown="1">
<summary>Model answer</summary>

Objective: $\min_\theta \max_{q \in \Delta_G} \sum_g q_g R_g(\theta)$, which equals minimising the worst group risk. Online algorithm (Sagawa et al., 2020): each step, compute minibatch group losses $\hat R_g$, update $q_g \propto q_g \exp(\eta_q \hat R_g)$, then take a gradient step on $\sum_g q_g \hat R_g$. Groups with persistently high loss gain weight until the model attends to them.

When it helps: groups are known, the worst-group error is reducible (the model underfits them because they are rare in the data), and the model has the capacity to improve them without hurting others much. Example: 12 markets where the three smallest have twice the loss due to under-representation.

When it backfires:

1. **Irreducible noise.** New users have higher loss partly because there is little history to predict from; that is aleatoric given the features. DRO will push weight to them indefinitely, degrading head users to buy tiny gains. Fix: optimise excess loss relative to a per-group reference (for example the loss of a group-specific model or a held-out estimate of achievable loss), or cap $q$.
2. **Overparameterisation.** If the model fits training data of every group nearly perfectly, training group losses are all small and DRO does nothing; generalisation gaps differ by group. Sagawa et al. found strong L2 or early stopping necessary.
3. **Noisy group losses.** Small groups give noisy $\hat R_g$; use larger $\eta_q$ carefully or smoothed estimates.
4. **Metric misalignment.** Log loss per group is not the product metric; worst-group log loss may not translate to worst-group engagement.

Practical sequence: first quantify the gap decomposition (is it data volume, features, or noise?), try cheaper levers (upweight by $n_g^{-\beta}$, group-specific features and towers, better cold-start features from [User modeling and embeddings](./13_user_modeling_and_embeddings.md)), then group DRO with excess-loss and regularisation, judged on a Pareto chart of average versus worst-group online metrics.

</details>

**Follow-ups:**

- What if groups are unknown? (CVaR DRO, or JTT-style: train once, upweight the examples it got wrong.)
- How does DRO relate to fairness constraints? (Worst-group optimisation is one fairness notion; it is not equal treatment.)

**Red flags:**

- Thinks DRO is free improvement on every group.
- Cannot distinguish group loss due to noise from group loss due to under-fitting.

#### Q31.18 — Conformal retrieval depth under drift
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** Our RAG system passes a fixed top 10 passages to the LLM. Some queries need 2, some need 30. Use conformal ideas to choose a per-query depth that includes an answer-bearing passage with 90% probability, and keep the guarantee meaningful as the corpus and queries drift.

**Listen for:**

- Formulate as risk control over a threshold on calibrated retriever or reranker scores
- Calibration set of queries with known answer-bearing passages
- Finite-sample correction and monotone loss
- Adaptive conformal update for drift with a concrete step size
- Cost control: cap depth, report set-size distribution

<details markdown="1">
<summary>Model answer</summary>

Define, for threshold $\lambda$, the retrieved set $C_\lambda(x) = \{d : s(x,d) \ge \lambda\}$ (with a minimum of 1 and maximum of, say, 50), and loss $L(\lambda) = 1$ if no answer-bearing passage is in $C_\lambda(x)$. $L$ is non-increasing as $\lambda$ decreases (bigger sets), bounded by $B = 1$. On $n$ calibration queries with labelled answer passages, pick the largest $\lambda$ such that

$$
\frac{n}{n+1}\hat R_n(\lambda) + \frac{1}{n+1} \le 0.1.
$$

Conformal risk control then gives $\mathbb{E}[L] \le 0.1$ for an exchangeable new query. Equivalently, with score $s_i$ equal to the score of the best answer-bearing passage for query $i$, set $\lambda$ to the $\lfloor \alpha(n+1) \rfloor$-th smallest $s_i$: split conformal on "how low did we have to go". The cap at 50 makes queries whose answer is deeper count as failures, which the calibration already accounts for if applied consistently.

Scores: use the reranker score made comparable across queries (calibrated per query class), because a single global threshold on raw dot products is poorly matched to query difficulty. The set size then adapts: easy navigational queries get 2 passages, ambiguous ones get 30. Report the set-size distribution; that is the efficiency cost in LLM tokens.

Drift: the corpus updates and query mix changes, so exchangeability with last month's calibration set fails. Two layers: (1) refresh the calibration set continuously from a labelled stream (LLM-judged answer presence, spot-checked by humans); (2) adaptive conformal on the miscoverage level, $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$, where $\text{err}_t$ comes from delayed judgments on sampled traffic. With $\gamma = 0.005$ and a few thousand judged queries per day, the level adapts over days without wild swings; ACI's long-run guarantee holds for arbitrary sequences but says nothing about any particular week, so monitor rolling coverage.

Caveat: the guarantee is about the passage being in the context, not about the LLM using it; answer correctness needs its own measurement.

</details>

**Follow-ups:**

- How do you get labels for "answer-bearing" cheaply? (Extractive QA or LLM judge with audits; label noise biases coverage.)
- Can you control recall at 5 relevant documents rather than one? (Yes, any monotone bounded loss, such as 1 minus recall.)

**Red flags:**

- Picks a threshold on the training set and calls it conformal.
- Ignores that scores must be comparable across queries.

#### Q31.19 — Robustness to spam and adversaries
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A wave of LLM-generated product listings is gaming our marketplace search ranker: they stuff attributes, mimic top sellers' titles and buy early clicks. How do you make the ranking stack robust, and how does continual learning interact with the adversary?

**Listen for:**

- Threat model: what the adversary controls and what is costly for them to fake
- Robust features, rate-limited feedback, ensembles of detectors
- Adversarial training data pipeline with fast turnaround; poisoning risk in continual training
- Measuring robustness: red-team sets, attack success rate, false positive cost on honest sellers

<details markdown="1">
<summary>Model answer</summary>

Threat model: the adversary controls listing text, images, price, and some engagement (purchased clicks, fake reviews), and can probe the ranker by observing positions. They do not cheaply control account age, verified payment history, return and complaint rates, fulfilment performance, or genuine long-term buyer engagement.

Defences in layers:

1. **Feature robustness.** Down-weight features the adversary controls cheaply (text similarity to the query beyond saturation, raw early CTR) and add costly signals (seller tenure, dispute rate, repeat-buyer rate). Cap the influence of any single signal through monotone constraints or saturation. Use semantic relevance (cross-encoder) rather than lexical overlap so stuffing gains little.
2. **Feedback hygiene.** Engagement features computed from de-duplicated, bot-filtered, per-user-capped interactions; delayed by a short window so purchased bursts can be filtered before they enter training. This is the most important defence for a continually trained ranker, because purchased clicks are training data: without hygiene, the adversary is poisoning the model directly.
3. **Detection models**: an independent spam classifier (text generation detectors, near-duplicate clustering across sellers, graph features linking accounts) whose output is a demotion feature or a filter. Use several independently trained detectors; adversaries optimise against what they can observe.
4. **Probing resistance**: small randomisation in positions for low-trust listings and rate limits on new listing creation make black-box optimisation slow.
5. **Fast loop**: caught spam becomes labelled training data within hours; continual training of the detector with replay of older attack types so it does not forget last month's pattern.

Measurement: a red-team set refreshed monthly; attack success rate (share of adversarial listings reaching top 10 for target queries); and the false-positive cost, honest new sellers demoted, which matters because overly aggressive defences kill marketplace growth. Report both on a curve.

</details>

**Follow-ups:**

- Could adversarial training in the embedding space (gradient perturbations) help? (Marginally; real attacks are discrete and semantic, so data-driven red-teaming dominates.)
- How do you prevent the detector itself from being poisoned? (Labels from trusted reviewers; audit samples; separate training data provenance.)

**Red flags:**

- Treats it as a pure classification problem without a threat model.
- Ignores that engagement-based continual learning is a poisoning channel.

#### Q31.20 — Continual training of a two-tower model without breaking the index
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** You move a two-tower retrieval model from weekly retraining to hourly incremental updates. Recall@500 for fresh items goes up, but overall recall drops 6% and slowly recovers each week when the full item index is re-embedded. Explain the symptom and design a continual-training scheme that keeps query and item embeddings compatible, with rough costs for re-embedding 500 million items.

**Listen for:**

- Diagnoses embedding-space drift: the query tower updates hourly while most item vectors in the ANN index are from an older model version.
- Quantifies re-embedding cost and why it cannot be hourly for the whole corpus.
- Proposes compatibility techniques: backward-compatible training loss, freezing or slowing the item tower, anchoring regularisation, versioned indexes.
- Includes monitoring for compatibility (cross-version recall), not only absolute recall.
- Considers forgetting: replay of older interactions.

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis.** Retrieval scores $s(q, d) = \langle f_\theta(q), g_\phi(d) \rangle$ only make sense if $f$ and $g$ come from the same training state. Hourly updates move both towers. Query embeddings are computed online with the newest $\theta$, but items in the ANN index were embedded with $\phi$ from up to a week ago, except new items, which get fresh vectors. Fresh items therefore live in the "current" space and are preferentially retrieved, while the bulk of the corpus drifts out of alignment. The weekly full re-embed restores alignment, then drift accumulates again: a sawtooth.

**Re-embedding cost.** 500 million items, a 100M-parameter item tower, about $2 \times 10^8$ FLOPs per item (2 FLOPs per parameter for a short text and some features): $10^{17}$ FLOPs. On accelerators sustaining around $10^{14}$ useful FLOP/s each, that is $10^3$ accelerator-seconds of pure compute, but realistically I/O, feature fetching and index rebuild dominate: rebuilding an IVF-PQ or graph index over 500M vectors takes hours on a sizeable cluster. Daily is feasible; hourly is not, and also churns every downstream cache.

**Design options, roughly in order of preference.**

1. *Asymmetric update rates.* Freeze or slowly update the item tower; update the query tower and lightweight item-side features hourly. Since items are re-embedded only daily or weekly, train the query tower against the *served* item embeddings, i.e. keep $\phi$ fixed between full rebuilds. Fresh items use the same frozen $\phi$, so all items share one space. You lose some item-side freshness, recovered by ID-free content features and a fast-updating ranking stage downstream.

2. *Backward-compatible training.* When you do update the item tower, add a compatibility loss so new item embeddings work with old query embeddings and vice versa:

$$
\mathcal{L} = \mathcal{L}_{\text{new}}(f_{\theta'}, g_{\phi'}) + \lambda\,\mathcal{L}_{\text{contrast}}(f_{\theta'}, g_{\phi_{\text{old}}}),
$$

   so the new query tower still retrieves correctly against the old index. This lets you roll out query-tower updates before the index rebuild finishes, and backfill items incrementally.

3. *Anchoring.* Penalise movement of item embeddings, $\mu \lVert g_{\phi'}(d) - g_{\phi}(d) \rVert^2$ on a sample of items, which bounds drift between rebuilds.

4. *Versioned index.* Build the new index in shadow, switch queries atomically once complete. Hard requirement for any change in dimension or architecture.

**Forgetting.** Hourly incremental training on recent data drifts towards trending items and recent user behaviour. Mix in a replay buffer of older interactions (e.g. 20-30% of each batch sampled from the last 30 days) and evaluate on a fixed long-horizon slice.

**Monitoring.** Track recall of the current query tower against the current served index (not against freshly embedded items), stratified by item embedding age. A healthy system shows flat recall across embedding age; the sawtooth shows as declining recall for older item vectors. Alert on the slope.

The thing nobody tells you: the most common version of this bug is not hourly training at all, but a single model push where the query tower deployed hours before the index rebuild finished. Make "query tower version must match index version, or be declared compatible" a deployment-time check.

</details>

**Follow-ups:**

- How would you handle a change in embedding dimension from 128 to 256?
- Does product quantisation make compatibility easier or harder?
- How would you test backward compatibility offline before rollout?

**Red flags:**

- Proposes re-embedding the entire corpus hourly without any cost estimate.
- Monitors only aggregate recall and so misses the age-stratified drift.
- Treats fresh-item recall gains as proof the system is healthy.

#### Q31.21 — Graceful degradation when a feature service fails
`Level: Staff` · `Type: Design | Debugging` · `Time: ~15 min`

**Ask:** At 14:05 the user-embedding feature service started timing out for 30% of requests; the ranking server substituted zeros. Revenue on affected requests fell 22%, much more than the 4% drop you measured when that feature group was ablated offline. Explain the discrepancy, and design the model and serving stack so that a partial feature outage costs close to the ablation number rather than five times it.

**Listen for:**

- Explains that zero is an out-of-distribution value, not "missing": the model never saw it in training and extrapolates badly.
- Distinguishes ablation (retrained without the feature) from removal at inference time.
- Proposes training with feature dropout and an explicit missing indicator or learned default embedding.
- Suggests fallback values (cached last-known embedding, segment-average embedding) and per-group fallback models.
- Adds degradation testing in CI and runtime guards on prediction distribution and calibration.

<details markdown="1">
<summary>Model answer</summary>

**Why 22% and not 4%.** The offline ablation retrained a model without user embeddings, so the remaining features learned to compensate. In production, the deployed model expects a user embedding with a particular distribution (non-zero norm, typical directions). A zero vector is far from anything seen in training; through the MLP and feature crosses, it produces arbitrary shifts in logits. Typically predictions collapse towards a narrow band, often systematically mis-calibrated, so the ranking is close to random and pCTR-dependent ad pricing is wrong. That is a covariate shift created by the serving stack itself. A second effect: if zero embeddings correlate with a specific dot-product value in a two-tower or attention block, some items get a large spurious boost.

**Model-side fixes.**

1. *Train with feature-group dropout.* For each training example, with probability $p$ (e.g. 5-10%) replace the entire user-embedding group with a learned "missing" embedding $e_{\varnothing}$ and set a binary indicator feature. The model learns a sensible conditional $p(y \mid x_{\text{rest}}, \text{missing})$, approximately the ablation model, inside the same network. Cost: a small drop in full-feature accuracy, typically within noise at $p \le 0.1$.
2. *Use the learned missing value at serving.* The server must send the same sentinel used in training, never a hand-written zero. Make this a contract in the feature specification, not a code path.
3. *Calibrate per missingness pattern.* Calibration layer conditioned on the missing indicator, so the downstream auction gets correct probabilities when features are absent.

**Serving-side fixes.**

1. *Stale over missing.* Cache last-known embeddings in a local store with a TTL of hours; a day-old user embedding is far better than none. Only fall back to the learned missing value on cache miss.
2. *Hedged requests and timeouts.* Feature fetches should have a budget with a hedge to a replica before declaring failure.
3. *Fallback model.* For outages of critical groups, route to a smaller model trained without that group; keep it warm and evaluated.
4. *Runtime guards.* Monitor the share of requests with each missing pattern and the prediction distribution per pattern. Alert if the missing share exceeds 1% or if mean pCTR shifts by more than a few percent.

**Testing.** Add degradation tests to the model release gate: evaluate offline with each major feature group removed at inference (using the serving path's actual fallback values), and require that the drop is within some multiple, e.g. 1.5 times, of the retrained ablation drop. Run periodic chaos tests in production on 0.1% of traffic.

**Back-of-envelope value.** If the service has three such incidents a year affecting 30% of traffic for two hours, the excess loss of 18 points versus the ablation number on 30% of two hours of revenue is about $0.18 \times 0.3 \times 6/8{,}760 \approx 0.004\%$ of annual revenue. Small on average, but each incident is a visible, executive-level event, and the same fix protects against the much more common silent partial failure (2% of requests with missing features for weeks), which costs far more in aggregate.

</details>

**Follow-ups:**

- How does feature dropout interact with feature importance analysis?
- Would you use a cached embedding for a user who has changed behaviour sharply in the last hour?
- How would you detect a silent partial failure where the feature service returns stale data instead of timing out?

**Red flags:**

- Treats zero-filling as neutral.
- Relies on offline ablation numbers to predict outage cost.
- Proposes only infra reliability fixes and nothing in the model.

### Principal

#### Q31.22 — Abstention policy for an LLM answer surface
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** We are putting a generated answer above search results for a hundred million daily users. Legal wants "no wrong answers on health and finance"; product wants high answer coverage. Design the uncertainty and abstention strategy, including which signals, how thresholds are set, and how it evolves over two years.

**Listen for:**

- Selective prediction framing with risk-coverage curves per domain and explicit risk targets
- Combination of signals: retrieval confidence, semantic entropy, verbalised confidence, task-specific verifiers
- Threshold setting with guarantees (conformal risk control on risk at chosen coverage) and per-domain budgets
- Fallback ladder rather than binary answer or nothing
- Organisational: risk owners, labelled evaluation streams, model upgrades invalidating thresholds

<details markdown="1">
<summary>Model answer</summary>

**Frame.** This is selective prediction with domain-specific risk budgets. "No wrong answers" is not achievable; translate it into an explicit target with legal: for example, at most 0.5% materially incorrect answers among shown answers in health and finance, 2% elsewhere, measured on a defined, audited sample. Then maximise coverage subject to that. Without an explicit number the system will either never ship or ship with an unowned risk.

**Signals** (combined by a small learned selector trained on judged answers):

1. Retrieval evidence: calibrated reranker relevance of the top passages, agreement between independent sources, source authority for the vertical. In health and finance, no authoritative source means no answer, regardless of the LLM.
2. Generation consistency: semantic entropy over 5 to 10 samples (clustered by entailment); cheaper proxy, agreement between two samples, for the common case. Use the expensive signal only on queries that pass cheaper gates, to keep cost bounded.
3. Grounding verification: an NLI or attribution model checking that each claim is entailed by cited passages.
4. Verbalised confidence and P(True): weak alone and often overconfident after RLHF; useful as features after recalibration.
5. Query-level priors: classifier for sensitive intents, query ambiguity, recency need (news), and OOD score of the query embedding.

**Thresholds.** For each domain, collect a judged calibration set, compute the selector's risk-coverage curve, and choose the threshold with conformal risk control so that the expected error rate among answered queries stays below the target with finite-sample correction (Learn-then-Test style procedures control risk with high probability rather than in expectation; prefer those for legal targets). Recalibrate after every model, retriever or prompt change: thresholds do not transfer across versions, which needs to be in the launch checklist.

**Fallback ladder:** full answer; answer with stronger hedging and prominent citations; extractive snippet from the top authoritative source; no answer, organic results only. Each step has its own risk profile, so coverage of "some help" can stay high while generated-claim risk stays low.

**Two-year evolution.** Year 1: conservative thresholds, heavy human evaluation (thousands of judged answers per week, stratified by domain), monitoring of rolling error rate with adaptive conformal adjustment and a kill switch per domain. Year 2: train domain-specific verifiers on accumulated judgments, distil semantic entropy into a single-pass uncertainty head to cut cost, expand coverage domain by domain as measured risk allows. Organisationally: a named risk owner per domain who signs off thresholds, an evaluation team independent of the model team, and incident review for every high-severity wrong answer with taxonomy (retrieval miss, hallucination, outdated source).

</details>

**Follow-ups:**

- Coverage drops from 60% to 35% after an LLM upgrade with better benchmark scores. Why? (The selector was calibrated on the old model's signal distribution; the new model is more confident and differently distributed; recalibrate before concluding anything.)
- How do you handle questions where the truth changes (election results, prices)? (Recency classifier, source freshness constraints, and higher abstention until sources update.)

**Red flags:**

- Relies solely on token log-probabilities or verbalised confidence.
- Treats thresholds as set once and forgotten.

#### Q31.23 — Post-mortem: a year of silent decay
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** You join an org whose recommendation stack is continuously trained. Over twelve months the online metric slowly declined by 4%, but every weekly launch was positive in A/B. Nobody can explain it. How do you investigate, and what do you change structurally?

**Listen for:**

- The "every launch positive, sum negative" paradox: novelty effects, metric drift, interactions, feedback loops, baseline decay
- Distinguish environmental decline (shift, competition, seasonality) from system decline (plasticity loss, feedback loop narrowing, stale components)
- Long-term holdouts and from-scratch reference models as structural controls
- Organisational changes: ownership of system health metrics, launch accounting

<details markdown="1">
<summary>Model answer</summary>

**Investigation.**

1. **Is the decline real and attributable?** Compare with external baselines: market-level engagement, seasonality from prior years, traffic mix changes (a growing share of new users from a new market lowers the average with no system fault). Decompose the 4% into mix and within-segment change. If within-segment metrics are flat, it is composition, not decay.
2. **Launch accounting.** Sum of A/B wins versus realised trend. Positive-but-illusory wins come from novelty effects (short tests), metric gaming (each launch optimises a proxy that drifts from the north star), interference between experiments, and winner's curse (selecting on noisy positive estimates inflates them; with 50 launches at true effect zero and p below 0.05, some will "win"). Re-run a sample of launches as reverse holdouts.
3. **System decay hypotheses.** (a) Plasticity loss in the continuously trained ranker (optimiser accumulators, dead units); test by training from scratch on the last 90 days and comparing offline and in a small online test. (b) Feedback-loop narrowing: the model trains on its own exposure, content diversity and catalogue coverage shrink, users' interest exploration decays; check coverage and diversity trends and the performance of a uniformly-randomised exploration slice. (c) Stale components: an embedding model or retrieval index refreshed annually while the ranker updates hourly; mismatch grows. (d) Calibration drift between cascade stages, making the multi-objective blend silently re-weight.
4. **Long-term holdout.** If one exists (a slice on a year-old stack), it answers the question directly. If not, its absence is the first structural finding.

**Structural changes.**

- A permanent long-term holdout (1% to 2% of users) on a frozen or slowly updated stack, plus a holdback of each half-year's launches, to measure cumulative value.
- A from-scratch reference model trained monthly as a plasticity control; alert when it beats production.
- A small exploration slice with randomised ranking to provide unbiased data and measure feedback-loop effects.
- System-health metrics with an owner: catalogue coverage, new-item success, diversity, calibration per stage, model age per component.
- Launch criteria that include longer tests or novelty-corrected estimates, and a shrinkage prior on effect sizes when summing launches.

The meta-lesson: continuous training plus weekly local A/B optimisation is a hill-climber on a moving, self-influenced landscape; without fixed reference points, it can drift downhill with every step looking uphill.

</details>

**Follow-ups:**

- The from-scratch model is 1.5% better offline but loses online. Why? (Offline data was generated by the production model; exposure bias favours the incumbent; it also lacks warm embedding state for long-tail items.)
- How much does a 2% long-term holdout cost, and how do you justify it? (Forgone launch gains on 2% of traffic, versus the ability to detect multi-percent cumulative decay.)

**Red flags:**

- Assumes A/B results compose additively.
- Proposes only a technical fix without structural controls.

#### Q31.24 — An uncertainty and shift platform for the company
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Forty model teams (search, feeds, ads, fraud, LLM features) each have ad hoc drift dashboards and calibration scripts. Incidents keep recurring. Propose a three-year strategy for a shared uncertainty, calibration and shift platform. What do you build, what do you buy, what do you mandate, and how do you show it is working?

**Listen for:**

- Separation of generic infrastructure (monitoring, calibration service, holdouts) from team-specific judgement (thresholds, actions)
- Alerting economics: precision of alerts, impact-calibrated thresholds, routing
- A small set of mandated contracts (calibration ratio per slice for any probability consumed downstream, model age, sampling metadata)
- Build versus buy reasoning tied to scale and integration with the feature store
- Success metrics: incident rate and time-to-detect, not dashboard count

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis first.** Classify the last two years of incidents: in most organisations the majority are pipeline shifts (feature semantics, logging, sampling config), then calibration breaks in cascades and auctions, then genuine statistical shift, then adversarial. That ordering should drive investment; a fancy MMD service solves the smallest bucket.

**Year 1: contracts and the boring layer.**

- Mandate metadata contracts: every model artefact carries its training window, sampling rates, label definitions and calibration map; serving refuses to load a model whose sampling metadata does not match its correction. This removes a whole class of incidents.
- Shared monitoring built on the feature store and prediction logs: per-feature null rates, range checks, PSI on top features, score distribution drift, and calibration ratio per declared slice once labels mature. Buy or adopt an existing observability stack for storage and alert routing; build the ML-specific computations, because they need joins to labels, slices and model metadata that vendors rarely handle at this scale.
- Alerting economics: each alert has an owner and a measured precision; thresholds are tuned on replayed historical incidents so that, say, at least half of pages correspond to real impact. Anything below that is a dashboard, not a page.

**Year 2: shared services.**

- A calibration service: fast-refresh intercept and piecewise-linear calibration per slice, owned centrally, consumed by ads, feeds and fraud. Calibration between cascade stages and in auctions is a cross-team contract; centralising it ends the "each team has its own calibration script" pattern.
- Long-term holdouts and from-scratch reference models as platform features rather than team heroics.
- An evaluation harness for uncertainty: shifted test sets (time-split, new-market, new-item), risk-coverage curves for any selective system, coverage tracking for conformal sets.

**Year 3: decision-grade uncertainty.**

- Epistemic uncertainty heads (last-layer or epinet) as a standard option in the training framework, consumed by exploration, bidding and abstention.
- Adaptive conformal and risk-control libraries with audited guarantees for LLM abstention and safety-critical classifiers.
- Automated mitigations for well-understood failure modes (prior-shift intercept correction, rollback on calibration break), with humans for the rest.

**Proof it works:** incidents per quarter by category, median time-to-detect and time-to-mitigate, revenue at risk from calibration breaks, page precision, and adoption (share of production models under contract). Expect the first year to *increase* detected incidents; frame that up front with leadership.

What not to do: a mandated universal drift score for every feature with a fixed threshold, which produces thousands of alerts, trains teams to ignore pages, and collapses trust in the platform within a quarter.

</details>

**Follow-ups:**

- A team argues their fraud model must stay off the central calibration service. When do you grant the exception? (Adversarial setting with different latency and secrecy needs; grant with contract-level monitoring still mandatory.)
- How do you fund it? (Attribute avoided incident cost from the post-mortem history; start with the highest-revenue consumers such as ads.)

**Red flags:**

- Proposes one statistical test for everything.
- No measure of success beyond adoption.

#### Q31.25 — Keeping an LLM-based ranker current: retrain, refresh or retrieve?
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Your search stack now uses a fine-tuned 8B-parameter LLM for query understanding and a distilled cross-encoder for ranking. Both have a knowledge cutoff. Product catalogues, slang, events and entity names change daily. Leadership asks for a two-to-three-year plan for keeping these models current. Lay out the options, their costs, the risks of each, and what you would commit to.

**Listen for:**

- Separates kinds of staleness: factual or entity knowledge, linguistic drift, behavioural (click) patterns, and policy changes.
- Matches mechanisms to each: retrieval or tool access for facts, periodic continual pre-training or fine-tuning for language, frequent light updates for the ranker head.
- Quantifies cost and cadence; understands forgetting and regression risk of continual fine-tuning.
- Proposes evaluation infrastructure: time-sliced test sets, freshness probes, regression suites.
- Makes the decision reversible and tied to measurable staleness cost.

<details markdown="1">
<summary>Model answer</summary>

**Decompose staleness.** "The model is out of date" bundles four problems with different half-lives:

1. *Entities and facts* (new products, brands, people, events): change daily. Weights are the wrong place to store these.
2. *Language* (new slang, new query patterns, new product categories): drift over months.
3. *Behaviour* (what users click for a query): shifts weekly, seasonally.
4. *Policy* (what is allowed, sponsored rules): changes on business decisions, needs to be instant.

**Mechanisms.**

- *Facts: retrieval and tools, not weights.* Give the query-understanding model retrieval over a continuously updated entity store and catalogue at inference time. The model learns to use context; the store is updated in minutes. Cost: added latency, typically 10-30 ms with a fast entity index, and context tokens. This is the highest-leverage bet and the one I would commit to first.
- *Language: periodic continual pre-training or fine-tuning.* Every quarter, fine-tune on recent query logs and catalogue text mixed with a replay set from earlier periods (30-50%) to control forgetting. Rough cost for an 8B model on, say, 20 billion tokens: $6 \times 8\times10^9 \times 2\times10^{10} \approx 10^{21}$ FLOPs, several hundred to a few thousand accelerator-hours depending on utilisation, small relative to the serving bill. The real cost is evaluation and safe rollout.
- *Behaviour: frequent light updates to small components.* Keep the large model mostly frozen; update ranker heads, adapters (LoRA) or the distilled cross-encoder daily or weekly from fresh interactions. Adapters are cheap to train, cheap to roll back and can be versioned per market.
- *Policy: rules and prompts, outside the model.* Never wait for a retrain to change policy.

**Risks.**

- Continual fine-tuning causes regressions on old behaviour and drift in calibration of scores consumed downstream. Mitigate with replay, regression suites on fixed historical slices, and recalibration after each update.
- Distillation chains (LLM to cross-encoder to cheaper ranker) multiply staleness: refresh the teacher, then re-distil, otherwise the student inherits old knowledge for months.
- Retrieval-augmented models can be poisoned through the entity store; treat it as an attack surface with provenance and moderation.

**Evaluation.** Build time-sliced test sets: queries from each month, labelled, and a "freshness probe" set of queries about entities introduced after the model's cutoff. Track quality on the newest slice as a first-class metric. The gap between the newest and the oldest slices is your staleness cost, measurable in revenue via the ranker's metric sensitivity. This number drives the refresh cadence: refresh when the expected gain exceeds training, evaluation and rollout cost.

**Commitment.** Year one: retrieval over a live entity store for query understanding, adapter-based weekly updates for ranking, time-sliced evaluation. Year two: quarterly continual pre-training with replay, automated re-distillation pipeline, calibration checks gated in release. Year three: re-evaluate whether a smaller, retrieval-heavy model can replace the 8B model, since the trend is towards smaller models with better tool use. Keep each layer swappable; the base model will probably change twice in that period.

</details>

**Follow-ups:**

- How would you measure forgetting in a production ranker, not just on benchmarks?
- What would make you choose full retraining from a new base model instead of continual fine-tuning?
- How do you keep adapters for 40 markets from becoming an unmaintainable fleet?

**Red flags:**

- Proposes daily full fine-tuning of the LLM to keep facts current.
- Treats all staleness as one problem with one fix.
- No evaluation strategy for freshness beyond aggregate offline metrics.

#### Q31.26 — Calibration as a contract across an ads marketplace
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** In your ads platform, pCTR and pCVR from six modelling teams feed the auction, budget pacing, advertiser forecasting and auto-bidding. Each team "owns calibration" for its model, and over the past year three incidents came from one model's miscalibration silently shifting spend across the others. Propose how calibration should be owned, specified, measured and enforced across the organisation, and what you would stop doing.

**Listen for:**

- Recognises calibration as an interface contract between systems, not a model-quality nicety.
- Specifies calibration precisely: by slice, at what granularity, with what tolerance and against what labels (including delayed conversions).
- Proposes a central, shared calibration layer and monitoring with automatic guards, while modelling teams own discrimination.
- Addresses incentives: teams optimise AUC or offline loss and are not accountable for spend shifts.
- Considers advertiser trust, auto-bidding feedback loops, and regulatory or contractual exposure.

<details markdown="1">
<summary>Model answer</summary>

**Reframe.** In an auction, bids are values times probabilities. If one model over-predicts by 10%, its ads win more auctions and pay prices computed from other models' predictions; auto-bidders then adapt bids to the observed cost per conversion, propagating the error into the next day's bids. Calibration is therefore the *API contract* between modelling and the marketplace. Contracts need a spec, an owner and enforcement, not good intentions.

**The specification.** For each prediction type:

- Target: calibration ratio $\sum \hat{p} / \sum y$ within $[0.97, 1.03]$ over a rolling 24-hour window, overall and on a defined set of slices (advertiser vertical, ad format, placement, country, new versus established advertiser), each with minimum volume so the ratio is estimable.
- Label definition: for conversions, the attribution window and how delayed labels are handled (estimate with a delay model or compare on matured cohorts only).
- Finer granularity: a reliability-diagram metric (binned ECE on log-odds bins) to catch models that are right on average but wrong in the tails, which is where high bids live.

**Ownership split.**

- *Modelling teams* own ranking quality (discrimination) and must ship models that are approximately calibrated at launch.
- *A central marketplace-quality team* owns a shared calibration service: a final per-slice recalibration layer (isotonic or Platt in log-odds, hierarchical across slices to stabilise small ones), retrained hourly on matured labels, applied to every model's output before the auction. It also owns monitoring and the authority to roll back.

This separation is deliberate. Modelling teams iterate faster when they need not hand-tune calibration, and the marketplace gets one consistent mechanism with one on-call.

**Enforcement.**

- Launch gate: a new model must pass calibration on a holdout with the shared layer applied, and be A/B tested with spend-shift metrics (share of spend moving across models, advertisers' cost per conversion) as guardrails, not only revenue.
- Runtime guard: if a slice's calibration ratio leaves tolerance for more than an hour, auto-apply a correction factor and page; beyond a hard limit, fall back to the previous model version.
- Post-incident review on spend shifts above a threshold, with the calibration service included in the review scope.

**Incentives.** Put calibration and spend-stability metrics in each modelling team's goals alongside AUC and revenue. Publish a monthly marketplace health report with per-model calibration and the dollar-equivalent impact of miscalibration (estimated as excess spend shift), so the cost is visible.

**Stop doing.** Stop letting each team run bespoke calibration code inside its model; stop evaluating models on offline log loss on downsampled data without the analytic correction; stop launching on revenue lift alone, since a miscalibrated model can raise short-term revenue by overcharging advertisers, which surfaces months later as churn of advertisers.

**Advertiser trust.** Advertisers experience miscalibration as unpredictable cost per acquisition. A stable, audited calibration contract is part of the product, and for large accounts it can become a stated commitment with reporting.

</details>

**Follow-ups:**

- How do you calibrate pCVR when conversion labels arrive up to 30 days late?
- What happens when the central calibration layer itself has a bug, and how do you guard against it?
- How do you allocate the cost of a calibration incident between teams?

**Red flags:**

- Leaves calibration entirely to individual model teams with no shared monitoring.
- Measures calibration only globally.
- Treats a revenue increase from a new model as sufficient evidence of quality.

## Case study / design exercise

**Prompt (40 minutes).** You own the conversion-rate model for a performance ads platform: 2 billion daily impressions, 30 million daily clicks, conversions arriving with a median delay of 9 hours and a long tail to 7 days. The model is continuously trained from the previous checkpoint every hour, with negatives downsampled to 10%. Predictions feed bidding (oCPA) directly, so calibration errors translate one-to-one into advertiser overspend or underdelivery. Three problems keep recurring: (1) calibration breaks around holidays and large sales events; (2) new advertisers (about 8% of spend, under 7 days old) get poor delivery; (3) quarterly, a from-scratch retrain is needed because the incremental model "stops improving". Design the uncertainty, calibration and continual learning strategy.

**Constraints and numbers.** Serving budget allows at most 15% extra compute per prediction. Advertisers tolerate calibration error within 10% at campaign level over a day. Engineering capacity: one team of six for two quarters.

**Expected phases.**

1. Clarify: which slices must be calibrated (campaign, placement, conversion type), label maturation handling, how bidding consumes the prediction and its uncertainty.
2. Calibration architecture: delay-aware labels, correction for downsampling, fast calibration layer, monitoring.
3. Continual learning: replay, optimiser and plasticity, periodic retrains, gates.
4. Cold start: epistemic uncertainty for new advertisers and its use in bidding and exploration.
5. Event handling: seasonal playbook and shift detection.
6. Evaluation and rollout.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Calibration | Downsampling correction, per-slice calibration layer, label-delay handling, monitors | Calibration as a contract with bidding; automated intercept correction with guardrails; advertiser remediation process |
| Continual learning | Replay, optimiser state analysis, scheduled from-scratch retrains with gates | Plasticity diagnostics, parameter-group design, reference models and long-term holdouts as standing controls |
| Uncertainty | Epistemic estimate for new advertisers via last-layer or count-based posteriors | Uncertainty consumed in bidding and exploration with explicit cost-benefit and advertiser-growth metrics |
| Shift and events | Holiday features, calibration refresh, PSI and score-drift monitors | Prior-shift estimation from early signals, pre-event playbooks, impact-calibrated alerting |
| Evaluation | Time-split offline evaluation, per-slice calibration ratio | Backtests of decay curves, cost model for refresh cadence, long-term advertiser outcomes |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Labels and delay.** Conversions are censored: an hour-old click with no conversion is not yet a negative. Options: train only on clicks whose attribution window has matured (fresh data lost), or model delay explicitly (a delayed feedback model jointly estimating conversion probability and delay distribution), or use importance-weighted fake negatives that are corrected when the conversion arrives. Pick a delay model plus a short matured-window calibration check; see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md).

**Calibration stack.** (1) Downsampling correction $p = q/(q + (1-q)/w)$ with $w$ read from model metadata, never from config. (2) A calibration layer: per (placement, conversion type) intercept and slope, plus a piecewise-linear map, refitted every 30 minutes on clicks old enough that 80% of their conversions have arrived, with the delay distribution used to adjust for the remaining 20%. (3) Campaign-level monitor of predicted versus realised conversions over rolling 24 hours, alert outside 0.9 to 1.1 for large campaigns, with automatic intercept correction bounded to plus or minus 20% and a human page beyond.

**Continual learning.** Hourly warm start retained for freshness. Replay of 20% data from the last 28 days stratified by day of week. Optimiser with exponentially decayed second moments; embeddings at higher learning rate. Monthly from-scratch retrain on 90 days (plus last year's equivalent window before major events), distilled from the incremental model, gated on time-split slices including new advertisers; promote only if it beats incumbent on matured labels. Track dead-unit fraction and weight norms as plasticity diagnostics; if the reference model beats incumbent by more than a set margin, promote early.

**New advertisers.** Per-advertiser logit bias with Gaussian posterior (variance shrinking with conversions observed), plus a last-layer Bayesian head; the extra compute is a few hundred multiply-adds. In bidding, use the posterior mean for pricing (keeps calibration) and a capped Thompson-style sample for an exploration budget (for example up to 5% of new-advertiser impressions), so uncertainty creates delivery without systematic overspend. Measure 30-day new-advertiser retention and spend, not only CVR.

**Events.** Calendar features and days-to-event; a pre-event playbook: shorter calibration windows, pre-computed prior multipliers from last year's event (applied as initial intercept shifts and validated hourly), frozen risky launches, staffed on-call. Post-event: expect a prior swing back; ramp the intercept down rather than waiting for the hourly model.

**Rollout.** Ship calibration monitors and metadata contracts first (week 2), calibration service next (month 2), replay and optimiser changes behind A/B (month 3), uncertainty-aware exploration with a long-term holdout (quarter 2). Success: calibration incidents per quarter, new-advertiser delivery and retention, removal of emergency retrains.

</details>

## Rapid-fire round

1. Does temperature scaling change AUC?
2. Which is proper: Brier, accuracy, AUC, log loss?
3. Split conformal with $n = 19$ calibration points and $\alpha = 0.05$: which calibration score is the threshold?
4. What does PSI of 0.3 on the model score usually mean?
5. Effective sample size of weights $(1, 1, 1, 1, 6)$?
6. Why is max softmax probability weak for OOD?
7. One-line intuition for EWC?
8. Negative sampling rate 0.05 and model output 0.5: what is the calibrated probability?
9. What is the epistemic term in the entropy decomposition?
10. Why sample once per request in neural Thompson sampling?
11. Optimal retrain interval with cost 800 and linear decay rate 4 per hour squared?
12. What does semantic entropy cluster on?
13. Name two reasons a group DRO model might not improve the worst group.
14. Why do AdaGrad-trained continuous models stop learning?
15. Is conformal coverage conditional on $x$?

<details markdown="1">
<summary>Answers</summary>

1. No. Dividing logits by a positive scalar preserves order.
2. Brier and log loss are strictly proper; accuracy and AUC are not proper.
3. $\lceil 20 \cdot 0.95 \rceil = 19$, so the largest of the 19 scores; with $n = 18$ the threshold would be infinite.
4. A significant shift by the conventional rule of thumb (above 0.25); investigate, but judge by impact, not by the number alone.
5. $(\sum w)^2/\sum w^2 = 100/40 = 2.5$.
6. Softmax discards logit magnitude and ReLU networks are overconfident far from data; it measures only the head's relative preference.
7. Bayesian updating with the old posterior as a Gaussian prior: moving a parameter costs in proportion to how well old data determined it (Fisher information).
8. $0.5/(0.5 + 0.5/0.05) = 0.5/10.5 \approx 0.048$.
9. Mutual information between label and parameters, $\mathcal{I}(y;\theta \mid x)$: disagreement among plausible models.
10. To keep joint predictions consistent across candidates so exploration commits to a hypothesis instead of adding per-item noise.
11. $T^* = \sqrt{2 \cdot 800/4} = 20$ hours.
12. Meaning: sampled answers grouped by bidirectional entailment, so paraphrases count as one answer.
13. Overparameterisation drives all group training losses to near zero; the worst group's loss is irreducible noise; noisy group loss estimates.
14. Per-coordinate accumulated squared gradients grow without bound, so effective learning rates decay toward zero; plasticity loss compounds it.
15. No, marginal over $x$ and the calibration draw; group-conditional variants give per-slice coverage.

</details>

## Preparation notes for candidates

- Be able to write, from memory and in under five minutes each: the entropy decomposition, the Brier properness derivation, the split conformal proof, the ESS formula, the energy score, the EWC penalty, the downsampling correction and the square-root retraining law. Interviewers at this level use these as fast filters.
- Build one small project end to end: train a classifier on a time-split dataset, fit temperature scaling, build a three-member ensemble, measure calibration and OOD detection on the later period, add split conformal sets and watch coverage break under drift, then fix it with adaptive conformal. Seeing coverage collapse on real drift teaches more than any paper.
- For ranking and ads, practise the calibration incident story. Most Staff interviews in ads include a version of Q31.16; the winning answers separate mitigation from root cause and know the closed-form corrections.
- Know what each guarantee does not cover: conformal is marginal, temperature scaling does not transfer under shift, ensembles share trunk errors, DRO chases noise. Precision about limits is the clearest Staff signal in this area.
- For continual learning, think in terms of optimiser state and plasticity, not just "forgetting"; production rankers fail more often by losing the ability to learn than by forgetting.
- For LLM uncertainty, have an opinion on verbalised confidence versus sampling-based measures and their costs, and be able to design a fallback ladder.
- Related chapters: [Production ML systems](./22_production_ml_systems.md) for monitoring and training-serving skew, [CTR prediction](./11_ctr_prediction.md) for calibration in ads, [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md) for long-term holdouts, and [Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md) for the testing machinery behind drift detectors.

## Further reading

- Gal and Ghahramani, 2016, *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning* — the MC dropout argument and its variational interpretation.
- Lakshminarayanan, Pritzel and Blundell, 2017, *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles* — the baseline every uncertainty method must beat.
- Ovadia et al., 2019, *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift* — the benchmark showing calibration degrades under shift and ensembles hold up best.
- Daxberger et al., 2021, *Laplace Redux: Effortless Bayesian Deep Learning* — practical Laplace approximations, including last-layer variants.
- Osband et al., 2023, *Epistemic Neural Networks* — joint predictions, epinets and why marginal calibration is not enough for decisions.
- Riquelme, Tucker and Snoek, 2018, *Deep Bayesian Bandits Showdown* — empirical comparison of posterior approximations for Thompson sampling; neural linear holds up.
- Guo et al., 2017, *On Calibration of Modern Neural Networks* — temperature scaling and the overconfidence of modern networks.
- Gneiting and Raftery, 2007, *Strictly Proper Scoring Rules, Prediction, and Estimation* — the theory of proper scoring rules.
- Angelopoulos and Bates, 2021, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* — the best entry point, with code.
- Gibbs and Candès, 2021, *Adaptive Conformal Inference Under Distribution Shift* — the online miscoverage update and its guarantee.
- Angelopoulos et al., 2022, *Conformal Risk Control* — extending conformal from coverage to monotone losses such as retrieval recall.
- Lipton, Wang and Smola, 2018, *Detecting and Correcting for Label Shift with Black Box Predictors* — BBSE.
- Rabanser, Günnemann and Lipton, 2019, *Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift* — which detectors actually work.
- Gretton et al., 2012, *A Kernel Two-Sample Test* — MMD.
- Liu et al., 2020, *Energy-based Out-of-distribution Detection*; Lee et al., 2018, *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks* — energy and Mahalanobis OOD scores.
- Kirkpatrick et al., 2017, *Overcoming Catastrophic Forgetting in Neural Networks* — EWC.
- Dohare et al., 2024, *Loss of Plasticity in Deep Continual Learning* — why long-running training stops learning, and remedies.
- Sagawa et al., 2020, *Distributionally Robust Neural Networks for Group Shifts* — group DRO and the role of regularisation.
- Kuhn, Gal and Farquhar, 2023, *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation* — semantic entropy for LLMs.
- McMahan et al., 2013, *Ad Click Prediction: a View from the Trenches* — FTRL, calibration and continuous training in a production ads system.
