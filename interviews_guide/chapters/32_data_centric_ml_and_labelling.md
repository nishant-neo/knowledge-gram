---
title: "32 - Data-centric ML and Labelling"
tags: [interviews, data-centric-ml, labelling, label-noise, weak-supervision, active-learning, synthetic-data, data-quality, privacy]
---

# 32. Data-centric ML and labelling

[Contents](../README.md) | [Previous: Uncertainty, robustness and continual learning](./31_uncertainty_robustness_and_continual_learning.md) | [Next: Responsible AI, fairness and LLM security](./33_responsible_ai_fairness_and_llm_security.md)

> *The model is a compiler; the dataset is the program. Most teams spend their careers tuning the compiler.*

## Why this matters at Staff and Principal level

In mature search, recommendation and ads systems, architecture changes buy a few tenths of a percent and take quarters. Fixing what the model is trained on (which clicks count as positives, which negatives are false, which annotator pool drifted, which pipeline silently started dropping a country) routinely buys more, faster. The thing nobody tells you early on is that most "model regressions" you will investigate in a career are data regressions wearing a model costume. A Staff engineer is expected to see the dataset as an engineered artefact with a specification, owners, tests, versions and a budget, not as a given.

This area tests whether a candidate can reason quantitatively about the training signal itself: how noisy labels bias the estimator and how to correct for it, how agreement between humans bounds achievable offline metrics, what a labelling programme costs per useful bit of information, when an LLM can replace a human judge and how you would prove it, and how synthetic data and model-generated feedback loops can quietly poison the well. At Principal level it becomes an organisational and economic question: who owns ground truth, how the company buys, builds or synthesises labels for years, how consent and deletion propagate into trained models, and how to keep a data flywheel from turning into a feedback loop.

Where senior candidates plateau: they treat labels as truth, quote "garbage in, garbage out" without being able to measure the garbage, run active learning and then evaluate on the actively selected set, report kappa without knowing what chance agreement is under skewed prevalence, and think deduplication is `DISTINCT`. They know cleanlab exists but cannot say what the confident joint estimates. They propose "use GPT to label it" with no calibration plan, no cost model and no answer for what happens when the judge and the student share the same blind spot.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Label noise | Knows labels are noisy; cleans by hand | Derives forward and backward correction; uses confident learning and robust losses with judgement | Sets quality targets per label source tied to metric ceilings and business risk |
| Annotation | Writes guidelines; computes accuracy against gold | Designs gold, adjudication, agreement metrics, Dawid-Skene, throughput and cost model | Runs a multi-year ground-truth strategy: vendors, in-house experts, LLM judges, budgets |
| Scaling labels | Uses one source | Weak supervision, active learning, LLM labelling with calibration, distillation | Builds a data flywheel with exploration, provenance and collapse safeguards |
| Data quality | Ad hoc checks | Data contracts, validation, versioning, lineage, dedup at scale | Organisational contracts and ownership; incident and post-mortem culture for data |
| Governance | Aware of PII | Minimisation, retention, de-identification in labelling | Consent, deletion and unlearning policy across models; regulatory posture |

## Primer: what you must own

This primer covers the data side of machine learning: where labels come from, how wrong they are, how to fix or tolerate that, how to label more cheaply with humans, rules and LLMs, and how to curate, value, mix, sample, govern and protect the data that models learn from. It is organised roughly in the order a dataset is built: first the argument for caring about data at all, then label sources and label noise, then the ways of producing labels, then curation and selection, and finally the governance and privacy rules that wrap everything. Each section opens with the idea in one sentence, builds intuition with a small worked example, and only then gives the formulas, with every symbol defined.

### 1. The case for data over models, with evidence

**The idea in one sentence.** "Data beats models" is a slogan; the defensible version is that the *marginal* value of better or more data is often higher than the marginal value of modelling work, and you should measure which is true for your system rather than assume it.

**Building intuition.** Imagine two teams with the same budget. One tunes architectures for a month; the other fixes the 5% of labels that are wrong and adds a missing slice of data. Which wins depends on where the system sits on its learning curve. If the model is starved of data, the data team wins easily. If the model already has billions of examples, the extra data barely registers, and the modelling team wins. The Staff-level skill is to tell these situations apart with evidence.

Four bodies of evidence support taking data seriously.

1. **Scaling curves.** Banko and Brill (2001) showed that for confusable-word disambiguation (choosing between words like "their" and "there"), the worst learner with a billion words beat the best learner with a million. Sun et al. (2017) found vision performance grows roughly logarithmically in dataset size up to 300M images. LLM scaling laws (Kaplan et al., 2020; Hoffmann et al., 2022) make data a first-class axis: for a fixed compute budget, the compute-optimal model trains on roughly 20 tokens per parameter, so many earlier models were data-starved, not capacity-starved. For example, a 10B-parameter model is compute-optimal at about 200B training tokens.
2. **Quality beats quantity at the margin.** Deduplicating web corpora improves LLM perplexity and reduces memorisation (Lee et al., 2022). Small, carefully curated instruction sets rival much larger noisy ones for alignment (Zhou et al., 2023, LIMA). Heavily filtered "textbook quality" code data lets small models punch above their size (Gunasekar et al., 2023). These results are real but contested at the edges; the honest summary is that quality filtering shifts the scaling curve, it does not repeal it.
3. **Label errors bound measurement.** Northcutt et al. (2021) estimated an average of about 3% label errors across ten popular benchmark test sets, enough to reorder model rankings. If the eval set is noisy, the "model improvement" you are chasing may be below the noise floor of the ruler.
4. **Production post-mortems.** Sambasivan et al. (2021) documented "data cascades": compounding, delayed failures from undervalued data work, present in the large majority of the high-stakes projects studied.

**Where the slogan fails.** In a well-instrumented CTR (click-through rate) system with billions of examples, the marginal example is nearly worthless, and architecture (feature interactions, sequence modelling) and objective design dominate.

**Measuring it: the learning curve.** The Staff-level answer is "measure the marginal value of data versus the marginal value of modelling work for this system". The usual tool is a learning curve: train on 1/8, 1/4, 1/2 and all of the data, record the error at each size, and fit

$$
\text{err}(n) \approx a + b\, n^{-\alpha}.
$$

Here $n$ is the number of training examples, $a$ is the irreducible error (the floor the curve approaches as data grows without limit), $b$ is a scale constant, and $\alpha > 0$ is how fast extra data helps.

**A worked example.** Suppose the fit gives $a = 0.06$, $\alpha = 0.5$, and at today's $n = 1$ million examples the data-dependent term $b\, n^{-\alpha}$ equals 0.04, so error is 0.10. Doubling the data multiplies that term by $2^{-0.5} \approx 0.71$, giving $0.04 \times 0.71 \approx 0.028$ and a total error of about 0.088. That is a 12% relative improvement, probably worth collecting. If instead the term were 0.004, doubling would save only about 0.001: the curve is flat and more of the same data is pointless.

The decision rule: if $b n^{-\alpha}$ is still large relative to $a$ at current $n$, more data of the same kind helps; if the curve is flat, you need *different* data (new label sources, new slices, cleaner labels) or a better model. The irreducible term $a$ contains label noise: no amount of data removes it.

The diagram below turns the learning-curve reading into a decision.

```mermaid
flowchart TD
    A[Train on 1/8, 1/4, 1/2, all data] --> B[Fit error curve]
    B --> C{Data term still large vs floor}
    C -->|yes| D[Collect more data of the same kind]
    C -->|no| E{Floor dominated by label noise}
    E -->|yes| F[Clean labels or add better label source]
    E -->|no| G[New slices, new signals or better model]
```

**Why it matters in practice.** In an interview, "data beats models" with no qualification sounds junior. "Here is how I would measure whether data or modelling is the bottleneck, and here is what I would do in each case" sounds senior.

### 2. Label sources and their biases

**The idea in one sentence.** Every label source measures something slightly different from what you actually want, and each one distorts it in a characteristic, predictable way.

**Building intuition.** A "label" is never ground truth handed down from above. A click says "this user, shown this item in this slot, tapped it". A star rating says "this user, who chose to rate, picked four stars on their personal scale". A human judgment says "this contractor, reading our guideline, thought it relevant". Knowing each source's distortion is how you decide which to trust for which job.

| Source | Strengths | Characteristic biases |
|---|---|---|
| Implicit feedback (clicks, dwell, purchases, skips) | Free, massive, fresh, reflects real users | Position and presentation bias, selection bias (only shown items get labels), popularity feedback loops, bots, delayed conversions, clickbait |
| Explicit ratings (stars, thumbs) | Direct preference statement | Self-selection (extremes rate), scale use differs by user and culture, sparse, social desirability |
| Expert or crowd human judgments | Controlled, can target any slice, can label unexposed items | Guideline ambiguity, annotator drift, fatigue, cultural mismatch, expensive, slow, judges are not the user |
| LLM judgments | Cheap, fast, consistent, scalable to any slice | Systematic and correlated errors, verbosity and position bias, knowledge cut-off, self-preference, prompt sensitivity |
| Synthetic data (generated queries, items, dialogues) | Unlimited coverage of rare intents | Distribution mismatch, low diversity, inherits generator errors, collapse under recursion |

**Implicit feedback depends on the previous model.** Implicit feedback measures *what users did given what we showed*, which is a function of the previous model. Clicks conflate relevance with exposure. Under the **examination hypothesis** (a user clicks only if they both look at a result and find it relevant):

$$
P(\text{click} \mid q, d, k) = P(\text{examined} \mid k)\, P(\text{relevant} \mid q, d).
$$

Here $q$ is the query, $d$ the document, and $k$ the position it was shown in. The first factor depends only on position; the second only on the query-document pair.

**A worked example.** Suppose position 1 is examined 90% of the time and position 5 only 30%. Document A, at position 1, is relevant with probability 0.5; document B, at position 5, with probability 0.8. Expected click rates are $0.9 \times 0.5 = 0.45$ for A and $0.3 \times 0.8 = 0.24$ for B. The less relevant document gets almost twice the clicks. A model trained on raw clicks learns position as relevance, and then keeps ranking A first, which generates more clicks for A: a feedback loop (see [Learning to rank](./10_learning_to_rank.md)).

The loop is shown below.

```mermaid
flowchart LR
    A[Current model ranks items] --> B[Users see top positions more]
    B --> C[Top items collect more clicks]
    C --> D[Clicks logged as labels]
    D --> E[Next model trained on clicks]
    E --> A
```

Two consequences follow. Absence of a click is not a negative; absence of exposure is not even an observation. Explicit labels fix exposure but not representativeness: the people who rate are not the people who scroll.

**Human judgments fill the gaps, at a cost.** Human judgments are the only source that can label items the system never showed, which makes them indispensable for measuring recall and for cold start. But a human judge is a proxy for the user, rated against a guideline that is itself a proxy for the product's notion of quality. Every hop loses information; the guideline is a product decision masquerading as an instruction sheet.

**A common confusion.** Teams often treat "more labels from the same source" as a fix for that source's bias. It is not. Ten times more clicks still carry position bias; ten times more LLM labels still carry the LLM's systematic errors. Bias is fixed by modelling it or by adding a source with a different bias.

### 3. Label noise: models and their effects

**The idea in one sentence.** Label noise can be described as a "noisy channel" that randomly rewrites true labels, and knowing the shape of that channel tells you what noise does to training and to evaluation.

**Building intuition.** Picture each true label passing through a faulty postal service before it reaches your dataset. Most letters arrive intact; some are delivered to the wrong address. If the wrong deliveries are random, the damage is mild and predictable. If one particular address always gets confused with its neighbour, the damage is systematic, and a model can learn the confusion as if it were the truth.

Let $y$ be the clean label and $\tilde{y}$ the observed label over $K$ classes. The **noise transition matrix** is

$$
T_{ij} = P(\tilde{y} = j \mid y = i),
$$

assumed class-conditional (independent of the input $x$ given $y$). Here row $i$ describes what happens to items whose true class is $i$, so rows sum to one. For a binary task with $T = \begin{pmatrix} 0.9 & 0.1 \\ 0.2 & 0.8 \end{pmatrix}$, 10% of true negatives are labelled positive and 20% of true positives are labelled negative.

There are three families of noise:

- **Symmetric (uniform) noise** with rate $\eta$: $T = (1-\eta) I + \frac{\eta}{K-1}(\mathbf{1}\mathbf{1}^\top - I)$. Here $I$ is the identity matrix and $\mathbf{1}\mathbf{1}^\top$ is the all-ones matrix. Labels flip to any other class equally.
- **Asymmetric (class-dependent) noise**: flips concentrate on confusable pairs ("partially relevant" read as "relevant", "cat" as "lynx"). This is the realistic case.
- **Instance-dependent noise**: $P(\tilde{y} \mid y, x)$ depends on $x$; hard examples are mislabelled more. Most theory does not cover it; most real noise is like it.

**Effect on the Bayes posterior.** The noisy posterior is a linear map of the clean posterior:

$$
P(\tilde{y} = j \mid x) = \sum_i P(y = i \mid x)\, T_{ij}, \qquad \tilde{p}(x) = T^\top p(x).
$$

Here $p(x)$ is the vector of clean class probabilities for input $x$, and $\tilde{p}(x)$ is the vector of noisy ones. In words: to get a noisy label $j$, the item must have some true class $i$ and then be flipped from $i$ to $j$.

For binary symmetric noise with rate $\eta < 0.5$, this becomes $\tilde{p} = (1-2\eta) p + \eta$, a monotone (order-preserving) map. With $\eta = 0.1$, a clean probability of 0.9 becomes $0.8 \times 0.9 + 0.1 = 0.82$ and a clean 0.2 becomes 0.26. The order of examples is preserved, so AUC-optimal scorers are unaffected in the population limit, but calibration is destroyed (probabilities are squashed toward 0.5). That is why ranking systems tolerate symmetric noise better than bidding systems, which need calibrated probabilities to compute bids.

**Effect on evaluation.** For binary labels with symmetric test-label noise $\eta$, a classifier with true accuracy $a$ (errors independent of the noise) has observed accuracy

$$
a_{\text{obs}} = a(1-\eta) + (1-a)\eta.
$$

The first term counts correct predictions on items whose label survived; the second counts wrong predictions that happen to match a flipped label. With $\eta = 0.1$, a perfect model scores 0.90 and a 0.95 model scores $0.95 \times 0.9 + 0.05 \times 0.1 = 0.86$. Gains near the top are compressed by the factor $1 - 2\eta$; a real 1 point gain shows up as 0.8 points. Worse, if a model learns the *same* systematic errors as the annotators (asymmetric noise), it can score above a better model.

The diagram below summarises the two effects.

```mermaid
flowchart LR
    A[True labels] --> B[Noisy channel T]
    B --> C[Noisy training labels]
    B --> D[Noisy test labels]
    C --> E[Ranking order kept, calibration squashed]
    D --> F[Measured gains compressed or reversed]
```

### 4. Training through label noise: corrections, robust losses and cleaning

**The idea in one sentence.** You can survive noisy labels by correcting the loss with the noise matrix, by using losses that ignore confidently wrong labels, or by finding and removing the likely-wrong examples.

**Building intuition.** Standard cross-entropy trusts every label completely. If a label is wrong and the model is confidently right, cross-entropy screams the loudest about exactly that example and drags the model toward the mistake. Each technique below reduces that pull in a different way.

**Loss correction (Patrini et al., 2017).** Two estimators given known or estimated $T$:

- *Forward correction*: push the model's clean prediction through the noise channel and compute the loss against the noisy label, $\ell_{\to}(\hat{p}, \tilde{y}) = \ell(T^\top \hat{p}, \tilde{y})$. Here $\hat{p}$ is the model's predicted clean distribution. The minimiser of noisy risk then recovers the clean posterior when $T$ is invertible. Example: with $T = \begin{pmatrix} 0.9 & 0.1 \\ 0.2 & 0.8 \end{pmatrix}$ and $\hat{p} = (0.7, 0.3)$, the predicted noisy distribution is $(0.7 \times 0.9 + 0.3 \times 0.2,\; 0.7 \times 0.1 + 0.3 \times 0.8) = (0.69, 0.31)$, and the loss is computed on that.
- *Backward correction*: let $\boldsymbol{\ell}(\hat{p}) \in \mathbb{R}^K$ be the vector of losses for each possible label. Define $\boldsymbol{\ell}_{\leftarrow} = T^{-1} \boldsymbol{\ell}$. It is unbiased:

$$
\mathbb{E}_{\tilde{y} \mid y}\big[\ell_{\leftarrow}(\hat{p}, \tilde{y})\big] = \sum_j T_{yj} (T^{-1}\boldsymbol{\ell})_j = (T T^{-1} \boldsymbol{\ell})_y = \ell(\hat{p}, y).
$$

Step by step: the noisy label is $j$ with probability $T_{yj}$; averaging the corrected losses with those weights is the same as multiplying by $T$; and $T T^{-1}$ cancels, leaving the clean loss.

Backward correction can produce negative per-example losses and high variance when $T$ is ill-conditioned; forward correction is better behaved in practice. With the $T$ above, $T^{-1} \approx \begin{pmatrix} 1.143 & -0.143 \\ -0.286 & 1.286 \end{pmatrix}$. For a confident prediction $\hat{p} = (0.95, 0.05)$, cross-entropy losses are $(0.051, 2.996)$, and the corrected loss for label 0 is $1.143 \times 0.051 - 0.143 \times 2.996 \approx -0.37$: a negative loss. Both corrections need $T$, which is estimated from anchor points (examples with near-certain class membership), from a small clean set, or by confident learning.

**Robust losses.** A loss is *symmetric* if $\sum_{k=1}^{K} \ell(f(x), k) = C$ for all $x$, where $C$ is a constant: the losses against all possible labels always add up to the same total. Ghosh et al. (2017) showed that under symmetric noise with $\eta < (K-1)/K$, the minimiser of the noisy risk with a symmetric loss equals the clean-risk minimiser. MAE on probabilities, $\ell = \lVert e_y - \hat{p} \rVert_1 = 2(1 - \hat{p}_y)$, is symmetric (summing over $k$ gives $2(K-1)$); here $e_y$ is the one-hot vector for label $y$. Cross-entropy is not, because $-\log \hat{p}_y$ is unbounded and a confidently wrong label generates huge gradients.

MAE, however, underfits: its gradient weights each example by $\hat{p}_y$, starving hard clean examples. Compromises: **generalised cross-entropy** $\ell_q = (1 - \hat{p}_y^q)/q$ (Zhang and Sabuncu, 2018), interpolating CE ($q \to 0$) and MAE ($q = 1$); **symmetric cross-entropy** (Wang et al., 2019) adding a reverse-CE term; label smoothing as a weak regulariser; bootstrapping targets with model predictions.

The table shows the per-example gradient weight relative to cross-entropy (GCE weights by $\hat{p}_y^q$), for $q = 0.7$.

| Model's probability on the given label | CE weight | GCE weight, q = 0.7 | MAE weight |
|---|---|---|---|
| 0.01 (likely a wrong label) | 1 | 0.04 | 0.01 |
| 0.5 (hard example) | 1 | 0.62 | 0.5 |
| 0.9 (easy example) | 1 | 0.93 | 0.9 |

GCE nearly ignores the suspicious example but still learns from the hard one.

**Sample selection.** Deep networks fit clean, consistent patterns before memorising noise (Arpit et al., 2017). Exploit it: early in training, small-loss examples are probably clean. **Co-teaching** (Han et al., 2018) trains two networks; each selects its $R(t)$ fraction of smallest-loss examples in a mini-batch and passes them to its *peer* for the update. Here $R(t)$ is the keep rate at training step $t$; it starts at 1 and decays to $1 - \hat{\eta}$ over the first epochs, where $\hat{\eta}$ is the estimated noise rate. Cross-update prevents a single network from confirming its own selection errors.

```mermaid
flowchart LR
    A[Mini-batch] --> B[Network A ranks by loss]
    A --> C[Network B ranks by loss]
    B -->|small-loss subset| D[Update network B]
    C -->|small-loss subset| E[Update network A]
```

Risk: hard but clean examples (rare classes, tail queries) look like noise and get discarded, so sample selection quietly shrinks your tail coverage.

**Confident learning (Northcutt et al., 2021).** Estimate the joint distribution $Q_{\tilde{y}, y^*}$ of noisy and true labels from out-of-sample predicted probabilities $\hat{p}(x)$ (cross-validated, so no model scores its own training data). The steps:

1. Per-class threshold $t_j$ = mean $\hat{p}_j$ over examples labelled $j$.
2. An example labelled $i$ is counted in the *confident joint* cell $C_{i,j}$ if $\hat{p}_j(x) \ge t_j$ (taking the argmax among classes that pass).
3. Calibrate rows so they sum to the observed label counts, normalise to get $\hat{Q}$.
4. Prune the $n \hat{Q}_{i,j}$ (off-diagonal) examples with the lowest self-confidence $\hat{p}_{\tilde{y}}(x)$.

Example: if items labelled "dog" average $\hat{p}_{\text{dog}} = 0.7$, then $t_{\text{dog}} = 0.7$. An item labelled "cat" with $\hat{p}_{\text{dog}} = 0.75$ passes the dog threshold and lands in cell $C_{\text{cat},\text{dog}}$: a candidate mislabel. Per-class thresholds make the method robust to class imbalance and to models that are overconfident on frequent classes. The open-source `cleanlab` implements it.

**A common confusion.** Confident learning finds candidates for review; it does not find truth. Always route flagged examples to humans before deleting large volumes, and never clean the test set with the model you are about to evaluate.

### 5. Annotation programme design

**The idea in one sentence.** A labelling programme is a production system with inputs (items to label, guidelines), workers (humans or models), quality control and outputs (labels with provenance), and it should be engineered like one.

**Building intuition.** Think of a factory line. Raw items come in, workers process them under written instructions, inspectors pull samples to check quality, and every output carries a batch number. The flow is shown below.

```mermaid
flowchart LR
    A[Items to label] --> B[Annotators with versioned guideline]
    G[Blind gold items] --> B
    B --> C{Annotators agree}
    C -->|yes| D[Final label with provenance]
    C -->|no| E[Expert adjudication]
    E --> D
    E --> F[Calibration sessions and guideline updates]
    F --> B
```

Its components:

- **Guidelines.** A decision procedure, not an essay: definitions, a rating scale with anchored examples at every level, explicit tie-breakers, and an "unsure / cannot judge" option so ambiguity is recorded rather than guessed. Version them; every label carries the guideline version.
- **Gold set.** Items with expert-adjudicated labels, injected blind at 5 to 10% of the stream to measure each annotator continuously. Gold must cover hard and boundary cases, not just easy ones, or it measures attention rather than judgement. Rotate it; annotators memorise gold.
- **Redundancy and adjudication.** Label each item $r$ times (typically 3 for boundary-heavy tasks, 1 plus spot checks for easy ones); disagreements go to an expert adjudicator. Adjudication outcomes feed back into guidelines.
- **Calibration sessions.** Weekly review of disagreements with annotators; this, not the guideline document, is what actually aligns a pool.
- **Throughput and cost.** Cost per label is

$$
\text{cost} = \frac{\text{hourly rate}}{\text{items per hour}} \times r \times (1 + \text{gold overhead}) + \text{adjudication}.
$$

At USD 20 per hour and 60 query-document judgments per hour, one judgment costs USD 0.33; with $r = 3$ that is USD 1.00, and 10% gold brings it to about USD 1.10 before adjudication. The cost per *useful* label is higher: divide by the fraction of items that change a training or evaluation decision. If only a quarter of labels change anything, each useful label costs about USD 4.40.

**Inter-annotator agreement.** Raw agreement $p_o$ (the fraction of items on which two raters agree) is inflated by chance. **Cohen's kappa** for two raters corrects for it:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}, \qquad p_e = \sum_k p^{(1)}_k p^{(2)}_k,
$$

where $p^{(a)}_k$ is rater $a$'s marginal rate for class $k$, so $p_e$ is the agreement expected if both raters guessed independently at their own base rates.

Worked example: two raters label 100 items as relevant or not and agree on 80, so $p_o = 0.80$. Rater 1 says "relevant" 70% of the time and rater 2 says it 72% of the time. Then $p_e = 0.70 \times 0.72 + 0.30 \times 0.28 = 0.588$, and $\kappa = (0.80 - 0.588)/(1 - 0.588) \approx 0.51$. The 80% raw agreement is only about halfway between chance and perfect.

Fleiss' kappa generalises to many raters with a fixed number per item; **Krippendorff's alpha** handles missing ratings and ordinal or interval scales, and is the right default for graded relevance. Rules of thumb (0.6 "substantial", 0.8 "almost perfect") are folklore; what matters is the ceiling agreement imposes on offline metrics. If two expert judges agree with each other at 80% on a binary task, a model "agreeing" with one judge at 85% is not obviously better than humans; it may have learned that judge's idiosyncrasies.

**Annotator quality modelling: Dawid-Skene (1979).** Majority vote treats every annotator as equally reliable. Dawid-Skene instead learns how reliable each one is. Each annotator $a$ has a confusion matrix $\pi^{(a)}_{kl} = P(\text{annotator } a \text{ says } l \mid \text{true } k)$; items have latent (unobserved) true class $z_i$ with prior $\rho_k$. With $n_{ial}$ the number of times $a$ gave label $l$ to item $i$, and $N$ the number of items, EM (expectation-maximisation) alternates:

$$
\text{E-step:}\quad P(z_i = k \mid \cdot) \propto \rho_k \prod_a \prod_l \big(\pi^{(a)}_{kl}\big)^{n_{ial}},
$$

$$
\text{M-step:}\quad \pi^{(a)}_{kl} = \frac{\sum_i P(z_i = k)\, n_{ial}}{\sum_i P(z_i = k) \sum_{l'} n_{ial'}}, \qquad \rho_k = \frac{1}{N}\sum_i P(z_i = k).
$$

The E-step guesses each item's true class given current annotator reliabilities; the M-step re-estimates reliabilities given those guesses.

Worked E-step: annotator A is careful (correct 90% of the time either way). Annotators B and C are biased: they say "relevant" 90% of the time for relevant items but also 70% of the time for irrelevant ones. On one item, A says "not relevant" and B and C say "relevant". Majority vote says relevant. With prior 0.5, Dawid-Skene computes $0.5 \times 0.1 \times 0.9 \times 0.9 = 0.0405$ for relevant and $0.5 \times 0.9 \times 0.7 \times 0.7 = 0.2205$ for not relevant, a posterior of about 0.85 for *not relevant*.

Unlike majority vote, it down-weights unreliable annotators, can exploit systematically biased ones (an annotator who always says "relevant" for "partially relevant" is informative once you know it), and produces soft labels. Initialise from majority vote; anchor with gold items (clamp their posteriors) to avoid label-switching and degenerate solutions. Extensions model item difficulty (GLAD, Whitehill et al., 2009).

### 6. Weak supervision

**The idea in one sentence.** Instead of hand-labelling examples, write many cheap, noisy labelling rules, learn how accurate each rule is from how they agree and disagree, and train a model on the combined soft labels.

**Building intuition.** Suppose you need a spam classifier and have no labels. You can quickly write rules: "contains a payment link", "sender not in contacts", "an old spam model says spam". Each rule is wrong sometimes and silent often. If three rules usually agree, and one of them disagrees with the other two a lot, you can infer it is the least accurate, without ever seeing a true label.

Data programming (Ratner et al., 2016) and Snorkel (Ratner et al., 2017) formalise this. **Labelling functions** (LFs) are heuristics, regexes, knowledge-base lookups, existing models or LLM prompts. Each LF $\lambda_j(x) \in \{-1, 0, +1\}$ votes negative, abstains (0) or votes positive. The **label model** estimates each LF's accuracy and correlations *without ground truth*, using agreement and disagreement patterns, and outputs probabilistic labels $P(y \mid \lambda(x))$. An **end model** (any discriminative model) is then trained on those soft labels with a noise-aware loss and generalises beyond LF coverage because it learns from features, not from the rules.

```mermaid
flowchart LR
    A[Unlabelled data] --> B[Labelling functions vote or abstain]
    B --> C[Label model learns LF accuracies]
    C --> D[Probabilistic labels]
    D --> E[End model trained on features]
    E --> F[Generalises beyond rule coverage]
```

**Why accuracies are identifiable.** Take binary $y \in \{-1, +1\}$, balanced classes, full coverage (no abstains) and LFs conditionally independent given $y$. Write $a_j = \mathbb{E}[\lambda_j y] = 2\,\text{acc}_j - 1$, where $\text{acc}_j$ is LF $j$'s accuracy; $a_j$ is 1 for a perfect LF and 0 for a coin flip. Then $\mathbb{E}[\lambda_i \lambda_j] = \mathbb{E}[\lambda_i y]\,\mathbb{E}[\lambda_j y] = a_i a_j$ because $y^2 = 1$. The left side is observable from data. With three LFs,

$$
|a_1| = \sqrt{\frac{\mathbb{E}[\lambda_1\lambda_2]\,\mathbb{E}[\lambda_1\lambda_3]}{\mathbb{E}[\lambda_2\lambda_3]}},
$$

because the numerator is $a_1^2 a_2 a_3$ and the denominator is $a_2 a_3$. This is a closed form (the triplet method of Fu et al., 2020) with the sign fixed by assuming LFs are better than random.

Worked example: true accuracies 0.9, 0.8 and 0.7 give $a = 0.8, 0.6, 0.4$. The observed agreement products are $0.48$, $0.32$ and $0.24$. Then $|a_1| = \sqrt{0.48 \times 0.32 / 0.24} = \sqrt{0.64} = 0.8$, so $\text{acc}_1 = 0.9$, recovered without a single label.

**A common pitfall.** Correlated LFs (two regexes copied from each other) violate the independence assumption and get double-counted; modelling dependencies or deduplicating LFs matters more than adding them.

### 7. Active learning

**The idea in one sentence.** Choose which unlabelled items to label so that each label buys the largest model improvement.

**Building intuition.** If a model is already 99% sure about an item, labelling it teaches little. Labels are most useful where the model is unsure, where it has seen nothing similar, or where a label would change the weights the most. Each strategy below formalises one of these.

- **Uncertainty sampling**: least confidence, margin ($\hat{p}_{(1)} - \hat{p}_{(2)}$, the gap between the top two predicted probabilities), or entropy. Cheap; prone to selecting outliers and redundant near-duplicates.
- **Bayesian disagreement (BALD)**: maximise mutual information between label and parameters,

$$
I(y; \theta \mid x, \mathcal{D}) = H[y \mid x, \mathcal{D}] - \mathbb{E}_{\theta}\, H[y \mid x, \theta],
$$

where $\theta$ are model parameters, $\mathcal{D}$ the labelled data and $H$ entropy. The first term is total uncertainty of the averaged prediction; the second is the average uncertainty of individual plausible models. It is approximated with MC dropout or ensembles. It separates epistemic uncertainty (the model does not know) from aleatoric uncertainty (the item is inherently ambiguous), so it avoids items that are inherently ambiguous, which pure entropy loves.

Worked example with a two-model ensemble. Item X: both models predict 0.5, so total entropy is 1 bit and each model's entropy is 1 bit; BALD is 0. Item Y: one model predicts 0.95, the other 0.05; the average is 0.5 (1 bit), but each model is confident (0.29 bits each), so BALD is $1 - 0.29 = 0.71$. Entropy ties X and Y; BALD correctly prefers Y, where a label resolves real disagreement.

- **Diversity / core-set** (Sener and Savarese, 2018): choose a batch minimising the maximum distance from any unlabelled point to its nearest labelled point (greedy $k$-centre in embedding space).
- **Expected model change**: expected gradient length $\mathbb{E}_{y \sim \hat{p}} \lVert \nabla_\theta \ell(x, y) \rVert$. BADGE (Ash et al., 2020) combines it with diversity by running $k$-means++ on gradient embeddings.

The loop looks like this.

```mermaid
flowchart LR
    A[Train model on labelled set] --> B[Score unlabelled pool]
    B --> C[Select diverse informative batch]
    C --> D[Humans label batch]
    D --> A
    R[Separate random sample] --> E[Unbiased evaluation]
```

**Pitfalls, which interviews should probe hard.**

- The labelled set is no longer i.i.d., so evaluation must use a separate random sample and any statistics (prevalence, calibration) need importance weights.
- The selection is tied to the model that selected, so labels may be less useful for the next architecture.
- Uncertainty estimates are least reliable exactly under distribution shift, where you most need them.
- Batch selection without diversity wastes budget on near-duplicates.
- Random sampling is a strong baseline that many published gains fail to beat at realistic budgets.

**A cheaper, stronger form for ranking.** Label where models *disagree* (the current production ranker versus the candidate), since those are the items that decide the A/B outcome.

### 8. LLM-assisted labelling

**The idea in one sentence.** An LLM judge is an annotator with near-zero marginal cost and correlated errors, so use it for volume and spend human effort on calibrating, auditing and covering the cases it gets wrong.

**Building intuition.** A human pool makes independent, idiosyncratic mistakes that partly cancel out. An LLM makes the *same* mistake every time it sees the same pattern, so its errors do not average away with volume. A sound pipeline:

```mermaid
flowchart LR
    A[Sample items by slice] --> B[LLM judge with rubric]
    B --> C[Calibrate against human gold]
    C --> D{Confidence high}
    D -->|yes| E[Accept label]
    D -->|no| F[Route to humans]
    F --> G[Adjudicated labels]
    E --> H[Train student model]
    G --> H
    G --> C
```

Key elements:

- **Rubric parity**: give the LLM the same guideline humans use, with anchored examples.
- **Calibration against humans**: on a stratified human-labelled set, measure agreement (kappa or alpha) LLM-versus-human relative to human-versus-human, per slice. The LLM is "human-level" on a slice only if its agreement with the adjudicated label is within the human-human band. For example, if humans agree with each other at kappa 0.70 on tail queries and the LLM reaches 0.68, it is human-level there; if it reaches 0.50, it is not, even if its overall kappa looks fine.
- **Bias controls**: randomise position in pairwise judgments and average both orders; length-normalise; never let a model family judge its own outputs without a cross-family check.
- **Selective routing**: use the LLM's verbalised or log-probability confidence, recalibrated with isotonic regression on gold, to send low-confidence items to humans.
- **Distillation**: train a small cross-encoder or classifier on millions of LLM labels for serving, keeping a human-labelled test set that the LLM never touched so you measure the student against truth, not against its teacher.

**Cost math, illustrative.** A judgment prompt of 1,500 input and 50 output tokens on a mid-tier model priced around USD 0.5 per million input and USD 2 per million output tokens costs $1{,}500 \times 0.5/10^6 + 50 \times 2/10^6 = 0.00075 + 0.0001$, about USD 0.00085. Ten million labels cost under USD 10,000 (about USD 8,500), versus roughly USD 10 million at USD 1 per human label.

**Why it matters in practice.** The economically interesting question is never "LLM or human" but where the marginal human dollar buys the most: gold, adjudication, hard slices and auditing the judge.

### 9. Synthetic data for retrieval

**The idea in one sentence.** When you lack real queries for a domain, an LLM can write plausible queries for your documents, and careful filtering turns those into training data for a retriever.

**Building intuition.** You have a million internal support documents and no query logs. Show an LLM a few real (query, document) examples, then ask it to write a query that each document answers. You now have a million training pairs. Many will be poor, so you keep only the ones that pass a quality check.

InPars (Bonifacio et al., 2022) and Promptagator (Dai et al., 2022) generate queries from documents with an LLM using a few in-domain examples, then filter:

- InPars keeps the generated pairs with the highest generation log-probability or reranker score.
- Promptagator applies **round-trip consistency**, keeping a pair only if a retriever trained on the synthetic data retrieves the source document for its query in the top $k$.

```mermaid
flowchart LR
    A[Documents] --> B[LLM writes query per document]
    B --> C[Retriever trained on synthetic pairs]
    C --> D{Source document in top k}
    D -->|yes| E[Keep pair]
    D -->|no| F[Drop pair]
    E --> G[Train domain bi-encoder]
```

The result is a domain-specific bi-encoder trained without human queries, which closed much of the gap to supervised models on BEIR-style tasks (see [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md)).

**Risks.** Generated queries are fluent, well-specified and lexically close to the document, unlike real queries (short, misspelled, ambiguous). "Positives" are only as good as the generator. And the document-to-query direction never produces queries for which *no* good document exists, so the retriever never learns what a hopeless query looks like.

**Model collapse** (Shumailov et al., 2024). Training generation after generation on model outputs loses the tails of the distribution first, then variance, converging to a narrow mode. Intuitively, each generation slightly under-samples rare cases, and the next generation learns from that thinner sample. Mitigations:

- Always mix in real data; accumulating real data rather than replacing it largely avoids collapse in reported experiments.
- Track provenance so synthetic data can be identified and down-weighted.
- Filter with a verifier independent of the generator.
- Measure diversity (distinct n-grams, embedding coverage), not just quality.

### 10. Curation and deduplication

**The idea in one sentence.** Remove exact and near-duplicate items cheaply at scale, because duplicates distort what the model learns and, worst of all, leak test data into training.

**Building intuition.** Exact dedup (hash of normalised content) is table stakes. But near-duplicates (templated product listings, boilerplate pages, re-posted content, query reformulations) differ by a few words and get different hashes. Comparing every pair of a billion documents is impossible, about $5 \times 10^{17}$ pairs, so we need approximate methods.

**MinHash.** Represent a document as a set $S$ of shingles (word $n$-grams). Similarity between two sets is the **Jaccard** index, the size of the overlap divided by the size of the union. For a random permutation $h$ of all possible shingles,

$$
P[\min h(S_1) = \min h(S_2)] = J(S_1, S_2) = \frac{|S_1 \cap S_2|}{|S_1 \cup S_2|}.
$$

Why: the first shingle of the union under the random order is equally likely to be any element of the union, and the two minima match exactly when that element is in the intersection. For $S_1 = \{a, b, c, d\}$ and $S_2 = \{b, c, d, e\}$, $J = 3/5 = 0.6$. With $m$ hash functions, the fraction of matching minima is an unbiased estimate of Jaccard with variance $J(1-J)/m$; for $J = 0.5$ and $m = 128$ the standard deviation is about 0.044.

**LSH banding.** Locality-sensitive hashing avoids comparing all signatures. Split the $m = b \cdot r$ signatures into $b$ bands of $r$ rows; two documents are candidates if any band matches exactly. Then

$$
P(\text{candidate} \mid J) = 1 - (1 - J^r)^b,
$$

since a band matches with probability $J^r$, all $b$ bands miss with probability $(1 - J^r)^b$. This is an S-curve with threshold near $(1/b)^{1/r}$. With $b = 20, r = 10$: threshold about 0.74.

| Jaccard J | Probability of becoming a candidate |
|---|---|
| 0.9 | 0.9998 |
| 0.8 | 0.90 |
| 0.5 | 0.019 |

Candidates are then verified with exact Jaccard. This makes dedup of billions of documents an embarrassingly parallel bucket join rather than an $O(N^2)$ comparison.

**Semantic dedup.** Paraphrases and translated copies have low shingle overlap. Embed with a sentence encoder, cluster (e.g. $k$-means), and within each cluster remove items above a cosine threshold, keeping a representative (SemDeDup, Abbas et al., 2023). Thresholds need eyeballing per domain: in product search, two listings for the same SKU from different sellers are near-duplicates for pretraining but *distinct* items for ranking.

```mermaid
flowchart LR
    A[Raw corpus] --> B[Dedup across train and test splits]
    B --> C[Exact hash dedup]
    C --> D[MinHash LSH near-dup]
    D --> E[Embedding cluster semantic dedup]
    E --> F[Curated corpus]
```

**Why dedup matters beyond compute.** Duplicates over-weight some patterns, increase memorisation and privacy leakage, and, most dangerously, leak between train and test. A test query whose near-duplicate is in training measures memorisation. Dedup *across* splits before dedup within them.

### 11. Data valuation and influence

**The idea in one sentence.** Data valuation asks how much each training example, or each data source, helped or hurt the model, so you can buy, keep, fix or drop data on evidence.

**Building intuition.** The gold-standard answer is simple: remove the example, retrain, and see what changes. Every method below is a cheaper approximation of that experiment, trading faithfulness for cost.

- **Leave-one-out and ablation by retraining.** Ground truth, expensive. Practical at the granularity of *sources* or *slices*: retrain without source $S$ and measure; with $G$ groups, that is $G$ retrains.
- **Influence functions** (Koh and Liang, 2017). Up-weighting a training example $z$ by $\epsilon$ moves the optimum by $\frac{d\hat\theta}{d\epsilon} = -H^{-1}\nabla_\theta \ell(z, \hat\theta)$, so the effect on test loss is

$$
\mathcal{I}(z, z_{\text{test}}) = -\nabla_\theta \ell(z_{\text{test}}, \hat\theta)^\top H^{-1} \nabla_\theta \ell(z, \hat\theta).
$$

Here $\hat\theta$ are the trained parameters, $H$ is the Hessian (matrix of second derivatives) of the training loss at $\hat\theta$, and $\nabla_\theta \ell$ are loss gradients. Read it as: "how aligned is the test example's gradient with the direction training on $z$ pushes the parameters". Removing $z$ corresponds to $\epsilon = -1/n$. Exact for strictly convex losses; for deep networks the Hessian is indefinite, the model is not at an optimum and estimates are fragile (Basu et al., 2021), though approximations such as EK-FAC scale to LLMs well enough to be useful for ranking candidates.

- **TracIn** (Pruthi et al., 2020): sum over checkpoints of $\eta_t \nabla\ell(z_{\text{test}}, \theta_t)^\top \nabla\ell(z, \theta_t)$, where $\eta_t$ is the learning rate and $\theta_t$ the parameters at checkpoint $t$. This is a first-order trace of how much each training step on $z$ reduced test loss. No Hessian, cheap with random projections of gradients.
- **Data Shapley** (Ghorbani and Zou, 2019): the Shapley value of example $i$ for a utility $V$ (validation accuracy),

$$
\phi_i = \frac{1}{n} \sum_{S \subseteq D \setminus \{i\}} \binom{n-1}{|S|}^{-1} \big[V(S \cup \{i\}) - V(S)\big],
$$

the average marginal contribution over all orders of arrival. Here $D$ is the full training set of $n$ examples and $S$ ranges over subsets not containing $i$.

Worked example with two near-duplicate examples: $V(\emptyset) = 0.5$, $V(\{1\}) = V(\{2\}) = 0.7$, $V(\{1, 2\}) = 0.75$. Then $\phi_1 = \tfrac{1}{2}[(0.7 - 0.5) + (0.75 - 0.7)] = 0.125$, and likewise $\phi_2 = 0.125$. They sum to $0.25 = V(D) - V(\emptyset)$ (efficiency). Leave-one-out would give each only 0.05, undervaluing both because each masks the other.

Shapley values are unique under fairness axioms (efficiency, symmetry, null player, additivity) and exponentially expensive; they are estimated by truncated Monte Carlo over permutations, or in closed form for $k$-NN utilities (Jia et al., 2019). Useful intuition: an example is valuable if it helps when data is scarce *and* when data is abundant.

- **Datamodels** (Ilyas et al., 2022): train many models on random subsets and regress outputs on inclusion indicators. Expensive, most faithful.

| Method | Cost | Faithfulness | Typical use |
|---|---|---|---|
| Ablation retrain by source | G retrains | Ground truth | Source purchase and pruning |
| Influence functions | Hessian approximation | Fragile for deep nets | Rank candidate examples |
| TracIn | Gradients at checkpoints | First-order | Find harmful or mislabelled examples |
| Data Shapley | Many subset retrains | Principled | Fair value attribution |
| Datamodels | Very many retrains | Most faithful | Research, deep audits |

**Why it matters in practice.** In production, valuation is used to rank sources for purchase or pruning, find mislabelled or harmful examples (strongly negative influence), and explain regressions. Treat scores as hypotheses to confirm with ablation retrains.

### 12. Training data selection and mixing

**The idea in one sentence.** When the data is not one distribution but many (sources, languages, surfaces, tasks), the mixture weights are hyperparameters with large effects.

**Building intuition.** Suppose you have three languages with 900M, 90M and 10M tokens. Sampling in proportion gives the smallest language 1% of training, and the model barely learns it. Sampling uniformly gives it a third, and you repeat its 10M tokens many times over. The right answer is in between.

- **Temperature sampling**: sample source $i$ with probability $p_i \propto n_i^{1/T}$, where $n_i$ is the source size and $T$ the temperature; $T = 1$ is proportional, $T \to \infty$ uniform. Multilingual models up-sample low-resource languages this way (mT5 used an exponent of 0.3, i.e. $T \approx 3.3$). In the example above, exponent 0.3 gives weights of about 0.57, 0.28 and 0.15 instead of 0.90, 0.09 and 0.01.
- **Learned mixtures**: DoReMi (Xie et al., 2023) trains a small proxy with group distributionally robust optimisation (optimising for the worst-off domain) to find domain weights that minimise worst-case excess loss, then trains the large model with them. Online methods adapt weights during training based on per-domain loss reduction.
- **Repetition budgets**: under data constraints, repeating data up to about 4 epochs is nearly as good as new data for LLM pretraining, with rapidly diminishing value afterwards (Muennighoff et al., 2023). Up-sampling a small high-quality source 20 times is memorisation, not emphasis. Check the example: if the model trains on 1B tokens in total, a 0.15 weight draws 150M tokens from the 10M-token source, about 15 epochs, well past the budget.
- **Quality filtering**: classifier-based (train a classifier for "looks like reference data"), perplexity-based (score with a model trained on clean data), heuristic (length, symbol ratios, language ID). Each filter encodes a definition of quality and silently removes dialects, domains or demographics that do not match the reference.

**Recommendation and ads.** Here "mixing" means surfaces (home feed, search, notifications), traffic types (organic, exploration, paid), and time. A shared model trained proportionally on traffic will be dominated by the biggest surface; up-weighting the small surface is a product decision, not just an ML one.

### 13. Sampling strategies for training sets

**The idea in one sentence.** How you sample and weight examples changes what the model learns, so every sampling choice must be either corrected for or made deliberately.

**Negative downsampling for CTR.** With CTR around 1%, keeping all negatives wastes compute. Keep negatives with rate $w$ (e.g. 0.1); the model then predicts $p'$ on a reweighted distribution. Odds scale by $1/w$, so recalibrate:

$$
p = \frac{p'}{p' + (1 - p')/w}.
$$

Here $p'$ is the model's prediction trained on downsampled data and $p$ the corrected probability on the real distribution. Worked example: a true CTR of 1% has odds $0.0101$; downsampling negatives by $w = 0.1$ multiplies odds by 10, so the model predicts $p' \approx 0.0917$. Correcting gives $0.0917 / (0.0917 + 0.9083/0.1) = 0.0917/9.175 \approx 0.010$, back to 1%.

Alternatively weight kept negatives by $1/w$ in the loss. He et al. (2014) reported negligible loss from aggressive downsampling with this correction. See [CTR prediction](./11_ctr_prediction.md).

**Stratification.** For evaluation and human labelling, sample stratified by slice (query frequency band, locale, category, new versus returning users), then reweight to the population for headline metrics. Head queries dominate random samples; the tail is where models differ.

**Negatives for retrieval.** In-batch, uniform corpus, and mined hard negatives, with false-negative control; see [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md).

**Recency weighting.** Weight an example of age $\Delta t$ by $w = \exp(-\Delta t \ln 2 / h)$ for half-life $h$; an example $h$ days old gets weight 0.5, one $2h$ days old gets 0.25. Shorter half-lives track drift but reduce effective sample size,

$$
n_{\text{eff}} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2},
$$

where $w_i$ is example $i$'s weight. For four examples weighted 1, 0.5, 0.25 and 0.125, $n_{\text{eff}} = 1.875^2 / 1.328 \approx 2.6$: four examples carry the statistical information of fewer than three. Tune $h$ by backtesting on future windows. The alternative is a sliding window plus incremental training, which gives a hard cut-off and a simpler pipeline.

**Per-user caps.** Heavy users and bots generate disproportionate events; cap examples per user per day so the model does not learn a few hundred power users.

| Technique | What it changes | Correction needed |
|---|---|---|
| Negative downsampling | Class balance | Recalibrate odds or reweight by 1/w |
| Stratified sampling | Slice coverage | Reweight to population for headline metrics |
| Recency weighting | Emphasis on fresh data | Watch effective sample size |
| Per-user caps | Influence of heavy users and bots | Usually none, a deliberate choice |

### 14. Data contracts, validation, versioning and lineage

**The idea in one sentence.** Treat datasets like APIs: agree what they mean, check them automatically before use, snapshot them immutably, and record where every byte came from.

**Data contracts.** A **data contract** is an agreement between producer and consumer: schema (names, types, nullability), semantics (what "click" means, which events are deduplicated, time zone), SLAs (freshness, completeness), owners and a change process. Most data incidents are semantic changes with no schema change: a client starts firing an impression on load instead of on view, and CTR halves with no error anywhere. Every column still has the right type; only the meaning changed.

**Validation checks**, run before training and before promotion: schema conformance; null and default rates per feature; categorical vocabulary changes; distribution drift versus a reference window (population stability index, KL, or quantile shift); label rate and label delay; join-key match rates; row counts by partition and by slice; train-serving skew on a logged sample. Tie checks to actions: block the training run, alert, or annotate. See [Production ML systems](./22_production_ml_systems.md).

**Versioning and lineage.** Every training set is an immutable, addressable snapshot (dataset id, partition range, filters, sampling seeds, code version, label-source versions, guideline versions). Lineage is the graph from raw logs through features and labels to dataset to model to deployment, so that you can answer within minutes: which models consumed events from the broken client release, and what must be retrained?

```mermaid
flowchart LR
    A[Raw logs] --> B[Features]
    A --> C[Labels]
    G[Guideline version] --> C
    B --> D[Dataset snapshot]
    C --> D
    D --> E[Model]
    E --> F[Deployment]
```

Two correctness rules complete the picture. Point-in-time correctness (features as of the event time, never later) prevents leakage. Label windows (conversions within 7 days of the click) must close before an example is final; otherwise recent examples look falsely negative.

### 15. Privacy-preserving data use

**The idea in one sentence.** Use personal data only for agreed purposes, keep as little as possible for as short as possible, and be able to find and delete it everywhere it went.

**Principles that survive across jurisdictions.**

- **Consent and purpose limitation**: use data only for purposes users agreed to; personalisation consent is not ad-targeting consent.
- **Minimisation**: collect and retain only what the model needs; aggregate or hash where raw is unnecessary.
- **Retention limits**: raw logs expire; derived datasets inherit the shortest retention of their inputs. A feature table built from 30-day logs and 1-year logs must expire at 30 days.
- **Deletion**: honouring erasure requests in raw data, derived data and, where required, models.

**In labelling**, minimisation means stripping or masking PII (personally identifiable information) before items reach annotators or external LLM APIs, contractual and technical controls on vendors, and access logging.

**In models**, deletion can be handled in three ways, compared below.

| Approach | How it works | Trade-off |
|---|---|---|
| Scheduled retraining | Retrain from retention-compliant data | Simple, but deletion waits for the next cycle |
| Sharded training, SISA (Bourtoule et al., 2021) | Train on shards, retrain only the affected shard | Limits retraining scope, some accuracy cost |
| Approximate unlearning | Edit weights to remove influence | Guarantees weaker and debated |

Differential privacy (DP-SGD, which clips per-example gradients and adds noise) bounds what a model can reveal about any individual at a utility cost that is acceptable for large aggregate models and painful for sparse ID embeddings, where each embedding row is learned from few users. Legal requirements vary; the engineering requirement is constant: lineage good enough to know where a user's data went.

### Key takeaways

- Measure whether data or modelling is the bottleneck with a learning curve $a + b n^{-\alpha}$; label noise sits in the floor $a$ and no amount of same-kind data removes it.
- Every label source has a characteristic bias; clicks measure exposure times relevance, and more of the same source never fixes its bias.
- Symmetric noise preserves ranking but destroys calibration; test-label noise compresses measured gains by $1 - 2\eta$ and asymmetric noise can reverse them.
- Forward correction, robust losses such as GCE, co-teaching and confident learning all help, but each risks discarding hard clean tail examples; flagged labels go to humans, not the bin.
- Run annotation as a production system: versioned guidelines, blind gold, redundancy, adjudication, kappa or alpha as the ceiling on offline metrics, and Dawid-Skene instead of majority vote.
- Weak supervision, active learning, LLM judges and synthetic queries all cut labelling cost; each needs a human-labelled, randomly sampled test set it never touched.
- Dedup across splits first, value data with retrain-confirmed hypotheses, and treat mixture weights, downsampling and recency weighting as hyperparameters that need correction or deliberate product choices.
- Data contracts, validation, immutable snapshots and lineage, plus privacy rules on purpose, retention and deletion, are what make all of the above trustworthy in production.

## Question bank

Eighteen questions, from the mechanics of noisy labels to the strategy of owning ground truth. Interviewers: the strongest signal in this chapter is whether the candidate puts numbers on data quality and cost, and whether they distrust their own labels by default.

### Foundations

#### Q32.1 — Data versus models
`Level: Foundations` · `Type: Strategy` · `Time: ~10 min`

**Ask:** Your team has one quarter. Half the team wants to try a new ranking architecture; half wants to invest in the training data. How do you decide, and what evidence would you gather in the first two weeks?

**Listen for:**

- Learning curve on data size to estimate the marginal value of more of the same data
- Label-quality audit: measured noise rate, and its effect on the metric ceiling
- Error analysis by slice to see whether errors come from missing data, wrong labels or model capacity
- Cheap architecture probes (scale existing model up) as the counterpart experiment
- Awareness that "data" includes new sources and objective changes, not just more rows

<details markdown="1">
<summary>Model answer</summary>

I would not decide on priors; both sides can produce cheap evidence in two weeks.

**Data-side evidence.** (1) Learning curve: retrain the current model on 1/8, 1/4, 1/2 and all of the data and fit $\text{err}(n) \approx a + b n^{-\alpha}$. If the last doubling still gives, say, 0.5% relative gain, more data of the same kind is worth pursuing; if it gives 0.02%, the same-kind data is exhausted. (2) Label audit: sample 500 training labels stratified by slice and have experts re-judge them. If 15% of "positives" are accidental clicks or bot traffic, that is both a ceiling and a bias. (3) Error analysis: take 200 losses from the offline eval and categorise them: wrong label in eval, missing feature or signal, unseen intent (coverage), or model got it wrong with the right information. Only the last category is directly an architecture problem.

**Model-side evidence.** Scale the existing model (width, depth, sequence length) by 2x with the same data. If scaling gives nothing, a new architecture probably gives little; if it gives a lot, capacity is binding.

**Decision.** Compare expected gain per engineer-week, including launch risk. In my experience on mature rankers with billions of implicit-feedback examples, the learning curve is flat and the gains are in label definition (what counts as a positive, debiasing position, delayed conversions) and in new signals, which is data work even if it looks like modelling. On young systems or human-labelled tasks with 50k labels, more and cleaner labels usually dominate. The evidence base for "data matters" includes Banko and Brill's scaling curves, compute-optimal LLM scaling and benchmark label-error studies, but none of it transfers automatically to your system; the learning curve does.

</details>

**Follow-ups:**

- The learning curve is flat. Does that mean data work is done? (No: flat for same-distribution data; new sources, cleaner labels or new slices can shift the curve.)
- How would you estimate the noise floor $a$ from label quality? (Re-label a sample; compute observed metric of a perfect oracle under measured noise.)

**Red flags:**

- Chooses based on what is more interesting to build.
- No experiment, only slogans.

#### Q32.2 — Label sources and their biases
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** You are training a search ranker. Compare clicks, purchases, explicit ratings, human relevance judgments and LLM judgments as label sources. For each, name the dominant bias and one mitigation.

**Listen for:**

- Clicks: position and presentation bias, selection bias, clickbait; mitigation with propensity weighting or randomisation
- Purchases: sparse, delayed, confounded by price and availability; mitigation by delayed-label windows and multi-task learning
- Explicit ratings: self-selection and scale-use differences; per-user normalisation
- Human judgments: guideline proxy, judge is not the user; can label unexposed items
- LLM judgments: correlated systematic errors; calibration against human gold

<details markdown="1">
<summary>Model answer</summary>

- **Clicks.** Massive, fresh, but $P(\text{click}) = P(\text{examined} \mid \text{position})\,P(\text{relevant})$ under the examination hypothesis, so raw clicks teach position. They only exist for items the previous ranker showed (selection bias), and attractive snippets get clicks without satisfying (clickbait). Mitigations: inverse propensity weighting with propensities estimated from randomisation or intervention harvesting, position as a training-only feature set to a constant at serving, and using dwell or post-click satisfaction rather than click alone.
- **Purchases or conversions.** Closer to value, but sparse (two orders of magnitude rarer than clicks), delayed by hours to days, and confounded by price, stock and shipping, which are not relevance. Mitigations: wait for the attribution window or model delay explicitly, multi-task learning sharing representations with clicks (see [CVR and multi-task learning](./12_cvr_and_multi_task_learning.md)), and separate relevance from commercial features.
- **Explicit ratings.** Stated preference, but users who rate are self-selected and extreme; scale use differs across users and cultures. Mitigation: per-user centring, treating ratings as ordinal, modelling missing-not-at-random.
- **Human relevance judgments.** Controlled, can cover tail queries and *items the system never showed*, which makes them essential for recall evaluation. But judges guess intent for queries they did not issue, and the guideline encodes the product's theory of relevance. Mitigations: anchored guidelines, gold, redundancy, side-by-side judging, periodic checks that human judgments predict online metrics.
- **LLM judgments.** Scalable and consistent, but errors are systematic and correlated across items (all copies make the same mistake), with known position, length and self-preference biases, and limited knowledge of your catalogue and users. Mitigation: calibrate per slice against adjudicated human labels, randomise order, route low-confidence items to humans.

The principled position: no source is ground truth. Use behavioural signals for scale and freshness, human or LLM judgments for coverage and debiasing, and keep one small, expensive, carefully adjudicated set as the reference that arbitrates between the others.

</details>

**Follow-ups:**

- Which source would you use for the offline evaluation set, and why not clicks? (Human-judged, includes unexposed items; clicks are biased toward the production ranker, so the incumbent always wins.)
- How do you combine clicks and human labels in one model? (Multi-task heads or weighted objectives; human labels as a debiasing or distillation teacher.)

**Red flags:**

- Treats non-click as a relevance negative without qualification.
- Believes human labels are unbiased.

#### Q32.3 — Agreement and the kappa paradox
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Two annotators label 100 query-document pairs as relevant or not. Case A: both say relevant on 40, both say not on 40, and they disagree on 20, split evenly. Case B: both say relevant on 85, both not on 5, and they disagree on 10, split evenly. Compute raw agreement and Cohen's kappa for each, and explain what you would conclude.

**Listen for:**

- Correct $p_e$ from marginals
- Case B has higher raw agreement and lower kappa; explanation via prevalence
- What kappa does and does not tell you about label usefulness
- Alternatives: per-class agreement, Krippendorff's alpha, agreement with adjudicated gold

<details markdown="1">
<summary>Model answer</summary>

**Case A.** $p_o = 80/100 = 0.80$. Each annotator says relevant on $40 + 10 = 50$ items, so marginals are 0.5 and 0.5. $p_e = 0.5 \cdot 0.5 + 0.5 \cdot 0.5 = 0.5$. $\kappa = (0.80 - 0.50)/(1 - 0.50) = 0.60$.

**Case B.** $p_o = 90/100 = 0.90$. Each says relevant on $85 + 5 = 90$, marginals 0.9 and 0.1. $p_e = 0.81 + 0.01 = 0.82$. $\kappa = (0.90 - 0.82)/0.18 \approx 0.44$.

This is the **prevalence paradox**: when one class dominates, chance agreement is high, so kappa penalises the same raw agreement much more. Case B's annotators agree on only 5 of 15 items where at least one of them said "not relevant": agreement on the rare class is poor (positive-specific agreement $2 \cdot 85/(2 \cdot 85 + 10) = 0.94$, negative-specific $2 \cdot 5/(2 \cdot 5 + 10) = 0.50$). If the product decision hinges on catching irrelevant results (as it usually does in search quality), Case B's labels are much less useful than 90% agreement suggests.

Conclusions: report per-class agreement alongside kappa; for graded scales use Krippendorff's alpha with an ordinal metric so "perfect versus excellent" disagreements cost less than "perfect versus bad"; and stratify the sample so the rare class is well represented when measuring agreement. Kappa thresholds like 0.6 are conventions, not laws. The operational question is what agreement implies for the metric: if humans agree at 0.80 raw, an offline metric computed against a single annotator's labels cannot distinguish models whose differences are smaller than the noise that implies.

</details>

**Follow-ups:**

- With three annotators per item, which statistic would you use? (Fleiss' kappa or Krippendorff's alpha.)
- How do you turn agreement into a model-quality ceiling? (Use the human-versus-adjudicated agreement as the upper reference; compare models on adjudicated labels.)

**Red flags:**

- Computes $p_e$ as 0.5 regardless of marginals.
- Reports only raw agreement.

#### Q32.4 — MinHash and LSH for near-duplicate detection
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** You need to deduplicate 2 billion web documents before training. Explain MinHash and LSH banding, derive the candidate probability, and pick bands and rows for a Jaccard threshold around 0.8.

**Listen for:**

- $P(\text{minhash match}) = J$
- $P(\text{candidate}) = 1 - (1 - J^r)^b$ and threshold $\approx (1/b)^{1/r}$
- Trade-off between false positives (compute for verification) and false negatives (missed duplicates)
- Practicalities: shingling, normalisation, connected components, keeping one representative
- When to add semantic dedup

<details markdown="1">
<summary>Model answer</summary>

Shingle each document into word 5-grams (after lowercasing, whitespace and punctuation normalisation), giving a set $S$. For a random hash $h$, $\min_{s \in S_1} h(s) = \min_{s \in S_2} h(s)$ exactly when the minimum over $S_1 \cup S_2$ lies in $S_1 \cap S_2$, which has probability $J(S_1, S_2)$. So each MinHash is a Bernoulli($J$) indicator.

LSH: compute $m = b r$ MinHashes, group them into $b$ bands of $r$. A band matches with probability $J^r$; at least one of $b$ bands matches with probability $1 - (1 - J^r)^b$. The curve's steepest point is near $J^\ast = (1/b)^{1/r}$.

For a 0.8 threshold: $b = 20, r = 10$ gives $J^\ast = 0.05^{0.1} \approx 0.74$. Check: $J = 0.9 \to 1 - (1 - 0.349)^{20} \approx 0.9998$; $J = 0.8 \to 1 - (0.893)^{20} \approx 0.90$; $J = 0.5 \to \approx 0.019$. So at 200 hashes, we catch 90% of 0.8-similar pairs and few 0.5-similar pairs; candidates are then verified with the estimated or exact Jaccard. Pushing $r$ up sharpens the curve but needs more bands (more hashes) to keep recall.

System: each band hash becomes a key; documents sharing a key are candidates (a distributed group-by). Build a graph of verified duplicate pairs, take connected components (union-find), keep one representative per component (the highest-quality or earliest). Cost is linear in documents times hashes; 2B documents times 200 hashes is 400B hash computations, comfortably a few hours on a large cluster. Watch giant buckets from boilerplate (cookie banners), which create quadratic verification; strip boilerplate first or cap bucket sizes.

Add embedding-based semantic dedup when duplicates are paraphrases or translations, and always dedup evaluation sets against training sets first.

</details>

**Follow-ups:**

- Why might connected components over-merge? (Transitivity: A~B and B~C with A and C dissimilar; chains through templated pages.)
- How would you dedup user queries for a retrieval training set? (Normalise, then decide whether frequency should be preserved: dedup for diversity, but keep counts as weights.)

**Red flags:**

- Proposes pairwise comparison of all documents.
- Cannot explain why the minimum hash match probability equals Jaccard.

#### Q32.5 — How many labels does an evaluation actually need?
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Your team wants to compare two ranking systems with human relevance judgments. Product asks "how many labels do we need?" Give a back-of-envelope answer for (a) estimating the precision of one system to within ±2 points, and (b) detecting a 1-point difference between two systems. How does the design of the labelling task change the number?

**Listen for:**

- The binomial variance formula and solving for $n$, with a concrete number rather than "it depends".
- The difference between estimating a level and detecting a difference, and why the second is far more expensive.
- Paired designs (both systems judged on the same queries) and the discordant-pair argument.
- Clustering: many documents per query are not independent; the design effect.
- Converting judgments to rater-hours, and the effect of rater noise.

<details markdown="1">
<summary>Model answer</summary>

**(a) Estimating a level.** If precision is around $p = 0.8$, each judged item is a Bernoulli draw with variance $p(1-p) = 0.16$. A 95% interval of half-width $e$ needs

$$
n = \frac{z^2 \, p(1-p)}{e^2} = \frac{1.96^2 \times 0.16}{0.02^2} \approx 1{,}540.
$$

Worst case $p = 0.5$ gives about 2,400. That is cheap; nobody should argue about it.

**(b) Detecting a difference, unpaired.** If the two systems are judged on independent samples, the variance of the difference doubles, and you need power as well as significance. With $\alpha = 0.05$ two-sided and 80% power, $(z_{\alpha/2} + z_\beta)^2 \approx (1.96 + 0.84)^2 = 7.84$:

$$
n_{\text{per arm}} = \frac{7.84 \times 2p(1-p)}{\delta^2} = \frac{7.84 \times 0.32}{0.01^2} \approx 25{,}000.
$$

Fifty thousand judgments to see one point. This is where budgets die.

**Paired.** Judge both systems on the same query set. Most items are judged identically by construction (the systems return overlapping results, or both are right on easy queries). Let $d$ be the fraction of discordant items (one system right, the other wrong). The per-item difference $D_i \in \{-1, 0, 1\}$ has variance roughly $d - \delta^2 \approx d$, so

$$
n \approx \frac{7.84 \, d}{\delta^2}.
$$

With $d = 0.1$, that is about 7,800 items, a threefold saving; with $d = 0.05$ it is under 4,000. Better still, only judge the *differing* results: shared documents contribute nothing to the difference, so labelling them is waste. Interleaving-style "judge only the diff" protocols are the single biggest lever on evaluation cost.

**Clustering.** If you sample 200 queries and judge 10 results each, you do not have 2,000 independent items. With intra-query correlation $\rho$, the effective sample size is $n / (1 + (m-1)\rho)$; with $m = 10$, $\rho = 0.3$ the design effect is 3.7. Usually more queries with fewer results each beats fewer queries judged deeply, for the same budget. Bootstrap over queries, not over items, when computing intervals.

**Rater noise.** If raters agree with the truth with accuracy $a$, the observed rate is attenuated toward 0.5 and the effective effect size shrinks by a factor of roughly $2a - 1$; required $n$ grows by $1/(2a-1)^2$. At $a = 0.9$ that is 1.56x more labels, or you pay for triple-labelling on the discordant items only.

**Cost.** At roughly 30 seconds per judgment, 8,000 paired judgments is about 65 rater-hours; 50,000 unpaired is over 400. The decision is a design decision, not a procurement one.

</details>

**Follow-ups:**

- The metric is NDCG@10 rather than precision. How would you size it? (Pilot, estimate per-query variance of the delta, bootstrap.)
- How do you choose which documents to judge when the two rankers retrieve mostly different results?
- When is it acceptable to stop early on an evaluation, and what does it do to the error rate?

**Red flags:**

- Treats every judged document as independent.
- Cannot produce an order-of-magnitude number without a calculator.
- Proposes labelling both full result lists in a paired comparison, including identical results.

#### Q32.6 — Splitting data so the offline number means something
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** A new query-document relevance model shows +6% offline AUC on a random 80/20 split of labelled pairs, and nothing online. Before anyone touches the model, what is wrong with the split, and how should a held-out set for search or recommendation data be constructed?

**Listen for:**

- Leakage through shared entities: the same query, document, or user in train and test.
- Near-duplicates crossing the split (templated queries, syndicated documents, re-labelled items).
- Temporal leakage: features or labels computed with information from after the prediction time.
- Grouped and time-based splits as defaults, with the split mirroring how the model will be used.
- Keeping a frozen, versioned test set separate from data the team iterates on.

<details markdown="1">
<summary>Model answer</summary>

A random row-level split answers the question "can the model interpolate between rows it has nearly seen?" Production asks a different question: "can it score queries, documents and moments it has not seen?" A 6-point offline gain with no online movement is the signature of the gap between those questions.

**Entity leakage.** Labelled pairs are clustered. The query "cheap flights to rome" may have 40 judged documents; a random split puts 32 in train and 8 in test, and the model learns a per-query prior (this query has mostly relevant results) that it can exploit in test. The same for documents with many judgments and users with many interactions. Fix: split by group, using the unit that will be new at serving time. For head queries that recur, a query-level split may be too pessimistic; for tail queries (most of the traffic by distinct count) it is the honest one. Often you report both.

**Near-duplicate leakage.** Group splits by exact ID still leak if "rome flights cheap" and "cheap flights rome" land on opposite sides, or a syndicated article exists under 12 URLs. Cluster with normalised text or MinHash first, then split by cluster. Label sets built by repeated rounds of active learning are especially prone: the same hard item gets re-sampled and re-labelled.

**Temporal leakage.** For behavioural labels, the split must be by time: train on weeks 1 to 4, test on week 5. Random splits let the model see the future popularity of an item. Worse, features computed as of "now" (cumulative click counts, the current version of the document) rather than as of the event time leak the label directly; a point-in-time feature join is non-negotiable. A gap between train end and test start the size of the label delay (for conversions, often days) avoids partially observed labels on the boundary.

**Distribution match.** The test set should be sampled the way traffic arrives (query-frequency weighted), plus separate slices for tail, new items and new users, so that a head-only gain is visible as such.

**Governance.** Keep a frozen golden test set, versioned and never used for tuning or for active-learning selection; a "dev" set absorbs the repeated peeking. Refresh the golden set on a schedule, and re-score the incumbent on every refresh so comparisons stay apples to apples.

The quick diagnostic: re-run the comparison on a group-and-time split. If the 6 points collapse to 1, the model learned the split, not the task.

</details>

**Follow-ups:**

- For a two-tower retrieval model, which entity should define the split, and does the answer differ for the query and item towers?
- How large a time gap do you leave for a conversion label with a 7-day attribution window?
- Your golden set is two years old. How do you tell whether it is stale?

**Red flags:**

- "We used stratified k-fold cross-validation, so it is fine."
- Does not mention point-in-time correctness of features.
- Tunes hyperparameters on the same set used to report the final number.

### Depth

#### Q32.7 — Noise transition matrices and loss correction
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** Labels in a three-class intent classifier are noisy with a known class-conditional transition matrix $T$. Derive forward and backward loss correction, prove that backward correction is unbiased, and tell me which you would use and how you would get $T$.

**Listen for:**

- $\tilde{p} = T^\top p$ and forward loss $\ell(T^\top \hat{p}, \tilde{y})$
- Backward $T^{-1}\boldsymbol{\ell}$ and the one-line unbiasedness proof
- Variance and negative losses of backward correction; conditioning of $T$
- Estimating $T$: anchor points, clean subset, confident learning
- Binary case: ranking preserved, calibration destroyed

<details markdown="1">
<summary>Model answer</summary>

Setup: $T_{ij} = P(\tilde{y} = j \mid y = i)$, independent of $x$. The noisy class posterior is $\tilde{p}(x) = T^\top p(x)$.

**Forward.** Let the network output $\hat{p}(x)$, interpreted as the clean posterior. Compute the loss on the noisy label after passing through the channel: $\ell_\to = -\log (T^\top \hat{p}(x))_{\tilde{y}}$. Minimising expected log loss on noisy data drives $T^\top \hat{p}$ toward $\tilde{p} = T^\top p$; if $T$ is invertible, $\hat{p} \to p$. At inference, use $\hat{p}$ directly. It is a fixed linear layer on the softmax, trivial to implement.

**Backward.** Let $\boldsymbol{\ell}(\hat{p}) = (\ell(\hat{p}, 1), \dots, \ell(\hat{p}, K))^\top$. Define $\ell_\leftarrow(\hat{p}, \tilde{y}) = (T^{-1}\boldsymbol{\ell}(\hat{p}))_{\tilde{y}}$. For a fixed clean label $y$:

$$
\mathbb{E}_{\tilde{y} \mid y}[\ell_\leftarrow] = \sum_j T_{yj} (T^{-1}\boldsymbol{\ell})_j = (T T^{-1} \boldsymbol{\ell})_y = \ell(\hat{p}, y).
$$

So the corrected noisy risk equals the clean risk in expectation, for any loss. But $T^{-1}$ has negative entries and large norm when $T$ is near-singular (say 40% symmetric noise over 3 classes gives diagonal 0.6 and off-diagonals 0.2; $T^{-1}$ has diagonal 2.0 and off-diagonals $-0.5$; at 2/3 noise it is singular), so per-example losses can be negative and unbounded below with CE, gradients are high-variance and deep nets overfit by driving some losses to minus infinity. Forward correction is the practical default; backward is mainly useful with bounded losses.

**Getting $T$.** (1) A small clean set, re-labelled by experts: $T_{ij}$ is the empirical fraction of clean-$i$ items with noisy label $j$; 300 items per class gives row estimates within roughly $\pm$5 points. (2) Anchor points: train on noisy data, take for each class the examples with highest $\hat{p}_i$, assume they truly are class $i$, and read row $i$ of $T$ off their noisy posteriors $\tilde{p}$. (3) Confident learning's estimated joint $\hat{Q}$ normalised by row.

**Binary sanity check.** With symmetric rate $\eta$, $\tilde{p} = (1 - 2\eta)p + \eta$: monotone, so rankings and AUC are unaffected in the limit, but probabilities are squashed; forward correction or post-hoc recalibration on clean data restores calibration. That matters for ads (calibrated pCTR feeds the auction) far more than for organic ranking.

</details>

**Follow-ups:**

- What breaks when noise is instance-dependent? (Class-conditional $T$ is misspecified; hard examples are noisier; correction under- or over-corrects by region.)
- Can you learn $T$ jointly with the network? (Yes, with a noise adaptation layer, but identifiability needs regularisation or anchors; otherwise the network can absorb noise into $T$ or vice versa.)

**Red flags:**

- Writes $T p$ instead of $T^\top p$ without noticing the row convention.
- Claims backward correction is always preferable because it is unbiased.

#### Q32.8 — Robust losses and co-teaching
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** Why is cross-entropy sensitive to label noise and MAE robust? If MAE is robust, why does nobody train with it? Then explain co-teaching and when it would hurt you in a recommendation or search context.

**Listen for:**

- Symmetric loss condition and the Ghosh et al. result
- Gradient weighting: CE weights by $1/\hat{p}_y$, MAE by $\hat{p}_y$; underfitting
- GCE as an interpolation
- Memorisation dynamics; small-loss selection; cross-update rationale
- Tail and hard-example discarding as the main risk

<details markdown="1">
<summary>Model answer</summary>

**Why CE is fragile.** CE $= -\log \hat{p}_y$. Its gradient with respect to the logit of the labelled class is $\hat{p}_y - 1$, and its gradient with respect to the network output probability is $-1/\hat{p}_y$, so a confidently wrong label (true class predicted at 0.99, label says another class with $\hat{p}_y = 0.001$) produces a huge push. Over-parameterised networks eventually memorise all those wrong labels.

**Why MAE is robust.** A loss is symmetric if $\sum_k \ell(f(x), k) = C$. For MAE on the simplex, $\ell(\hat{p}, k) = 2(1 - \hat{p}_k)$, so $\sum_k \ell = 2(K-1)$. Under symmetric noise with rate $\eta$, the noisy risk is $R_\eta(f) = (1 - \eta)R(f) + \frac{\eta}{K-1}\big(C - R(f)\big) = \big(1 - \frac{\eta K}{K-1}\big)R(f) + \text{const}$, a positive multiple of the clean risk when $\eta < (K-1)/K$, so the minimisers coincide.

**Why nobody uses plain MAE.** Its gradient with respect to the logits scales with $\hat{p}_y(1 - \hat{p}_y)$-like terms; examples the model currently gets badly wrong, which include the hard *clean* examples, receive almost no gradient. Training is slow and underfits, especially with many classes. **Generalised cross-entropy** $\ell_q = (1 - \hat{p}_y^q)/q$ has gradient equal to CE's gradient multiplied by $\hat{p}_y^q$: a tunable down-weighting of low-confidence examples ($q = 0.7$ is a common choice). Symmetric CE adds a reverse-CE term for the same effect.

**Co-teaching.** Networks fit clean patterns before memorising noise, so early in training noisy examples have high loss. Two networks $A$ and $B$ each rank the mini-batch by their own loss, keep the $R(t)$ smallest-loss fraction and give it to the *other* network for its update. $R(t)$ decays from 1 to $1 - \hat{\eta}$ over the first $T_k$ epochs. The cross-update matters because a single network's selection errors are self-confirming; two differently initialised networks make different errors, so each filters some of the other's mistakes.

**When it hurts in search and recsys.** Small-loss selection equates "hard" with "noisy". In recommendation, hard examples are disproportionately cold-start items, niche users, long-tail queries and new intents. A 20% drop rate can remove most of the tail signal, improving aggregate offline metrics while degrading coverage and new-item performance. Also, implicit-feedback noise is not symmetric (non-clicks on unseen items are structured missingness), so the theory does not apply cleanly. Mitigations: select per stratum (per item-popularity band) rather than globally, use soft down-weighting instead of hard dropping, and evaluate on tail slices explicitly.

</details>

**Follow-ups:**

- How do you set the forget rate without knowing $\eta$? (Estimate from a clean sample or confident learning; tune on a clean validation set.)
- How would you apply these ideas to click labels? (Better: model the noise source, e.g. position bias and dwell thresholds, than treat it as generic noise.)

**Red flags:**

- Cannot state the symmetric-loss condition.
- Treats sample selection as free of side effects.

#### Q32.9 — Implement confident learning
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** Given noisy labels and out-of-sample predicted probabilities for $n$ examples over $K$ classes, write code to compute the confident joint, estimate the noise joint distribution, and return the indices most likely to be mislabelled.

**Listen for:**

- Out-of-sample probabilities (cross-validation), not training-set predictions
- Per-class thresholds as mean self-confidence
- Row calibration to observed label counts
- Ranking flagged items by self-confidence or margin
- Handling classes with no examples and items above no threshold

<details markdown="1">
<summary>Model answer</summary>

```python
import numpy as np

def confident_learning(labels: np.ndarray, probs: np.ndarray):
    """labels: int array [n], noisy labels in 0..K-1.
    probs: float array [n, K], out-of-sample predicted probabilities.
    Returns estimated joint Q[noisy, true] and indices of likely label issues."""
    n, K = probs.shape
    thresholds = np.full(K, np.inf)
    for k in range(K):
        mask = labels == k
        if mask.any():
            thresholds[k] = probs[mask, k].mean()

    C = np.zeros((K, K), dtype=np.float64)
    true_guess = np.full(n, -1)
    for i in range(n):
        above = np.flatnonzero(probs[i] >= thresholds)
        if above.size == 0:
            continue
        j = above[np.argmax(probs[i, above])]
        true_guess[i] = j
        C[labels[i], j] += 1

    label_counts = np.bincount(labels, minlength=K).astype(np.float64)
    row_sums = C.sum(axis=1, keepdims=True)
    C_cal = np.divide(C, row_sums, out=np.zeros_like(C), where=row_sums > 0)
    C_cal *= label_counts[:, None]
    Q = C_cal / C_cal.sum()

    # Prune by noise rate: for each off-diagonal cell, flag the
    # n * Q[i, j] examples labelled i with the highest margin for class j.
    issues = []
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            num = int(round(n * Q[i, j]))
            if num == 0:
                continue
            cand = np.flatnonzero(labels == i)
            margin = probs[cand, j] - probs[cand, i]
            issues.extend(cand[np.argsort(-margin)[:num]].tolist())
    issues = np.unique(np.array(issues, dtype=np.int64))
    order = np.argsort(probs[issues, labels[issues]])
    return Q, issues[order]
```

Notes. The probabilities must be out-of-sample (K-fold cross-validated); in-sample predictions have memorised the noise and find nothing. Per-class thresholds handle imbalance: a model that predicts the majority class at 0.9 on average and a minority class at 0.4 needs different bars. Calibrating rows to observed counts corrects for items that pass no threshold. The returned list is sorted by self-confidence so reviewers see the most suspicious first; the simpler variant flags exactly the off-diagonal confident-joint entries. In production, send the top flagged items to adjudication, measure the precision of flags (typically well above random but far from 100%), and only auto-remove when precision on a sample justifies it. Report $\sum_{i \ne j} Q_{ij}$ as the estimated label-noise rate per source and track it over time as a data-quality metric.

</details>

**Follow-ups:**

- The model is miscalibrated. Does the method still work? (Largely: per-class thresholds make it robust to some miscalibration; temperature scaling first still helps.)
- How would you apply this to pairwise relevance labels? (Treat graded labels as classes; or apply to pair preferences; flag by disagreement with a cross-encoder ensemble.)

**Red flags:**

- Uses training-set predictions.
- Deletes all flagged examples without review, including from the test set.

#### Q32.10 — Annotator quality with Dawid-Skene
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** You have three labels per item from a crowd pool of 200 annotators with very different reliability, plus 2% gold items. Majority vote is your current aggregation. Derive the Dawid-Skene model, sketch EM, and tell me when it beats majority vote and when it fails.

**Listen for:**

- Per-annotator confusion matrices and latent true class
- E-step posterior and M-step closed forms
- Exploits systematically biased annotators; soft labels
- Failure modes: sparse annotators, label switching, correlated errors, item difficulty
- Use of gold to anchor and to evaluate the aggregator

<details markdown="1">
<summary>Model answer</summary>

Model: item $i$ has latent class $z_i \sim \text{Cat}(\rho)$; annotator $a$ labels it $l$ with probability $\pi^{(a)}_{z_i l}$, independently of other annotators given $z_i$. With counts $n_{ial}$, the complete-data log-likelihood is $\sum_i \sum_k \mathbb{1}[z_i = k]\big(\log \rho_k + \sum_{a,l} n_{ial} \log \pi^{(a)}_{kl}\big)$.

E-step: $T_{ik} = P(z_i = k \mid \text{labels}) \propto \rho_k \prod_{a,l} (\pi^{(a)}_{kl})^{n_{ial}}$. M-step: $\pi^{(a)}_{kl} \propto \sum_i T_{ik} n_{ial}$ (normalised over $l$), $\rho_k = \frac{1}{N}\sum_i T_{ik}$.

```python
import numpy as np

def dawid_skene(counts: np.ndarray, n_iter: int = 50, eps: float = 1e-6):
    """counts[i, a, l]: times annotator a gave label l to item i."""
    n, A, K = counts.shape
    T = counts.sum(axis=1) + eps                 # majority-vote initialisation
    T /= T.sum(axis=1, keepdims=True)
    for _ in range(n_iter):
        rho = T.mean(axis=0)
        pi = np.einsum("ik,ial->akl", T, counts) + eps
        pi /= pi.sum(axis=2, keepdims=True)
        log_T = np.log(rho)[None, :] + np.einsum("ial,akl->ik", counts, np.log(pi))
        log_T -= log_T.max(axis=1, keepdims=True)
        T = np.exp(log_T)
        T /= T.sum(axis=1, keepdims=True)
    return T, pi, rho
```

**When it beats majority vote.** With three labels per item, majority vote treats a 95%-accurate expert and a 55%-accurate spammer equally. Dawid-Skene weights each vote by the log-likelihood ratio implied by that annotator's confusion matrix. It also exploits *biased but consistent* annotators: someone who maps "partially relevant" to "relevant" every time still carries information once their confusion matrix is known. And it yields calibrated-ish soft labels usable as training targets. Gains are largest when reliability is heterogeneous and redundancy is low.

**When it fails.** (1) Sparse annotators: someone with 15 labels has a $K \times K$ confusion matrix estimated from almost nothing; use Bayesian priors (Dirichlet smoothing) or pool annotators by cohort. (2) Label switching and degenerate optima: EM can converge to a permuted or collapsed solution; initialise from majority vote and clamp gold items' posteriors to their known labels. (3) Correlated errors: annotators trained on the same misleading guideline make the same mistake, violating conditional independence; the model becomes overconfident in the wrong answer. No aggregation fixes a guideline bug. (4) Item difficulty: hard items confuse everyone; models like GLAD add per-item difficulty.

**Using gold.** Gold serves two purposes: anchoring EM and, held out, measuring the aggregator. Report accuracy of majority vote versus Dawid-Skene on held-out gold; if Dawid-Skene does not win there, do not ship it. Use the per-annotator confusion matrices operationally: route hard tasks to reliable annotators, retrain or remove the bottom decile, and pay attention to drift in an annotator's matrix over weeks.

</details>

**Follow-ups:**

- How would you choose redundancy per item adaptively? (Stop requesting labels once the posterior max exceeds a threshold; request more on disagreement.)
- How does this relate to Snorkel's label model? (Same idea with labelling functions as annotators, plus abstains and dependency modelling.)

**Red flags:**

- Assumes all annotators have a single scalar accuracy without noticing asymmetric confusions.
- No plan for degenerate EM solutions.

#### Q32.11 — Weak supervision with labelling functions
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** You need a classifier that detects "query intends a local business" across 40 markets, and you have no labels. Design a weak-supervision approach. How does the label model estimate labelling-function accuracies without ground truth, and what goes wrong?

**Listen for:**

- Concrete labelling functions: lexicon, map clicks, entity linker, existing classifiers, LLM prompt
- Label model from agreements; conditional independence and its violation
- End model trained on probabilistic labels generalises beyond LF coverage
- Small labelled dev set for LF development and final evaluation
- Coverage and per-market biases

<details markdown="1">
<summary>Model answer</summary>

**Labelling functions.** (1) Lexicon of local intents ("near me", "open now", cuisine and service terms) per language, abstaining otherwise. (2) Behavioural: query led to a map-pack click or directions request in logs, positive; strong click on non-local content, negative. (3) Entity linker: query contains a business-category entity plus a location entity. (4) Existing English local-intent classifier, translated queries or multilingual embeddings. (5) An LLM prompt with a rubric, used as one more LF rather than as truth. (6) Negative LFs: navigational queries to global brands, informational question patterns.

**Label model.** Each LF outputs $\lambda_j \in \{-1, 0, +1\}$. Assuming conditional independence given $y$ and balanced classes, $\mathbb{E}[\lambda_i \lambda_j] = a_i a_j$ on items where both vote, with $a_j = 2\,\text{acc}_j - 1$. From three LFs, $|a_1| = \sqrt{\mathbb{E}[\lambda_1\lambda_2]\mathbb{E}[\lambda_1\lambda_3]/\mathbb{E}[\lambda_2\lambda_3]}$, and similarly for the others, all from unlabelled agreement rates. Snorkel generalises this to a factor graph with abstains, class balance and modelled dependencies, then produces $P(y \mid \lambda(x))$.

**End model.** Train a multilingual transformer on unlabelled queries with soft labels and a noise-aware loss (expected CE under the label distribution). It learns from query text, so it covers queries where every LF abstains, and usually beats the label model itself.

**Evaluation and development.** Hand-label 300 queries per market for a dev set (LF iteration) and a separate test set. Check per-LF coverage, conflict and empirical accuracy on dev.

**What goes wrong.** Correlated LFs (lexicon and LLM both triggered by "restaurant") violate independence and get double-counted, inflating confidence. Behavioural LFs inherit the production system's bias: map clicks only happen where a map pack was shown, so the LF learns the old classifier's decision boundary. Coverage is uneven across markets: lexicons are rich in English and thin in Thai, so the label model is confident where it is easy and silent where it is hard. And the class-balance prior strongly affects the posterior when LFs are weak; estimate it per market from the dev set.

</details>

**Follow-ups:**

- When would you skip weak supervision and just buy labels? (Small label space, stable task, and labels cheap relative to engineer time writing LFs.)
- How would an LLM change this design? (LLM as a strong LF or as direct labeller with calibration; weak supervision still useful to combine it with cheap behavioural signals.)

**Red flags:**

- Trains directly on the majority vote of LFs and evaluates on LF-labelled data.
- No ground-truth evaluation set.

#### Q32.12 — Active learning and its traps
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** You have budget for 20,000 human labels per month to improve a harmful-content classifier for a recommendation feed with 0.3% prevalence. Design the sampling strategy. Then: your active learning looks great offline but the launch disappoints. What happened?

**Listen for:**

- Prevalence problem: random sampling finds 60 positives in 20,000
- Mix of uncertainty, diversity and a random slice
- Separate random or stratified evaluation set; importance weighting for prevalence estimates
- Distribution shift and miscalibrated uncertainty; model-specific selection
- Evaluating on the actively selected set as the classic bug

<details markdown="1">
<summary>Model answer</summary>

**Prevalence first.** At 0.3%, a random 20,000 contains about 60 positives: useless for training, barely useful for measuring recall. So most budget must be targeted.

**Design per month.**

- 12,000 by **uncertainty plus diversity**: score the candidate pool, keep items with predicted probability in an uncertainty band (or high BALD score with an ensemble), embed them, and pick a diverse batch with $k$-centre or $k$-means++ on gradient embeddings (BADGE) so we do not label 500 near-duplicates of one meme.
- 4,000 by **stratified score sampling**: bins of predicted score across the full range, sampled with known inclusion probabilities. Gives an unbiased estimate of precision and recall at every threshold via Horvitz-Thompson weights $1/\pi_i$, and finds false negatives at low scores.
- 2,000 **uniform random** from traffic: guards the prevalence estimate and catches unknown unknowns.
- 2,000 for **disagreement and escalations**: items where the production and candidate models disagree, and user reports.

Training uses everything; evaluation uses only the stratified and random portions, reweighted to the population.

**Why the launch disappointed.** (1) Offline evaluation on the actively selected pool: those items are hard by construction and not distributed like traffic; or worse, the evaluation set was selected by the same model, inflating gains. (2) Sampling bias in training: uncertainty sampling concentrated labels near the old decision boundary; the classifier improved there and regressed elsewhere, and the training distribution's prevalence (now 30% positives) miscalibrated scores, so the launch threshold was wrong. Fix with importance weights or recalibration on the random slice. (3) Distribution shift: new content types appeared; uncertainty estimates were confidently wrong on them (the model was confident and wrong, so they were never selected). Only the random and stratified slices could surface them. (4) Model dependence: labels selected by last quarter's model were less informative for this quarter's architecture.

The overarching lesson: active learning optimises label efficiency for training; it must never be allowed to define the evaluation distribution.

</details>

**Follow-ups:**

- How do you estimate recall when positives are this rare? (Stratified sampling by score with inclusion probabilities; Horvitz-Thompson; confidence intervals via bootstrap.)
- When does active learning fail to beat random? (Cold start with a weak model, large batches without diversity, high label noise; outlier selection.)

**Red flags:**

- Evaluates on the actively labelled set.
- Ignores the prevalence change when setting thresholds.

#### Q32.13 — Estimate precision and recall over a billion items with 3,000 labels
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** A classifier flags low-quality documents in a corpus of one billion. Positives are about 0.5% of the corpus. You have budget for 3,000 human labels and must report prevalence, precision at the deployed threshold, and recall, each with a confidence interval. Write the sampling plan and the estimator.

**Listen for:**

- Uniform random sampling yields about 15 positives: useless for recall.
- Stratifying by model score, with strata defined on the full population so $N_h$ is known exactly.
- Neyman allocation using calibrated scores as a prior for within-stratum variance.
- Correct weighting back to the population; recall as a ratio estimator.
- Interval by stratified bootstrap or delta method; finite-population correction is negligible here.

<details markdown="1">
<summary>Model answer</summary>

Uniform sampling fails: 3,000 draws at 0.5% prevalence gives about 15 positives, so recall (which needs the positives the model *missed*) has an interval spanning almost everything. Score-stratified sampling fixes this: bucket the whole corpus by model score (say 10 quantile-ish buckets, finer at the top), so every stratum size $N_h$ is known. Sample $n_h$ items per stratum, label them, and estimate each stratum's positive rate $\hat p_h$.

Population positives and their variance:

$$
\hat T = \sum_h N_h \hat p_h, \qquad \widehat{\mathrm{Var}}(\hat T) = \sum_h N_h^2 \frac{\hat p_h (1 - \hat p_h)}{n_h - 1}.
$$

Allocation: Neyman allocation minimises variance for a fixed budget with $n_h \propto N_h S_h$, where $S_h = \sqrt{p_h(1-p_h)}$. Use the mean calibrated score in each stratum as a prior for $p_h$, and enforce a floor (say 50 per stratum) so a wrong prior cannot starve a stratum. The low-score strata are enormous and nearly all negative, but they hide the false negatives that decide recall; Neyman allocation still sends them a meaningful share because $N_h$ is huge.

Precision at threshold $t$ uses only strata above $t$ (align a stratum boundary with $t$); recall is a ratio of two correlated estimates, so bootstrap within strata.

```python
import numpy as np

def neyman_allocation(N_h, p_prior, budget, floor=50):
    N_h, p = np.asarray(N_h, float), np.clip(np.asarray(p_prior, float), 1e-3, 0.5)
    w = N_h * np.sqrt(p * (1 - p))
    n = np.maximum(floor, np.floor(budget * w / w.sum())).astype(int)
    return np.minimum(n, N_h.astype(int))

def estimate(N_h, labels_per_stratum, above_threshold, n_boot=2000, seed=0):
    """labels_per_stratum: list of 0/1 arrays; above_threshold: bool per stratum."""
    rng = np.random.default_rng(seed)
    N_h = np.asarray(N_h, float)
    above = np.asarray(above_threshold, bool)

    def point(samples):
        p = np.array([s.mean() for s in samples])
        pos = N_h * p
        prevalence = pos.sum() / N_h.sum()
        precision = pos[above].sum() / N_h[above].sum()
        recall = pos[above].sum() / max(pos.sum(), 1e-12)
        return prevalence, precision, recall

    est = point(labels_per_stratum)
    boots = np.array([
        point([rng.choice(s, size=len(s), replace=True) for s in labels_per_stratum])
        for _ in range(n_boot)
    ])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {k: (e, l, h) for k, e, l, h in
            zip(["prevalence", "precision", "recall"], est, lo, hi)}
```

Practical points the strong candidate raises unprompted:

- **Zero-positive strata.** If a low stratum of 400 million items has 0 positives in 300 labels, $\hat p_h = 0$ and the bootstrap says zero variance, which is false. Use a rule-of-three upper bound ($3/n_h$) or a Beta prior, and report recall as a range. This single stratum usually dominates recall uncertainty.
- **Freeze the sample.** Draw strata and samples from a snapshot; if the model is retrained, the old labels remain valid (labels attach to items), but strata must be recomputed and re-weighted.
- **Reuse.** The same labelled sample evaluates the next model by post-stratifying on the new model's scores, as long as you keep the original inclusion probabilities and weight by $1/\pi_i$ (Horvitz-Thompson).

</details>

**Follow-ups:**

- Raters are 92% accurate. How does that bias recall, and how would you correct it?
- How would you extend this to estimate the recall of two classifiers combined with OR?
- Why not just use the calibrated scores to estimate prevalence and skip labelling?

**Red flags:**

- Samples uniformly, or samples only from flagged items and calls that recall.
- Forgets to weight strata back by $N_h$ and reports the raw labelled positive rate.
- Treats a zero-positive stratum as proof of zero false negatives.

#### Q32.14 — Absolute grades or side-by-side preferences?
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** You are setting up human evaluation for a generative answer feature in search. One camp wants 5-point absolute quality grades per answer; the other wants side-by-side (SxS) preference judgments between two systems. Compare them, show how you would turn many pairwise judgments into a ranking of several systems, and name the biases you must design out.

**Listen for:**

- SxS has higher agreement and sensitivity; absolute grades are reusable and give a level, not just an ordering.
- Bradley-Terry: $P(i \succ j) = \sigma(s_i - s_j)$, fit by maximum likelihood; ties handled explicitly.
- Position (left/right) bias, length bias, and the need for randomisation and balanced designs.
- Pairwise labels go stale when a new system arrives; absolute labels attach to an artefact.
- Intervals via bootstrap over prompts, not over judgments.

<details markdown="1">
<summary>Model answer</summary>

**Why SxS is more sensitive.** Absolute grading asks raters to hold a stable internal scale across hours and across raters; they do not. Each rater has an offset and a compression (some never give 5), and a 0.1-point mean difference between two systems is smaller than rater-to-rater offset variance. A side-by-side judgment cancels the rater offset because both items are seen with the same scale in the same moment. In practice inter-rater agreement on "which is better" is materially higher than on exact grade, and fewer judgments are needed to detect the same difference.

**Why absolute grades still matter.** They give a level ("38% of answers are rated poor or worse"), which is what launch criteria and quality floors are written against. They are reusable: an answer graded once stays graded, while a pairwise judgment between systems A and B says nothing about new system C. And they diagnose: "factuality 2/5" is actionable; "B preferred" is not unless you also collect reason codes. A common resolution is SxS for launch decisions, absolute grades with rubric dimensions on a smaller sample for tracking and diagnosis.

**From pairs to a ranking.** With $K$ systems and many pairwise judgments, the Bradley-Terry model assigns each system a strength $s_k$:

$$
P(i \succ j) = \frac{e^{s_i}}{e^{s_i} + e^{s_j}} = \sigma(s_i - s_j).
$$

Given $w_{ij}$ wins of $i$ over $j$, maximise

$$
\ell(s) = \sum_{i \ne j} w_{ij} \log \sigma(s_i - s_j),
$$

which is logistic regression on difference features; fix $s_1 = 0$ for identifiability and add a small L2 penalty in case some system never loses. Ties: either split them as half a win each, or use the Davidson extension with a tie parameter. The comparison graph must be connected, and the estimate is most precise when pairs are between systems of similar strength, so adaptive pairing (compare the close ones more) saves labels. Get intervals by bootstrapping prompts, since judgments on the same prompt are correlated. This is the same machinery behind public LLM arenas, and the same caveats apply: strengths are relative to the prompt distribution.

**Biases to design out.**

- **Position bias:** raters (and LLM judges even more) favour one side. Randomise sides per item and estimate the bias from the side-swapped data; for LLM judges, judge both orders and count only consistent verdicts.
- **Length and style bias:** longer, more confident, better formatted answers win independent of correctness. Use rubrics that ask about correctness first, and report win rate stratified by length difference.
- **Identical-ish pairs:** force-choice inflates noise; allow "about the same" and model it.
- **Prompt mix:** win rate on easy prompts dilutes differences; stratify by query class.

</details>

**Follow-ups:**

- A new system D arrives. What is the minimum labelling to place it on the existing scale?
- Bradley-Terry assumes transitivity. What do you do when A beats B, B beats C and C beats A on your data?
- How would you convert an SxS win rate into an expected change in an online metric?

**Red flags:**

- Averages 5-point grades across raters with no thought for rater offsets.
- Reports a win rate without randomising left/right presentation.
- Thinks pairwise judgments can be reused to evaluate a system that was not in the comparison.

### Staff

#### Q32.15 — Replacing human relevance raters with an LLM
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Your search team spends heavily on human relevance judgments for training a cross-encoder and for offline evaluation. Leadership wants to replace them with an LLM judge. Design the pipeline, the validation that would convince you, the cost model, and what you would refuse to replace.

**Listen for:**

- Calibration against adjudicated human labels per slice, relative to human-human agreement
- Bias controls: position, length, self-preference, prompt sensitivity
- Selective routing by confidence; humans on hard slices and for auditing
- Separate roles: training labels versus evaluation labels; circularity risk
- Cost per label with explicit token math; distillation into a small serving model

<details markdown="1">
<summary>Model answer</summary>

**Pipeline.** Sample query-document pairs stratified by query frequency, locale and category. The LLM receives the same graded guideline the humans use (four levels with anchored examples), the query, the document fields and optionally user-visible context, and outputs a label plus rationale. Use two prompts (or two models from different families) and measure self-consistency; for pairwise judgments, evaluate both orders and average.

**Validation.** Build a 5,000-pair reference set with three expert labels and adjudication. Compute three numbers per slice: human-human agreement (Krippendorff's alpha, ordinal), LLM-versus-adjudicated, and single-human-versus-adjudicated. The LLM replaces a single human on a slice only if its agreement is not worse than a single human's, within a confidence interval. Then the decisive test: do model rankings change? Evaluate five historical model pairs whose A/B outcomes are known; LLM-based offline metrics should order them the same way human-based ones did (and the A/B tests did). Published industrial work (e.g. Thomas et al., 2024, on LLM relevance labelling at a large search engine) found LLM labels can match or approach typical crowd-worker quality, but results are prompt- and domain-sensitive, so this validation is not optional.

**Routing.** Recalibrate the LLM's confidence (token log-probability over labels, or agreement across samples) with isotonic regression on gold. Accept above a threshold chosen to hit target accuracy; route the rest (typically 10 to 25%) to humans. Always route certain slices: new verticals, legal or medical queries, and queries in languages where validation is weak.

**Cost.** Human: USD 20 per hour, 60 judgments per hour, triple-labelled, with 10% gold, about USD 1.10 per final label. LLM: 1,500 input and 60 output tokens per judgment, at illustrative prices of USD 0.5 and 2 per million, is about USD 0.00087; with two prompts, about USD 0.002. For 5 million labels a year: humans about USD 5.5M, LLM about USD 10k plus 20% routed to humans (USD 1.1M). The saving is large but the residual human budget is the expensive part, and it is exactly where quality lives.

**Distillation.** The LLM cannot score billions of pairs online; train the serving cross-encoder (and via it the bi-encoder, see [Cross-encoders, late interaction and distillation](./08_cross_encoders_late_interaction_and_distillation.md)) on millions of LLM labels.

**What I would not replace.** (1) The adjudicated reference set itself: if the LLM labels the evaluation set and also trains the student, offline metrics measure agreement with the LLM, and the LLM's blind spots become invisible. (2) Periodic human audits of the judge, since model upgrades silently change label distributions. (3) Guideline ownership: product quality decisions should not be delegated to a prompt.

</details>

**Follow-ups:**

- The LLM agrees with humans at 0.75 alpha overall but 0.45 on product queries with model numbers. What now? (Route that slice to humans; add retrieval-augmented catalogue context to the judge; re-validate.)
- The vendor upgrades the LLM. What do you do? (Pin versions; re-run the reference validation before switching; version labels by judge.)

**Red flags:**

- Uses the LLM to label both training and evaluation without a human reference.
- No per-slice validation.

#### Q32.16 — Synthetic query generation for a new domain
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** You are launching retrieval over a new corpus of 5 million technical support documents with no query logs. Design an InPars or Promptagator-style synthetic training set for a bi-encoder. How do you filter, how do you know it worked, and what are the risks of iterating this loop?

**Listen for:**

- Few-shot query generation per document, with style examples resembling real queries
- Filtering: generator likelihood, reranker score, round-trip consistency
- Hard negatives and false negatives in synthetic data
- Evaluation on a small real query set, not synthetic held-out
- Collapse, diversity loss and real-data anchoring

<details markdown="1">
<summary>Model answer</summary>

**Generation.** Sample 500k documents stratified by product and document type. For each, prompt an LLM with 8 examples of realistic support queries (short, symptom-phrased, error codes, sometimes misspelled; written by support staff if no logs exist) and ask for 3 queries a user might type that this document answers. Vary prompts to diversify style: symptom queries, how-to queries, error-code queries. That gives 1.5M candidate pairs.

**Filtering.** (1) Round-trip consistency: train an initial retriever on all pairs, keep pairs where the source document is in the top 20 for its query (Promptagator). (2) Reranker filter: score with an off-the-shelf cross-encoder and keep the top fraction (InPars). (3) Deduplicate near-identical queries; drop queries with high lexical overlap with the document title (they teach copying). Expect to keep 30 to 50%.

**Training.** In-batch negatives plus BM25 hard negatives, but synthetic data has a false-negative problem: support corpora have many near-duplicate articles across versions, so the "negative" often also answers the query. Denoise hard negatives with the cross-encoder.

**Evaluation.** Synthetic held-out pairs are useless for this: the model will score well on its own distribution. Collect 300 real queries (support tickets, chat logs, staff-written) with human-judged relevant documents and measure recall@20 and nDCG@10 against BM25 and an off-the-shelf retriever. Also check slices by product version.

**Risks of iterating.** If the next round generates queries using the retriever trained on round one (or filters with it), selection becomes self-confirming: queries the model handles survive, hard ones are filtered out, and diversity shrinks each round. This is the retrieval analogue of model collapse: tails disappear first. Mitigations: keep the filter independent of the student, track diversity (distinct query n-grams, coverage of document clusters), always anchor with real queries as they arrive, and treat synthetic data as a bootstrap to be progressively diluted with logged queries.

</details>

**Follow-ups:**

- Synthetic queries are too well-formed. How do you make them realistic? (Style-transfer prompts, noise injection, generate from ticket text rather than documents.)
- How would you handle queries that have no answer in the corpus? (Generate unanswerable queries from adjacent products; train a no-answer threshold.)

**Red flags:**

- Evaluates only on synthetic held-out data.
- Uses the student model to filter its own next training round without safeguards.

#### Q32.17 — Building a CTR training set
`Level: Staff` · `Type: Math` · `Time: ~15 min`

**Ask:** You train a pCTR model for ads on 50 billion impressions a month at 1.2% CTR, and you can afford to train on 6 billion examples. Design the sampling: negative downsampling, recency, per-user caps. Derive the calibration correction and the effective sample size cost of recency weighting.

**Listen for:**

- Keep all positives, downsample negatives at rate $w$; derive odds correction
- Effect on calibration versus ranking; importance weights as alternative
- Recency weighting with half-life; $n_{\text{eff}}$
- Per-user and bot caps; stratification for small advertisers or surfaces
- Validation on unsampled data

<details markdown="1">
<summary>Model answer</summary>

**Budget.** Positives: $0.012 \times 50\text{B} = 600\text{M}$. Remaining budget 5.4B negatives out of 49.4B, so $w \approx 0.11$. Training CTR becomes about $600\text{M} / 6\text{B} = 10\%$.

**Correction.** In the sampled data, the odds are scaled by $1/w$: $\frac{p'}{1 - p'} = \frac{1}{w}\frac{p}{1 - p}$. Solving for $p$:

$$
p = \frac{w\,p'}{w\,p' + 1 - p'} = \frac{p'}{p' + (1 - p')/w}.
$$

Equivalently, subtract $\log(1/w)$ from the logit. Ranking within a request is unaffected (monotone transform), but the auction needs calibrated pCTR, so the correction is mandatory; verify with calibration (predicted over observed) on an unsampled holdout, by slice. Alternative: weight kept negatives by $1/w$ in the loss; same expected gradient, noisier, no post-hoc correction.

**Which negatives.** Uniform downsampling is safe. Smarter schemes (keep more negatives from high-pCTR impressions, which are more informative) need per-example inclusion probabilities and per-example correction, $\text{logit}(p) = \text{logit}(p') - \log(1/w_i)$, or importance weights.

**Recency.** Ads drift: new campaigns, seasonality. Weight by $w_t = 2^{-\Delta t / h}$. With uniform daily volume over 30 days and $h = 7$ days, $n_{\text{eff}} = (\sum w)^2/\sum w^2$; for a continuous approximation with decay $\lambda = \ln 2 / h$ over window $L$, $n_{\text{eff}}/n = \frac{(1 - e^{-\lambda L})^2}{\lambda L \cdot \frac{1}{2}(1 - e^{-2\lambda L})}$. With $\lambda L = 30 \ln 2 / 7 \approx 2.97$: numerator $(0.949)^2 = 0.90$, denominator $2.97 \times 0.499 = 1.48$, so $n_{\text{eff}} \approx 0.61 n$. Tune $h$ by backtesting next-day log loss; in practice the bigger win is often continuous incremental training rather than heavy decay weights.

**Caps and hygiene.** Remove invalid traffic first (bot filtering, since fraudulent clicks are label noise with an adversary). Cap examples per user per day (heavy users dominate otherwise). Ensure small advertisers and small surfaces are not starved: stratify the negative rate so each surface keeps enough examples, with per-stratum correction.

**Label hygiene.** Click labels must use a fixed attribution window and dedup repeated clicks; impression must mean viewable impression consistently across clients (a data contract issue).

</details>

**Follow-ups:**

- Why not downsample positives too? (They are the scarce information; downsampling them loses signal at a far higher rate.)
- Calibration is fine overall but off by 20% for one surface. Causes? (Different sampling rates or label definitions by surface; position distribution; recency mix.)

**Red flags:**

- Forgets to correct calibration after downsampling.
- Proposes class-balancing to 50/50 without discussing calibration.

#### Q32.18 — Which data sources are worth paying for
`Level: Staff` · `Type: Concept` · `Time: ~15 min`

**Ask:** Your recommendation model trains on eight data sources, two of which are purchased from partners at significant annual cost. How would you quantify each source's value? Compare ablation retraining, influence functions, TracIn and Data Shapley, and tell me which you would trust for a renewal decision.

**Listen for:**

- Ablation retrains at source granularity as ground truth
- Influence function derivation and its assumptions (convexity, optimum, Hessian)
- TracIn as a cheaper first-order trace
- Shapley axioms, interactions between sources, Monte Carlo cost
- Online validation and translating offline value into money

<details markdown="1">
<summary>Model answer</summary>

**Ablation retraining.** With eight sources, train eight leave-one-source-out models (plus baseline), with 2 to 3 seeds each to measure seed variance. Measure offline metrics by slice and, for the two paid sources, run online A/B tests of the ablated model. This is the ground truth at the granularity of the decision; for a renewal worth millions, a few dozen training runs are cheap.

**Influence functions.** For example $z$, up-weighting by $\epsilon$ moves the optimum: from the first-order condition $\nabla R(\hat\theta) + \epsilon \nabla \ell(z, \hat\theta) = 0$, a Taylor expansion gives $\frac{d\hat\theta}{d\epsilon} = -H^{-1} \nabla \ell(z, \hat\theta)$, so the test-loss influence is $-\nabla \ell(z_{\text{test}})^\top H^{-1} \nabla \ell(z)$. Summing over a source's examples estimates the first-order effect of removing it. Assumptions: strictly convex loss, $\hat\theta$ at the optimum, small perturbation. Removing a whole source is not small, deep recommenders with huge sparse embeddings are not at a convex optimum, and Hessian-inverse approximations are fragile. Useful for finding individual harmful examples, not for a renewal decision.

**TracIn.** $\sum_t \eta_t \nabla \ell(z_{\text{test}}, \theta_t)^\top \nabla \ell(z, \theta_t)$ over saved checkpoints. Cheap (gradients with random projections), captures training dynamics, but still first-order and per-example; aggregating per source is heuristic.

**Data Shapley.** Treat sources as players; $\phi_i$ is the average marginal contribution of source $i$ over all orderings. With eight sources there are $2^8 = 256$ subsets, which is feasible with a smaller proxy model, or use truncated Monte Carlo over permutations. Shapley's merit is handling interactions: if the two paid sources are redundant with each other, leave-one-out says each is worthless (removing one, the other compensates), while Shapley splits their joint value. That matters for the decision: you might drop one but not both. Its weakness is the proxy: values on a small model may not transfer.

**What I would trust.** Leave-one-out and leave-both-out retrains on the production architecture, confirmed by an online A/B of the ablated model, with Shapley on a proxy to reveal redundancy. Translate into money: the A/B delta in revenue or engagement, times annual traffic, versus licence cost. Include non-model value (cold-start coverage, a market launch) and option value (the source may matter more as the model grows; check the learning curve of each source).

</details>

**Follow-ups:**

- A source shows near-zero value offline but the A/B is positive. How? (Offline eval biased toward existing logged distribution; source helps unexposed or new items.)
- How would you value data you have not bought yet? (Trial licence; small sample learning curve; proxy Shapley on the sample.)

**Red flags:**

- Treats influence-function scores as reliable for non-convex deep models without validation.
- Ignores redundancy between sources.

#### Q32.19 — The silent label regression
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** After a routine weekly retrain, your feed ranker's offline AUC improves by 0.4 points, it passes all checks, ships, and two days later watch time drops 1.5%. No code changed in the model. Walk me through the investigation and the data contracts that should have caught it.

**Listen for:**

- "AUC improved" as a warning sign: label or leakage change
- Diff training data snapshots: label rate, feature distributions, row counts by slice and client version
- Upstream semantic change without schema change (event definition, client release, dedup logic)
- Lineage to find affected models; rollback; backfill
- Contracts and checks with owners and blocking thresholds

<details markdown="1">
<summary>Model answer</summary>

**Triage.** Roll back to the previous model first; if watch time recovers, the model is the cause. An offline gain of 0.4 AUC on a mature ranker in a routine retrain is itself suspicious: the most common causes are an easier label (a label definition changed), leakage (a feature now contains post-impression information), or a changed eval distribution.

**Diff the datasets.** With versioned snapshots, compare this week's and last week's training sets: row counts by partition, platform and client version; positive rate overall and by slice; per-feature null rate and distribution (PSI). Suppose the positive rate for "long watch" jumped from 18% to 26% on Android only. Lineage shows the Android client release on Tuesday changed the watch-time event to fire on app background rather than on video exit, so backgrounded sessions count as long watches. The schema did not change, so schema checks passed; the model learned to promote content that people leave the app on, and evaluation on the same corrupted labels rewarded it.

Other classic culprits: a dedup job change that dropped repeated impressions (raising CTR), a join that now matches impressions to clicks from a later session, a time-zone change shifting label windows, a feature computed with a later snapshot (leakage), a bot-filter outage.

**Fix.** Quarantine affected partitions, correct or exclude them, retrain, and use lineage to identify every other model that consumed the event (often a dozen). Ask the client team to fix or version the event.

**Contracts that should have caught it.** (1) An event contract: semantic definition of "watch completion" owned by the producing team, with a change process that notifies consumers, and an event version field. (2) Label-rate checks per platform and client version with a blocking threshold (for example a relative change above 10% versus a trailing four-week band blocks training promotion). (3) A gold behavioural check: a small fixed panel of internal test accounts or a long-running holdout whose label rates should be stable. (4) Model-promotion guardrails: an offline gain larger than historical variance triggers review rather than auto-ship. (5) A canary launch with online metrics before full rollout, which would have contained the damage.

</details>

**Follow-ups:**

- How do you set check thresholds without drowning in alerts? (Seasonality-aware bands, slice-level aggregation, blocking only on label and key features, alert budgets.)
- Who owns the contract, producer or consumer? (Producer owns semantics and change notification; consumer owns validation; platform enforces.)

**Red flags:**

- Starts by tuning the model.
- Treats an unexpected offline gain as good news.

### Principal

#### Q32.20 — A ground-truth strategy for the company
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Today, twelve teams across search, recommendations and ads each run their own labelling: different vendors, guidelines, tools and quality standards, totalling a large annual spend. You are asked to propose a three-year ground-truth strategy. What do you centralise, what do you leave to teams, how do LLM judges change the picture, and how do you measure whether it worked?

**Listen for:**

- Platform versus policy: shared tooling, quality standards and vendor management centrally; task definitions with product teams
- Tiered labour model: experts, trained vendor pool, LLM judges, with routing
- Reference sets as company assets with governance; guideline ownership
- Metrics: cost per useful label, agreement, label-to-online correlation, cycle time
- Build versus buy; vendor lock-in; data security and privacy

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis first.** Inventory spend, volumes, tasks, agreement levels and cycle times per team. Typical finding: a few task families (query-document relevance, item quality and policy, ad relevance, pairwise side-by-side comparisons) cover most spend; agreement is unmeasured for half the programmes; cycle time from request to labels is weeks; and nobody knows whether labels predict online outcomes.

**Centralise the platform and the standards.**

- One labelling platform: task templates, gold injection, redundancy, adjudication, Dawid-Skene aggregation, annotator analytics, label provenance (who or what labelled, guideline version, judge model version), PII masking.
- Vendor management: two or three vendors under one contract framework (avoid single-vendor lock-in; keep the ability to move tasks), with security requirements and audits.
- Quality standards: every programme reports agreement, gold accuracy, and drift; dashboards are shared.
- An LLM-judge service: versioned prompts and models, calibration harness against reference sets, routing by confidence, cost accounting.

**Leave to teams.** Task definitions and guidelines (product decisions), sampling strategies, and decisions on how labels are used. A central team that owns relevance definitions for twelve products becomes a bottleneck and gets them wrong.

**Tiered labour.** Year 1: LLM judges for high-volume, well-validated tasks (most pointwise relevance in major locales), with 10 to 20% routed to humans. Vendor pools for medium-difficulty and low-resource locales. A small in-house expert team (a few dozen) owns reference sets, adjudication, guideline calibration and judge audits; this team is the company's measurement standard and should not be outsourced. Years 2 to 3: shift vendor spend toward hard tasks and adversarial evaluation (policy, safety, ambiguous intents); invest in judges with retrieval of catalogue context; distil judges into cheap in-house models to reduce API dependence.

**Reference sets as assets.** Each major surface maintains an adjudicated reference set, refreshed quarterly with a rolling fraction, never used for training, with access controls. These arbitrate between all other label sources and are the basis for judge validation.

**Success metrics.** Cost per label and per useful label (labels that changed a launch decision or moved an evaluation); cycle time (target days not weeks); agreement and gold accuracy; and most importantly, *predictive validity*: over the past N launches, did offline metrics on these labels predict the sign and rough size of the A/B result? Raise it from, say, 60% to 80% sign agreement.

**Risks.** Over-reliance on one LLM provider (pin versions, maintain a fallback, keep human reference). Homogenisation (all teams' labels share the judge's blind spots). Privacy (user queries and content shown to vendors and external APIs: minimise, mask, contract). Change management: teams lose autonomy and will resist unless the platform is faster and cheaper for them.

</details>

**Follow-ups:**

- One team insists their task is special and refuses the platform. (Let them, but require the quality reporting standard; win them over with cycle time.)
- How do you budget across teams? (Value of information: allocate to tasks where label quality limits launch decisions or model quality, measured by learning curves and predictive validity.)

**Red flags:**

- Centralises guideline ownership.
- Plans to replace all humans with LLMs, including reference sets.

#### Q32.21 — Data mixture and the feedback loop for a shared foundation model
`Level: Principal` · `Type: Design` · `Time: ~25 min`

**Ask:** You are building a shared user-and-item foundation model trained on interaction data from five surfaces of very different sizes, plus LLM-generated item descriptions and synthetic queries. Over the next two years it will be retrained monthly on data that it increasingly shaped itself. How do you decide the data mixture, and how do you prevent the flywheel from becoming a feedback loop?

**Listen for:**

- Mixture weights as explicit, versioned, product-owned decisions; temperature sampling or learned mixtures
- Per-surface evaluation and worst-group objectives; avoiding domination by the largest surface
- Exposure bias: model-shaped data; exploration traffic and randomised slices as clean signal
- Synthetic data provenance, caps and collapse monitoring
- Governance: who can change the mixture; ablation protocol; diversity and tail metrics

<details markdown="1">
<summary>Model answer</summary>

**Mixture.** Proportional mixing lets the largest surface (say, the home feed at 70% of interactions) dominate the representation, and small surfaces (notifications, search) get a model tuned for someone else. Start with temperature sampling $p_s \propto n_s^{1/T}$ with $T$ around 2 to 3, evaluate per surface, then optimise weights. A DoReMi-style procedure works at this scale: train small proxies with group-DRO weights that maximise worst-surface excess loss reduction, then transfer weights to the large model, validated by a few full-scale runs. Cap repetition of small sources (a few epochs at most). Treat the weights as a versioned config owned jointly by surface leads, because upweighting a surface is a product trade-off.

**The feedback loop.** Every surface's interaction data is generated by rankers that consume this model's embeddings. Month over month, the data over-represents what the model already likes; items it never surfaces get no data and drift further from relevance; popularity concentrates. Offline metrics on logged data improve while discovery and new-item performance decline: a flywheel turning into a loop. Countermeasures:

- **Exploration traffic**: a small, permanent slice (0.5 to 2%) of randomised or exploration-boosted impressions per surface, logged with propensities. This is the only data not shaped by the model; up-weight it in training and use it for unbiased evaluation (see [Recommender systems end to end](./14_recommender_systems_end_to_end.md)).
- **Propensity-aware training**: log the serving propensity of each impression; correct with inverse propensity weights (clipped) for the parts of the loss where exposure bias matters.
- **Long-running holdouts**: a user holdout served by a frozen older model, to measure drift in long-term metrics the loop could erode.
- **Ecosystem metrics** as launch guardrails: catalogue coverage, new-item exposure share, creator concentration (Gini).

**Synthetic data.** LLM-generated descriptions and synthetic queries help cold-start items and rare intents. Tag provenance on every example; cap the synthetic share per batch (for example 20%); never let synthetic data replace real data, only add; generate from a model independent of the one being trained; monitor diversity of generated text across versions. If the description generator is later fine-tuned on outputs from the recommender's own surfaces, you have a recursive loop: watch tail-item embedding quality as the canary.

**Governance.** Mixture changes go through an ablation protocol (two seeds, per-surface metrics, a short A/B on the smallest surface). Every model card lists its mixture, synthetic share and exploration share. Over two years the strategic asset is not the model but the clean data: exploration logs, reference sets and provenance.

</details>

**Follow-ups:**

- Exploration costs 0.3% engagement. How do you defend it? (Value of unbiased data for evaluation and for new-item learning; measure with long-term holdouts; budget it like R&D.)
- How would you detect collapse early? (Embedding-space coverage and effective rank over versions; tail-slice metrics; diversity of recommendations.)

**Red flags:**

- Proportional mixing by default without per-surface evaluation.
- No source of data independent of the model.

#### Q32.22 — Consent, deletion and the trained model
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** A regulator inquiry and an internal audit find that (a) user search queries were sent to an external labelling vendor without masking, and (b) your models were trained on data from users who later deleted their accounts, and nobody can tell which models. You own the remediation and the multi-year fix. Walk me through it.

**Listen for:**

- Immediate containment: stop the flow, vendor deletion attestation, legal and privacy partnership
- Lineage as the root cause: no mapping from user data to datasets to models
- Minimisation and masking in labelling pipelines; access controls
- Deletion strategy for models: retraining cadence, retention windows, SISA, unlearning limits, DP
- Blameless post-mortem and organisational ownership

<details markdown="1">
<summary>Model answer</summary>

**Containment (days).** Stop the vendor feed. Work with legal and the privacy office (I am not the legal decision-maker, but I own the technical facts). Get vendor attestation of deletion and an access log. Quantify scope: how many queries, which date range, which fields, whether queries contained PII (names, addresses, emails, phone numbers); sample and measure with PII detectors. Assess which models used the affected data.

**Root cause.** Both findings share one: no lineage and no enforced data-handling policy at pipeline boundaries. The labelling export was a script that pulled raw queries; the training pipelines read raw logs directly; datasets had no recorded inputs.

**Fix for labelling (quarter one).** All labelling exports go through the platform with mandatory PII masking (detectors plus pattern rules, with recall measured on a labelled PII set), minimisation (send only fields the task needs; drop user ids, coarsen location), k-anonymity-style frequency thresholds for raw queries (only queries issued by at least N distinct users go to external parties; rarer ones go to in-house raters under stricter access), contracts with security terms, and audit logging.

**Fix for training data and deletion (year one).**

- **Lineage**: every dataset records its input partitions and filters; every model records its datasets. This is the prerequisite to answering any deletion or consent question.
- **Retention and consent at source**: raw logs expire after a fixed window; derived datasets inherit the shortest retention of their inputs; consent flags are joined at dataset build time, so withdrawn consent excludes data from the next build automatically.
- **Model deletion policy**: models are retrained from retention-compliant data on a cadence (monthly for most rankers already); a model older than the retention window must be retrained or retired. This handles deletion for most models "by construction" without exotic unlearning.
- **High-risk cases**: for models that memorise individuals (user-id embeddings, generative models trained on user content), delete user-specific parameters directly (drop the embedding row), use sharded training (SISA) where retraining affected shards is cheaper, or train with differential privacy where utility permits. Approximate unlearning methods exist but their guarantees are weak and debated; I would not rely on them for compliance without legal sign-off.

**Organisation (years one to two).** A blameless post-mortem with concrete owners; a data governance function with authority to block pipelines; privacy review integrated into the ML launch checklist; privacy metrics on dashboards (fraction of datasets with complete lineage, retention violations, export volume to third parties). The long-term principle: privacy properties must be enforced by the platform (default-deny exports, automatic expiry, consent joins), not by individual diligence.

</details>

**Follow-ups:**

- A user id embedding table of 2 billion rows: how do you honour deletion? (Delete or reset rows on request; retrain cadence covers residual effects in shared weights.)
- Does DP-SGD solve this? (Bounds per-user influence formally, at a utility cost that is severe for sparse id features; useful for some shared models.)

**Red flags:**

- Treats it as a pure legal problem or a pure model problem.
- Relies on approximate unlearning as a compliance guarantee.

## Case study / design exercise

**Prompt.** A marketplace search team serves 40 million queries a day in 8 languages over 200 million listings. Relevance labels currently come from a vendor at about 400,000 judgments a year; the cross-encoder reranker and the bi-encoder retriever train mostly on clicks. Offline nDCG gains have predicted A/B outcomes poorly for the past year. Design a labelling and data programme for the next 12 months that improves both training data and evaluation fidelity, within a labelling budget equivalent to the current one.

**Constraints to provide on request.** Current vendor cost about USD 1.20 per final label (triple-labelled); human-human alpha 0.62 overall, 0.41 in two smaller languages; 35% of query volume is head (top 10k queries), 40% torso, 25% tail; LLM judge pricing about USD 0.002 per judgment; 15 engineers; queries may contain personal information.

**Expected phases.**

1. Diagnosis (8 min): why offline does not predict online; agreement, sample composition (head-heavy?), click bias, stale reference set.
2. Reference set and guidelines (8 min): adjudicated reference per language, stratified by frequency band; guideline revision driven by disagreement analysis.
3. Scaling labels (10 min): LLM judge validated per slice, routing, human budget reallocation, distillation into training labels.
4. Training data (8 min): combining clicks (debiased) with judged labels; synthetic queries for tail; negatives.
5. Quality, governance, measurement (6 min): contracts, provenance, PII masking, predictive-validity metric.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Diagnosis | Identifies label noise and sampling as causes; proposes measurement | Quantifies metric ceiling from agreement; proposes predictive validity as the programme's north star |
| Label sources | LLM judge with calibration against humans; routing | Per-slice validation, judge versioning, reference set governance, circularity safeguards |
| Economics | Correct cost math; reallocation of human budget | Value-of-information allocation by slice; multi-year vendor and in-house plan |
| Training data | Debiased clicks plus judged labels; denoised negatives | Synthetic tail queries with independent filtering and collapse safeguards; exploration data |
| Governance | PII masking and provenance | Contracts with click-event producers; lineage enabling deletion and audits |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Diagnosis.** Pull the last 20 launches with offline and A/B results; sign agreement is likely near 55 to 60%. Causes to test: the evaluation sample is head-heavy (random query sampling), while launches differ on torso and tail; human alpha of 0.41 in two languages means offline deltas there are noise; the reference set is two years old (catalogue and intents drifted); training on clicks favours the incumbent's exposure.

**Reference set.** 12,000 query-listing pairs per year, 1,500 per language, stratified equally across head, torso and tail, with candidates pooled from production, the candidate model and BM25 (so unexposed items are judged). Five expert labels plus adjudication on boundary cases: at roughly USD 3 per adjudicated pair, about USD 36k. Refresh 25% each quarter. Revise guidelines using the top disagreement categories; target alpha above 0.7 in every language.

**LLM judge.** Validate per language and frequency band against the reference set; accept a slice only if LLM-versus-adjudicated agreement is at least single-human-versus-adjudicated. Expected: major languages pass; the two weak languages and tail queries with model numbers or brand constraints need catalogue context in the prompt and a higher human routing rate. Volume: 3 million LLM judgments a year (about USD 6k), with 15% routed to vendor humans (450,000 at USD 1.20 is about USD 540k; trim routing to roughly 10% to stay near the current budget of about USD 480k, or reduce redundancy on easy items).

**Training data.** Cross-encoder trains on LLM-labelled pairs (graded) plus clicks with position debiasing as a second task; distil into the bi-encoder with listwise KL. Tail coverage: generate synthetic queries for listings in categories with sparse traffic, filter with round-trip consistency using an independent retriever, cap synthetic share at 20%. Hard negatives denoised by the LLM-labelled cross-encoder.

**Measurement.** Offline nDCG computed on the reference set only, reweighted to traffic by frequency band and reported per slice with confidence intervals. Track predictive validity on every launch; target 80% sign agreement within a year.

**Governance.** PII masking and frequency thresholds before any query leaves the company; provenance on every label (human id or judge version, guideline version); a data contract with the client teams for click and impression events; lineage from labels to models.

</details>

## Rapid-fire round

1. Under binary symmetric noise $\eta$, what happens to AUC and to calibration of the Bayes-optimal scorer?
2. Observed accuracy of a perfect classifier on a test set with 5% symmetric binary label noise?
3. Forward or backward correction in practice, and why?
4. What makes a loss "symmetric", and name one?
5. What does co-teaching exchange between the two networks?
6. In confident learning, what is the per-class threshold?
7. Cohen's kappa with $p_o = 0.9$ and $p_e = 0.82$?
8. MinHash match probability equals what?
9. LSH threshold for 25 bands of 4 rows?
10. CTR negatives kept at rate 0.1; model predicts 0.1. Calibrated probability?
11. Effective sample size of weights $w_i$?
12. Why must active learning evaluation use a separate sample?
13. Promptagator's filtering criterion?
14. Main early symptom of model collapse?
15. What property makes the Shapley value attractive for data valuation, and what makes it hard?

<details markdown="1">
<summary>Answers</summary>

1. AUC is unchanged in the population limit because $\tilde{p} = (1 - 2\eta)p + \eta$ is monotone; calibration is squashed toward 0.5.
2. 0.95.
3. Forward: no matrix inverse on losses, no negative losses, lower variance.
4. $\sum_k \ell(f(x), k)$ is constant; MAE on probabilities.
5. Each network's selected small-loss examples are used to update the other network.
6. The mean predicted probability of class $j$ over examples labelled $j$.
7. $(0.9 - 0.82)/0.18 \approx 0.44$.
8. The Jaccard similarity of the two shingle sets.
9. $(1/25)^{1/4} \approx 0.45$.
10. $0.1/(0.1 + 0.9/0.1) = 0.1/9.1 \approx 0.011$.
11. $(\sum_i w_i)^2 / \sum_i w_i^2$.
12. The selected set is non-i.i.d. and model-dependent, so metrics on it are biased.
13. Round-trip consistency: keep a synthetic query only if a retriever trained on the synthetic data retrieves its source document in the top $k$.
14. Loss of tails: rare items, styles or intents disappear before the mean shifts.
15. Fair attribution under interactions (unique under efficiency, symmetry, null player, additivity); exponential cost requiring Monte Carlo or proxies.

</details>

## Preparation notes for candidates

Treat labels as measurements with error bars. Practise three calculations until they are reflexive: kappa with skewed marginals, observed metrics under label noise, and negative-downsampling recalibration. Be able to derive forward and backward correction on a whiteboard and implement confident learning and Dawid-Skene in twenty lines of NumPy.

Build something: take a public dataset, inject asymmetric noise, and compare CE, GCE, forward correction and confident-learning cleaning, measuring on a clean test set. Then label 200 examples yourself with a friend, compute agreement, and write the guideline revision your disagreements imply; you will learn more about annotation than from any paper.

Common traps: evaluating on actively selected or LLM-labelled data that also trained the model; treating non-clicks as negatives; deleting flagged "noisy" examples that were actually the tail; quoting LLM labelling costs without the residual human budget; ignoring privacy until someone asks. At Principal level, have a view on who should own ground truth in an organisation and why, and be ready to tell a data-incident story with a root cause that was organisational, not technical.

Related chapters: [Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md) for sampling and estimation, [Evaluation, metrics and the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md) for predictive validity, and [Production ML systems](./22_production_ml_systems.md) for validation and lineage infrastructure.

## Further reading

- Banko and Brill, 2001, *Scaling to Very Very Large Corpora for Natural Language Disambiguation*: the original "more data beats better algorithms" curves.
- Sambasivan et al., 2021, *"Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes AI*: field evidence of compounding data failures.
- Northcutt, Jiang and Chuang, 2021, *Confident Learning: Estimating Uncertainty in Dataset Labels*: the confident joint and cleanlab's theory.
- Northcutt, Athalye and Mueller, 2021, *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks*: why your ruler is noisy.
- Patrini et al., 2017, *Making Deep Neural Networks Robust to Label Noise: a Loss Correction Approach*: forward and backward correction.
- Ghosh, Kumar and Sastry, 2017, *Robust Loss Functions under Label Noise for Deep Neural Networks*: the symmetric-loss result.
- Zhang and Sabuncu, 2018, *Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels*: the practical CE-MAE interpolation.
- Han et al., 2018, *Co-teaching: Robust Training of Deep Neural Networks with Extremely Noisy Labels*: small-loss selection with cross-update.
- Dawid and Skene, 1979, *Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm*: the foundation of annotator modelling.
- Ratner et al., 2017, *Snorkel: Rapid Training Data Creation with Weak Supervision*: labelling functions and the label model in practice.
- Settles, 2009, *Active Learning Literature Survey*: the classic taxonomy; read with Ash et al., 2020 (BADGE) for the deep-learning era.
- Bonifacio et al., 2022, *InPars: Data Augmentation for Information Retrieval using Large Language Models*, and Dai et al., 2022, *Promptagator: Few-shot Dense Retrieval From 8 Examples*: synthetic queries for retrieval.
- Thomas et al., 2024, *Large Language Models Can Accurately Predict Searcher Preferences*: industrial evidence on LLM relevance labelling.
- Shumailov et al., 2024, *AI Models Collapse When Trained on Recursively Generated Data*: the collapse mechanism.
- Lee et al., 2022, *Deduplicating Training Data Makes Language Models Better*: MinHash dedup at scale and its benefits.
- Koh and Liang, 2017, *Understanding Black-box Predictions via Influence Functions*; Ghorbani and Zou, 2019, *Data Shapley*: the two pillars of data valuation.
- Xie et al., 2023, *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining*: learned mixture weights.
- He et al., 2014, *Practical Lessons from Predicting Clicks on Ads at Facebook*: negative downsampling and recalibration in production.
- Bourtoule et al., 2021, *Machine Unlearning*: SISA training for tractable deletion.
