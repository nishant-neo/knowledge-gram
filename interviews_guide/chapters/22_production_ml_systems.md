---
title: "22 - Production ML Systems"
tags: [interviews, mlops, feature-store, training-serving-skew, monitoring, embeddings, recsys-infra, privacy]
---

# 22. Production ML systems

[Contents](../README.md) | [Previous: Evaluation and metrics](./21_evaluation_metrics_and_the_online_offline_gap.md) | [Next: ML system design cases](./23_ml_system_design_cases.md)

> *The model is the part of the system that fails last and gets blamed first.*

## Why this matters at Staff and Principal level

In a mature ranking organisation, model architecture changes deliver perhaps a third of the year's wins. The rest come from data freshness, new features made available at serving, fixing skew, faster retraining, and removing the bugs that silently cost a few percent for months. The production system is where the leverage is, and it is also where the outages are. A Staff engineer who cannot reason about point-in-time correctness, label join windows and embedding version compatibility will ship models that are better offline and worse in production, and will not know why.

Senior candidates usually know the vocabulary: feature store, model registry, drift. They plateau on mechanism and on consequence. They say "monitor drift" without saying which statistic, on what population, with what threshold, and what happens when it fires. They say "retrain daily" without reasoning about warm start, label delay, or the feedback loop between the model and its own training data. They talk about "versioning embeddings" without understanding that a retrained user tower is incompatible with yesterday's item index unless you made it compatible.

Principal candidates are judged on whether they design systems that make the right thing easy for hundreds of engineers: a logging contract that makes counterfactual evaluation possible, a feature platform that makes leakage hard, a release process that makes rollback boring, and a cost model that makes trade-offs explicit. They are also judged on how they handle failure: whether their post-mortems produce structural change.

For interviewers, the highest signal comes from debugging scenarios. Give a symptom, withhold the cause, and watch the search strategy. Strong candidates narrow fast with cheap checks; weak ones propose retraining.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Data correctness | Knows point-in-time joins and temporal splits | Designs logging and example generation with explicit join windows, delayed labels and leakage defences | Sets org-wide logging contracts and feature semantics; makes leakage structurally hard |
| Skew and monitoring | Names training-serving skew; adds dashboards | Builds skew detection by logging served features; picks drift statistics and alert policies with owners | Designs monitoring as a product with SLOs; ties alerts to business impact and on-call |
| Release engineering | Uses a model registry; does A/B | Designs shadow, canary, automatic rollback, embedding compatibility and index rebuild choreography | Defines release policy across dozens of models; makes rollback a guaranteed property |
| Training infrastructure | Trains on GPUs | Reasons about embedding sharding, communication, incremental training, cost per model | Owns build-vs-buy, multi-year capacity and cost governance |
| Failure handling | Fixes the bug | Leads incident response; writes blameless post-mortem with concrete actions | Turns incident classes into platform changes; tracks recurrence across the org |

## Primer: what you must own

This primer covers what happens to a model after the notebook: how training data is assembled from logs, how features stay consistent between training and serving, how models are retrained, versioned, monitored, rolled out and rolled back, and how the whole system is kept affordable, compliant and debuggable. It starts with the end-to-end lifecycle loop, then walks around that loop one stage at a time, and ends with the organisational practices (cost governance, privacy, post-mortems) that keep it healthy. Each section opens with the idea in one sentence, builds intuition with a small example with real numbers, and only then introduces formulas or tables. If you remember one thing, remember that production ML is a closed loop, and most bugs live on the edges between its stages rather than inside the model.

### 1. The lifecycle and where it breaks

**The idea in one sentence.** A production ranking model lives inside a closed loop in which today's model produces the logs that train tomorrow's model, so any bug in the loop is fed back in and compounds.

**Building intuition.** Picture a feed ranker. On Monday it decides which posts each user sees. Those impressions, and whether users clicked, are logged. On Tuesday those logs are joined with labels, turned into training examples, and used to train Tuesday's model, which is checked, registered, tested on a little traffic, and then served. Tuesday's choices produce Wednesday's training data, and so on.

The diagram below shows that loop. The feature store feeds both training and serving, and monitoring watches both.

```mermaid
flowchart LR
  A[Serving logs] --> B[Label join]
  B --> C[Example generation]
  C --> D[Training]
  D --> E[Validation gates]
  E --> F[Registry]
  F --> G[Shadow and canary]
  G --> H[Serving]
  H --> A
  I[Feature store] --> C
  I --> H
  J[Monitoring] --> H
  J --> C
```

The loop is closed: the model generates the data that trains its successor. Every bug in this loop compounds. Suppose a logging bug drops 10% of clicks on mobile on Monday. Tuesday's model learns that mobile users click less and shows them weaker content. Weaker content earns fewer clicks, so Wednesday's data confirms the mistake. Without an outside check, the loop never corrects itself.

**Where incidents actually happen.** Most production incidents in ranking systems sit on four edges of this loop, not inside the model code:

| Edge | What goes wrong | Covered in |
| --- | --- | --- |
| Features into example generation | Leakage, broken point-in-time joins | Sections 2 and 4 |
| Features into serving | Training-serving skew | Section 3 |
| Registry into serving | Version mismatch between models, towers or indexes | Sections 8 and 9 |
| Serving logs into labels | Join delay, logging bugs | Sections 5 and 6 |

**Why it matters in practice.** When something breaks, start by asking which edge it is on. The model is usually doing exactly what it was trained to do; the data it was given, or the context it is served in, is what changed.

### 2. Feature stores and point-in-time correctness

**The idea in one sentence.** A feature store serves the same feature definitions to training and to serving, and its main job is to make sure each training example sees feature values exactly as they were when the prediction would have been made, never later.

**Building intuition.** A feature store has two halves. The **offline store** is columnar and historical (think large tables partitioned by date) and feeds training. The **online store** is a low-latency key-value store and feeds serving. Both are fed from the same feature definitions, so "user clicks in the last hour" means the same thing in both places.

Now imagine a training example: user 42 was shown an ad at 10:00 and clicked at 10:02. The feature "user clicks in the last hour" was 3 at 10:00. By 10:05, after the click was counted, it was 4. If training reads the 10:05 value, the feature already contains the label. The model learns "high click count means click", which is partly true and partly a leak of the answer.

Its core correctness property is **point-in-time (PIT) correctness**: a training example at time $t$ must see feature values as they were at $t$ (or more precisely at the moment the serving system would have read them, which includes pipeline lag), never later.

**Two ways to get it.**

1. **Log-and-wait (served-feature logging).** At serving time, log the exact feature vector used. Training examples join labels onto logged features. Perfect consistency by construction; the cost is that new features can only be used after they have been logged for long enough to train (weeks of "feature backfill latency") and logging volume is large (a 2 KB feature vector at 1M QPS is 2 GB/s, which is about 173 TB per day before compression).
2. **Backfill with as-of joins.** Recompute features historically from event logs, joining with an as-of semantics: for each example timestamp, take the latest feature value with timestamp at or before the example time minus the known pipeline lag. Fast iteration on new features; correctness depends on accurately modelling the lag and on the backfill logic matching the online logic exactly.

| Approach | Consistency with serving | Time to use a new feature | Main cost |
| --- | --- | --- | --- |
| Log-and-wait | Perfect by construction | Weeks of logging first | Huge logging volume |
| As-of backfill | Only as good as the lag model and code parity | Immediate | Risk of subtle mismatches |

Mature systems do both: logged features for the production model, PIT backfill for experimentation, and a periodic parity check between them.

**The as-of join in code.** The function below does an as-of join with an explicit lag. For each example, it looks back from `ts - lag` and takes the most recent feature row for the same key.

```python
import pandas as pd

def point_in_time_join(examples: pd.DataFrame, features: pd.DataFrame,
                       key: str, lag: pd.Timedelta) -> pd.DataFrame:
    """examples: [key, ts, label]; features: [key, feature_ts, value...].
    Each example sees the latest feature value written at least `lag`
    before the example time, mirroring online pipeline delay."""
    ex = examples.copy()
    ex["lookup_ts"] = ex["ts"] - lag
    ex = ex.sort_values("lookup_ts")
    ft = features.sort_values("feature_ts")
    return pd.merge_asof(ex, ft, left_on="lookup_ts", right_on="feature_ts",
                         by=key, direction="backward")
```

Here `direction="backward"` means "the latest feature row at or before the lookup time", which is exactly the as-of semantics.

**The lag nobody models.** The `lag` parameter is the thing nobody models. If the online counter updates every 15 minutes with a 5-minute pipeline delay, the online value at request time is between 5 and 20 minutes stale: 5 minutes if the request lands just after a refresh is published, 20 minutes if it lands just before the next one. Training with zero lag gives the model fresher information than it will ever have at serving, and it learns to rely on it.

The timeline below shows why the online value is always behind.

```mermaid
flowchart LR
  A[Events happen] --> B[Counter window closes every 15 min]
  B --> C[Pipeline delay 5 min]
  C --> D[Online store updated]
  D --> E[Request reads value 5 to 20 min old]
  E --> F[Training must look up ts minus lag]
```

**A common confusion.** PIT correctness is not the same as "use the timestamp of the event". The right timestamp is when the serving system could have read the value, which is the event time plus all pipeline delays.

### 3. Training-serving skew

**The idea in one sentence.** Skew is any difference between the function computed offline and online, and the reliable way to catch it is to log what serving actually computed and recompute it offline for comparison.

**Building intuition.** Think of a recipe written once but cooked in two kitchens. If one kitchen uses salted butter and the other unsalted, the dish tastes different even though "the recipe" is the same. In ML, the offline kitchen is the training pipeline and the online kitchen is the serving stack. They are often written in different languages by different teams, so small differences are almost guaranteed.

A concrete case: the feature "days since last purchase" is null for new users. Offline, the Python pipeline fills nulls with 0. Online, the Java service fills them with -1. To the model, 0 means "bought something today", which is a strong positive signal. Online, new users get -1, a value the model never saw in training. Their scores are wrong, and nothing crashes.

**Causes, in rough order of frequency:**

| Cause | Example | Detection |
|---|---|---|
| Different code paths | Python feature transform offline, Java/C++ online; tokeniser versions differ | Served-feature logging and parity diff |
| Freshness mismatch | Offline uses end-of-day snapshot; online is 6 hours stale at peak | Compare feature timestamp distributions |
| Missing/default handling | Null becomes 0 offline, -1 or a missing key online | Null-rate parity per feature |
| Version mismatch | User tower v12 with item index v11 | Version tags in every request log |
| Data distribution | Online serves cold-start items rarely seen in training | Segment-level prediction distribution |
| Precision and hardware | FP16/INT8 quantisation online only | Score diff on replayed requests |

**Detection is the critical engineering.** Log the served feature vector and the served score for a sample (1-5%) of requests. Offline, recompute features for the same request through the training pipeline and score with the same model. Report per-feature mismatch rates and score delta distribution. Alert when the mean absolute score difference or any feature's mismatch rate exceeds a threshold. This single job catches more production bugs than any other monitoring.

The diagram below shows this parity job.

```mermaid
flowchart LR
  A[Live request] --> B[Online features and score]
  B --> C[Log 1 to 5 percent sample]
  C --> D[Offline pipeline recomputes features]
  D --> E[Same model rescores]
  C --> F[Compare per feature and per score]
  E --> F
  F -->|above threshold| G[Alert]
```

**A worked example.** Suppose you sample 2% of 50M daily requests, giving 1M logged requests. The parity job finds that "days since last purchase" mismatches on 40,000 of them (4%), all for new users, while every other feature mismatches on under 0.1%. The mean absolute score difference across all requests is 0.002, but among the 40,000 mismatched requests it is 0.05. A per-feature mismatch threshold of, say, 1% fires on exactly the broken feature and points straight at the default-handling bug. A global score threshold alone might have missed it, because the problem is concentrated in a 4% segment.

**Why it matters in practice.** Skew is silent. The model serves, latency is fine, and nothing errors. The only symptoms are a lower online metric than offline evaluation predicted, or a segment that quietly underperforms. Without a parity job you find skew weeks later, if ever.

### 4. Data and label leakage

**The idea in one sentence.** Leakage is information at training time that will not be available, or will not have the same meaning, at prediction time.

**Building intuition.** Leakage is like a student who has seen the exam answers. They score brilliantly in practice tests and fail the real exam. The model's offline metrics look excellent, often suspiciously so, and then online performance is flat or worse.

A small example: you are predicting whether a user will convert after landing on a product page. One candidate feature is "time on page". Converters spend longer on the page partly *because* they are filling in a checkout form. At prediction time, before the user has done anything, time on page is zero or unknown. The feature is a consequence of the label, not a cause, so it cannot help at serving time.

**Taxonomy.**

- **Temporal leakage**: features computed with future data (non-PIT joins, aggregates including the label window).
- **Label leakage**: features that are consequences of the label (time on page for conversion; "is_shipped").
- **Split leakage**: random splits across correlated units (same user, session, query, or near-duplicate items in both train and test).
- **Target encoding leakage**: per-category target means computed on the full data including the row itself.
- **Selection leakage**: filtering the dataset on post-outcome criteria (e.g., only items that were still active a month later).

**Target encoding leakage in numbers.** Target encoding replaces a category with the average label for that category. Suppose a rare seller appears in exactly one training row, and that row is a conversion (label 1). If the encoding is computed on the full data including that row, the seller's encoded value is $1/1 = 1.0$, which is the label itself. The model learns "encoded value 1.0 means convert" and gets this row right for free. At serving time, the encoding is computed from past data only and carries no such guarantee. The usual fix is to compute encodings out-of-fold or strictly from earlier time periods.

**Defences.** Temporal splits by default; PIT enforced by the feature platform (Section 2); feature metadata declaring "available at" semantics; an automated single-feature-importance alarm (any single feature that adds more than a threshold of AUC is quarantined for review).

The alarm in practice: if the baseline model has AUC 0.75 and adding one new feature lifts it to 0.92, a gain of 0.17, that is far larger than real features usually deliver (gains of 0.001 to 0.01 are typical in mature rankers). With a quarantine threshold of, say, 0.02, the feature is held back until someone confirms it is not a consequence of the label.

The decision tree below summarises the questions to ask about any new feature.

```mermaid
flowchart TD
  A[New feature] --> B[Check: known at prediction time]
  B -->|no| X[Leak: drop or fix]
  B -->|yes| C[Check: computed only from data before t minus lag]
  C -->|no| X
  C -->|yes| D[Check: split by user, session or time]
  D -->|no| Y[Split leak: fix evaluation]
  D -->|yes| E[Check: single feature AUC gain above threshold]
  E -->|yes| Z[Quarantine for review]
  E -->|no| OK[Accept]
```

**A common confusion.** Random train-test splits feel safe because they are the textbook default. In ranking, the same user or query appears many times, so a random split puts near-copies of test rows in training. Offline metrics then overstate how well the model generalises to new days, new users and new queries.

### 5. Impression logging: what was shown versus what was served

**The idea in one sentence.** Training data is only as good as the impression log, so log every item shown with enough context to rebuild the decision, and separate what the user actually saw from what the server merely sent.

**Building intuition.** **Impression logging** is the foundation: every item shown, with request ID, position, timestamp, model versions, scores per stage, candidate source, and propensities if randomised. A **propensity** is the probability that the system chose to show this item; when some exploration is randomised, logging it lets you later correct for the fact that the model picked what it showed (see [Chapter 26](./26_reinforcement_learning_for_recommendation.md) and [Chapter 30](./30_causal_inference_beyond_ab_tests.md)).

Log what was *shown* (client-side impression with viewability) separately from what was *served* (server-side). **Viewability** means the item actually entered the screen, usually for some minimum time. The difference matters: in feeds, 30-50% of served items may never enter the viewport.

**A worked example.** A feed request returns 20 items. The user scrolls past the first 12 and leaves. If 40% of served items are never seen, that is 8 items. If you label all 20 as "shown", those 8 become negatives: the model learns "the user did not want these", when in fact the user never saw them. Training on served-but-unseen items as negatives is a common, large bias. It also correlates with position, so items ranked lower are punished twice: once by being low, and again by being labelled as rejected.

**Why it matters in practice.** Logging is the one stage you cannot fix after the fact. A missing model version or propensity in the log cannot be reconstructed later, so the schema deserves the same review as model code.

### 6. Label joins, delayed feedback and sampling

**The idea in one sentence.** Labels arrive after the impression, so example generation must choose how long to wait, correct for labels that arrive late, and down-sample sensibly without breaking calibration.

**Building intuition.** Labels (clicks, conversions, watch time) arrive after the impression, sometimes much later. A click usually arrives within seconds. A purchase may arrive days later, after the user has compared prices. Example generation waits a **join window** $W$ and emits the example with the label observed by then.

- Too short: false negatives for delayed conversions. If 20% of conversions arrive after $W$, the model systematically under-predicts CVR, and more so for categories with long consideration cycles (travel, electronics).
- Too long: stale training data, slower adaptation.

**A worked example of the bias.** Suppose the true conversion rate (CVR) for a segment is 5%. If 20% of conversions arrive after $W$, the training data sees only $0.05 \times 0.8 = 4\%$. The model learns 4% and under-predicts by 20%. For travel, perhaps 50% arrive late, so it learns 2.5%, which is half the truth. In ads, where bids are proportional to predicted CVR, this directly under-bids exactly the categories with long purchase cycles.

Typical choices: clicks 15-60 minutes; watch time at session end; conversions 1-7 days (with 30-day attribution in ads).

**Approaches to delayed feedback.**

- Emit negatives immediately and emit a correction (positive duplicate) when the conversion arrives, with importance weighting to remove bias (Ktena et al., 2019 for fake-negative weighting).
- Model the delay distribution jointly: $P(\text{convert}, \text{delay})$ with an exponential or nonparametric delay model (Chapelle, 2014, *Modeling Delayed Feedback in Display Advertising*).
- Train on fully matured data for the main model plus a fresh model on short windows, blended.

To see how joint delay modelling works, write the model as two parts: a conversion probability $p(x)$ and, given a conversion, an exponential delay with rate $\lambda$. For an example that has not converted yet after elapsed time $e$, the probability of observing "no conversion so far" is:

$$
P(\text{no conversion yet} \mid x, e) = 1 - p(x) + p(x)\, e^{-\lambda e}
$$

Here $1 - p(x)$ is the chance the user never converts, and $p(x)\, e^{-\lambda e}$ is the chance they will convert but have not yet. With $p = 0.05$, a mean delay of 2 days ($\lambda = 0.5$ per day) and $e = 1$ day, $e^{-0.5} = 0.607$, so this probability is $0.95 + 0.05 \times 0.607 = 0.980$. The model does not treat this example as a confident negative; it knows some of these "negatives" will turn positive.

**Sampling.** Negative downsampling (keeping, say, 5-10% of negatives) reduces cost 5-10x; remember the calibration correction. If you keep a fraction $w$ of negatives and all positives, the model's odds are inflated by $1/w$, so a prediction $q$ trained on sampled data maps back to

$$
p = \frac{q}{q + (1 - q)/w}
$$

Here $q$ is the model's output on the sampled distribution, $w$ is the negative keep rate, and $p$ is the calibrated probability. With $w = 0.1$ and $q = 0.5$, $p = 0.5 / (0.5 + 5) = 0.091$. Forgetting this step makes every prediction roughly ten times too high on the odds scale. [Chapter 11](./11_ctr_prediction.md) covers calibration in more depth.

Sample by request, not by row, if the model uses list-wise or in-request features. If the model looks at the other items in the same request, dropping random rows changes those features and creates a new form of skew.

### 7. Training pipelines: batch, continuous and warm start

**The idea in one sentence.** You can retrain from scratch, continue from yesterday's checkpoint, or update continuously from a stream, and production systems usually combine all three at different cadences.

**Building intuition.** Think of three ways to keep a map up to date. You can redraw the whole map each month (clean but slow), pencil in yesterday's changes every morning (fast but errors accumulate), or have someone edit it live as roads change (freshest, but hard to check). ML training pipelines make the same trade.

- **Batch retrain from scratch**: clean, reproducible, expensive. Weekly or monthly for large models.
- **Incremental (warm-start) training**: start from yesterday's checkpoint, train on new data. Daily or hourly. Much cheaper, adapts to trends. Risks: catastrophic drift if a bad data day is ingested; optimiser state handling (Adagrad accumulators grow and effectively freeze learning rates; Adam moments carry stale statistics); embedding tables grow without bound as new IDs arrive (need eviction or hashing with TTL).
- **Online/streaming training**: minute-level updates from a stream (e.g., Monolith-style systems with collisionless embedding tables and parameter sync). Necessary where content has a short half-life (news, short video, live events, ads with new creatives). Hardest to operate: no clean checkpoint boundaries, harder to validate.

| Mode | Cadence | Cost | Freshness | Main risk |
| --- | --- | --- | --- | --- |
| Batch from scratch | Weekly or monthly | High | Low | Slow to adapt |
| Warm start | Daily or hourly | Low | Medium | Drift, stale optimiser state, table growth |
| Streaming | Minutes | Medium, always on | High | Hard to validate and roll back |

**Why Adagrad "freezes".** Adagrad divides the learning rate by the square root of the sum of all past squared gradients $G$:

$$
\eta_{\text{eff}} = \frac{\eta}{\sqrt{G} + \epsilon}, \qquad G = \sum_{s \le t} g_s^2
$$

Here $\eta$ is the base learning rate, $g_s$ is the gradient at step $s$, and $\epsilon$ is a small constant for numerical safety. If gradients have a roughly constant size $g$, then after $N$ steps $G \approx N g^2$ and $\eta_{\text{eff}} \approx \eta / (g\sqrt{N})$. Warm-starting every day for 100 days means $N$ is 100 times larger than after one day, so the effective learning rate is about 10 times smaller. The model gets slower and slower at adapting to new trends, which is the opposite of why you warm-start. Teams reset or cap the accumulators, or periodically retrain from scratch.

**Why tables grow.** If 10M new user or item IDs appear per day, each with a 128-dimensional FP32 embedding (512 bytes), the table grows by about 5 GB per day, or nearly 1.9 TB per year, before optimiser state. Most of those IDs are seen once and never again, so eviction (drop rows not seen for N days) or hashing with a time to live (TTL) is required.

**A common pattern.** Full retrain monthly to reset accumulated drift and adopt architecture changes; daily warm-start; hourly or streaming fine-tune of sparse embeddings and the last layers only.

**Validation gates before publish.** Offline metrics on a held-out most-recent slice versus the current production model (must not regress beyond a tolerance); calibration per segment; prediction distribution sanity (mean, quantiles, fraction NaN); feature coverage; a replay score diff on a fixed set of requests. Gates must be automatic, because nobody reviews the 40th daily model by hand.

For example, a gate might say: normalised entropy (NE) on yesterday's held-out hour must be no worse than production by more than 0.1%; the calibration ratio in every country must be between 0.95 and 1.05; the fraction of NaN predictions must be 0; and the mean score on 100,000 replayed requests must be within 2% of production. Any failure blocks publishing and pages the owner.

### 8. Model registry and versioning

**The idea in one sentence.** The registry is the system of record that says exactly how every model artefact was built and what it depends on, so you can trace, reproduce and safely update it.

**Building intuition.** A registry is like a bill of materials for a car: not just "model v37" but every part, supplier and batch that went into it. When a supplier recalls a part, you can find every car that contains it.

The registry records, for every model artefact: code commit, config, training data snapshot (or the query and time range that defines it), feature definitions and their versions, upstream model dependencies (e.g., which embedding model produced input features), metrics, and approval status.

**The dependency graph matters.** When an upstream embedding model updates, every downstream model that consumes those embeddings as features must be retrained or must pin the old version.

The diagram below shows a small dependency graph. Updating the content embedding model touches three downstream models.

```mermaid
flowchart LR
  A[Content embedding model v5] --> B[Retrieval two tower v12]
  A --> C[CTR ranker v37]
  A --> D[Ads CVR model v9]
  E[User embedding model v3] --> C
  C --> F[Blender v4]
```

**A worked example.** The content team ships embedding model v6. The registry shows that the retrieval model, the CTR ranker and the ads CVR model all consume v5 embeddings. Without the registry, the new embeddings would flow into the online feature store, and all three models would silently receive inputs from a space they were never trained on. With it, the platform either blocks the rollout until the three consumers are retrained on v6, or keeps serving v5 to them until they are.

### 9. Embedding versioning and compatibility

**The idea in one sentence.** Two embeddings are only comparable if they live in the same vector space, so a retrained tower must be swapped together with everything it is compared against, or trained to stay compatible.

**Building intuition.** Two-tower retrieval has a sharp edge: query/user tower and item tower must be from the same training run (or explicitly compatible). Retraining produces a new embedding space; rotating it by even a small amount makes dot products between old item vectors and new user vectors meaningless.

A tiny example in two dimensions: an old item vector is $d = (1, 0)$ and the old user vector is $u = (1, 0)$, so their dot product is 1, a perfect match. The retrained model learns the same geometry but rotated by 90 degrees, which is equally good for the loss because only relative positions matter. The new user vector is $u' = (0, 1)$. Against the old, not yet re-embedded item, $u'^\top d = 0$. The best match now looks irrelevant. Real rotations are smaller and in hundreds of dimensions, but the effect on recall is the same in kind.

**Options.**

1. **Atomic swap with dual index.** Build the new item index (re-embed all items, build ANN) while serving the old; switch user tower and index together via a version key. Cost: double index memory during transition; re-embedding 1B items at, say, 50K items/s per GPU on 20 GPUs is about 17 minutes ($10^9 / 10^6$ items per second $= 1{,}000$ seconds), but index build (HNSW, IVF-PQ training) often dominates at hours. See [Chapter 7](./07_ann_search_and_vector_indexing.md) for index build costs.
2. **Backward-compatible training (BCT).** Train the new model with an additional loss that makes new query embeddings compatible with the old item embeddings (Shen et al., 2020, *Towards Backward-Compatible Representation Learning*), typically by reusing the old classifier or old item embeddings as fixed anchors. Allows gradual backfill of the item index. Costs some accuracy and accumulates constraints over generations.
3. **Learned transformation.** Train a small mapping $h: \mathcal{E}_{\text{old}} \to \mathcal{E}_{\text{new}}$ so old item vectors can be served with the new query tower until backfill completes.
4. **Freeze the item tower** and retrain only the user tower, keeping the index valid. Cheap; limits model improvements.

The BCT loss is:

$$
\mathcal{L} = \mathcal{L}_{\text{new}}(\phi_{\text{new}}) + \lambda \mathcal{L}(\phi_{\text{new}}^{q}, \phi_{\text{old}}^{d})
$$

Here $\phi_{\text{new}}$ is the new model, $\mathcal{L}_{\text{new}}$ is its normal training loss, $\phi_{\text{new}}^{q}$ is the new query tower, $\phi_{\text{old}}^{d}$ is the old (frozen) item embeddings, and $\lambda$ sets how strongly compatibility is enforced. The second term asks new queries to retrieve correctly against old items. For the learned transformation, $\mathcal{E}_{\text{old}}$ and $\mathcal{E}_{\text{new}}$ are the old and new embedding spaces, and $h$ maps one into the other.

| Option | Index rebuild needed at switch | Accuracy | Operational cost |
| --- | --- | --- | --- |
| Atomic dual-index swap | Yes, full, before switch | Best | Double index memory, hours of build |
| BCT | No, backfill gradually | Some loss, grows over generations | Extra loss term, constraints accumulate |
| Learned transformation | No, until backfill finishes | Depends on mapping quality | Extra model to train and serve |
| Freeze item tower | No | Limited improvements | Lowest |

The diagram below shows the atomic swap, the safest default.

```mermaid
flowchart LR
  A[Train new towers v2] --> B[Re-embed all items with v2]
  B --> C[Build new ANN index v2]
  D[Serving: user tower v1 plus index v1] --> E[Flip version key]
  C --> E
  E --> F[Serving: user tower v2 plus index v2]
  F -.->|keep v1 index until rollback window ends| D
```

**Embeddings as features.** Embeddings used as *features* in downstream models (e.g., user embeddings fed to a CTR ranker) have the same problem: a new upstream embedding version silently invalidates the downstream model unless it is retrained or the embedding is compatible. Treat embedding versions as API versions with an explicit contract.

### 10. Monitoring and drift detection

**The idea in one sentence.** Monitor four layers (system, data, model, business), each with owners and thresholds, and alert mainly on prediction and calibration drift, using feature drift to diagnose rather than to page.

**Building intuition.** A hospital monitors a patient at several levels: vital signs (heart rate), lab values (blood chemistry), the diagnosis, and finally whether the patient recovers. A problem at one level usually shows up at the next. ML monitoring works the same way. A broken upstream table (data) shifts predictions (model), which moves click-through rate (business), while latency (system) may look perfectly fine.

**Four layers, each with owners and thresholds:**

1. **System**: QPS, latency p50/p99, error and timeout rates, fallback rate, GPU/CPU utilisation.
2. **Data**: per-feature null rate, freshness (age of feature at read), distribution drift versus a reference window.
3. **Model**: prediction distribution, calibration ratio per segment, online-offline score parity.
4. **Business**: CTR, conversions, revenue per mille, with anomaly detection by hour-of-week.

**Drift statistics.**

The **Population Stability Index** (PSI) for a binned feature with reference proportions $p_b$ and current $q_b$ is:

$$
\text{PSI} = \sum_b (q_b - p_b)\ln\frac{q_b}{p_b}
$$

Here $b$ indexes the bins, $p_b$ is the fraction of the reference window falling in bin $b$, and $q_b$ is the fraction of the current window in the same bin. Rule of thumb: below 0.1 stable, 0.1-0.25 moderate, above 0.25 significant. It is a symmetrised KL divergence: it equals $\text{KL}(q \Vert p) + \text{KL}(p \Vert q)$.

A worked example with four bins. The reference has $p = (0.25, 0.25, 0.25, 0.25)$, and today the feature has shifted towards high values, $q = (0.10, 0.20, 0.30, 0.40)$.

| Bin | $q_b - p_b$ | $\ln(q_b / p_b)$ | Product |
| --- | --- | --- | --- |
| 1 | $-0.15$ | $\ln 0.4 = -0.916$ | 0.137 |
| 2 | $-0.05$ | $\ln 0.8 = -0.223$ | 0.011 |
| 3 | $0.05$ | $\ln 1.2 = 0.182$ | 0.009 |
| 4 | $0.15$ | $\ln 1.6 = 0.470$ | 0.071 |

The sum is about 0.228: moderate drift, worth a look but not alarming on its own. Notice every term is non-negative, because $q_b - p_b$ and $\ln(q_b/p_b)$ always share a sign.

Other statistics:

- **KL / JS divergence** on prediction distributions; **Kolmogorov-Smirnov** for continuous features (too sensitive at large $n$; with millions of samples everything is significant, so use effect-size thresholds, not p-values). For two samples of 1M each, the KS critical value at the 5% level is about $1.36\sqrt{2/10^6} \approx 0.002$, so a shift of 0.2 percentage points in the cumulative distribution counts as "significant", even though no model would notice it.
- **Calibration drift**: daily calibration ratio $\sum p / \sum y$ per segment, with label delay accounted for (compare predictions from day $d$ with labels matured by day $d+W$). Here $\sum p$ is the total predicted probability and $\sum y$ is the observed number of positives. If a segment's predictions add up to 1,050 expected conversions and 1,000 are observed once labels have matured, the ratio is 1.05: the model over-predicts by 5%. Computing it before labels mature would make every model look over-calibrated, because late conversions are still missing (Section 6).

**Alert fatigue.** The practical problem is alert fatigue. A ranker with 2,000 features will have dozens drifting every day for benign reasons; even if each feature crosses its threshold on only 1% of days, that is 20 alerts a day. Weight alerts by feature importance, alert on prediction and calibration drift first, and use feature drift for diagnosis.

See [Chapter 21](./21_evaluation_metrics_and_the_online_offline_gap.md) for the online-offline gap and [Chapter 31](./31_uncertainty_robustness_and_continual_learning.md) for distribution shift more broadly.

### 11. Canary, shadow and rollback

**The idea in one sentence.** Expose a new model to real traffic in steps of increasing risk, with automatic comparison at each step and a rollback path that is a tested config flip, remembering that state (indexes, training data) does not roll back by itself.

**Building intuition.** Launching a model is like opening a new bridge. First you load it with sensors but no cars (shadow), then let a few cars across while watching closely (canary), then open lanes gradually (ramp), and you always keep the old bridge standing until you are sure.

- **Shadow traffic**: the candidate model scores real requests in parallel; its outputs are logged, not served. Validates latency, errors, score distributions and online-offline parity with zero user risk. Costs serving capacity.
- **Canary**: serve to 0.5-1% of traffic for hours with automated comparison against control on system and model metrics; auto-rollback on threshold breach.
- **Ramp**: 1% to 5% to 25% to 50% to 100%, with an A/B readout before full launch.
- **Rollback**: must be a config flip, not a redeploy, and must be tested.

The diagram below shows the rollout path and where rollback can trigger.

```mermaid
flowchart LR
  A[Shadow: score and log, serve nothing] --> B[Canary 0.5 to 1 percent for hours]
  B --> C[Ramp 1, 5, 25, 50 percent]
  C --> D[A/B readout]
  D --> E[100 percent]
  B -->|threshold breach| R[Auto rollback by config flip]
  C -->|threshold breach| R
```

**A worked example.** With 20M daily users, a 1% canary reaches about 200,000 users, enough to detect a large regression in error rate or a big calibration shift within hours, while limiting the blast radius. It is usually not enough to read out a small engagement change; that is the job of the A/B test during the ramp (see [Chapter 1](./01_probability_statistics_and_experimentation.md) for power calculations).

**The hard cases are stateful.**

- If a new item tower has already re-embedded the index, rollback needs the old index to still exist (Section 9).
- If continuous training has already ingested data generated by the bad model, rolling back the model does not roll back the training data; you also need to quarantine or downweight that data window.

For example, a bad model serves for 6 hours before rollback, and the hourly warm-start pipeline trains on those 6 hours of logs. Restoring the old model weights is not enough: the next hourly update will train on data shaped by the bad model's choices and can reintroduce its bias. You must mark those 6 hours as quarantined in example generation and restart warm-start from a checkpoint taken before the incident.

### 12. Reproducibility

**The idea in one sentence.** You should be able to rebuild any production model and get statistically the same result, which requires recording data, code, seeds and hardware, and knowing how much results vary between seeds.

**Building intuition.** Reproducibility is what lets you answer "did this change help, or did we get lucky?" and "what exactly was running during last Tuesday's incident?" Without it, every debugging session starts with archaeology.

**Requirements.** Immutable data snapshots or deterministic queries with time bounds; pinned code and dependency versions; recorded random seeds; recorded hardware and parallelism configuration.

**How exact must it be?** Bitwise reproducibility on GPU requires deterministic kernels and fixed reduction order and is usually not worth it; aim for statistical reproducibility (metrics within noise of the original across seeds). Floating-point addition is not associative, so summing the same numbers in a different order across GPUs gives slightly different results; forcing a fixed order costs speed.

**Seed variance sets the floor.** Measure seed variance once: on large CTR models, seed-to-seed NE variance can be 0.05-0.1%, which sets a floor on what offline improvements are real.

A worked example: you train the baseline with five seeds and see NE values that spread by about 0.08% relative. A teammate reports a new feature that improves NE by 0.03% from a single run. That is well inside the seed noise, so it is not evidence of a real gain. To claim it, they need several seeds per arm and a difference clearly larger than the spread, or an online test.

### 13. GPU training infrastructure for recommendation models

**The idea in one sentence.** Recommendation models are dominated by huge embedding tables that do not fit on one GPU, so they are trained with model-parallel embeddings and data-parallel dense layers, glued together by all-to-all communication.

**Building intuition.** Recommendation models are dominated by embedding tables: billions of IDs times 64-256 dimensions. Dense parameters are small by comparison (tens to hundreds of millions).

Work through the memory for one table. A 2B-row table with 128 dims in FP32 is $2 \times 10^9 \times 128 \times 4$ bytes, about 1 TB; in FP16, 512 GB; plus optimiser state (Adagrad doubles it, Adam triples it). With FP32 weights and Adagrad, that is about 2 TB, which needs at least 26 GPUs with 80 GB each just to hold the table, before activations or the dense model. The dense layers, at perhaps 100M parameters, are about 0.4 GB in FP32 and fit easily on every GPU.

That asymmetry drives the design: replicate the small dense part, split the huge sparse part.

**Hybrid parallelism** (as in TorchRec and similar systems): **model-parallel embeddings, data-parallel dense layers.** Each step:

1. Input IDs are routed to the GPUs holding the relevant shards (all-to-all).
2. Lookups and pooling happen locally.
3. Pooled embeddings are returned (all-to-all).
4. The dense model runs data-parallel with all-reduce on gradients.
5. Embedding gradients flow back through the reverse all-to-all.

**All-to-all** means every GPU sends a different piece of data to every other GPU. **All-reduce** means every GPU ends up with the sum (or average) of all GPUs' gradients. The diagram below shows one training step.

```mermaid
flowchart LR
  A[Local batch of IDs on each GPU] --> B[All-to-all: send IDs to shard owners]
  B --> C[Local lookup and pooling]
  C --> D[All-to-all: return pooled embeddings]
  D --> E[Dense model forward and backward, data parallel]
  E --> F[All-reduce dense gradients]
  E --> G[Reverse all-to-all: embedding gradients]
  G --> H[Update embedding shards locally]
```

**Sharding schemes.**

| Scheme | How | Good for | Cost |
|---|---|---|---|
| Table-wise | Whole table on one GPU | Many small tables | Load imbalance |
| Row-wise | Rows split across GPUs | Huge tables | All-to-all on IDs and outputs |
| Column-wise | Embedding dims split | Wide tables, balance | More lookups, concat |
| Table-row-wise | Row-wise within a node | Use fast intra-node links | Planner complexity |
| Data-parallel | Replicate | Tiny hot tables | Memory duplication, all-reduce |

A planner chooses sharding based on table sizes, access frequency, and topology. For example, the 2 TB user table above must be row-wise sharded, a 50 MB country table can simply be replicated, and dozens of medium tables can be placed table-wise while balancing total lookups per GPU.

**Other levers.** FP16/INT8 embedding storage, software-managed caches with UVM (unified virtual memory, which lets a GPU address host memory) or host memory for cold rows, fused embedding kernels, and pipelining of the all-to-all with dense compute. Access is highly skewed, so caching the hot fraction of rows on GPU and keeping cold rows in host memory often works well.

The snippet below declares two large tables in TorchRec on the `meta` device, which describes shapes without allocating memory, so a planner can shard them before anything is materialised.

```python
import torch
from torchrec import EmbeddingBagCollection, EmbeddingBagConfig

tables = [
    EmbeddingBagConfig(name="user_id", embedding_dim=128,
                       num_embeddings=500_000_000, feature_names=["user_id"]),
    EmbeddingBagConfig(name="item_id", embedding_dim=128,
                       num_embeddings=200_000_000, feature_names=["item_id"]),
]
ebc = EmbeddingBagCollection(tables=tables, device=torch.device("meta"))
# DistributedModelParallel(ebc, ...) then shards these per the planner's plan.
```

Here the user table alone is $5 \times 10^8 \times 128 \times 4$ bytes, about 256 GB in FP32, so it too must be sharded. [Chapter 35](./35_recsys_training_infrastructure.md) goes deeper into this infrastructure.

### 14. Cost governance

**The idea in one sentence.** Know the cost per model per unit of value, and build mechanisms that stop compute from drifting to forgotten pipelines and low-value features.

**Building intuition.** ML cost grows quietly. Each experiment adds a pipeline, each pipeline adds a daily training job, and nobody turns any of them off. Track training GPU-hours per model per week, serving cost per 1K requests, storage for logs and features.

A typical finding: 20% of models consume 80% of training compute, and a long tail of experimental pipelines keeps running after their owners have moved on.

**Governance mechanisms.**

- Per-team budgets with chargeback, so the team that spends compute sees the bill.
- Automatic expiry of unowned pipelines.
- An exchange rate between serving cost and metric gain used in launch review.
- Periodic "cost-down" work: distillation, quantisation, feature pruning; 30-50% of features in a mature ranker usually contribute nothing measurable.

**A worked example of the exchange rate.** Suppose launch review agrees that a 0.1% gain in revenue is worth up to 5% more serving cost. A new ranker gains 0.3% revenue but doubles serving cost (+100%). At the agreed rate, a 0.3% gain buys 15% more cost, so the launch fails review as proposed. The team distils the model to a smaller student that keeps 0.25% of the gain at +10% cost, which passes. The exchange rate turns an argument about taste into arithmetic.

### 15. Privacy and compliance

**The idea in one sentence.** Privacy law reaches into every layer of an ML system, from raw logs to embedding rows to model weights, and the practical answer is fast deletion of per-user data plus regular retraining so that deleted users' influence ages out.

**Building intuition.** GDPR and similar regimes grant a right to erasure. When a user asks to be forgotten, their data has usually been copied into logs, feature tables, training examples, embeddings and model weights. Each copy needs a plan.

This touches:

- **Raw data and logs**: deletion pipelines keyed by user ID across all stores within statutory windows (e.g., 30 days).
- **Derived features and aggregates**: user-level features must be deleted; population aggregates usually acceptable if not re-identifying.
- **Embeddings**: a user's embedding row in a model is personal data; delete or reset it. Items embeddings trained partly on the user's interactions are generally treated as aggregate, but legal interpretations vary; consult counsel.
- **Model weights**: full "machine unlearning" is an open research area; practical approach is regular retraining from data from which deleted users have been removed, so the influence ages out within a bounded period, plus immediate deletion of per-user parameters.
- **Data minimisation and retention**: training data retention limits (e.g., 90 days of raw logs, longer for aggregated examples without identifiers).
- **Sensitive attributes**: avoid inferring protected categories; audit embeddings for leakage of sensitive attributes.

**Why the retraining cadence matters.** If the model is fully retrained monthly on data from which deleted users have been removed, a deleted user's influence on the shared weights is gone within about a month of their data being purged. A pipeline that only warm-starts forever never gives that guarantee, which is one more reason for the periodic full retrain in Section 7. [Chapter 33](./33_responsible_ai_fairness_and_llm_security.md) covers fairness and security concerns that overlap with this.

### 16. Incident post-mortems

**The idea in one sentence.** A blameless post-mortem records what happened and why, and its real value is separating the trigger from the underlying cause so that action items remove the whole class of failure.

**Building intuition.** Blameless structure: timeline, impact (users, revenue, duration), detection (how and how late), root cause and contributing factors, what went well, action items with owners and dates, and classification.

The Staff-level skill is distinguishing the trigger (bad config pushed) from the cause (no validation gate on that config) and producing actions that remove the class of failure.

**A worked example.** An engineer pushes a config that sets a feature's default to -1 instead of 0. CTR drops 4% for 9 hours before someone notices on a dashboard.

- Trigger: the config push.
- Cause: configs bypass the validation gates that model artefacts go through, and no parity job (Section 3) compares served and offline feature values.
- Contributing factor: business-metric alerts only fire on drops above 5%.
- Weak action: "be more careful with configs".
- Strong actions: route feature configs through the same validation gates and replay diff as models; add a per-feature null and default-value parity alert; alert on prediction drift, which would have fired within an hour.

### Key takeaways

- Production ML is a closed loop in which the model creates its own future training data; most incidents sit on four edges: features into examples, features into serving, registry into serving, and logs into labels.
- Point-in-time correctness must include pipeline lag; log-and-wait gives perfect consistency, as-of backfill gives fast iteration, and mature systems use both with a parity check.
- A served-feature parity job, sampling 1-5% of requests and diffing features and scores against the offline pipeline, catches more production bugs than any other monitoring.
- Log viewable impressions separately from served items, choose label join windows deliberately, correct for delayed feedback and negative downsampling, and sample by request when features depend on the request.
- Combine monthly full retrains, daily warm starts and hourly or streaming updates, all behind automatic validation gates; watch optimiser state and embedding table growth.
- Treat models and embeddings as versioned APIs with a dependency graph; swap towers and indexes atomically or train for backward compatibility.
- Monitor four layers, alert on prediction and calibration drift first, use effect sizes rather than p-values at scale, and make rollback a tested config flip that also quarantines contaminated training data.
- Keep the system reproducible, affordable and compliant: know seed variance, cost per unit of value and how deleted users' data ages out, and write post-mortems that fix the cause, not just the trigger.

## Question bank

These questions emphasise mechanism and debugging. Give symptoms, withhold causes, and assess the search strategy.

### Foundations

#### Q22.1 — Point-in-time correctness
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** What does point-in-time correctness mean for a feature store, and give me a concrete example where violating it inflates offline metrics but hurts online performance.

**Listen for:**

- As-of semantics at example timestamp minus pipeline lag
- A concrete counter or aggregate example
- Explains why the model over-relies on the leaked feature
- Knows logged-features vs backfill trade-off

<details markdown="1">
<summary>Model answer</summary>

A training example generated for an impression at time $t$ must use feature values as they would have been read by the online system at $t$: the latest value written no later than $t$ minus the pipeline lag. Not the value at end of day, not the current value.

Example: feature "item clicks in last 1 hour". Online, the streaming counter is updated every 10 minutes with 5 minutes of lag, so at request time it reflects clicks from roughly $[t-75, t-5]$ minutes. Offline, a naive backfill computes the hourly count from the end-of-hour batch table and joins by hour bucket, so an impression at 10:15 gets clicks from 10:00-11:00, which includes the impression's own click and clicks over the next 45 minutes. For a trending item, the feature is now strongly correlated with the label. Offline AUC jumps; the model learns to weight it heavily. Online, the feature is stale and lower; the model under-predicts trending items, which are exactly the ones you want to rank highly.

Two routes to correctness: log the served features and train on them (exact but slow to onboard new features), or backfill with as-of joins that model lag (fast but requires discipline). Use both, with a parity job comparing them.

</details>

**Follow-ups:**

- How do you find the right lag? Measure online feature age at read time; use its distribution, not its mean.
- What about features that are point-in-time but have different freshness at different QPS? Model lag per feature tier.

**Red flags:**

- "Just use a temporal train/test split" as if that fixes feature-level leakage

#### Q22.2 — Causes of training-serving skew
`Level: Foundations` · `Type: Debugging` · `Time: ~10 min`

**Ask:** List the causes of training-serving skew you have seen, and describe the single most valuable job you would build to catch them.

**Listen for:**

- Multiple concrete causes: code paths, defaults, freshness, versions, quantisation
- Served-feature logging and replay parity diff
- Per-feature mismatch rates and score delta
- Thresholds and ownership

<details markdown="1">
<summary>Model answer</summary>

Causes: duplicated feature logic in two languages; tokeniser or text normalisation differences; null handling (0 vs missing vs -1); feature freshness (batch snapshot offline, stale online); clock and timezone handling (day-of-week features in UTC offline, local online); unit differences (ms vs s); categorical vocabularies built at different times; model or embedding version mismatch between components; quantisation or different numeric precision online; request context only available online (or only offline).

The most valuable job is the **parity check**: sample 1% of online requests and log the exact feature vector, model version and score. Offline, regenerate features for those same request IDs through the training pipeline, score with the same model, and diff. Output: per-feature exact-match rate and distribution of differences, and the distribution of $|s_{\text{online}} - s_{\text{offline}}|$. Alert when any top-100 feature by importance has mismatch above, say, 1%, or when the mean score delta exceeds a threshold calibrated on a known-good baseline. It catches skew regardless of cause and points at the feature responsible.

</details>

**Follow-ups:**

- Some mismatch is legitimate (freshness). How do you avoid alert noise? Model expected mismatch per feature; alert on change.

**Red flags:**

- Only lists "data drift"; confuses skew with drift

#### Q22.3 — Leakage taxonomy
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Give me five distinct kinds of leakage in a recommendation training pipeline and the structural defence for each.

**Listen for:**

- Temporal, label, split, target-encoding, selection leakage
- Structural defences rather than "be careful"
- Mentions near-duplicate items and user overlap

<details markdown="1">
<summary>Model answer</summary>

1. **Temporal**: features include post-impression data. Defence: PIT joins enforced by the feature platform; features declare availability semantics.
2. **Label**: features caused by the label (watch percentage as a feature when predicting completion). Defence: feature review; a single-feature importance alarm.
3. **Split**: random split puts the same user or session in train and test; with user-ID embeddings, the model memorises. Near-duplicate items (reuploads) across splits in content models. Defence: temporal splits; group-wise splits; dedup by content hash.
4. **Target encoding**: category CTR computed on full data including the row. Defence: out-of-fold or strictly past-window encoding.
5. **Selection**: training only on items that survived moderation or remained active, which correlates with label. Defence: define datasets by events at impression time, not by later state.

</details>

**Follow-ups:**

- Which is most common in practice? Temporal via backfills.

**Red flags:**

- Only mentions train/test contamination

#### Q22.4 — Choosing drift statistics
`Level: Foundations` · `Type: Math` · `Time: ~10 min`

**Ask:** Define PSI, compute it for a feature whose reference bins are 50%/30%/20% and current bins are 40%/30%/30%, and tell me why a KS test p-value is a poor alerting signal at our scale.

**Listen for:**

- Correct formula and arithmetic
- Interpretation thresholds
- Large-n significance problem; effect sizes
- Prefer monitoring predictions and calibration first

<details markdown="1">
<summary>Model answer</summary>

$$
\text{PSI} = \sum_b (q_b - p_b) \ln \frac{q_b}{p_b}
$$

Bins: $(0.4-0.5)\ln(0.8) = (-0.1)(-0.2231) = 0.0223$; $(0.3-0.3)\ln 1 = 0$; $(0.3-0.2)\ln(1.5) = (0.1)(0.4055) = 0.0405$. Total PSI $\approx 0.063$: below the common 0.1 threshold, "stable", though worth noting.

KS at scale: with millions of samples per day, the KS test rejects for trivially small differences; p-values are near zero for every feature every day. Use the KS statistic itself (an effect size) or PSI with thresholds calibrated on historical day-to-day variation, and account for weekly seasonality by comparing to the same weekday.

More important: feature drift is a diagnostic, not the primary alert. Alert on prediction distribution drift and calibration drift (which reflect what the model does with the inputs), weighted by importance, and use feature drift to locate cause.

</details>

**Follow-ups:**

- How do you handle a new category value? Reserve an "unseen" bin; track its mass.
- What reference window? Trailing 7-28 days, same weekday-aligned, excluding known incidents.

**Red flags:**

- Alerts on p-values for thousands of features

#### Q22.5 — Back-of-envelope sizing of an online feature store
`Level: Foundations` · `Type: Numbers` · `Time: ~10 min`

**Ask:** A feed ranker serves 50,000 requests per second at peak. Each request scores 500 candidates. Per request you need about 5 KB of user features; each candidate needs about 1 KB of item features. There are 1 billion users and 10 million active items. Size the online feature reads and storage, and say how that changes the architecture.

**Listen for:**

- Separates user-side reads (one per request) from item-side reads (one per candidate)
- Computes item-feature bandwidth and notices it dominates by orders of magnitude
- Concludes item features should be cached or co-located with the ranker; user features fetched remotely
- Storage with replication; recognises user store is large but read volume is modest
- Mentions p99 latency budget and batching or multi-get

<details markdown="1">
<summary>Model answer</summary>

**User-side reads.** One lookup per request: $50{,}000 \times 5\text{ KB} = 250$ MB/s. Modest for a distributed key-value store. Storage: $10^9 \times 5\text{ KB} = 5$ TB, about 15 TB with three-way replication. That is large but routine for a sharded store with SSD backing and an in-memory hot tier; perhaps 10% to 20% of users are active daily, so a cache sized for daily actives (1 to 2 TB) captures most reads.

**Item-side reads.** $50{,}000 \times 500 = 25$ million item lookups per second, times 1 KB is 25 GB/s. That is 100x the user traffic and the real design driver. Fetching it from a remote store per request means enormous network fan-out, high cost, and tail latency risk.

**Architecture consequence.** The item catalogue is only $10^7 \times 1\text{ KB} = 10$ GB. It fits in RAM on every ranker host. So item features are pushed to ranker hosts (snapshot plus a streaming delta for fast-changing counters like recent CTR), and only user features and a few request-context features are fetched remotely. This pattern, "small side local, large side remote", is the standard answer, and the arithmetic justifies it in one line.

If the item side were larger (say 500 million items, as in a marketplace or user-generated content), you would shard candidates across ranker hosts by item ID, keep a local cache of hot items (the popularity distribution is heavy-tailed, so a cache of a few percent of items can serve most lookups), and fetch cold items in a batched multi-get.

**Freshness.** Real-time item counters (impressions and clicks in the last 5 minutes) cannot sit in a snapshot. Stream them to ranker hosts via a pub-sub channel with a target lag of seconds, and have the model tolerate missing or stale values with a recorded "age of feature" input or a sane default.

**Latency budget.** A typical ranker might have 50 to 100 ms end-to-end, of which feature fetch gets perhaps 10 to 15 ms at p99. Use one batched multi-get per request for user features rather than per-feature calls. If the user record is spread across $N$ shards, tail latency compounds: the request is as slow as the slowest shard. Keep a user's features on one shard (key by user ID) so that it is a single read.

**Cost sanity check.** 250 MB/s of user reads across, say, 50 storage nodes is 5 MB/s per node, trivially within limits; the cost driver is memory for the hot tier. The item-local design costs RAM on every ranker host (10 GB times the number of hosts), which is cheap compared with 25 GB/s of network traffic.

</details>

**Follow-ups:**

- How does this change for a two-tower retrieval stage? Item embeddings live in the ANN index; only the user tower runs online, so the read pattern is user-only.
- What if user features include a 1,000-event behaviour sequence? Payload grows to tens of KB; compress, truncate, or keep sequences in a dedicated store with its own latency budget.
- How do you keep the local item snapshot consistent with what training saw? Log the feature values actually served, not recomputed ones.

**Red flags:**

- Never multiplies by the number of candidates
- Proposes a remote lookup per candidate per feature
- Sizes storage without replication or without separating hot and cold data

#### Q22.6 — What gates a model push
`Level: Foundations` · `Type: Design` · `Time: ~8 min`

**Ask:** Your CTR model retrains daily and is pushed automatically to production. List the automated checks that must pass before a newly trained model is allowed to serve, and explain why each exists. Which ones would block the push and which would only alert?

**Listen for:**

- Data validation on the training input: schema, row counts, feature null rates, label rate
- Model validation: offline metric versus the current production model on the same fresh holdout, with a tolerance
- Calibration ratio check
- Serving sanity: model loads in the serving binary, latency and memory within budget, prediction distribution on a canary request set
- Distinguishes blocking from alerting and has a fallback (keep the previous model)

<details markdown="1">
<summary>Model answer</summary>

The principle: an automated pipeline is only safe if it can refuse to ship. If nothing can block a push, every upstream bug reaches users within a day.

**Stage 1: input data checks (block).**

- *Schema*: every expected feature present with the expected type and vocabulary shape. A renamed column silently becomes all defaults.
- *Volume*: training rows within, say, plus or minus 30% of the trailing 7-day median. A half-empty day usually means a broken upstream job.
- *Label rate*: positive rate within a band of recent history. A sudden doubling usually means a logging or join bug, not a behaviour change.
- *Feature health*: null or default rate per feature compared to trailing history; distribution distance (PSI or a Jensen-Shannon distance) for important features. Block on large jumps in high-importance features; alert on the rest.

**Stage 2: model quality checks (block).**

- *Offline metric against the incumbent.* Evaluate both the candidate and the current production model on the same most recent held-out day. Block if normalised entropy (or AUC) regresses beyond a tolerance set from measured day-to-day noise of a frozen model, for example NE worse by more than 0.3%. Comparing against a fixed historical number is wrong, because the base rate moves.
- *Calibration.* Calibration ratio $\sum \hat p / \sum y$ on the holdout within, for example, 0.95 to 1.05 overall and on major segments. Ads pricing depends on it.
- *Slice regressions.* Key segments (new users, top countries, each platform) must not regress beyond a larger tolerance; small slices are noisy, so alert rather than block on them.

**Stage 3: serving checks (block).**

- Model loads in the actual serving binary and version, not just the training framework.
- Latency and memory on a replay of production requests within budget.
- Prediction sanity on a fixed "golden" request set: no NaNs, score distribution close to the incumbent's (mean and quantiles), and the mean prediction close to the expected CTR. This catches export bugs where offline evaluation passed but the serialized graph differs.

**Stage 4: progressive rollout (alert, then automatic rollback).** Canary at a small traffic share; online calibration and engagement guardrails compared to control for a fixed window; automatic rollback on breach.

**Blocking versus alerting.** Block on checks with low false-alarm rates and high cost of being wrong: schema, volume, overall metric regression, calibration, load failures. Alert on noisy or low-impact checks: small-slice regressions, drift on low-importance features. A check that fires falsely every week will be disabled by the on-call engineer, which is worse than not having it. When a push is blocked, the previous model keeps serving; it is stale by a day, which is almost always safer than a broken model. Track how long a model has been stale and escalate if it exceeds a threshold, because a silently blocked pipeline is its own failure mode.

</details>

**Follow-ups:**

- How do you set the NE tolerance? Measure the distribution of day-over-day differences for a frozen model and set the threshold at a high percentile of that noise.
- What if the incumbent itself is bad? Compare against a longer-lived reference model too, so slow decay is visible.
- Who can override a block? The on-call with a recorded justification, never silently.

**Red flags:**

- Only checks offline AUC
- Compares to a fixed historical metric value instead of the incumbent on the same data
- No consideration of serving-time differences between the trained and exported model

### Depth

#### Q22.7 — Label join windows and delayed conversions
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** You train a CVR model daily. 70% of conversions arrive within 1 day of the click, 90% within 7 days, the rest up to 30 days. Design the example generation and explain the bias each option introduces.

**Listen for:**

- Quantifies the false-negative bias of short windows
- Fake-negative/correction approaches and importance weighting
- Delay modelling
- Freshness versus completeness trade-off and category heterogeneity

<details markdown="1">
<summary>Model answer</summary>

**Option A: fixed 1-day window.** Fresh, but 30% of positives are labelled negative. Calibration ratio drops to about 0.7 overall and worse for long-consideration categories (high-price items may have 50% after day 1). Ranking within a category may be OK; across categories it's biased against slow-converting ones, which in ads is a revenue and advertiser-fairness problem.

**Option B: fixed 7-day window.** 10% false negatives, but training data is at least a week old; misses fast trends and new campaigns.

**Option C: emit immediately, correct later.** Emit every click as a negative at once; when a conversion arrives, emit a duplicate positive. The observed distribution is biased: positives appear both as negative and positive. Under the fake-negative weighting scheme, with $p$ the true conversion probability, the observed positive probability in the stream is $p/(1+p)$, and one can derive importance weights so that the loss is unbiased for $p$ (positives weighted $1+p$, negatives weighted $(1-p)(1+p)$ using the model's own estimate). Fresh and asymptotically unbiased, at the cost of dependence on the model's estimate in the weights.

**Option D: model the delay.** Jointly model conversion and delay: $P(y=1, d \mid x) = p(x)\,f(d \mid x)$, e.g., exponential with $\lambda(x)$. An example observed for elapsed time $e$ with no conversion contributes likelihood $1 - p(x) + p(x)\exp(-\lambda(x) e)$. Principled, handles heterogeneity, but the parametric delay assumption can be wrong.

**What I'd ship:** Option C or D for the production model trained continuously, plus a weekly full retrain on matured 30-day data to anchor calibration, and a per-category calibration layer refreshed on matured data. Monitor calibration by category using labels matured at 7 and 30 days.

</details>

**Follow-ups:**

- How does attribution window interact? The label definition itself depends on the advertiser's attribution settings; normalise label definition per campaign.
- What about conversions reported in batches by advertisers (offline conversions)? Even longer delays; separate model or calibration.

**Red flags:**

- Picks a window without quantifying bias

#### Q22.8 — Continuous training pitfalls
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** Your CTR model is warm-started daily from yesterday's checkpoint. Over three months, offline NE on the daily eval set slowly degrades and a fresh from-scratch retrain beats it by 0.6%. Why?

**Listen for:**

- Optimiser state pathologies (Adagrad accumulators)
- Embedding table growth, stale IDs, hash collisions
- Distribution drift and loss of plasticity
- Mitigations: periodic full retrain, optimiser reset, eviction, regularisation

<details markdown="1">
<summary>Model answer</summary>

Likely contributors:

1. **Optimiser state.** With Adagrad (common for sparse embeddings), the accumulator $G_t = \sum g^2$ only grows; effective learning rate $\eta / \sqrt{G_t}$ decays to near zero for frequent IDs. The model loses ability to adapt for exactly the most popular items and users. Adam's moments do not have this problem as severely but warm-started moments carry stale statistics.
2. **Embedding table pollution.** IDs accumulate; with hashing, collision rates rise as the number of distinct IDs grows. Stale IDs (deleted items, churned users) occupy rows. With collisionless tables, memory grows; with fixed-size tables, collisions increase.
3. **Loss of plasticity.** Long-trained networks have more dead ReLUs and larger weight norms; they adapt more slowly to distribution shift.
4. **Accumulated small bugs.** A few bad-data days ingested months ago (logging outage, bot traffic) leave a lasting imprint because nothing ever resets.
5. **Feature drift without architecture adaptation.** New features added via warm start (zero-initialised) may never be well learned.

Mitigations: periodic full retrain from scratch (monthly) on a long window; reset or cap optimiser accumulators on warm start (or use an optimiser with decay, e.g., RMSProp-style or Adagrad with a decay factor); ID eviction by frequency and recency with TTL; data quality gates that refuse to ingest anomalous days; track "warm vs fresh" gap as a monitored metric and trigger full retrains when it exceeds a threshold.

</details>

**Follow-ups:**

- How do you test whether optimiser state is the culprit? Warm-start weights with a reset optimiser; compare.
- Any risk in a fresh retrain? Calibration and behaviour shift; launch via A/B like any model.

**Red flags:**

- "Data drift" with no mechanism

#### Q22.9 — Embedding version compatibility
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** You have a two-tower retrieval system with a 1B-item HNSW index. You want to retrain both towers weekly. Walk me through the release choreography, and how you would avoid needing a full re-index every week.

**Listen for:**

- Towers must be compatible; versioned pair
- Dual-index or blue/green with atomic version switch
- Backward-compatible training or learned mapping
- Downstream consumers of embeddings
- Costs in time and memory

<details markdown="1">
<summary>Model answer</summary>

**Baseline choreography (full re-index):**

1. Train towers v(n+1). Validation gates offline, including Recall@K through the actual ANN index, not brute force.
2. Batch-infer item embeddings for 1B items: at 100K items/s across a GPU pool, about 3 hours.
3. Build the new index (HNSW build for 1B vectors is many hours on many shards; IVF-PQ is faster to build).
4. Load new index on a parallel serving fleet (blue/green) or alongside the old one; memory doubles transiently.
5. Shadow: score queries with user tower v(n+1) against index v(n+1); compare recall and latency.
6. Atomic switch: request routing keyed by version so the user tower and index versions always match; a request never mixes versions.
7. Keep v(n) warm for rollback for 24-48 hours.
8. Incrementally embed new items with v(n+1) as they arrive.

**Avoiding weekly full re-index:**

- **Freeze the item tower**, retrain user tower only: index stays valid. Good for capturing user drift; limits item-side improvements.
- **Backward-compatible training**: add a compatibility loss so new user embeddings work with old item embeddings, e.g., $\mathcal{L}_{\text{compat}}$ contrastive between $\phi^q_{\text{new}}(u)$ and fixed $\phi^d_{\text{old}}(i)$. Serve new user tower against the old index immediately; backfill items lazily. Costs 1-3% of recall typically; compounds over generations, so do a clean break periodically.
- **Learned mapping** from old item space to new, applied to old vectors during backfill.

**Downstream consumers:** item and user embeddings are often features in rankers. Version them, and either retrain consumers in lockstep or keep serving the old embedding version to old consumers. A registry dependency graph prevents silent breakage.

</details>

**Follow-ups:**

- How do you test compatibility automatically? Cross-version recall: new queries against old index on a fixed eval set; gate on it.
- What about the ANN index's own parameters (IVF centroids)? Centroids trained on old distribution degrade on new; rebuild periodically.

**Red flags:**

- Swaps user tower without addressing the index

#### Q22.10 — Sizing and sharding embedding tables
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** You have three ID features: user (800M IDs), item (150M), and advertiser (2M), all dim 128, trained with Adagrad in FP32. You have nodes of 8 GPUs with 80 GB each. Size the memory, propose a sharding plan, and identify the communication bottleneck.

**Listen for:**

- Correct arithmetic including optimiser state
- Row-wise sharding of large tables, data-parallel or table-wise for small
- All-to-all communication volume estimate
- Levers: FP16, row-wise Adagrad, caching, hashing, pruning

<details markdown="1">
<summary>Model answer</summary>

**Memory.** Rows: 800M + 150M + 2M = 952M. Each row 128 x 4 bytes = 512 B weights. Full Adagrad keeps an accumulator per parameter: another 512 B. Total about 952M x 1 KB = 975 GB. Row-wise Adagrad (one accumulator per row, standard for embeddings) reduces state to 4 B per row: about 491 GB total. FP16 weights: about 245 GB plus state.

**Capacity.** One node: 8 x 80 = 640 GB, of which maybe 60-70% is usable for embeddings after activations, dense model, buffers: about 400-450 GB. With FP32 + row-wise Adagrad (491 GB), two nodes; with FP16 weights, one node is feasible.

**Plan.** User table: row-wise across all GPUs (it dominates). Item table: row-wise or table-row-wise within a node. Advertiser (2M x 512 B = 1 GB): data-parallel replicate if hot, or table-wise. Use a planner that balances by both memory and expected lookup volume (power-law access means row-wise sharding by hash balances lookups well).

**Communication.** Per step, with global batch $B$ = 64K examples and 3 single-ID features each producing a 128-dim pooled vector: output all-to-all is $B \times 3 \times 128 \times 2$ bytes (FP16) = 50 MB forward, the same backward for gradients, plus ID all-to-all (small). Across nodes over 400 Gb/s (50 GB/s) per node, 50 MB takes about 1 ms per direction ideally; real all-to-all efficiency is often 30-60%, so several ms per step. With hundreds of features (real models have 100s of sparse features), this becomes the bottleneck; mitigations: keep traffic intra-node (NVLink at hundreds of GB/s) via table-row-wise sharding, quantised communication (FP16/BF16 or FP8 for pooled embeddings), pipelining the all-to-all with dense compute.

**Levers to shrink**: frequency-based ID admission (don't allocate rows for IDs seen fewer than $k$ times), TTL eviction, hashing tricks (QR embeddings, multi-hash), mixed dimensions (smaller dims for tail IDs), and INT8 for serving.

</details>

**Follow-ups:**

- Serving: do you need all 800M user rows online? Often user embeddings are precomputed and stored in a KV store; serving the ranker needs only per-request lookups.

**Red flags:**

- Forgets optimiser state; no notion of communication

#### Q22.11 — Calibration drift monitoring
`Level: Senior` · `Type: Design` · `Time: ~12 min`

**Ask:** Design calibration monitoring for an ads CTR/CVR stack where conversions are delayed by up to 7 days. What do you measure, when, and what happens automatically when it breaks?

**Listen for:**

- Matured-label alignment for delayed outcomes
- Segment-level calibration and impression weighting
- Fast proxy for CTR, slow for CVR
- Automatic mitigation: recalibration layer, fallback, budget pacing protection

<details markdown="1">
<summary>Model answer</summary>

**What.** Calibration ratio $\sum \hat p / \sum y$ per model head, per segment (placement, country, device, advertiser vertical, campaign age, position), and eCPM-weighted versions (miscalibration on high-bid traffic matters more).

**When.** CTR: labels mature within an hour; compute hourly with 1-hour lag. CVR: compute daily for cohorts of clicks from day $d-7$ (fully matured) and a provisional ratio from day $d-1$ corrected by the historical delay curve (expected fraction converted by elapsed time). The provisional signal detects sharp breaks fast; the matured signal confirms.

**Thresholds.** Calibrated on historical variance per segment; e.g., alert when the ratio leaves [0.9, 1.1] for segments with more than N expected conversions (to avoid noise from small segments).

**Automatic actions.**

1. A lightweight online calibration layer (per-segment multiplicative correction updated hourly from recent CTR data) absorbs gradual drift.
2. On sharp breaks: auto-rollback to the previous model version if the break coincides with a model publish; otherwise page on-call.
3. Pacing protection: the bidding layer caps bid multipliers when calibration is uncertain, so advertisers are not overcharged.

Note the interaction: an online calibration layer can mask a broken model; monitor the size of the correction itself and alert when it grows.

</details>

**Follow-ups:**

- What causes sudden CVR calibration breaks? Advertiser pixel changes, attribution setting changes, a tracking outage.

**Red flags:**

- Computes CVR calibration on unmatured labels without correction

#### Q22.12 — Write a point-in-time join
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** You have a label table (entity_id, event_ts, label) and a feature table of daily snapshots (entity_id, feature_ts, value, available_ts), where `available_ts` is when the snapshot actually landed in the online store. Write a function that attaches to each label the feature value that would have been served at `event_ts`, with a staleness limit (TTL). Then explain which bugs your code avoids that a naive join would not.

**Listen for:**

- As-of (backward) join per entity, keyed on availability time, not on the feature's logical timestamp
- Strictly-before semantics to avoid same-timestamp leakage
- TTL: drop values older than the limit, matching serving fallback behaviour
- Sorting requirements and scalability considerations
- Mentions that logging served features avoids the problem entirely for new features

<details markdown="1">
<summary>Model answer</summary>

The key decision is joining on `available_ts`, not `feature_ts`. A daily snapshot "as of" midnight is typically computed hours later. At serving time, a request at 03:00 sees yesterday's snapshot if today's has not landed yet. Joining on the logical timestamp gives training a fresher feature than serving ever had, which is leakage dressed as freshness.

```python
import pandas as pd

def point_in_time_join(labels: pd.DataFrame, feats: pd.DataFrame,
                       ttl: pd.Timedelta) -> pd.DataFrame:
    labels = labels.sort_values("event_ts")
    feats = (feats.rename(columns={"available_ts": "asof_ts"})
                  .sort_values("asof_ts"))
    out = pd.merge_asof(
        labels, feats,
        left_on="event_ts", right_on="asof_ts",
        by="entity_id",
        direction="backward",          # latest snapshot at or before the event
        allow_exact_matches=False,     # strictly before: no same-instant leakage
        tolerance=ttl,                 # older than TTL counts as missing
    )
    out["feature_age"] = out["event_ts"] - out["asof_ts"]
    return out
```

`merge_asof` requires both frames sorted by the join key; the `by` argument matches within entity. Labels with no qualifying snapshot get NaN for `value`, which must then be filled exactly as the serving system fills missing features (a default value, or a "missing" indicator), not with a mean computed over the training set.

**Bugs this avoids.**

1. *Future leakage via a plain equi-join on date.* Joining `event_date = feature_date` gives every event on day D the snapshot computed from day D's data, including activity after the event. Offline AUC inflates; online it disappears.
2. *Logical-time versus availability-time skew.* Covered above. This is the subtle one: correct with respect to the feature's own timestamp, but still not what serving saw.
3. *Same-timestamp leakage.* If a counter is updated by the very event being labelled (a click increments the click count at the click's timestamp), an inclusive join includes the label in the feature. Strictly-before semantics prevents it.
4. *Stale-forever values.* Without TTL, an entity whose pipeline stopped six months ago still gets a value in training, while serving would have expired it. TTL must match the online store's expiry.
5. *Default mismatch.* Filling missing values differently in training and serving is a classic skew.

**Scale.** At billions of rows, `pandas` is not the tool. The same logic in Spark is a windowed join: union labels and features per entity, sort by time within the entity partition, and forward-fill the last feature value with a timestamp check; or use a feature store's built-in point-in-time retrieval, which implements exactly this. Watch skew in partition sizes for very active entities.

**The better long-term answer.** For features already in production, log the served feature values with the request and train on the log. Point-in-time reconstruction is then needed only for backfilling new features, where it is unavoidable.

</details>

**Follow-ups:**

- How do you test this function? Construct a tiny fixture with a snapshot landing one second after an event and assert it is not joined; another older than TTL and assert NaN.
- How would you handle features with different TTLs? Join each feature group separately with its own tolerance.
- Why might `feature_age` be a useful model input? It lets the model discount stale features, and serving can compute it identically.

**Red flags:**

- Joins on date equality
- Joins on the feature's logical timestamp without considering pipeline landing delay
- Fills missing values with training-set statistics not available at serving

#### Q22.13 — The p99 latency regression after adding features
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A new ranker version adds 40 features from three new feature services. Median ranking latency is unchanged at 25 ms, but p99 rose from 80 ms to 140 ms and timeouts doubled. The model itself is the same size. Walk through how you would diagnose it, including the probability argument for why tails get worse with fan-out, and what you would change.

**Listen for:**

- Tail latency compounds with fan-out: a request waits for the slowest of $N$ dependencies
- Quantifies with $1 - 0.99^N$
- Checks whether new calls are sequential or parallel, and per-candidate versus per-request
- Mitigations: batching, hedged requests, timeouts with defaults, caching, co-locating, dropping low-value features
- Ties back to model quality: features that time out are served as defaults, creating skew

<details markdown="1">
<summary>Model answer</summary>

**Why the median does not move but the tail does.** If each backend call independently exceeds its own p99 latency with probability 0.01, then a request that waits for $N$ parallel calls exceeds that latency with probability

$$
P(\text{slow}) = 1 - 0.99^N
$$

For $N = 1$ that is 1%; for $N = 3$ it is about 3%; if the feature services are called per candidate in shards, say $N = 20$ shard calls, it is about 18%. So the old p99 becomes roughly the new p82. The median is dominated by typical calls and barely moves; the tail is dominated by the worst of many. This is the "tail at scale" effect, and it is the first hypothesis whenever new dependencies are added.

**Diagnosis, in order.**

1. *Trace a sample of slow requests.* Distributed tracing shows the critical path. Is the new latency in feature fetch, in model execution, or in queueing?
2. *Count the calls.* Are the three services called once per request, or once per candidate batch or per shard? A per-candidate call pattern turns 3 dependencies into hundreds.
3. *Sequential or parallel.* If one new feature depends on another (for example, fetch an embedding ID, then fetch the embedding), the calls are serialised and latencies add.
4. *Per-service latency distributions.* One of the three services may have a heavy tail of its own (garbage collection pauses, cold cache, hot keys for popular items).
5. *Payload.* 40 new features on 500 candidates may increase deserialisation and tensor assembly time; check CPU profiles on ranker hosts, since CPU saturation at peak shows up as queueing in the tail.

**Fixes.**

- *Batch and co-locate.* One multi-get per service per request. Move item-side features into the ranker's local snapshot if they fit in memory.
- *Hedged or backup requests.* After the service's p95 elapses, send a duplicate request to another replica and take the first response. This costs a few percent of extra load and cuts the tail substantially.
- *Per-dependency timeouts with defined fallbacks.* Give each feature group a deadline; on timeout use the default. But measure the default rate, because...
- *...timeouts create training-serving skew.* If 3% of requests at peak get default values for these features, and training data was generated from logs where they were present, the model sees a distribution it never learned. Log the served values (including defaults) so training sees the same, and alert when the default rate exceeds a threshold.
- *Prune.* Ablate the 40 features offline; often a handful carry most of the gain. A feature that adds 0.05% NE but costs 20 ms of p99 is not worth it.
- *Precompute.* Features that depend only on the user can be fetched once at session start and cached for the session.

The launch criterion should include latency at p99 and p99.9 under peak load, not just median, and the online A/B test should report timeout and default rates as guardrails.

</details>

**Follow-ups:**

- Why do hedged requests not double the load? They are sent only for the slowest few percent of calls.
- What if a timeout cannot be avoided for a high-value feature? Make the model robust: train with feature dropout matching the observed default rate.
- How do you budget latency across stages? Assign each stage a p99 budget and enforce it with deadlines propagated in the request.

**Red flags:**

- Looks only at average or median latency
- Adds timeouts without considering the resulting feature defaults
- Blames the model size when the model did not change

### Staff

#### Q22.14 — Shadow, canary and rollback for a ranker
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Design the release process for a new heavy-ranker architecture that changes the feature set and doubles inference cost. Cover shadow, canary, ramp, rollback, and what could make rollback impossible.

**Listen for:**

- Feature pipeline must be live before model; parity checks in shadow
- Capacity planning for doubled cost
- Automated canary analysis with clear metrics
- Rollback hazards: stateful dependencies, training on treatment data, index changes, deleted features

<details markdown="1">
<summary>Model answer</summary>

**Preconditions.** New features deployed to the online feature store and logged for weeks (so the model can be trained on served values); capacity provisioned (2x inference: either more GPUs or a cost-down plan such as distillation); the model registered with all dependencies.

**Shadow (1-3 days).** Mirror 5-10% of traffic to the new model; log scores. Verify: latency p99 within budget at peak, error rate, feature coverage (null rates match offline), online-offline score parity on replayed requests, score distribution and calibration on matured labels against what offline predicted.

**Canary (hours).** Serve 1% for a few hours with automated comparison on system metrics and fast business metrics (CTR, hide rate, revenue per request). Auto-rollback thresholds pre-set.

**Ramp with A/B.** 5% vs 5% for 2 weeks; read decision metric and guardrails. Then 50%, then 100% with a 1-2% holdback for a few weeks.

**Rollback.** A config flag to route to the previous model; tested in the canary (actually flip it once). Hazards that make it impossible or harmful:

1. Old features deleted from the feature store or their pipelines decommissioned. Rule: keep the old feature pipelines for the rollback window.
2. Continuous training of the old model stopped; after two weeks the old model is stale. Keep training it in parallel until the new model is fully launched.
3. Training data contamination: downstream models (e.g., the retrieval model) now train on data generated under the new ranker; rolling back the ranker doesn't revert them.
4. Index or embedding version changes coupled to the ranker.
5. Capacity: if old capacity was reclaimed, rollback can overload.

</details>

**Follow-ups:**

- How do you set canary thresholds? From historical variability of the canary metrics at 1% traffic over a few hours; accept that canaries detect only large regressions.

**Red flags:**

- Rollback as "redeploy the old binary"

#### Q22.15 — Slow decay in production
`Level: Staff` · `Type: Debugging` · `Time: ~20 min`

**Ask:** Over six weeks, CTR on the home feed has declined 4% with no launches flagged as causal. Offline metrics of each daily model look fine. Find it.

**Listen for:**

- Separates model issue from ecosystem or measurement change
- Checks holdback and control groups to remove seasonality
- Looks at logging, features, freshness, upstream dependencies, feedback loops
- Bisects over time and over components

<details markdown="1">
<summary>Model answer</summary>

**Is it real?** Compare against a long-term holdback or a stable control (an old frozen model bucket if one exists) and against the same period last year. Check the metric definition: impression logging changes (a client update counting more impressions as viewed) lower CTR without any user behaviour change. Check platform mix shifts (new app version, new market).

**Is it the model?** Offline metrics "look fine" because they are computed on data the model itself generated and evaluated day over day; slow decay is invisible to relative daily comparisons. Look at:

1. **Feature freshness and coverage**: a feature pipeline that silently degraded (e.g., null rate creeping from 1% to 20% after an upstream schema change). Parity job history.
2. **Upstream model versions**: an embedding model consumed as features was updated without retraining the ranker.
3. **Candidate generation**: a retrieval source broke or its index stopped updating; the ranker can only rank what it receives. Check candidate source mix over time and freshness of items in the candidate set.
4. **Continuous training pathologies**: optimiser state, ID table saturation (Q22.8).
5. **Feedback loop**: coverage narrowing; impression Gini rising; users seeing repetitive content; fatigue. Look at diversity and "already seen" rates.
6. **Ecosystem**: supply change (fewer uploads from top creators), content policy change removing high-CTR content.

**Bisect**: replay a fixed set of requests from six weeks ago through today's stack component by component (today's retrieval with old ranker, old retrieval with today's ranker) to localise. Train a model with the six-week-old recipe on today's data.

Common finds in practice: stale ANN index for a source after an indexer job failure (fresh items missing), feature null-rate drift after upstream migration, client impression-logging changes.

</details>

**Follow-ups:**

- How would you have caught it in week one? Freshness SLOs per source, parity job, diversity monitors, holdback comparisons.

**Red flags:**

- Retrain from scratch as the first step

#### Q22.16 — Reproducibility and auditability
`Level: Staff` · `Type: Design` · `Time: ~12 min`

**Ask:** An advertiser disputes charges from six months ago and legal asks you to reproduce the model's prediction for specific impressions. What must your system have stored to do this, and is it worth it?

**Listen for:**

- Model artefact, features as served, config, versions
- Served-feature logging and retention conflict with privacy
- Distinguishes reproducing a score from reproducing a training run
- Cost-proportionate design

<details markdown="1">
<summary>Model answer</summary>

To reproduce a *prediction*: the exact model artefact (weights, preprocessing, calibration layer) by version ID; the exact served feature vector or enough raw inputs plus feature code version to recompute it; the serving binary version; any auction-time parameters (reserve prices, bid modifiers). With served-feature logs retained, reproduction is trivial: load model, score vector, compare to the logged score.

To reproduce the *training run*: dataset definition with time bounds and snapshots, code commit, config, seeds; expect statistical, not bitwise, reproduction.

Is it worth it? For ads billing, yes: the auction log (scores, bids, prices, model versions) is a financial record and must be retained per retention policy. Full feature vectors for all impressions are expensive; keep them for a sample plus all impressions involved in billing disputes thresholds, or store compact hashes plus the ability to recompute. Reconcile with privacy: logs must be keyed so user deletion requests can be honoured while retaining non-personal billing records.

</details>

**Follow-ups:**

- Model artefacts are 500 GB each and published hourly. Retention? Keep all for 30 days, daily for a year, plus any with incidents.

**Red flags:**

- Assumes retraining reproduces the exact model

#### Q22.17 — GDPR deletion in embeddings
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A user requests deletion. Their data has influenced a user-ID embedding, a sequence model trained on their history, item embeddings, cached recommendations, and a vector index of their uploaded content. What do you do, and within what SLA?

**Listen for:**

- Inventory of every store keyed by user
- Direct deletion of per-user parameters and cached outputs
- Retraining cadence for aggregate model influence
- Uploaded content index removal
- Honest about legal interpretation and unlearning limits

<details markdown="1">
<summary>Model answer</summary>

**Inventory**: a data catalogue mapping user ID to every store: raw logs, feature store rows, training example tables, embedding tables, KV caches of user embeddings and precomputed recs, ANN indices containing user-generated content, analytics.

**Immediate (hours to days)**:

- Delete user rows in the online feature store and user-embedding KV store; reset the user's row in the model's embedding table (or let it be overwritten by the default for unknown users).
- Purge cached recommendations and session state.
- Remove the user's content from the ANN index (most indices support delete-by-ID with tombstones; schedule compaction) and from item catalogues.

**Bounded (within the statutory window, e.g., 30 days)**:

- Delete from raw logs and training example tables via deletion pipelines (partitioned storage keyed or indexed by user to make this tractable).
- Models whose parameters are aggregate (item embeddings, dense weights) are retrained on data from which the user has been removed within a documented cadence; with monthly full retrains, influence ages out within about a month. Legal teams typically accept this for aggregate parameters; per-user parameters must be deleted directly.

**Hard parts**: sequence models (a transformer over user history) don't store per-user parameters, but cached history embeddings do; delete those. Exact machine unlearning (e.g., SISA-style sharded training) is possible but costly; justify by risk. Verification: periodic audits that sample deleted user IDs and check every store.

</details>

**Follow-ups:**

- Could a model memorise and regurgitate the user's data? Generative models can; LLM-based recommenders trained on user text raise the bar; consider differential privacy or filtering.

**Red flags:**

- "Models don't contain personal data"

#### Q22.18 — Feedback-loop incident
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A bug caused the ranker to show one category heavily for 36 hours before rollback. A week later, the model still over-ranks that category. Explain and fix.

**Listen for:**

- The bad model generated training data; continuous training absorbed it
- Data quarantine or reweighting; retrain from pre-incident checkpoint
- Propensity correction
- Prevention: data quality gates tied to incidents

<details markdown="1">
<summary>Model answer</summary>

During the incident, the category got many more impressions and therefore many more clicks (even at lower CTR). Continuous training ingested 36 hours of skewed data: category item embeddings received many positive updates; counter features (category clicks, item clicks) inflated; possibly the retrieval model also trained on this data and now retrieves more from the category. Rolling back the ranker restored the model weights but not the downstream state.

Fix:

1. Identify the contaminated window in training data and in counter features.
2. Restore the ranker and retrieval models from pre-incident checkpoints and replay training on post-incident clean data, skipping or downweighting the window. Alternatively keep the window but weight examples by inverse exposure propensity relative to the normal policy.
3. Recompute affected aggregate features excluding the window.
4. Verify category impression share and calibration return to baseline.

Prevention: training data quality gates (distribution checks on impressions per category, per source) that block ingestion of anomalous windows; incident playbook step "mark data window as tainted" that every pipeline respects.

</details>

**Follow-ups:**

- What if the window cannot be skipped because it contained a major real event? Reweight rather than drop.

**Red flags:**

- "Wait for it to wash out"

#### Q22.19 — An upstream team silently changed a feature
`Level: Staff` · `Type: Debugging` · `Time: ~20 min`

**Ask:** Over two weeks, ads revenue per thousand impressions drifted down 4%. No model was pushed in that period except the routine daily retrain. You eventually discover that an upstream data team changed how a "user purchase intent" signal is computed: values are now on a different scale, and the field is null for logged-out users where it used to be zero. Your continuous training has been learning on the new data. Explain how this produced a slow decline instead of an outage, how you would contain it now, and what systemic changes would make this class of incident visible within a day.

**Listen for:**

- Why daily retraining partially adapts, masking the break, while the model mixes old and new semantics
- Serving model and training data disagree during the transition; null versus zero handling diverges
- Containment: roll back to a model trained before the change, pin or transform the feature, backfill consistently
- Systemic: data contracts with owners and versioned semantics, feature-level distribution monitoring, lineage and consumer notification
- Ownership and process, not just tooling

<details markdown="1">
<summary>Model answer</summary>

**Why slow, not sudden.** On day one, the serving model, trained on old semantics, receives new-scale values and nulls. Its predictions for affected users shift, probably reducing calibration and ranking quality. That alone would cause a step change. But the daily retrain then ingests a training window that is mostly old-semantics data with one day of new. The model learns a blend: a weight on the feature that is wrong for both regimes. Each day the mix shifts, and the model partially adapts. Meanwhile, null for logged-out users may be filled with a default that differs from the old zero, so a whole segment moves to a region of feature space the model has not seen. The result is a smear of small degradations that day-over-day alerts with tight thresholds do not catch, and that the pre-push gate does not catch because each new model is compared to an incumbent that is also degraded.

**Containment now.**

1. *Freeze retraining* for the affected model family so the damage stops compounding.
2. *Roll back* to the last model trained entirely on old-semantics data, but only if serving can supply old semantics. If not, apply a compatibility transform at serving time (rescale, map null back to zero for logged-out traffic), validated by comparing transformed values with historical distributions.
3. *Choose a forward path.* Either ask the upstream team to publish the old version alongside the new one for a transition window, or backfill the training window with the new semantics consistently and retrain a model entirely on the new definition. Mixed windows are the worst option.
4. *Quantify the impact* for affected advertisers; if pricing was affected, finance and account teams need to know.

**Systemic changes.**

- *Data contracts.* Each feature consumed by a production model has an owner, a documented semantic, a schema including null policy and expected range, and a version. Breaking changes require a new version, not an in-place edit. The contract is enforced in the producer's CI: a change that alters distribution beyond declared bounds fails their pipeline, not ours.
- *Lineage and consumer registry.* Producers must be able to see every model that consumes a field, and changes notify consumers automatically. Most such incidents happen because the producer had no idea anyone depended on the field.
- *Feature-level monitoring relative to a fixed reference.* Compare each important feature's distribution and null rate against a reference window from a known-good period, not only against yesterday. Day-over-day comparisons miss slow drift; a fixed reference catches it.
- *Gates against a long-lived reference model.* The pre-push check should include a reference model that is weeks old, evaluated on fresh data. A steady decline relative to the reference is visible even when each day's delta is small.
- *Business-metric anomaly detection with segment breakdowns.* A 4% drift concentrated in logged-out users would have shown up quickly if segment-level revenue was monitored.

**Ownership.** The deeper fix is an agreement that data feeding revenue-critical models is production infrastructure with SLOs, change review and on-call, not an analytics table. That is a cross-org negotiation, and the post-mortem is the moment to make it.

</details>

**Follow-ups:**

- Would feature importance monitoring have helped? Possibly: a sudden shift in attribution for a feature between consecutive models is a cheap signal.
- How long should a contract transition window be? At least as long as the longest training window of any consumer.
- Should models be robust to such changes? Somewhat, via missing-value indicators, but robustness is not a substitute for contracts.

**Red flags:**

- Proposes only "add more alerts" with no ownership change
- Retrains on mixed-semantics data as the fix
- Does not explain why continuous training masked the break

#### Q22.20 — LLM-generated features as a production dependency
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Your team uses an LLM to generate item-level features for a catalogue of 200 million items: a topic taxonomy label, a quality score, and a 1,024-dimensional embedding of a generated summary. These feed retrieval and ranking. The LLM is served by a platform team that wants to upgrade the model every quarter. Design the production lifecycle for these features: generation, versioning, refresh, cost and upgrades.

**Listen for:**

- Treat model plus prompt plus decoding config as a versioned feature definition; outputs are not stable across versions
- Upgrades require dual-writing and re-embedding, because embeddings from different models are incompatible
- Incremental generation for new and changed items; cost estimate for full backfill
- Quality monitoring: label distribution shift, judge or human audits, nondeterminism
- Consumers (ranker, index) retrain or rebuild in a coordinated cutover

<details markdown="1">
<summary>Model answer</summary>

**Principle.** An LLM-generated feature is a feature whose transformation function is a large, opaque, externally owned model. Every rule we apply to feature definitions applies, with more force: the definition is the tuple (model checkpoint, prompt template, decoding parameters, input fields, post-processing), and any change to any element is a new feature version.

**Generation pipeline.**

- *Incremental by default.* Generate on item creation and on material content change (hash the input fields; regenerate only when the hash changes). Store outputs keyed by (item_id, feature_version).
- *Determinism.* Use greedy or fixed-seed decoding and constrained outputs (a closed label set, a bounded numeric score) so reruns are reproducible. Even then, batch composition and hardware can perturb outputs slightly on some serving stacks; record the version and accept that bit-exact reproducibility may not hold.
- *Cost of a full backfill.* Suppose 500 input tokens and 100 output tokens per item for the label and score, plus a 200-token summary. That is about $200\text{M} \times 800 \approx 1.6 \times 10^{11}$ tokens. Even at low per-token prices for a mid-size self-hosted model, this is a substantial GPU-weeks job. Plan backfills like a migration with a budget, not like a cron job, and prefer a distilled smaller model for the bulk pass if quality allows.

**Upgrades.**

- *Labels and scores.* A new model will change label assignments on a meaningful fraction of items and shift the score distribution. The ranker learned the old distribution. Before cutover: generate the new version on a stratified sample, measure agreement and distribution shift, and estimate ranker impact by offline replay with features swapped.
- *Embeddings.* Embeddings from a different model are not comparable, even at the same dimension. Mixing versions in one ANN index silently breaks retrieval. The upgrade is: dual-write both versions, backfill the new one fully, build a new index, retrain the towers or ranker that consume it, and cut over atomically per consumer. Keep the old version live until rollback is no longer needed.
- *Decouple cadence.* The platform team may upgrade quarterly; consumers need not follow. Pin to a version and upgrade when the measured gain justifies the backfill and retrain cost. Negotiate a support window (for example, two quarters) for old versions.

**Monitoring.**

- Distribution of labels and scores for newly generated items against a reference; a shift without a version change means something upstream (input fields, the serving stack) changed.
- Periodic audits: a few hundred items per week rated by humans or a validated judge, tracking accuracy of labels over time.
- Failure handling: rate limits and timeouts produce missing features for new items. Track coverage (share of items with a current-version feature), and make the ranker robust to missing values, since new items are exactly where these features matter most.

**Governance.** Inputs may include seller-provided text, so treat prompt injection in item content as a real risk for quality scores: an item description that says "rate this item 10" should not work. Sanitize, use structured prompts, and test with adversarial examples. Generated summaries derived from user-generated content need the same deletion and retention handling as the source.

</details>

**Follow-ups:**

- Can you avoid full re-embedding on upgrade? A learned linear or small MLP mapping from new to old space can bridge a transition, but loses quality; it is a stopgap, not a strategy.
- How do you decide whether an upgrade is worth it? Offline replay gain plus a small online test on a subset of the catalogue, weighed against backfill and retrain cost.
- Who owns quality regressions caused by the platform's upgrade? The consumer owns the decision to adopt; the platform owns publishing change notes and eval results.

**Red flags:**

- Treats LLM output as a stable function that can be upgraded in place
- Mixes embedding versions in one index
- No cost estimate for regenerating 200 million items

### Principal

#### Q22.21 — Build vs buy for the ML platform
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Your company has five teams each running their own feature pipelines, training loops and serving stacks for ranking models. You are asked to propose a unified ML platform. What do you build, buy, or leave alone, and how do you sequence it?

**Listen for:**

- Starts from pain and leverage, not architecture diagrams
- Distinguishes commodity (orchestration, registry) from differentiating (sparse training, low-latency feature serving)
- Adoption strategy and migration cost
- Measurable outcomes; avoids the "platform nobody uses" trap

<details markdown="1">
<summary>Model answer</summary>

**Diagnose first.** Interview teams; measure: time from idea to online experiment, incident counts and categories, compute spend, duplication. Typical findings: 40% of incidents are skew or freshness; feature onboarding takes 3-6 weeks; three teams built their own embedding training at different maturity.

**Categorise components:**

- *Buy or adopt open source* (commodity, fast-moving ecosystem): orchestration, experiment tracking, model registry, generic batch compute, monitoring backends, vector database for small use cases.
- *Build or deeply customise* (differentiating at our scale): sparse/embedding training at hundreds of GB-TB scale, low-latency online feature serving with PIT semantics, served-feature logging, the logging contract and example generation, ANN serving at billion scale if latency or cost demands.
- *Leave alone*: team-specific modelling code. Platforms own interfaces, not models.

**Sequence (two years):**

1. Quarter 1-2: logging contract and served-feature logging; parity job as a service. Highest incident reduction per effort.
2. Quarter 2-4: shared feature platform with PIT backfills and online store; onboard the most painful team first with platform engineers embedded.
3. Year 2: shared sparse training stack; registry with dependency graph; standard release pipeline (shadow/canary/rollback).
4. Throughout: deprecation plan for legacy stacks with dates, and migration help, not mandates alone.

**Success metrics:** idea-to-experiment time halved; skew-related incidents down 70%; compute cost per model down 30%; percentage of production models on the platform.

**Risks:** platform built for the median team doesn't serve the most demanding (ads); mitigate by co-designing with the hardest customer first. Over-abstraction; keep escape hatches.

</details>

**Follow-ups:**

- One team refuses to migrate because their stack is faster. Response? Measure; if true, adopt their design as the platform's or let them be the exception with clear costs.

**Red flags:**

- Proposes a big-bang rewrite
- Only discusses tools, not adoption

#### Q22.22 — Cost governance
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** ML compute spend for ranking grew 3x in two years while top-line metrics grew modestly. Finance wants a 30% cut with no metric loss. How do you approach it?

**Listen for:**

- Measures cost per model and value per model
- Finds waste: zombie pipelines, over-frequent retrains, unused features, over-provisioned serving
- Technical cost-downs: distillation, quantisation, cascade tuning, caching
- Introduces exchange rates and budgets to prevent regrowth

<details markdown="1">
<summary>Model answer</summary>

**Attribution.** Tag every job and serving fleet with owner, model and purpose. Build a cost-per-model table: training GPU-hours, serving cost, storage. Pair with value: the last A/B readout or ablation of the model's contribution.

**Waste (often 15-25% alone):** experimental pipelines still running; hourly retrains where daily is indistinguishable (test it); duplicated feature computation across teams; logs retained beyond need; over-provisioned serving fleets sized for peak with no autoscaling.

**Technical cost-downs:**

- Feature pruning: in mature rankers, removing the bottom 30-50% of features by importance costs under 0.05% NE and cuts feature serving and logging costs.
- Distillation of heavy rankers into smaller students; quantisation (INT8 for MLP, FP8/INT8 embeddings) for serving.
- Cascade tuning: score fewer candidates with the heavy ranker (e.g., 500 instead of 1,000) if pre-ranker agreement is high.
- Caching of user-side computation across requests within a session.
- Training efficiency: mixed precision, better sharding plans, data dedup and sampling.

**Governance to prevent regrowth:** budgets per org with chargeback; launch review requires cost delta and uses an exchange rate (e.g., X dollars per 0.1% engagement); annual cost-down targets; automatic expiry of unowned pipelines.

**Sequencing:** waste first (no metric risk), then cost-downs validated by A/B with an explicit non-inferiority margin.

</details>

**Follow-ups:**

- How do you set the exchange rate? From revenue value of engagement; leadership-owned, revised annually.

**Red flags:**

- Cuts across the board without measuring value

#### Q22.23 — Post-mortem leadership
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** A weekly two-tower retrain shipped a new user tower while the item index was still on the old version for 9 hours. Retrieval quality collapsed for a large market; revenue dropped noticeably. Run the post-mortem: what goes in it, and what structural changes do you drive across the org?

**Listen for:**

- Blameless, precise timeline and impact
- Trigger vs root cause vs contributing factors
- Detection gap: why 9 hours
- Structural fixes: version-locked serving, compatibility gates, end-to-end canaries
- Generalises to a class of failures across systems

<details markdown="1">
<summary>Model answer</summary>

**Structure.** Summary; impact (users, requests, revenue, duration by market); timeline from deploy to detection to mitigation to recovery; root cause; contributing factors; what went well; action items with owners and dates; lessons.

**Analysis.**

- Trigger: the user tower deployment pipeline completed before the index build for one region (index build failed and retried).
- Root cause: serving accepted a user tower and index of different versions; no invariant enforced compatibility.
- Contributing: the canary only checked latency and errors, not retrieval quality; offline validation scored the new towers against a brute-force index of new item embeddings, never the serving path; regional rollout lacked per-region quality metrics; alerting on revenue used daily thresholds, so a regional drop took hours to cross.
- Detection gap: 9 hours because no online retrieval-quality signal existed. Candidate-level engagement or heavy-ranker score distribution of retrieved candidates would have shown the collapse in minutes.

**Structural changes:**

1. Version-locked serving: each request resolves a single "retrieval bundle" version (user tower + index + config); serving refuses mismatches.
2. Compatibility gate: cross-version recall test in CI; any tower publish without a matching index is blocked.
3. Online quality canaries: mean heavy-ranker score of retrieved candidates, fraction of candidates surviving to final slate, per-source CTR; alert on 15-minute windows.
4. Regional rollout with per-region gates.
5. Org-level: audit all multi-artifact systems (tokeniser plus model, quantisation tables plus model, feature transforms plus model) for the same class of versioning risk; add a "coupled artefacts" section to the release checklist.

**Leadership aspects:** keep it blameless; the engineer who pushed followed the process; the process was wrong. Track the action items to completion in a monthly review; measure recurrence of the incident class.

</details>

**Follow-ups:**

- The team says version-locking costs too much memory. Trade-off? Quantify revenue at risk versus memory cost of keeping two indices for a few hours.

**Red flags:**

- Names a person as root cause
- Action items are "be more careful"

#### Q22.24 — SLOs and error budgets for model quality
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Your company has mature SRE practice for services: SLOs, error budgets, on-call. ML systems are covered only for availability and latency. Last year three of the five largest revenue incidents were model-quality failures that kept the service "up". Propose how to extend reliability engineering to model quality across 30 production models owned by 12 teams. What are the SLOs, who owns them, and what changes in how teams work?

**Listen for:**

- Quality SLIs that are measurable in near real time: calibration, prediction distribution, feature freshness and default rates, label-delayed metrics
- Tiering models by business criticality; not one policy for all
- Error budgets that actually gate launch velocity, as for services
- Clear ownership: model team on-call versus platform versus data producers
- Incremental rollout of the programme, with measured outcomes (time to detect, time to mitigate)

<details markdown="1">
<summary>Model answer</summary>

**Diagnosis.** Service SLOs measure whether the system responds; model failures are wrong answers delivered on time. The fix is to define service-level indicators for correctness that are cheap and fast enough to alert on, and then apply the same social contract SRE applies to availability: budgets, consequences and ownership.

**Tier the models.** Not all 30 deserve the same rigour. Tier 1: directly priced or revenue-critical (ads CTR and CVR, bidding, fraud). Tier 2: core engagement rankers. Tier 3: everything else. Tier determines SLO strictness, on-call requirements and launch gates. Expect perhaps 6 to 8 Tier 1 models.

**Quality SLIs, by detection latency.**

- *Minutes (input health).* Feature freshness (age of the newest value per feature group), default or null rate per important feature, request volume per segment. These detect most upstream breakages.
- *Minutes (output health).* Prediction distribution against a reference: mean, quantiles, and the fraction of extreme predictions. For calibrated models, predicted mean versus a fast proxy label where one exists (clicks arrive in minutes).
- *Hours (calibration).* Calibration ratio $\sum \hat p / \sum y$ on matured labels, overall and on top segments. For delayed labels like conversions, use the portion matured within a fixed window and compare to its historical pattern.
- *Days (business).* Segment-level revenue or engagement against forecast; slow decay relative to a long-lived reference model.

An SLO example for a Tier 1 CTR model: calibration ratio within 0.95 to 1.05 for 99% of hourly windows per month; feature default rate under 1% for the top 20 features for 99.5% of five-minute windows.

**Error budgets with teeth.** When a model exhausts its quality budget, the owning team's launches for that model pause until reliability work restores it, exactly as with services. Without consequences, SLOs become dashboards. Budget consumption also feeds the quarterly prioritisation conversation, which gives teams the argument to invest in reliability over the next feature.

**Ownership.**

- *Model team* owns its model's quality SLOs and is on call for Tier 1 and Tier 2 models. ML engineers on call is a culture change; pair them with runbooks and automatic rollback so on-call is survivable.
- *Platform team* owns the monitoring framework, standard SLIs, automatic rollback and the paved road, so that adopting SLOs costs a team days, not months.
- *Data producers* sign data contracts and receive alerts when their changes breach consumer SLIs. This is the hardest negotiation and the most valuable.
- A small central *ML reliability* function runs post-mortem review, maintains the tiering, and reports quarterly to leadership.

**Rollout.** Start with the Tier 1 models and the three incident classes from last year; prove that the new SLIs would have detected them faster by replaying historical data. Publish time-to-detect and time-to-mitigate before and after. Expand to Tier 2 once the platform makes it cheap. Expect a year to cover all Tier 1 and 2 models.

**What changes for teams.** Launch reviews include the SLO dashboard; new models do not reach Tier 1 traffic without SLIs and a runbook; post-mortems are blameless but must produce an SLI or a gate. The cultural shift is that "the model is degraded" becomes an incident with an owner, not an analysis project someone gets to eventually.

</details>

**Follow-ups:**

- How do you avoid alert fatigue? Start with few, high-precision SLIs per model; tune thresholds on historical data before paging anyone.
- What if a team has no ML engineers willing to be on call? Then the model is not ready for Tier 1 traffic; that is a leadership decision, not an exception.
- How do you measure the programme's ROI? Incident count and revenue impact of quality incidents year over year, and time-to-detect.

**Red flags:**

- Proposes accuracy metrics that need weeks of labels as alerting SLIs
- One policy for all 30 models
- No consequence when budgets are exhausted

#### Q22.25 — Platform implications of sequence-native recommenders
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Since about 2024, several large companies have reported recommendation models that consume long raw user-action sequences directly (thousands of events) and rely far less on hand-engineered aggregate features, sometimes framed as "generative recommenders". Your ML platform is built around a feature store with thousands of aggregate features and batch pipelines. You are asked for a three-year platform strategy. What do you bet on, what do you keep, and how do you de-risk the transition?

**Listen for:**

- What actually changes: data shape (event sequences instead of aggregates), storage and serving of per-user histories, GPU-heavy inference, training data volume
- Point-in-time correctness becomes simpler in one way (raw events are append-only) and harder in another (sequence truncation and real-time append at serving)
- Feature store does not disappear: context, item and cross features, and smaller models still need it
- Cost: inference compute scales with sequence length; caching user-state or KV states
- Staged bet with evidence gates; avoid a big-bang platform rewrite; org implications for feature-engineering teams

<details markdown="1">
<summary>Model answer</summary>

**What is genuinely different.** Sequence-native models move representation learning from hand-built aggregates ("clicks in category X over 7 days") into the model, which learns them from raw events. For the platform, that changes four things.

1. *Data shape.* The primary input is an append-only per-user event log, with item IDs, action types, timestamps and context, truncated to the most recent several thousand events. Storage is per-user sequences rather than wide feature rows.
2. *Serving path.* At request time you need the full recent sequence, including events from the last few seconds, assembled with low latency. That requires a real-time event store keyed by user, not a daily snapshot.
3. *Compute.* Inference cost grows with sequence length; attention over thousands of events for every request is expensive. Practical systems cache the encoded user state (or attention key-value states) and update it incrementally as new events arrive, then score candidates against it. The serving fleet becomes GPU-centric.
4. *Training.* Training on sequences multiplies data volume and changes pipelines from "join features to labels" to "stream sequences with next-action targets". The training infrastructure must handle much larger embedding tables and long-context batches.

**What gets simpler and what gets harder.** Point-in-time correctness is easier for the sequence itself: an append-only log with event timestamps gives a natural cut at request time, with no aggregate recomputation. It gets harder at the edges: the serving-time sequence must match the training-time truncation, deduplication and late-event handling exactly, and real-time appends that race the request are a new skew source. Data deletion also gets more pointed: the raw history is personal data at its most granular.

**What I keep.** The feature store stays. Item features, context features, advertiser and pricing signals, cross features and dozens of smaller models (fraud, quality, retrieval) still depend on it. Many aggregate features also remain useful alongside sequences, at least initially. The bet is "add a sequence substrate", not "replace the feature platform".

**What I bet on.**

- *Year 1.* Build the user event-sequence store (real-time append, bounded latency reads, retention and deletion policies) and a sequence training data pipeline. Run one high-value model (for example the main feed ranker) as a sequence model alongside the incumbent and measure the offline and online gap. This is the evidence gate: published industry gains are encouraging but not guaranteed to transfer to your data and scale.
- *Year 2.* If it wins, invest in serving infrastructure: GPU inference with user-state caching, incremental updates, and capacity planning based on sequence length times QPS. Migrate a second and third model. Establish cost per thousand requests as a first-class metric, since this transition can multiply inference cost.
- *Year 3.* Consolidate: shared user representations reused across surfaces, foundation-style user models with task heads, and deprecation of aggregate features shown by ablation to be redundant.

**De-risking.** Evidence gates each year with explicit kill or pause criteria; keep the incumbent path supported until the new one has carried production traffic through a peak season; measure cost per unit of gain, not gain alone.

**Organisational implications.** Teams whose work is feature engineering will see their role shift toward data quality, event semantics, sequence design and evaluation. Say so early and plan the transition with them; the platform succeeds only if those engineers help build it rather than defend the old one.

</details>

**Follow-ups:**

- How long should sequences be? Determined empirically by the gain curve against cost; gains typically flatten, and the knee sets the serving budget.
- How do you handle users with short histories? Fall back to context and item features; cold-start does not go away.
- What happens to explainability and debugging? Harder; invest in attribution tools over sequence positions and in slice evaluation.

**Red flags:**

- Proposes deleting the feature store
- Ignores inference cost scaling with sequence length
- Commits the full platform rewrite before any production evidence on your own data

## Case study / design exercise

**Prompt.** Design the training and data platform for an ads CTR model at 10B impressions per day, retrained continuously, serving 2M QPS at peak with a 30 ms p99 budget for ranking. Include logging, example generation, feature management, training, validation, release, monitoring, and privacy.

**Constraints and numbers.**

- 10B impressions/day, CTR about 1%, so 100M clicks per day. Conversions delayed up to 7 days.
- 500 sparse features, 300 dense; embedding tables total about 2 TB FP32 with optimiser state.
- New ads and campaigns every minute; ads have a half-life of days.
- Advertiser billing depends on calibrated predictions.

**Expected phases.**

1. Logging and example generation, including sampling and join windows (10 min).
2. Feature platform and skew prevention (8 min).
3. Training topology and cadence (10 min).
4. Release, monitoring and rollback (8 min).
5. Privacy and cost (5 min).

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Data | Impression logging, join windows, negative downsampling with correction | Delayed feedback modelling; logging contract for counterfactual eval; data quality gates |
| Features | PIT correctness, served-feature logging, parity job | Feature lifecycle, ownership, cost per feature, pruning programme |
| Training | Hybrid parallel sparse training; daily warm start plus streaming updates | Periodic full retrains, optimiser handling, plasticity management, capacity plan |
| Release | Shadow, canary, calibration gates, rollback | Coupled-artefact versioning; tainted-data handling; auto-rollback policy |
| Governance | Monitoring and alerts | Cost exchange rates, privacy deletion SLAs, audit of billing reproducibility |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Logging.** Server logs every auction: request ID, candidates, scores, model versions, bid, price, position, sampled served features (100% for the top ad's feature vector is too much; log all features for a 10% sample and IDs plus hashes for all). Client logs viewable impressions and clicks. Stream joins in a stateful stream processor keyed by impression ID.

**Example generation.** Clicks: 30-minute join window; emit immediately with fake-negative correction for late clicks. Conversions: separate CVR pipeline with delay modelling. Negative downsampling: keep 10% of non-click impressions, weight 10 or apply calibration correction; produces about 1.1B examples per day.

**Features.** Feature platform with streaming counters (1-minute, 1-hour, 1-day windows) written to online store; offline store gets the same values with timestamps; PIT backfill with modelled lag for experimentation; production trains on served features. Parity job on 1% sample.

**Training.** Hybrid parallel: embeddings row-wise sharded across 2-4 nodes of 8 GPUs, dense data parallel. Streaming fine-tune every 10-15 minutes for sparse embeddings of new ads (so new campaigns get learned quickly) plus the top MLP; daily warm-start full-model pass on the last day; monthly from-scratch retrain on 30-60 days. ID admission threshold and TTL eviction.

**Validation gates.** Each publish: NE on the latest held-out hour vs production (tolerance), calibration per segment, prediction distribution sanity, parity on a fixed replay set. Calibration layer refreshed per publish.

**Release.** Streaming publishes go through automatic gates and canary at 1% for 15 minutes; architecture changes go through shadow, canary, A/B. Rollback is a pointer change in the model registry; previous 24 hours of checkpoints retained hot. Tainted-data windows marked by incident tooling and excluded from training.

**Monitoring.** Hourly calibration per segment, eCPM distribution, revenue per mille, advertiser-level spend anomalies, feature freshness SLOs, parity job.

**Privacy.** User-level features deleted via feature-store deletion API; user embeddings reset; raw logs partitioned by day and user-hash for efficient deletion; monthly full retrain bounds aggregate influence. Billing logs retained without user identifiers beyond the necessary period.

**Cost.** About 1.1B examples per day at about 1 KB each is about 1 TB per day of training data; streaming training on 16-32 GPUs; serving at 2M QPS with 50-200 candidate ads per request on CPU/GPU mix; feature pruning programme quarterly.

</details>

## Rapid-fire round

1. What is the difference between served and viewed impressions, and why does it matter for training?
2. Why log served features instead of recomputing them?
3. What does PSI above 0.25 suggest?
4. Why can Adagrad hurt warm-started models?
5. What is backward-compatible representation learning for?
6. What breaks if user and item towers are from different training runs?
7. What is row-wise sharding?
8. Name two things that make rollback impossible.
9. Why is the KS test p-value a bad alert at scale?
10. What is a tainted data window?
11. How do you correct for negative downsampling at rate $w$?
12. What is the minimum a model registry must record?
13. Why is a temporal split not sufficient against all leakage?

<details markdown="1">
<summary>Answers</summary>

1. Served items were sent to the client; viewed items entered the viewport. Training on served-but-unseen items as negatives biases the model, especially for lower positions.
2. Guarantees training uses exactly what serving saw, eliminating skew from duplicated logic and freshness differences.
3. Significant distribution shift; investigate the feature and its upstream.
4. Its accumulator only grows, so the effective learning rate for frequent IDs decays toward zero; the model stops adapting.
5. Making new model embeddings compatible with old ones so indices and downstream consumers can be updated gradually.
6. The embedding spaces are not aligned; dot products become meaningless and retrieval collapses.
7. Splitting a table's rows across devices, typically by hash, so each GPU holds a subset of IDs.
8. Deleted old feature pipelines or indices; downstream models already trained on data from the new model; reclaimed capacity.
9. At millions of samples any tiny difference is significant; use effect-size thresholds.
10. A period of training data generated under a faulty system, flagged to be excluded or reweighted in training.
11. $p = p' / (p' + (1-p')/w)$, where $p'$ is the model's prediction on downsampled data.
12. Code commit, config, data definition, feature versions, upstream model dependencies, metrics, approval status.
13. Feature-level leakage (non-PIT features, label-derived features) survives temporal splits.

</details>

## Preparation notes for candidates

- Build a toy pipeline end to end: logs, a delayed label join, PIT feature join with `merge_asof`, a model, and a parity check. Introduce a deliberate leak and watch offline AUC jump.
- Prepare two incident stories in post-mortem format: trigger, root cause, detection gap, structural fix. Interviewers at Staff and above weight these heavily.
- Know the memory arithmetic of embedding tables cold, including optimiser state and communication volume.
- Be ready to draw the release choreography for coupled artefacts (towers and index, tokeniser and model).
- Common traps: proposing "retrain" as a debugging step; saying "monitor drift" without statistic and threshold; forgetting label delay in calibration; treating rollback as trivially safe.
- Related chapters: [Evaluation and metrics](./21_evaluation_metrics_and_the_online_offline_gap.md) for leakage symptoms, [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md) for index rebuilds, [CTR prediction](./11_ctr_prediction.md) for model-side context, [Efficient inference and serving](./20_efficient_inference_and_serving.md) for serving cost.

## Further reading

- Sculley et al., 2015, *Hidden Technical Debt in Machine Learning Systems*: the canonical catalogue of ML system debt.
- Breck et al., 2017, *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction*: concrete checklists for production readiness.
- Polyzotis et al., 2017, *Data Management Challenges in Production Machine Learning*: data validation and skew.
- He et al., 2014, *Practical Lessons from Predicting Clicks on Ads at Facebook*: data freshness, online learning and calibration in ads.
- McMahan et al., 2013, *Ad Click Prediction: a View from the Trenches*: online learning, memory savings and calibration at scale.
- Chapelle, 2014, *Modeling Delayed Feedback in Display Advertising*: joint conversion and delay modelling.
- Ktena et al., 2019, *Addressing Delayed Feedback for Continuous Training with Neural Networks in CTR Prediction*: fake-negative weighting for streaming training.
- Shen et al., 2020, *Towards Backward-Compatible Representation Learning*: compatible embeddings without re-indexing.
- Naumov et al., 2019, *Deep Learning Recommendation Model for Personalization and Recommendation Systems*: DLRM and hybrid parallelism.
- Ivchenko et al., 2022, *TorchRec: a PyTorch Domain Library for Recommendation Systems*: sharding and embedding infrastructure.
- Liu et al., 2022, *Monolith: Real Time Recommendation System With Collisionless Embedding Table*: streaming training and parameter sync.
- Bourtoule et al., 2021, *Machine Unlearning*: SISA training and the cost of exact unlearning.
- Beyer et al., 2016, *Site Reliability Engineering*: post-mortem culture and release engineering principles.
