---
title: "13 - User Modeling and Embeddings"
tags: [interviews, user-modeling, embeddings, sequential-recommendation, transformers, graph-neural-networks, recommendation, privacy]
---

# 13. User modeling and embeddings

[Contents](../README.md) | [Previous: CVR and multi-task learning](./12_cvr_and_multi_task_learning.md) | [Next: Recommender systems end to end](./14_recommender_systems_end_to_end.md)

> *A user is not a vector; a user is a stream. The vector is just where you chose to stop reading.*

## Why this matters at Staff and Principal level

Every system this team builds has a user on one side of the dot product. Two-tower retrieval needs a user tower; CTR and CVR rankers need user features and sequence encoders; ads targeting, notifications, cold-start, trust and safety and growth all want "a good user embedding". In most large companies, the user representation is the single most reused ML artefact, and also the most mismanaged: three teams train three slightly different user embeddings from the same logs, none is versioned, one leaks future data, and the one that matters is computed daily for a product where interests shift by the minute.

The technical content is broad: ID embeddings and their failure in cold-start, pooled histories, sequential models from GRU4Rec to SASRec and BERT4Rec, multi-interest representations, lifelong sequences, graph methods, pretrained general-purpose embeddings, and the recent move toward large generative sequential models (HSTU) that blur the line between user model and recommender. Staff candidates should be able to choose among these on evidence, cost and serving constraints, and to be honest about the field's reproducibility problems (several celebrated sequential-recommendation results did not survive careful baselines).

Principal-level questions are about platforms and bets: should the company build one foundation user model consumed by many teams, how do you version and serve it, how do you respect consent, deletion and minimisation obligations while still personalising, and is the generative-recommender paradigm worth a multi-year migration. Candidates plateau when they treat the user embedding as a model rather than a product with consumers, SLAs, and legal obligations.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Representation knowledge | Knows ID embeddings, pooling, SASRec | Compares sequence, multi-interest, graph, pretrained approaches with evidence and costs | Decides which representation family the org standardises on and why |
| Training objectives | Next-item prediction with sampled softmax | Designs objectives for horizon, multiple actions and bias correction; avoids leakage | Aligns objectives with consumers' needs across products |
| Serving and freshness | Precomputes embeddings daily | Designs hybrid batch plus real-time towers, cost and latency trade-offs | Platform strategy for embedding services, versioning, backward compatibility |
| Evaluation | Offline recall@k | Temporal splits, downstream and probe evaluation, stability metrics | Evaluation contracts across consumer teams; online impact attribution |
| Responsibility | Aware of privacy | Implements deletion, retention, sensitive-attribute audits | Sets privacy-by-design architecture, federated or on-device bets |

## Primer: what you must own

This primer covers how recommendation and ads systems represent a user as numbers: what the representation is for, the main families of models that build it, how they are trained, served, kept fresh, kept private and evaluated. It starts with the purpose of a user representation and the menu of options, then walks through sequence models, multi-interest and lifelong models, pretrained embeddings, graphs, cold start, freshness and serving, and ends with generative recommenders, privacy and evaluation. Each section opens with the idea in one sentence, builds intuition with a small worked example, and only then introduces formulas, with every symbol defined. If a passage feels dense, read the plain-language explanation around it first.

### 1. What a user representation is for

**The idea in one sentence.** A user representation is a compact summary of a user's past behaviour, built so that it predicts what they will do next, and its design depends on which model is going to consume it.

**Building intuition.** Imagine a video app with a billion users. Each user has watched, searched, liked and skipped thousands of things. No model can read all of that raw history for every request, so we compress it into a vector, written $u$. Formally, $u$ is a compressed *sufficient statistic* of the user's past for predicting their future behaviour: "sufficient" means that, ideally, once you know $u$ you do not need the raw history to make good predictions.

The same user might be represented three different ways, because three different consumers need different things:

1. **Retrieval** (two-tower models). The retrieval stage must find a few hundred good items out of millions in a few milliseconds. To do that, $u$ must live in the same vector space as the item vectors $v_i$, so that the score $\langle u, v_i\rangle$ (the dot product of user and item vectors) can be searched with approximate nearest neighbour (ANN) search over millions of items. You compute one vector, or a few, per request. [Chapter 7](./07_ann_search_and_vector_indexing.md) covers ANN indexes and [Chapter 6](./06_bi_encoders_and_contrastive_learning.md) covers two-tower training.
2. **Ranking**. The ranker scores only a few hundred candidates, so $u$ can be *candidate-dependent*: the model can look at the user's history differently for each candidate (target attention, as in DIN) and use rich cross features between user and item. The latency budget is spent per candidate.
3. **Downstream reuse**. A general-purpose embedding is computed once and fed as a feature to many models owned by other teams (ads, notifications, safety). It must be stable, versioned and broadly informative, because many consumers depend on it.

A small example makes the difference concrete. Suppose retrieval has a budget of 10 ms for 50 million items. It cannot afford to re-read the user history once per item, so it computes one 128-dimensional $u$ and runs one ANN query. The ranker, scoring 500 candidates in 20 ms, can afford about 40 microseconds per candidate, enough for a small attention over the last 100 actions for each candidate. A notifications model that runs once a day can simply look up yesterday's general-purpose embedding from a key-value store.

The diagram below shows the three consumers drawing on the same user history.

```mermaid
flowchart LR
    H[User action history] --> R[Retrieval user vector: one per request]
    H --> K[Ranking user features: per candidate]
    H --> G[General-purpose embedding: daily batch]
    R --> A1[ANN search over millions of items]
    K --> A2[Ranker with target attention and cross features]
    G --> A3[Ads, notifications, safety models]
```

**A common confusion.** Most confusion in interviews comes from not saying which consumer you are designing for. "Should the user embedding use target attention?" has no answer until you say whether it feeds retrieval (no: one vector must serve all items), ranking (often yes), or a shared feature store (no: it must be candidate-independent and stable). State the consumer first, then design.

### 2. The menu of representations

**The idea in one sentence.** There are six main ways to build a user representation, ranging from a learned row per user to a large pretrained model, and each trades memorisation, generalisation, freshness and cost differently.

**Building intuition.** Think of describing a friend's taste in films. You could remember a private nickname that only means something to you (an ID embedding), list the last ten films they liked (aggregated history), retell the order in which they watched them (a sequence), say "they like two quite different things" (multi-interest), describe them by the friends they share taste with (graph), or hand over a polished profile that anyone can use (a pretrained general-purpose embedding).

**The six options.**

- **User ID embedding**: a learned row per user in a big embedding table. It captures idiosyncrasy for heavy users, but it is useless for new users (their row is untrained), requires a huge table (about $10^9$ users), goes stale between retrains, and memorises rather than generalises. In two-tower retrieval it is often dropped or heavily regularised in favour of history-based features.
- **Aggregated history**: pool the embeddings of recently engaged items, for example the mean of the last $L$ watched videos, plus counts and categorical histograms (such as "fraction of watches per category"). YouTube's candidate generation DNN (Covington et al., 2016) is the canonical example: averaged watch and search embeddings, demographics, and an "example age" feature (how old the training example is, so the model can learn freshness effects), trained with sampled softmax as extreme classification over videos (predict which video, out of millions, is watched next). It is cheap, robust, and generalises to new users after a few actions. It loses order and relevance: every past item counts equally, whether it was yesterday's binge or an accidental click last month.
- **Sequence models**: encode the ordered sequence of actions (Sections 3 and 4).
- **Multi-interest**: several vectors per user (Section 6).
- **Graph-based**: propagate information over the user-item bipartite graph (Section 9).
- **Pretrained general-purpose**: one embedding trained for broad future-action prediction, consumed by many models (Section 8).

**A worked example: ID table size versus pooling.** A table of $10^9$ users with 64-dimensional float32 rows takes $10^9 \times 64 \times 4$ bytes, which is 256 GB, before optimiser state. Each row is only updated when that user appears in training data, so a user who was active last week but not in today's training window keeps a stale row.

Compare mean pooling. Suppose item embeddings are 2-dimensional for illustration, and the user watched three videos with embeddings $(1, 0)$, $(1, 0)$ and $(0, 1)$. The pooled vector is the average:

$$
u = \frac{1}{L}\sum_{j=1}^{L} e_{s_j} = \frac{(1,0)+(1,0)+(0,1)}{3} = (0.67,\ 0.33)
$$

Here $L$ is the number of recent items pooled, $s_j$ is the $j$-th item in the history, and $e_{s_j}$ is that item's embedding. A brand-new user with a single watch immediately gets a meaningful vector, which is why pooling generalises. But swap the order of the three watches and $u$ does not change: pooling cannot tell that the user's latest interest is the second dimension.

| Representation | Strength | Weakness |
| --- | --- | --- |
| User ID embedding | Captures idiosyncrasy of heavy users | No cold start, huge table, stale, memorises |
| Aggregated history | Cheap, robust, works after a few actions | Loses order and relevance |
| Sequence model | Uses order and recency | More compute, longer sequences cost more |
| Multi-interest | Covers several distinct tastes | K times serving cost, merging is tricky |
| Graph-based | Borrows signal from neighbours for sparse users | Freshness and scale, batch propagation |
| Pretrained general-purpose | One embedding reused by many teams | Must be stable and versioned, less task-specific |

### 3. Sequence models: GRU4Rec, SASRec, BERT4Rec and Transformers4Rec

**The idea in one sentence.** Sequence models read a user's actions in order and predict the next one, and the history of this field shows that the training loss and the choice of negatives matter more than the architecture.

**Building intuition.** Suppose a shopper views, in order: running shoes, running socks, a water bottle. A pooled average treats these as an unordered bag. A sequence model notices the order and the trajectory, and predicts something like a running belt next. Each step of the sequence is a small "given what came before, what comes next?" question, which is the same structure as language modelling with items in place of words.

**GRU4Rec** (Hidasi et al., 2016) applied GRUs (gated recurrent units, a type of recurrent neural network) to session-based recommendation. It used *session-parallel mini-batches* (each batch row follows a different session, and when one session ends the next one takes its slot) and ranking losses: BPR (Bayesian personalised ranking, which pushes the positive's score above a sampled negative's) and TOP1. A follow-up (Hidasi and Karatzoglou, 2018) introduced more negatives and BPR-max, which substantially improved it. Many later papers compared against the weak original configuration, so their reported wins over GRU4Rec are overstated.

**SASRec** (Kang and McAuley, 2018) is a causal (left-to-right) Transformer over item embeddings plus learned positional embeddings. "Causal" means position $t$ can only attend to positions up to $t$, never the future. At position $t$, the output $h_t$ predicts the next item $s_{t+1}$ by scoring every candidate item $i$ with $\langle h_t, e_i\rangle$, where $e_i$ is item $i$'s embedding. Every position is a training example, so a sequence of length $L$ gives $L$ supervised predictions per forward pass. The original used binary cross-entropy with one sampled negative per position.

A worked example: the logged sequence is (shoes, socks, bottle, belt, cap). Feed the first $L = 4$ items as input and use the sequence shifted by one as targets. One forward pass gives four predictions: shoes predicts socks, (shoes, socks) predicts bottle, (shoes, socks, bottle) predicts belt, and (shoes, socks, bottle, belt) predicts cap. A model trained only on "predict the last item" would get one example from the same data; SASRec gets four.

The diagram below shows how a causal sequence model turns one sequence into many training examples.

```mermaid
flowchart LR
    S1[Item 1] --> T[Causal Transformer]
    S2[Item 2] --> T
    S3[Item 3] --> T
    T --> H1[Output at 1 predicts item 2]
    T --> H2[Output at 2 predicts item 3]
    T --> H3[Output at 3 predicts item 4]
    H1 --> L[Loss summed over all positions]
    H2 --> L
    H3 --> L
```

**BERT4Rec** (Sun et al., 2019) is a bidirectional Transformer trained with a Cloze objective: mask random items in the sequence and predict them from both sides, as BERT does with words. At inference, it appends a mask token at the end and predicts what fills it. It reported large gains over SASRec.

**The replication story.** A systematic replicability study (Petrov and Macdonald, 2022) found BERT4Rec's results inconsistent across implementations, and found that BERT4Rec needs much longer training to match its reported numbers. Later work (for example Klenitskiy and Vasilev, 2023) showed that SASRec trained with full softmax cross-entropy, instead of one-negative BCE, matches or beats BERT4Rec. The lesson, which Staff candidates are expected to know: **the loss and negatives matter more than the attention direction.** BERT4Rec's Cloze objective effectively computed a softmax over the whole catalogue, while original SASRec saw one negative per position; the comparison was mostly a comparison of losses.

**Transformers4Rec** (de Souza Pereira Moreira et al., 2021) is a library and study bridging NLP Transformer architectures (XLNet, GPT-2, BERT-style) to session-based recommendation, with side-information fusion (combining item IDs with features such as category and price). It is useful as an engineering reference.

| Model | Architecture | Training signal | Key caveat |
| --- | --- | --- | --- |
| GRU4Rec | Recurrent GRU | BPR, TOP1; later BPR-max with more negatives | Original configuration is a weak baseline |
| SASRec | Causal Transformer | Next item at every position, BCE with one negative | Much stronger with full softmax cross-entropy |
| BERT4Rec | Bidirectional Transformer | Cloze: predict masked items | Gains inconsistent, needs long training |
| Transformers4Rec | Library of NLP architectures | Several | Engineering reference, side-information fusion |

### 4. Objective details that matter: sampled softmax, in-batch negatives and logQ correction

**The idea in one sentence.** When the catalogue is too large for a full softmax, you train against a sample of negatives, and you must correct each logit by the log of how often that item is sampled, or the model's view of popularity is distorted.

**Building intuition.** The ideal loss for next-item prediction is a full softmax over the whole catalogue of size $N$: raise the score of the true next item and lower the scores of all others. For $N$ in the millions, computing $N$ scores per position per training example is too expensive. So we approximate it by scoring the positive against a small set of sampled negatives.

The catch is *which* negatives get sampled. With **in-batch negatives**, the negatives for one example are the positives of the other examples in the same batch. Positives are engagements, and engagements are dominated by popular items, so in-batch negatives are **popularity-sampled**: a hit song shows up as a negative far more often than a niche track. If nothing corrects for this, the model learns "popular items are usually wrong answers" and pushes them down.

**The options.**

- **Sampled softmax with logQ correction**: subtract $\log Q(i)$, the log sampling probability of item $i$, from each logit, so the sampled loss is consistent with the full softmax.
- **In-batch negatives**: cheap because the item embeddings are already computed, but popularity-sampled, so the logQ correction is essential (Yi et al., 2019).
- **Mixed in-batch plus uniform negatives**: uniform negatives add coverage of the long tail that in-batch sampling rarely touches.
- **gSASRec-style calibrated BCE with many negatives**: keeps a binary cross-entropy loss but uses many negatives and a calibration adjustment so the scores do not become overconfident.

**The formula.** For a positive item $p$ and a sampled set of negatives $S$, the corrected sampled softmax loss is:

$$
\mathcal{L} = -\log \frac{\exp\big(s(u,p) - \log Q(p)\big)}{\exp\big(s(u,p) - \log Q(p)\big) + \sum_{j \in S} \exp\big(s(u,j) - \log Q(j)\big)}
$$

Here $s(u, i) = \langle u, e_i\rangle$ is the model's score for user $u$ and item $i$, $Q(i)$ is the probability that item $i$ is drawn as a sample (for in-batch negatives, roughly its share of engagements), and $S$ is the set of sampled negatives. At serving time you use the raw score $s(u,i)$ without the correction.

**A worked example.** Take two items whose true relevance to a user is equal: the ideal logit is 2 for both. Item A is popular with sampling probability $Q = 0.1$, so $\log Q = -2.30$. Item B is niche with $Q = 0.001$, so $\log Q = -6.91$.

Without the correction, the scores the model learns end up absorbing the sampling bias: they behave like the true logit minus $\log Q$. Item A ends up near $2 + 2.30 = 4.30$ and item B near $2 + 6.91 = 8.91$. At serving time, the niche item outscores the equally relevant popular item by 4.6 logits, so the popular item is under-recommended. With the correction applied during training, the subtraction happens inside the loss, and the raw scores the model learns converge to 2 for both items, which is what serving needs.

**Why it matters in practice.** Removing popularity bias via logQ is not optional. Without it, the model under-recommends popular items in retrieval relative to their true conditional probability, or over-recommends them, depending on the setup (for example, uniform negatives with no correction push the other way, because popular items are rarely sampled as negatives). The direction of the error depends on the sampler; the existence of the error does not.

The diagram below shows where the correction sits in training.

```mermaid
flowchart LR
    B[Batch of user and positive item pairs] --> S[Score every user against every item in batch]
    S --> C[Subtract log sampling probability from each logit]
    C --> L[Softmax cross-entropy over the batch]
    L --> G[Gradient update]
    S -->|serving uses raw scores| V[ANN retrieval]
```

### 5. Long-term versus short-term interests

**The idea in one sentence.** Users have stable tastes that change over months and momentary intents that change within a session, and strong systems encode both separately and then fuse them, with time encoded explicitly.

**Building intuition.** A user has watched jazz videos for two years. Tonight they search for "how to fix a leaking tap" and watch three plumbing videos. For the next item in this session, plumbing is the right answer (short-term intent). Tomorrow morning, when they open the app with no session context, jazz is the right answer (long-term taste). A model that only sees the last hour forgets the jazz; a model that only sees two years of averages drowns out the plumbing.

**The two horizons.**

- **Short-term**: the current session or last hour. It is dominant for "next item" in feeds and e-commerce browsing.
- **Long-term**: stable tastes over months. It is dominant for cold sessions (the user has just opened the app), returning users, and retrieval diversity.

**The standard architecture.** A short-term encoder runs over the last 50 to 500 events (a Transformer or target attention). A long-term component is one of: a pooled summary, a periodically recomputed embedding, or a retrieval-based lifelong module (Section 7). The two are fused by gating (a learned weight decides how much each contributes, often depending on context such as session length) or by concatenation.

The diagram below shows this two-branch design.

```mermaid
flowchart LR
    R[Last 50 to 500 events] --> SE[Short-term encoder: Transformer or target attention]
    LH[Months of history] --> LE[Long-term component: pooled, daily embedding, or lifelong retrieval]
    T[Time gaps, time of day, session boundaries] --> SE
    SE --> F[Fusion by gating or concatenation]
    LE --> F
    F --> U[User representation]
```

**Time matters explicitly.** Encode time gaps (bucketed log time deltas), time of day, and session boundaries. A Transformer with only positional indices cannot tell "two items one minute apart" from "two items a month apart": both are just positions 7 and 8.

**A worked example of log time buckets.** Use bucket $b = \lfloor \log_2 \Delta t \rfloor$, where $\Delta t$ is the gap in seconds between consecutive events and $\lfloor\cdot\rfloor$ rounds down. A gap of 60 seconds gives $\log_2 60 = 5.9$, so bucket 5. A gap of one day (86,400 seconds) gives $\log_2 86400 = 16.4$, so bucket 16. A gap of 30 days (2,592,000 seconds) gives $\log_2 2592000 = 21.3$, so bucket 21. Each bucket gets a learned embedding added to the item embedding. The log scale matters: the difference between 1 minute and 2 minutes is behaviourally large, while the difference between 30 and 31 days is not, and log buckets give fine resolution where it matters and coarse resolution elsewhere.

### 6. Multi-interest representations: MIND, ComiRec and PinnerSage

**The idea in one sentence.** One vector cannot point at two unrelated tastes at once, so multi-interest models give each user several vectors, one per interest, and retrieve for each.

**Building intuition.** A single vector forces a user who likes cooking and football into the midpoint, retrieving neither well. Put cooking items near direction $(1, 0)$ and football items near $(0, 1)$. The average of the two interests is $(0.5, 0.5)$, which after normalising is $(0.707, 0.707)$. Its cosine similarity with a pure cooking item is 0.707, and the nearest items to it in ANN search are things halfway between, such as a "cooking for match day" video, which may not interest the user at all. With two vectors, $(1, 0)$ and $(0, 1)$, each interest has cosine 1 with its own items. Multi-interest models therefore output $K$ vectors.

**MIND** (Li et al., 2019, Tmall). A behaviour-to-interest *dynamic routing* layer (capsule-style: an iterative soft clustering in which each history item "votes" for the interest capsules it agrees with) clusters history items into $K'$ interest capsules. The number of interests adapts to history length:

$$
K' = \max\big(1, \min(K, \log_2 \lvert \text{history} \rvert)\big)
$$

(roughly; implementations round it to an integer). Here $K$ is the maximum number of interests and $\lvert \text{history} \rvert$ is the number of items in the user's history. With $K = 4$, a user with 3 history items gets $\log_2 3 = 1.6$, so about 1 to 2 interests; a user with 100 items gets $\min(4, 6.6) = 4$ interests. Light users are not artificially split into interests they do not have.

Training uses **label-aware attention**: the target item attends over the interest capsules with a sharpened softmax,

$$
\text{weights} = \text{softmax}\big(\text{pow}(V_u^\top e_i,\ p)\big)
$$

Here $V_u$ is the matrix whose columns are the user's interest vectors, $e_i$ is the target item's embedding, $V_u^\top e_i$ is the vector of similarities between the target and each interest, and $\text{pow}(\cdot, p)$ raises each similarity to the power $p$. Larger $p$ makes the attention harder, so each training example updates mainly the relevant interest. For example, with similarities 3 and 1: with $p = 1$ the softmax weights are $e^3/(e^3+e^1) = 20.1/22.8 = 0.88$ and 0.12; with $p = 2$ the inputs become 9 and 1, and the weights are 0.9997 and 0.0003. The football interest is now almost untouched by a cooking example.

At serving, each interest vector issues its own ANN query and the results are merged.

**ComiRec** (Cen et al., 2020) extracts interests either with dynamic routing (ComiRec-DR) or with self-attentive multi-head extraction (ComiRec-SA, where each attention head pools the history into one interest). It adds a **controllable aggregation** stage that trades off accuracy and diversity when merging results from the different interests.

**PinnerSage** (Pal et al., 2020) clusters a user's engaged pins with Ward clustering (a hierarchical clustering that merges groups to minimise the growth in within-cluster variance), represents each cluster by a **medoid** (the actual pin closest to the cluster centre, rather than an average), and samples clusters by importance for retrieval. It is a non-parametric multi-interest method that scales well: there is no learned interest extractor, only clustering on top of existing pin embeddings.

The diagram below shows multi-interest serving.

```mermaid
flowchart LR
    H[User history] --> X[Interest extractor: routing, multi-head attention or clustering]
    X --> I1[Interest 1 vector]
    X --> I2[Interest 2 vector]
    X --> I3[Interest K vector]
    I1 --> Q1[ANN query]
    I2 --> Q2[ANN query]
    I3 --> Q3[ANN query]
    Q1 --> M[Merge: score normalisation plus quotas]
    Q2 --> M
    Q3 --> M
    M --> C[Candidates for ranking]
```

**Trade-offs.** Serving cost scales with $K$, because each interest issues its own ANN query. The merge needs score normalisation across interests, since raw scores from different interest vectors are not directly comparable. And a **dominance problem** appears: one interest (often the most active or the one with the largest vector norm) floods the results, unless per-interest quotas or the controllable aggregator are used.

| Method | How interests are found | Notable feature |
| --- | --- | --- |
| MIND | Dynamic routing into capsules, count adapted to history length | Label-aware attention in training |
| ComiRec-DR / ComiRec-SA | Dynamic routing or multi-head self-attention | Controllable accuracy-diversity aggregation |
| PinnerSage | Ward clustering of engaged pins, medoid per cluster | Non-parametric, scales well, importance sampling of clusters |

### 7. Lifelong sequences

**The idea in one sentence.** Heavy users accumulate tens of thousands of actions, far too many to attend over on every request, so lifelong modelling either compresses the history offline or retrieves the relevant slice of it per request.

**Building intuition.** A user who has used an app daily for five years may have 50,000 logged actions. Full self-attention cost grows with the square of sequence length. Going from 500 events to 10,000 events multiplies the number of attention pairs from $500^2 = 250{,}000$ to $10^4 \times 10^4 = 10^8$, a factor of 400. Yet most of those old actions are irrelevant to any given prediction: if the candidate is a hiking boot, the user's hiking purchases from three years ago matter and their thousands of news clicks do not.

**The ranking-side answer.** As in the CTR chapter ([Chapter 11](./11_ctr_prediction.md)), two-stage retrieval over history (SIM, ETA, TWIN) is the ranking-side answer: first a cheap search selects the history items most related to the candidate, then precise target attention runs over only those.

**Options for user embeddings.**

- **(a) Periodic offline encoding** of very long histories. This is affordable once per day per user, because the cost is paid in batch, not on the request path.
- **(b) Hierarchical summarisation**: compute session-level embeddings, then run a sequence model over sessions. 10,000 events in 400 sessions becomes a 400-step sequence.
- **(c) Clustering histories into interests**, as PinnerSage does (Section 6).
- **(d) Retrieval of relevant history per request**: fetch only the past actions similar to the current context or candidate.

**Production evidence.** TWIN-style designs (Chang et al., 2023; TWIN-V2 by Si et al., 2024) show production lifelong modelling at sequence lengths in the $10^4$ to $10^5$ range. They achieve this by caching item-side projections (the per-item parts of the attention computation are precomputed, so the request only has to combine them) and by compressing long histories (TWIN-V2 clusters older behaviours and attends over the cluster representatives).

The diagram below summarises the four strategies for user embeddings.

```mermaid
flowchart TD
    H[Lifelong history: ten thousand plus events] --> A[Periodic offline encoding, daily]
    H --> B[Hierarchical: sessions then sequence over sessions]
    H --> C[Cluster into interests]
    H --> D[Retrieve relevant history per request]
    A --> U[User representation]
    B --> U
    C --> U
    D --> U
```

### 8. Pretrained user embeddings: PinnerFormer

**The idea in one sentence.** PinnerFormer trains one user embedding, refreshed daily, to predict everything the user will engage with over the next few weeks rather than their very next click, which makes a daily batch embedding nearly as good as a real-time one.

**Building intuition.** Suppose you compute a user's embedding at midnight and use it all day. If it was trained to predict the very next action, it is optimised for the user's state at midnight, and by noon that target is long gone. If instead it was trained to predict the set of things the user will engage with over the next two weeks, then being twelve hours old barely matters: the target it was built for is still mostly in the future.

PinnerFormer (Pancha et al., 2022) is the reference design for a general-purpose user embedding computed in daily batch:

- **Input**: a long sequence of user actions (pins engaged, action type, surface, timestamp), each action represented with pre-existing item embeddings plus metadata.
- **Encoder**: a Transformer over the sequence producing a single user embedding.
- **Dense all-action loss**: rather than predicting only the next action, sample several positions in the sequence; from the embedding at each, predict a random sample of *all* positive actions the user takes in a future window (for example 14 to 28 days). The embedding is explicitly trained to be good for a horizon, not the next minute.
- **Negatives**: in-batch plus random, with logQ correction, sampled softmax (Section 4).
- **Serving**: daily batch inference for all users, written to a key-value (KV) store; consumers fetch it. The paper's key observation is that training with a long-horizon objective substantially closes the gap between a daily-batch embedding and a real-time one, because the embedding is no longer trying to predict the next click.

**A worked example of the dense all-action loss.** A user's sequence has 200 actions. Training samples, say, 4 positions from it. At position 120, the future window of 14 days contains 30 positive engagements. The loss draws a random sample of those (say 10) and asks the embedding at position 120 to score each of them above the negatives. A next-action model would get one target from position 120; this loss gets 10 targets that together describe the user's next two weeks, and does so at 4 positions, so 40 positive targets per sequence.

The diagram below shows the training and serving loop.

```mermaid
flowchart LR
    A[Action sequence with item embeddings and metadata] --> T[Transformer encoder]
    T --> E[User embedding at sampled positions]
    E --> L[Predict sample of all positives in next 14 to 28 days]
    L --> T
    T --> B[Daily batch inference for all users]
    B --> K[KV store]
    K --> C[Consumer models fetch embedding]
```

**The general principle.** **Match the training horizon to the refresh period.** If you refresh daily, train to predict the next day or week, not the next action. A short-horizon objective paired with a slow refresh wastes the model's capacity on a target it will never be served for.

### 9. Graph-based user representations: PinSage and LightGCN

**The idea in one sentence.** Graph methods represent users and items by repeatedly averaging the embeddings of their neighbours in the interaction graph, so sparse users and items borrow signal from the people and things they are connected to.

**Building intuition.** Draw a bipartite graph with users on one side and items on the other, and an edge whenever a user engaged with an item. A user who has interacted with only two items has very little signal of their own. But those two items have been engaged by many other users, and those users have engaged with many other items. Averaging over neighbours, then neighbours of neighbours, lets the sparse user inherit a sensible position in embedding space. [Chapter 25](./25_graph_learning_and_knowledge_graphs.md) covers graph learning in more depth.

**PinSage** (Ying et al., 2018) runs GraphSAGE-style convolution (each node's new embedding is computed from an aggregate of a sample of its neighbours) on a billions-of-nodes pin-board graph. Its key engineering choices:

- **Neighbourhoods defined by random-walk visit counts** (importance pooling): instead of all direct neighbours, a node's neighbourhood is the set of nodes most often visited by short random walks from it, and the aggregation weights neighbours by visit count.
- **Producer-consumer minibatch construction on CPU and GPU**: CPUs sample neighbourhoods and assemble subgraphs while GPUs run the model, so neither waits.
- **Curriculum hard negatives**: training starts with easy random negatives and adds progressively harder ones.

PinSage produces item embeddings. Users are represented by aggregating their items or by running the same machinery on user nodes.

**LightGCN** (He et al., 2020) strips graph convolutional networks (GCNs) down to neighbourhood averaging on the user-item bipartite graph, with no feature transforms and no non-linearities:

$$
e_u^{(k+1)}=\sum_{i\in\mathcal{N}_u}\frac{1}{\sqrt{|\mathcal{N}_u|}\sqrt{|\mathcal{N}_i|}}e_i^{(k)},\qquad e_i^{(k+1)}=\sum_{u\in\mathcal{N}_i}\frac{1}{\sqrt{|\mathcal{N}_i|}\sqrt{|\mathcal{N}_u|}}e_u^{(k)}
$$

Here $e_u^{(k)}$ and $e_i^{(k)}$ are the embeddings of user $u$ and item $i$ after $k$ layers of propagation, $e^{(0)}$ are the learned ID embeddings (the only trainable parameters), $\mathcal{N}_u$ is the set of items user $u$ interacted with, $\mathcal{N}_i$ is the set of users who interacted with item $i$, and $|\mathcal{N}|$ is the size of that set (the node's degree). The factor $1/(\sqrt{|\mathcal{N}_u|}\sqrt{|\mathcal{N}_i|})$ is a symmetric normalisation that stops high-degree nodes from dominating.

The final embedding combines all layers:

$$
e_u=\sum_{k=0}^{K}\alpha_k e_u^{(k)}, \qquad \alpha_k = \frac{1}{K+1}
$$

Here $K$ is the number of propagation layers and $\alpha_k$ is the weight on layer $k$ (a plain average). The model is trained with BPR.

**A worked example.** User $u$ has interacted with two items, so $|\mathcal{N}_u| = 2$. Item $i_1$ has 2 users and item $i_2$ has 4 users. Their layer-0 embeddings are $e_{i_1}^{(0)} = (1, 0)$ and $e_{i_2}^{(0)} = (0, 1)$. The weights are $1/(\sqrt{2}\sqrt{2}) = 0.5$ for $i_1$ and $1/(\sqrt{2}\sqrt{4}) = 0.354$ for $i_2$. So:

$$
e_u^{(1)} = 0.5\,(1, 0) + 0.354\,(0, 1) = (0.5,\ 0.354)
$$

The more popular item $i_2$ contributes less, because its signal is shared among more users. If the user's own ID embedding is $e_u^{(0)} = (0.2, 0.2)$ and $K = 1$, the final embedding is $\tfrac{1}{2}\big((0.2, 0.2) + (0.5, 0.354)\big) = (0.35,\ 0.277)$.

**The matrix view.** In matrix form, $E^{(k+1)}=\tilde AE^{(k)}$ with $\tilde A=D^{-1/2}AD^{-1/2}$. Here $E^{(k)}$ stacks all user and item embeddings at layer $k$ as rows, $A$ is the adjacency matrix of the bipartite graph, and $D$ is the diagonal matrix of node degrees. Repeated multiplication by $\tilde A$ is a **low-pass smoothing** of ID embeddings: connected nodes are pulled towards each other, smoothing away node-specific noise.

**Why it matters in practice.** LightGCN is strong on academic benchmarks. In production, graph methods earn their keep mainly for items and for sparse users (borrowing from neighbours). They face freshness and scale challenges, because full-graph propagation is a batch job: a user who interacted five minutes ago is not reflected until the next run.

### 10. Cold-start users

**The idea in one sentence.** New users have zero or few actions, so the model must lean on context, onboarding and population priors, adapt from the very first action, and be trained on data that looks like what new users actually provide.

**Building intuition.** A user installs the app and opens it for the first time on a phone in Brazil at 9 pm, having arrived from an ad for football highlights. There is no history at all, yet there is real signal: locale, device, time, and the content that brought them in. After they tap one video, a session encoder already has one action to work with.

**The toolkit.**

- **Context features**: device, locale, time, acquisition channel, referring content.
- **Onboarding signals**: topics the user selected during sign-up.
- **Population priors**: what is popular in the user's region.
- **Fast in-session adaptation**: a session sequence encoder that works from the first action.
- **Meta-learning or explicit "few-shot" training**: train the model on truncated histories so it learns to use short ones.
- **Exploration**: deliberately show some diverse items to learn the user's taste quickly.

**A practical rule.** Train on examples with history lengths sampled to mimic the serving distribution, including zero, or the model will learn to rely on features new users do not have.

**A worked example.** Suppose 15% of serving requests come from users with fewer than 3 actions, but in the training logs (dominated by heavy users, who generate most events) only 2% of examples have fewer than 3 actions. The model sees short histories so rarely that it learns to put most of its weight on history features, and it behaves poorly for exactly the 15% of traffic that is new. The fix: for some training examples, truncate the history to a random shorter length (including zero) so that roughly 15% of training examples have fewer than 3 actions. The model then learns to fall back on context and priors when history is missing.

### 11. Freshness and real-time features

**The idea in one sentence.** User interests shift within minutes, so production systems combine features at three levels of freshness: request-time, near-real-time streaming, and daily batch.

**Building intuition.** A user searches for "tents" and starts browsing camping gear. A daily embedding computed last night knows nothing about this. If the next recommendation ignores the search, it looks oblivious. User interests shift within minutes (a search, a binge), so some signal must reach the model within seconds.

**The hierarchy of freshness.**

1. **Request-time features**: the current query and session events sent from the client with the request. Zero lag.
2. **Near-real-time streaming features**: the last-N events computed by a stream processor, with seconds of lag.
3. **Daily batch embeddings**: hours to a day of lag, but rich and cheap per request.

**A common production design.** A batch long-term embedding, plus a request-time short-term encoder, plus streaming counters (for example, "clicks per category in the last hour").

The diagram below shows how the three freshness levels combine at request time.

```mermaid
flowchart LR
    C[Client: current query and session events] --> RT[Request-time short-term encoder]
    E[Event stream] --> SP[Stream processor: last-N events and counters, seconds of lag]
    D[Daily batch job] --> KV[KV store: long-term embedding]
    RT --> M[Model at request time]
    SP --> M
    KV --> M
    M --> O[Retrieval or ranking]
```

| Level | Lag | Example signal |
| --- | --- | --- |
| Request-time | None | Current query, events in this session |
| Near-real-time streaming | Seconds | Last-N events, counters per category |
| Daily batch | Hours to a day | Long-term embedding such as PinnerFormer |

### 12. Serving: precomputed versus online user towers

**The idea in one sentence.** You can compute the user representation ahead of time and look it up, recompute it when events arrive, or compute it on every request, and the choice is a trade between freshness and cost.

**Building intuition.** Precomputing is like printing tomorrow's newspaper tonight: cheap per reader, but stale by the afternoon. Request-time computation is like a live broadcast: always current, but you pay for it every time someone tunes in.

| Option | Freshness | Cost | Typical use |
|---|---|---|---|
| Daily batch to KV store | Hours to a day | Low, amortised | General-purpose embeddings, long-term interest |
| Streaming recompute on events | Seconds to minutes | Medium, event-driven | Active users, notifications |
| Request-time tower | Real time | Per request, on serving path | Two-tower retrieval user tower |
| Hybrid | Mixed | Medium | Most large systems |

**Why request-time towers suit retrieval.** Request-time user towers are natural for retrieval because the cost is one forward pass per request, not one per candidate. The item side is precomputed and indexed, so only the user side runs live.

**A worked cost estimate.** Take a Transformer over $L = 500$ events with width $d = 256$ and 4 layers. Per layer, the cost in multiply-adds is about $12 L d^2 + 2 L^2 d$:

$$
4 \times \left(12 \cdot 500 \cdot 256^2 + 2 \cdot 500^2 \cdot 256\right) \approx 2.1 \times 10^9 \text{ multiply-adds}
$$

Here the $12 L d^2$ term covers the QKV and output projections ($4d^2$ per token) plus a 4x feed-forward block ($8d^2$ per token), and the $2L^2 d$ term covers computing the attention scores and the weighted sum of values. Step by step: $12 \cdot 500 \cdot 65{,}536 = 393{,}216{,}000$; $2 \cdot 250{,}000 \cdot 256 = 128{,}000{,}000$; their sum is $521{,}216{,}000$; times 4 layers gives about $2.08 \times 10^9$ multiply-adds, which is about 4 GFLOPs (one multiply-add is two floating-point operations).

That is a few milliseconds on a GPU, but too slow on CPU at high QPS (queries per second). So the options are: GPU serving, shorter sequences, or precompute with incremental updates (cache the KV states of the history, meaning the attention keys and values already computed for past events, and append new events instead of recomputing everything). KV-caching is where generative recommender serving is heading (Section 14).

The diagram below is a decision guide for where to compute the user tower.

```mermaid
flowchart TD
    Q[Which consumer and freshness need?] --> A[Needs session-level freshness?]
    A -->|no| B[Daily batch to KV store]
    A -->|yes| C[Cheap enough per request on CPU?]
    C -->|yes| D[Request-time tower on CPU]
    C -->|no| E[GPU serving, shorter sequences, or KV-cached incremental updates]
    B --> H[Hybrid: combine batch embedding with live short-term features]
    D --> H
    E --> H
```

### 13. Scaling sequence length

**The idea in one sentence.** Self-attention cost grows with the square of sequence length, so long user histories need levers that cut compute, memory and storage.

**Building intuition.** Doubling the history from 1,000 to 2,000 events doubles the projection cost but quadruples the attention cost. At some length, attention dominates everything else.

**The costs.** Self-attention is $O(L^2 d)$ per layer in compute and $O(L^2)$ in attention memory without flash-style kernels (fused kernels that compute attention in tiles without materialising the full $L \times L$ matrix). Here $L$ is the sequence length and $d$ the model width.

**Levers.**

- **Truncation**: keep the most recent $L$ events.
- **Sampling by importance**: keep events that carry more signal (purchases over impressions, for example).
- **Hierarchical compression**: summarise sessions, then model the sequence of sessions.
- **Linear or kernelised attention**: approximations whose cost grows linearly in $L$.
- **Retrieval of relevant history per target**: as in SIM, ETA and TWIN (Section 7).
- **Stateful caches**: keep computed states and only process new events.

**Storage is a system too.** $10^9$ users $\times\,10^4$ events $\times$ 16 bytes is $1.6 \times 10^{14}$ bytes, or 160 TB, a real system to own. At 16 bytes per event you can store roughly an item ID, an action type, a surface and a timestamp; adding richer metadata multiplies this.

### 14. Generative recommenders and HSTU

**The idea in one sentence.** HSTU treats recommendation like language modelling over a single stream of user actions and impressions, so the user model and the ranker become one large sequence model that scales with compute.

**Building intuition.** A classic stack has a user embedding model, hundreds of hand-crafted features, and a separate ranker that consumes them. A generative recommender instead feeds the raw stream "saw item A, clicked, saw item B, skipped, saw item C, watched to the end, ..." into one big sequence model, and asks it to predict the next action, just as a language model predicts the next word. There is no separate user embedding: the user is the model's state after reading the stream.

**The design.** HSTU (Zhai et al., 2024) reframes ranking and retrieval as **sequential transduction** (mapping one sequence to another) over a unified stream of user actions and item impressions, an approach called "generative recommenders". Its architecture changes relative to a standard Transformer:

- **Pointwise aggregated attention**: attention weights are SiLU-activated, not softmax-normalised. Softmax forces weights to sum to 1, which hides *how much* relevant history there is; pointwise weights preserve intensity (ten relevant past actions count more than one), in the spirit of DIN.
- **Relative attention bias with time**: attention depends on how far apart two events are in position and in time.
- **Fewer separate feed-forward blocks**.
- **Training efficiency** through stochastic sequence length (randomly shortening long sequences during training) and sparse kernels.

**Amortised inference (M-FALCON).** Inference amortises candidate scoring by appending candidates to the user sequence and scoring many at once with cached computation. For example, to rank 1,000 candidates for a user with a long history, the naive approach runs the model 1,000 times over the history. M-FALCON processes the history once, caches it, and then scores the candidates in a few large batches appended to the cached sequence (with attention masked so candidates do not see each other), so the expensive history part is paid once rather than 1,000 times.

**Reported results.** The paper reports power-law scaling of quality with training compute over roughly three orders of magnitude, models up to about 1.5 trillion parameters, and online gains in production. In this paradigm the user model and the ranker merge: the "user embedding" is the model's state over the action stream.

The diagram below contrasts the classic stack with a generative recommender.

```mermaid
flowchart LR
    subgraph Classic
        H1[History] --> U1[User embedding model]
        F1[Hand-crafted features] --> R1[Ranker]
        U1 --> R1
    end
    subgraph Generative
        S2[Unified stream of actions and impressions] --> G2[HSTU sequence model]
        C2[Candidates appended to the stream] --> G2
        G2 --> P2[Scores for many candidates at once]
    end
```

**The debate.** Generative recommenders demand GPU serving, a new feature paradigm (many hand-crafted features are dropped in favour of raw sequences), and a large migration. Evidence outside a few companies is still limited. The author's view: the direction is right for sequence-rich products; the bet must be staged (for example, first as a feature or retrieval source alongside the existing ranker, then expanded as wins are proven).

### 15. Sequence modelling inside the ranker: BST, DSIN and TransAct

**The idea in one sentence.** Rankers can model the user's action sequence *together with the candidate item*, which retrieval towers cannot, and modern rankers combine a short real-time sequence with longer batch-computed embeddings.

**Building intuition.** A retrieval user tower must produce one vector before it knows the candidates, so it summarises the whole history blindly. A ranker scores perhaps 500 candidates that are already known. It can therefore ask a sharper question for each one: "given *this* candidate, which of the user's recent actions matter?" A user who watched cooking videos this morning and football highlights last night should have the cooking history weigh heavily when the candidate is a recipe video, and the football history when it is a match preview.

**The family tree.** Most ranking-side sequence models are refinements of one idea, target attention, introduced by DIN and covered in [Chapter 11](./11_ctr_prediction.md):

| Model | What it adds | Typical sequence length |
| --- | --- | --- |
| DIN (Zhou et al., 2018) | Attention from the candidate to each past behaviour, weights not normalised | Tens |
| DIEN (Zhou et al., 2019) | A GRU over behaviours to model how interests evolve | Tens |
| BST (Chen et al., 2019) | A Transformer over the behaviour sequence with the candidate appended, so behaviours also attend to each other | Tens |
| DSIN (Feng et al., 2019) | Splits behaviour into sessions; self-attention within sessions, then a sequence model across sessions | Hundreds |
| SIM, ETA, TWIN, TWIN-V2 | A cheap search over a lifelong history, then target attention over the retrieved subset (Section 7) | Thousands to hundreds of thousands |
| TransAct (Xia et al., 2023) | A Transformer over the most recent real-time actions, combined with batch user embeddings | Around 100 recent actions |

**TransAct and the hybrid pattern.** Pinterest's TransAct is a useful template because it is explicit about combining two time scales. A Transformer encodes the user's most recent actions, read from a real-time event stream, with each action's embedding fused with the candidate's embedding before the Transformer (*early fusion*), so the encoder is candidate-aware. Its output is combined with PinnerFormer embeddings (Section 8), which are computed daily in batch over a long horizon. The real-time branch captures what the user is doing right now; the batch branch captures stable taste. Pinterest reported that the combination beat either branch alone, and that the real-time branch was especially valuable for responsiveness within a session.

The diagram below shows the hybrid pattern.

```mermaid
flowchart LR
    E[Real-time event stream] --> R[Last 100 actions]
    C[Candidate item] --> F[Early fusion with each action]
    R --> F
    F --> T[Transformer encoder]
    B[Daily batch user embedding] --> M[Ranking model]
    T --> M
    X[Other features] --> M
    M --> S[Score for this candidate]
```

**Why it matters in practice.** Candidate-aware sequence modelling is the single most reliable source of ranking gains in sequence-rich products, but its cost grows with *candidates times sequence length*. That is why production designs keep the real-time sequence short, use retrieval over history for the long tail (SIM, TWIN), or amortise the history computation across candidates (HSTU's M-FALCON, Section 14).

### 16. Scaling the dense model: Wukong and recommendation scaling laws

**The idea in one sentence.** For years recommendation models grew mainly by adding embedding-table rows, which does not follow the smooth scaling laws seen in language models; Wukong and HSTU are two different answers to "how do we make recommendation quality improve predictably with more compute?"

**Building intuition.** A typical deep learning recommendation model (DLRM) might have a trillion parameters, but almost all of them sit in embedding tables, and each training example touches only a few hundred rows. The dense part, which does the actual reasoning, is often only tens of millions of parameters. Making tables bigger helps until every ID already has a row; after that, extra parameters add little. Language models instead scale *dense* compute, and their quality improves as a smooth power law. The question for recommendation is which dense component to scale, and whether it keeps paying off.

**Wukong.** Meta's Wukong (Zang et al., 2024) scales the *feature-interaction* stack, the part of a ranker that combines features (as FM and DCN do; see [Chapter 11](./11_ctr_prediction.md)). Each Wukong layer has two blocks:

- A **Factorization Machine Block** that computes pairwise interactions between all the current embeddings, like an FM, and maps the result to new embeddings.
- A **Linear Compression Block** that linearly recombines the current embeddings, keeping lower-order information.

Their outputs are concatenated and passed to the next layer, with residual connections and normalisation. Because each layer multiplies the existing interactions together again, stacking $l$ layers captures interactions of order up to $2^l$: four layers reach 16-way feature combinations. The paper reports that Wukong's quality keeps improving across more than two orders of magnitude of training compute, while earlier architectures such as DCN-v2 and AutoInt plateau. Its largest configurations use dense training compute per example in the same range as large language models.

**Two different bets.**

| | Wukong | HSTU |
| --- | --- | --- |
| What is scaled | The feature-interaction stack | A sequence model over the action stream |
| Input | Many engineered and embedded features | Raw sequences of actions and items |
| Fits into an existing DLRM | Yes, it replaces the interaction module | No, it replaces the feature paradigm |
| Main cost driver | Dense FLOPs per example | Sequence length and candidates per request |

**Scaling laws for sequential models.** Work on ID-based sequential recommenders (for example Zhang et al., 2024, *Scaling Law of Large Sequential Recommendation Models*) reports that, with careful training (techniques that stabilise deep, wide models), next-item prediction quality also improves predictably as models grow to hundreds of millions of dense parameters, with the largest gains on harder tasks such as cold-start and long-tail items.

**A common confusion.** A scaling law fitted offline tells you how the *training loss* falls with compute. It does not guarantee that online metrics follow, and in recommendation the data distribution shifts daily. Use scaling curves to choose model size for a fixed budget, then confirm with online tests.

### 17. The 2024-2025 wave: LLM-based and end-to-end generative recommenders

**The idea in one sentence.** Several large companies now report production systems that either use language-model architectures directly over user histories or replace the multi-stage cascade with one generative model; the ideas are important, but most evidence comes from the companies that built them.

**Building intuition.** HSTU (Section 14) showed that a single large sequence model can act as both user model and ranker. Three directions followed:

- **Using LLMs as the sequence model.** **HLLM** (Chen et al., 2024, ByteDance) is hierarchical: an *item LLM* turns each item's text into an embedding, and a *user LLM* reads the sequence of those item embeddings and predicts the next item's embedding. Both start from pretrained language-model weights. Because items are represented by their content rather than by an ID, new items get useful embeddings immediately, which helps cold start. The cost is running a language model over every item and over long user sequences.
- **Replacing the cascade.** **OneRec** (Kuaishou, 2025) generates the recommended items directly as sequences of semantic IDs (see [Chapter 9](./09_generative_retrieval.md)) with an encoder-decoder model with mixture-of-experts layers, instead of retrieving candidates and then ranking them. It then aligns the generator with a reward model trained on user feedback, using preference optimisation in the spirit of DPO (see [Chapter 18](./18_llm_training_and_alignment.md)). Kuaishou reported deploying it in its main short-video feed.
- **Adapting generative models to ranking realities.** Meituan's **MTGR** (2025) builds on the HSTU architecture but keeps hand-crafted cross features, which pure sequence models drop and which matter a lot in local-services recommendation. ByteDance's **LONGER** (2025) targets very long sequences in industrial ranking, with techniques for compressing the sequence and caching computation at serving time.

The diagram below places these approaches relative to the classic cascade.

```mermaid
flowchart TD
    A[Classic cascade: retrieval, pre-ranking, ranking] --> B[Bigger sequence features inside the ranker: TWIN, TransAct]
    A --> C[One sequence model as user model and ranker: HSTU, MTGR, LONGER]
    C --> D[End-to-end generation of the item list: OneRec]
    C --> E[LLM backbones over item content: HLLM]
```

**How to read these results.** The reported gains are real signals of direction, but treat them carefully:

- Most results are from one company's traffic, with baselines and evaluation chosen by the authors.
- Offline gains are often reported on metrics that do not transfer one-to-one to other products.
- Serving cost is frequently the deciding factor and is reported less consistently than quality.

The practical lesson for an interview is not to memorise every system, but to be able to say *which problem each one attacks*: cold start (content-based LLM items), cascade inconsistency (end-to-end generation), missing cross features (MTGR), or sequence length (LONGER, TWIN).

### 18. Engineering user sequences in production

**The idea in one sentence.** Most failures of sequence models in production come from how the sequences are built and served, not from the architecture.

**Building training sequences without leakage.** A training example says "given the actions before time $t$, predict the action at $t$". The sequence must contain *only* events that the serving system would have seen at time $t$. Three common leaks:

- **Logging delay ignored.** Events take minutes to reach the feature store. If training uses events up to the exact second, the model learns to rely on events it will not have at serving time. Build sequences with the same delay the production pipeline has.
- **Future events through aggregates.** A "user's total watch count" computed over the whole day includes the future. Compute every aggregate as of time $t$ (point-in-time correctness; see [Chapter 22](./22_production_ml_systems.md)).
- **The label in the sequence.** If the target interaction is also appended to the history before the example is built, the model sees the answer.

**Time, not just position.** Positions tell the model the order of events, not the gaps between them. Two events one minute apart and two events one month apart look the same to a positional embedding. Add time-gap features (bucketed log of seconds since the previous event and since now), or a relative time bias in attention as HSTU does.

**Jagged tensors.** Users have very different history lengths: a new user has 3 events, a heavy user 10,000. Padding every sequence to the maximum wastes most of the compute. Production systems store sequences as *jagged* tensors (a flat array of all events plus offsets marking where each user's sequence starts, like `EmbeddingBag` in [Chapter 38](./38_ml_coding_from_scratch.md)) and use kernels that operate on them directly.

**Serving cost arithmetic.** Suppose a ranker runs a 4-layer Transformer of width $d = 256$ over a 1,000-event history, for 500 candidates per request, at 50,000 requests per second. A naive design that recomputes the history for every candidate costs roughly

$$
\text{FLOPs per request} \approx C \times 2 \times P_{\text{layer}} \times n_{\text{layers}} \times L
$$

where $C$ is the number of candidates, $P_{\text{layer}} \approx 12 d^2$ is the parameter count of one Transformer layer, and $L$ is the sequence length. That is $500 \times 2 \times 12 \times 256^2 \times 4 \times 1{,}000 \approx 3.1 \times 10^{12}$ FLOPs per request, ignoring attention, or about $1.6 \times 10^{17}$ FLOPs per second at 50,000 requests per second: hundreds of high-end GPUs for this one model. Encoding the history once per request and letting candidates attend to the cached result divides the history cost by $C = 500$. This is why amortisation (M-FALCON, Section 14) and caching are not optimisations but prerequisites.

**Incremental state.** Most users add only a few events between requests. Caching each user's encoded history (for example the attention keys and values) and processing only the new events turns per-request cost from proportional to $L$ into proportional to the number of new events. The cache needs an eviction policy and must be invalidated whenever the model version changes.

The diagram below shows the request path with caching.

```mermaid
flowchart LR
    Q[Request] --> K{Cached user state for this model version?}
    K -->|yes| N[Encode only new events]
    K -->|no| F[Encode full history]
    N --> S[Updated user state]
    F --> S
    S --> W[Write back to cache]
    S --> A[Score candidates against user state]
    A --> O[Ranked results]
```

**Why it matters in practice.** Sequence models fail quietly when training and serving sequences differ: offline metrics look excellent and online results are flat. Q13.14 covers that pattern; the checks above prevent most of it.

### 19. Privacy, consent and federated considerations

**The idea in one sentence.** A user embedding is personal data derived from behaviour, so it can leak sensitive attributes, must respect consent and deletion, and may need privacy-preserving training.

**Building intuition.** An embedding looks like an anonymous list of 128 numbers, but a simple linear classifier (a "probe") trained on it can often recover a user's age bracket or city. If the embedding is shared with ten downstream teams, each of them effectively has access to those inferred attributes.

**The risks.** User embeddings can leak sensitive attributes (probes recover age, location, sometimes health or political interests), they can be linked across products, and they must respect deletion. If a user deletes history, embeddings derived from it should be recomputed within the retention SLA (service-level agreement), and models trained on it may need retraining or unlearning according to policy.

**Practical toolkit.**

- **Data minimisation**: use only what the objective needs.
- **Retention windows** on training data and on stored embeddings.
- **Consent-aware feature pipelines**: features gated per user's consent state.
- **Sensitive-attribute audits by probing**: train probes for sensitive attributes and check how much they recover.
- **Aggregation thresholds**: only expose statistics computed over enough users.
- **Differential privacy for training on sensitive signals**: DP-SGD (clipping per-example gradients and adding noise) costs accuracy, especially at the tail, where users and items have few examples.
- **On-device or federated learning** (McMahan et al., 2017) where the product allows: the model is trained on users' devices and only updates are sent to the server.

**Why federated recommendation is hard.** Item embedding tables are huge and per-user updates are sparse: a phone cannot hold a billion-row table, and each user only touches a handful of rows. Hybrid designs keep item models on the server and personalise a small user component on device.

The diagram below traces a deletion request through the system.

```mermaid
flowchart LR
    D[User deletes history] --> P[Remove events from training data and feature store]
    P --> R[Recompute derived embeddings within retention SLA]
    R --> K[Overwrite KV store and notify consumers]
    P --> M[Retrain or unlearn models per policy]
```

### 20. Evaluating user embeddings

**The idea in one sentence.** The only evaluation that ultimately matters is the improvement an embedding gives to the models that consume it, but intrinsic metrics, probes, stability and coverage checks tell you why, and leakage traps can make all of them lie.

**Building intuition.** A new user embedding version shows 10% better recall on next-week engagements. Is it better? Only if the ads ranker, the retrieval system and the notifications model also improve when they swap it in, if it does not rotate so much that every consumer must retrain, and if the gain is not concentrated in heavy users while new users get worse.

**Five lenses.**

- **Downstream tasks**: plug the embedding into consumer models (retrieval recall, ranking NE, normalised entropy) and measure deltas. This is the only evaluation that ultimately matters.
- **Intrinsic future-action prediction**: recall@k of future engagements within a horizon, on a strict temporal split (train before time $T$, evaluate on actions after $T$), with users disjoint or not depending on the claim (disjoint users test generalisation to unseen users; shared users test prediction of the future for known users).
- **Probes**: linear probes for interpretable attributes (topics, lifecycle stage) to understand what the embedding contains; also used for privacy audits (Section 19).
- **Stability**: day-over-day cosine drift and nearest-neighbour overlap. Consumers hate embeddings that rotate every retrain, because their models were trained on the old coordinates.
- **Coverage and fairness**: quality by activity level, region, and new versus tenured users.

**A worked example of stability.** For each user, compute the cosine between yesterday's and today's embedding, and the overlap between their 100 nearest-neighbour items on both days. If the median cosine is 0.95 and neighbour overlap is 80%, consumers can keep using their models. If a retrain gives median cosine 0.1 but neighbour overlap still 80%, the space has rotated while preserving its structure: the embedding is just as good intrinsically, but every downstream model now sees garbage inputs until it is retrained. This is why versioning matters.

The diagram below shows the evaluation flow, from offline checks to the decision.

```mermaid
flowchart LR
    N[New embedding version] --> I[Intrinsic: recall at k on temporal split]
    N --> P[Probes and privacy audits]
    N --> S[Stability: cosine drift and neighbour overlap]
    N --> C[Coverage by activity, region, tenure]
    I --> D[Downstream deltas in consumer models]
    P --> D
    S --> D
    C --> D
    D --> V[Ship as new version or reject]
```

**Leakage traps.**

- **Random splits over interactions**: future items predict past ones, because the model trains on events that happened after the test events.
- **Item popularity computed on the full dataset**: features or samplers that use popularity counts including the test period leak the future.
- **Sampled-metric evaluation**: ranking the target among 100 random negatives instead of the full catalogue can reorder models relative to full-catalogue ranking (Krichene and Rendle, 2020). With 100 random negatives, most negatives are easy long-tail items, so a model that is good at beating obscure items but poor at the head can look better than one that is genuinely better at full-catalogue ranking. Report full-catalogue metrics, or at least confirm that sampled metrics agree with them. [Chapter 21](./21_evaluation_metrics_and_the_online_offline_gap.md) covers metrics and the online-offline gap.

### Key takeaways

- Always state the consumer first: retrieval needs candidate-independent vectors in the item space, ranking can use candidate-dependent attention, and shared embeddings must be stable and versioned.
- The loss and negatives matter more than the architecture: SASRec with full softmax cross-entropy matches or beats BERT4Rec, and the original GRU4Rec was a weak baseline.
- With sampled or in-batch negatives, the logQ correction is not optional; without it, popularity is systematically mis-scored.
- Model short-term intent and long-term taste separately and fuse them, and encode time gaps explicitly, because positions alone cannot tell a minute from a month.
- Multi-interest models (MIND, ComiRec, PinnerSage) fix the "midpoint" problem at the cost of K ANN queries, score normalisation and dominance control.
- Match the training horizon to the refresh period, as PinnerFormer does with its dense all-action loss over a 14 to 28 day window.
- Combine freshness levels: daily batch embeddings, streaming features and a request-time short-term encoder; long sequences need truncation, compression, retrieval or KV caching, and generative recommenders such as HSTU push this furthest.
- In the ranker, combine a short candidate-aware real-time sequence with long-horizon batch embeddings (TransAct), and scale dense compute deliberately: interactions (Wukong) or sequences (HSTU), judged by online results, not offline curves alone.
- Newer systems (HLLM, OneRec, MTGR, LONGER) each attack a specific problem: cold start, cascade inconsistency, missing cross features or sequence length; most serving cost is avoided only by amortising and caching the history.
- Evaluate by downstream deltas on strict temporal splits, check stability and coverage, avoid sampled metrics, and treat embeddings as personal data subject to consent and deletion.

## Question bank

Ask the candidate early who consumes the user representation; good answers change shape completely depending on whether it is a retrieval tower, a ranking feature or a shared platform embedding.

### Foundations

#### Q13.1 — Representing a user
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Compare a learned user-ID embedding with a representation computed from the user's interaction history. When does each win, and what do production systems usually do?

**Listen for:**

- ID embeddings: memorisation for heavy users, no cold-start, giant tables, staleness between updates.
- History-based: generalises, works for new users after few actions, inductive, fresher.
- Hybrid with regularisation or dropout of ID; retrieval often drops user IDs.
- Table size and privacy implications of per-user parameters.

<details markdown="1">
<summary>Model answer</summary>

A user-ID embedding is a free parameter per user. It can capture idiosyncratic taste not explained by history features, and for very heavy users with stable tastes it adds a bit. Costs: $10^9$ rows of $d=64$ is 256 GB in fp32 plus optimizer state; a new user has an untrained row; the row changes only when the user appears in training, so it lags behaviour; it is transductive (cannot represent users not seen in training); and it is per-user personal data that must be deleted on request.

A history-based representation is a function $u=f(\text{history}, \text{context})$, inductive: any user with any history gets a vector, it updates the moment history updates (if computed online), and it shares parameters across users, so it generalises. It loses some idiosyncrasy and costs compute per request.

In practice: retrieval user towers are mostly history- and context-based (YouTube's candidate generation averaged watch and search embeddings); ranking models often include user-ID embeddings with admission thresholds (only users with enough data get a row) and frequency-aware regularisation, plus sequence features. A useful trick is ID dropout during training so the model does not depend on it and degrades gracefully for new users.

</details>

**Follow-ups:**

- How do you tell if the user-ID embedding helps? (Ablation sliced by user activity; usually helps only the head.)
- What is the deletion story for each? (ID row deleted; history-based embedding recomputed from remaining history.)

**Red flags:**

- Believes user-ID embeddings are required for personalisation.

#### Q13.2 — Training a retrieval user tower with sampled softmax
`Level: Foundations` · `Type: Math` · `Time: ~15 min`

**Ask:** You train a user tower to predict the next watched video among 10 million using in-batch negatives. Write the loss, explain why it is biased, and fix it.

**Listen for:**

- Softmax over catalogue; sampled softmax approximation.
- In-batch negatives are sampled proportionally to popularity.
- logQ correction: subtract $\log Q(i)$ from logits.
- Estimating $Q$ in streaming (frequency estimation); mixing uniform negatives.
- Temperature and normalisation choices.

<details markdown="1">
<summary>Model answer</summary>

Full objective: $-\log\frac{\exp(s(u,i^+))}{\sum_{j=1}^{N}\exp(s(u,j))}$ with $s(u,i)=\langle u,v_i\rangle/\tau$, too expensive for $N=10^7$.

In-batch: for a batch of $B$ (user, positive) pairs, the other positives serve as negatives. Items appear in a batch proportionally to their frequency in the training data, so popular items are over-represented among negatives. The sampled softmax is consistent with the full softmax only if each logit is corrected by its sampling probability:

$$
\ell=-\log\frac{\exp\big(s(u,i^+)-\log Q(i^+)\big)}{\sum_{j\in\text{batch}}\exp\big(s(u,j)-\log Q(j)\big)} .
$$

Without the correction, the model learns to push popular items down too hard (they are negatives too often), producing under-recommendation of the head relative to the true conditional, and the scores are not comparable to a full softmax. Yi et al. (2019) describe estimating $Q(j)$ in a streaming setting by tracking the average gap between consecutive occurrences of each item (hashed), since you cannot count exact frequencies over a stream.

Practical additions: mix in uniformly sampled negatives to cover the tail (whose items rarely appear in batches); L2-normalise towers and use a temperature around 0.05 to 0.1; mask accidental hits (the positive appearing as a negative for the same user). Note that whether you want the correction at serving depends on the goal: some teams deliberately keep a popularity penalty for diversity, but that should be an explicit choice.

</details>

**Follow-ups:**

- What changes with batch size 256 versus 32k? (Better approximation and harder negatives; need logQ either way.)
- How would you add hard negatives? (Mine from ANN on the current model; risk of false negatives.)

**Red flags:**

- Unaware of popularity bias in in-batch negatives.

#### Q13.3 — SASRec versus BERT4Rec
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** Explain the difference between SASRec and BERT4Rec, and what we learned when people tried to reproduce BERT4Rec's advantage.

**Listen for:**

- Causal next-item objective versus Cloze masked objective.
- Training signal per sequence; inference with appended mask.
- Replicability findings; loss choice (full softmax CE versus one-negative BCE) explains much of the gap.
- Practical choice: causal models align with serving and support KV caching.

<details markdown="1">
<summary>Model answer</summary>

SASRec: causal self-attention; position $t$ predicts $s_{t+1}$; every position supervised; originally trained with BCE against one sampled negative per position. BERT4Rec: bidirectional self-attention; mask a fraction of items and predict them from both sides with softmax over the catalogue; at inference, append a [mask] at the end and predict it.

BERT4Rec reported large improvements. Replication work found the advantage inconsistent: some implementations underperform, and the original results need far longer training. Later work showed SASRec trained with full (or many-negative) softmax cross-entropy matches or beats BERT4Rec; the original comparison was largely a comparison of losses (softmax over the catalogue versus one negative), not of bidirectionality. There is also a train-test mismatch for BERT4Rec: training masks random positions with bidirectional context, inference predicts the last one with only left context.

My choice in production: a causal model with a strong sampled-softmax loss and logQ correction. It aligns with the serving task (predict what comes next), allows incremental computation with KV caches as new events arrive, and is simpler. Bidirectional pretraining can still help as an auxiliary objective in data-poor settings.

</details>

**Follow-ups:**

- Why do sampled evaluation metrics make this worse? (Ranking against 100 random negatives can reorder models relative to full ranking.)
- What would you change for session-based recommendation without user IDs? (Same architecture; session boundaries, shorter sequences, stronger context features.)

**Red flags:**

- Asserts bidirectional is strictly better because "BERT beat GPT".

#### Q13.4 — Cold-start users
`Level: Foundations` · `Type: Design` · `Time: ~10 min`

**Ask:** A third of daily sessions come from users with fewer than five actions. How do you build user representations and models that serve them well?

**Listen for:**

- Context and acquisition features; onboarding signals; population priors.
- Training on truncated histories to match serving distribution.
- Fast in-session adaptation; session encoder from first event.
- Exploration and diversity early; measuring by activity cohort.

<details markdown="1">
<summary>Model answer</summary>

1. **Features that exist at zero history**: device, OS, locale, time, acquisition channel, referral content or campaign, app entry point, coarse location. These carry real signal, especially the referral item.
2. **Onboarding**: explicit topic selection or a few quick-rating cards; treat the choices as pseudo-history.
3. **Train for the serving distribution**: if training examples are dominated by heavy users, the model learns to rely on long histories. Create training examples by truncating histories at random lengths including zero and few (or stratify by history length) so the model learns how to use short histories.
4. **Session encoder from event one**: a request-time sequence encoder uses the current session's clicks immediately; the first two or three actions in a session are very informative.
5. **Priors**: popularity in region and cohort; graph-based neighbours from referral content.
6. **Exploration**: early sessions should explore categories to learn interests quickly (a bandit-style allocation or diversity constraints), balanced against early retention risk.
7. **Measurement**: metrics by activity cohort (0, 1 to 5, 6 to 50, 50+ actions), and retention of new users as the north star for this slice.

</details>

**Follow-ups:**

- How do you avoid the model relying on user-ID embeddings that are random for new users? (ID dropout, admission thresholds, default embedding.)
- How fast should the representation update during the first session? (Per action; request-time encoder.)

**Red flags:**

- "Show popular items until they have history" as the full answer.

#### Q13.5 — Sizing a user-embedding store
`Level: Foundations` · `Type: Estimation` · `Time: ~10 min`

**Ask:** You have 1 billion monthly active users. The retrieval team wants a 256-dimensional user embedding per user, refreshed daily, served from a key-value store at 200k lookups per second. Estimate storage, daily write volume and read bandwidth, then tell me which numbers you would change first to cut cost.

**Listen for:**

- Correct arithmetic: $10^9 \times 256 \times 4$ bytes is about 1 TB in fp32.
- Awareness that replication, key overhead and versioning multiply the raw number.
- Quantisation (fp16, int8, product quantisation) as the first lever, with a measured recall check.
- Refreshing only active users rather than the whole base.
- Read bandwidth being trivial compared to storage and write amplification.

<details markdown="1">
<summary>Model answer</summary>

Start with raw size. One user at 256 dimensions in fp32 is $256 \times 4 = 1024$ bytes, so 1 KB. A billion users is about 1 TB of payload. Add key and per-record overhead in a typical key-value store (say 50-100 bytes), a replication factor of 3 for availability, and two versions kept side by side so a bad model can be rolled back. That gives roughly

$$
1\,\text{TB} \times 1.1 \times 3 \times 2 \approx 6.6\,\text{TB}
$$

of provisioned storage. This is not large by modern standards, but it lives in a low-latency tier (RAM or NVMe-backed), which is where the cost is.

Daily writes: if every user is rewritten each day, that is 1 TB of payload, times 3 replicas, so about 3 TB per day, or roughly 35 MB/s sustained. Spread over a batch window of four hours it becomes about 200 MB/s, which is the number that actually stresses compaction in LSM-based stores. Write amplification from compaction can multiply this by 5-10x on disk.

Reads: 200k lookups per second at 1 KB is 200 MB/s across the fleet. That is modest; a handful of nodes handle it. The p99 latency, not the bandwidth, is the concern, and it is driven by tail effects such as compaction stalls.

Where to cut, in order:

1. **Precision.** fp16 halves everything with no measurable recall loss in almost every system I have seen. int8 with per-vector scale halves it again; check recall@K against the fp32 baseline on a held-out set before shipping. Product quantisation can get you to 32-64 bytes per user but costs a decode step and some recall.
2. **Refresh only users who changed.** Typically 30-50% of monthly actives are active on a given day. An inactive user's embedding does not move if it is a function of their history alone, so skip the write. That alone cuts write volume by half or more.
3. **Dimension.** Ask whether 256 is justified. Retrieval quality often saturates at 64-128 for user towers; run a dimension sweep. Matryoshka-style training lets you serve a 64-d prefix to cheap consumers and the full vector to ones that need it.
4. **Tiering.** Keep the hot 20% of users in RAM and the long tail on SSD.

The thing nobody tells you is that the second version for rollback is what doubles your bill, and teams forget to garbage-collect it. Put a TTL on old versions.

</details>

**Follow-ups:**

- If the user tower is computed online instead, what is the GPU or CPU cost per request and how does it compare? (See [serving trade-offs](./20_efficient_inference_and_serving.md).)
- How would you detect that int8 quantisation hurt a specific user segment rather than the average?
- What changes if ten downstream teams each want their own 256-d embedding?

**Red flags:**

- Off by 1000x on bytes (forgetting 4 bytes per float, or confusing GB and TB).
- Ignoring replication and rollback versions entirely.
- Proposing to quantise without any recall check.

#### Q13.6 — Mean pooling versus target attention over history
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** A ranking model represents the user as the mean of the embeddings of their last 100 clicked items. A colleague proposes replacing it with target attention, as in Deep Interest Network. Explain what goes wrong with mean pooling, what target attention computes, and why target attention is usable in ranking but not directly in two-tower retrieval.

**Listen for:**

- Mean pooling blurs multiple interests into one point that may be close to none of them.
- Target attention weights history items by relevance to the candidate item.
- The user representation becomes candidate-dependent, so it cannot be precomputed and indexed for ANN.
- Cost scales with candidates times history length.

<details markdown="1">
<summary>Model answer</summary>

Mean pooling gives

$$
u = \frac{1}{L} \sum_{i=1}^{L} e_i ,
$$

a single vector regardless of what is being scored. If a user clicks running shoes and baby clothes, the mean sits between the two clusters, and a dot product with either a shoe or a onesie is diluted. Recent or rare but important interests get weight $1/L$, the same as noise clicks. Mean pooling also ignores order and recency unless you add positional or time-decay weights.

Target attention, as in DIN, makes the user representation a function of the candidate $c$:

$$
u(c) = \sum_{i=1}^{L} a(e_i, e_c)\, e_i ,
$$

where $a(\cdot)$ is a small network or a scaled dot product scoring how relevant history item $i$ is to the candidate. When scoring a shoe, the shoe clicks dominate; when scoring a onesie, the baby clicks dominate. DIN deliberately did not softmax-normalise the weights, so the magnitude of $u(c)$ also carries how much relevant history exists, which is a useful intensity signal.

Why it works in ranking: the ranker already sees a few hundred to a few thousand candidates per request and runs a candidate-dependent network anyway. The added cost is $O(N \cdot L \cdot d)$ for $N$ candidates; with $N=500$, $L=100$, $d=64$ that is about 3.2M multiply-adds, cheap on a GPU or even CPU.

Why it does not work in two-tower retrieval: ANN search needs a single query vector to compare against a precomputed index of item vectors. If $u$ depends on $c$, you would have to recompute it for every item in a corpus of millions, which defeats the purpose of the index. Retrieval's answer is multi-interest models (several user vectors, each querying the index) or a late-interaction step over a shortlist. Some systems approximate target attention in retrieval by clustering history and issuing one query per cluster.

Practical note: target attention needs the history item embeddings to share a space with the candidate embedding, which usually means sharing the item embedding table between the history and candidate features. Forgetting to share it is a common source of a flat offline result.

</details>

**Follow-ups:**

- How does DIN's attention differ from self-attention in SASRec? (See [CTR prediction](./11_ctr_prediction.md).)
- What happens to latency when history grows from 100 to 10,000 items?
- How would you approximate candidate-aware user modelling in retrieval?

**Red flags:**

- Claiming target attention can be precomputed per user.
- No mention of multi-interest collapse under mean pooling.
- Treating attention as free without any cost estimate.

#### Q13.7 — Building training sequences without leakage
`Level: Foundations` · `Type: Debugging` · `Time: ~10 min`

**Ask:** You are building training examples for a next-item sequence model from an interaction log. Walk me through how you construct each example, and name three ways the sequence can accidentally contain information the serving system would not have.

**Listen for:**

- Each example is "events strictly before time $t$ predict the event at $t$", built with the same cut-off the serving system sees.
- Logging and feature-pipeline delay reproduced in training.
- Point-in-time correctness for aggregates attached to events.
- The target event never appearing in its own history, and a temporal train-test split.

<details markdown="1">
<summary>Model answer</summary>

A training example pairs a history with a target: the history is every event for that user with a timestamp before $t$ (minus whatever the serving system could not yet see), and the target is the event at $t$. For a causal model such as SASRec, one sequence yields many such examples at once, one per position. The rule that keeps it honest is that **every input must be reconstructible from what the production system knew at the moment of the request**.

Three common leaks:

1. **Ignoring pipeline delay.** If events take five minutes to reach the feature store, the serving model never sees the last five minutes of activity. Training on histories that include them teaches the model to rely on the most predictive events of all, the immediately preceding ones, which it will not have online. Reproduce the delay when building training histories.
2. **Aggregates computed over the whole day.** Attaching "number of times the user watched this creator today" to an event, computed at the end of the day, includes future events. Compute aggregates as of the event's timestamp.
3. **The target inside the history.** A bug that appends the current interaction before building the example lets the model read the answer. Offline metrics become spectacular and online results are flat.

Finally, split train and test **by time** (train on everything before a date, test after it), not by randomly holding out events, or the model is evaluated on the past using the future.

</details>

**Follow-ups:**

- How would you detect such a leak after the fact? *(Offline metrics far better than any comparable model; a large drop when you add an artificial delay to the inputs; feature-importance analysis dominated by the most recent event.)*
- Is leave-one-out evaluation (the last item of each user as test) safe? *(It is time-ordered per user but not globally: test events of one user can precede training events of another, leaking global trends such as newly popular items.)*

**Red flags:**

- Random splits of events for a sequential model.
- No awareness that the production pipeline has a delay.

#### Q13.8 — Softmax attention versus HSTU's pointwise attention
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** HSTU replaces softmax-normalised attention weights with pointwise SiLU-activated weights. Using a small example, explain what information softmax attention throws away in a user-history model, and why the authors made this change.

**Listen for:**

- Softmax weights always sum to 1, so the output is a weighted *average*.
- An average cannot express *how much* relevant history there is.
- Pointwise weights produce a weighted *sum* whose size grows with the amount of relevant evidence, as DIN's unnormalised weights do.
- Awareness of the trade-off: unnormalised sums need normalisation elsewhere to stay stable.

<details markdown="1">
<summary>Model answer</summary>

Softmax attention computes weights $w_j = e^{s_j} / \sum_k e^{s_k}$ over the history, so they always sum to 1 and the output $\sum_j w_j v_j$ is a weighted average of the value vectors $v_j$.

Consider two users and a candidate cooking video. User A has 1 cooking video among 100 history events; user B has 30. Suppose cooking events get a score of 3 and other events a score of 0, and every cooking event has the same value vector $v_c$.

- With softmax, user A's weight on cooking is $e^3 / (e^3 + 99) \approx 0.17$ and user B's is $30 e^3 / (30 e^3 + 70) \approx 0.90$. The output differs, but only through the *proportion* of cooking events in the history.
- Now give user A only 6 events, 1 of them cooking: the weight on cooking becomes $e^3 / (e^3 + 5) \approx 0.80$, almost the same as user B, even though B has thirty times more evidence.

Softmax answers "what fraction of the history looks relevant?" but not "how much relevant history is there?". For recommendation, the absolute amount is a strong signal: thirty cooking sessions mean much more than one. DIN made the same argument and used unnormalised weights for target attention.

HSTU computes weights pointwise, for example $w_j = \mathrm{SiLU}(s_j)$, without dividing by a sum, so the output is a weighted *sum* that grows with the amount of relevant evidence. The paper also argues this suits non-stationary item vocabularies better than softmax. The trade-off is that the output scale now depends on history length, so the architecture needs normalisation (HSTU normalises the attention output) and care with very long sequences.

</details>

**Follow-ups:**

- Does this matter for language models? *(Less: language modelling benefits from a well-calibrated distribution over context positions, and the amount of relevant context is less informative.)*
- What would you check if you switched an existing ranker to pointwise attention? *(Output scale against history length, training stability, and gains sliced by user activity level.)*

**Red flags:**

- Believing softmax attention can count relevant events.
- Missing the stability implications of unnormalised sums.

### Depth

#### Q13.9 — Multi-interest retrieval
`Level: Senior` · `Type: Concept | Design` · `Time: ~15 min`

**Ask:** Explain why a single user vector is a problem for retrieval, describe how MIND or ComiRec produce multiple interests and how they are trained, and design how you would serve them.

**Listen for:**

- Geometry: one vector averages distinct interests; ANN retrieves near the centroid.
- Dynamic routing or multi-head self-attentive extraction; adaptive $K$.
- Label-aware attention in training: route each positive to the relevant interest.
- Serving: $K$ ANN queries, merging, quotas, score normalisation, cost.
- Evaluation: diversity, coverage, recall by interest.

<details markdown="1">
<summary>Model answer</summary>

With a dot-product retriever, the top results for a single vector $u$ are items most aligned with $u$. If the user likes cooking (direction $a$) and football (direction $b$), the best single vector for likelihood may be near $(a+b)/2$, which retrieves items that are a bit of both or generic popular items, missing the best cooking and best football items. A softmax model also tends to collapse onto the dominant interest.

MIND: a behaviour-to-interest routing layer, iterating a few times: compute routing logits between history item embeddings and $K'$ capsules, softmax over capsules, aggregate items into capsules weighted by routing coefficients, squash. $K'$ adapts with history length so light users get fewer interests. ComiRec-SA: $K$ attention heads over the history, each producing one interest vector, $V_u = H\,\text{softmax}(W_2\tanh(W_1H^\top))^\top$.

Training: the positive target item $e_i$ should be scored against the relevant interest, not an average. Label-aware attention: $u_i = V_u\,\text{softmax}(\text{pow}(V_u^\top e_i,p))$, with $p$ large approaching hard max: the interest closest to the target gets the gradient. Sampled softmax with logQ correction on $\langle u_i, e_j\rangle$.

Serving: each of $K$ vectors issues an ANN query for top $M$ (e.g. $K=4$, $M=200$), then merge. Merging is not trivial: raw scores from different interests are not comparable if interests have different norms; use per-interest quotas proportional to interest weight (recent engagement share), or ComiRec's controllable aggregation, which greedily picks items maximising score plus a diversity term with factor $\lambda$. Cost: $K$ ANN queries per request; acceptable for $K\le8$. Evaluate recall@k overall and per interest category, plus diversity metrics; online, watch both engagement and category coverage.

</details>

**Follow-ups:**

- How do you prevent interest collapse (all $K$ vectors similar)? (Diversity regulariser on interest vectors, routing initialisation, monitoring pairwise cosine.)
- How does PinnerSage differ? (Non-parametric clustering of engaged items with medoids; no learned routing; scales to arbitrary $K$.)

**Red flags:**

- Merges by raw score without considering norms.

#### Q13.10 — Short-term and long-term interests
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Design a user representation for a short-video feed that captures both what the user is into right now and their stable tastes, under a 15 ms user-side latency budget.

**Listen for:**

- Request-time short-term encoder (last 50 to 200 events), time-gap encodings.
- Precomputed long-term embedding or lifelong retrieval module.
- Fusion by gating; training with both available, dropout of each.
- Latency math, GPU vs CPU, caching.
- Evaluation sliced by session position and user tenure.

<details markdown="1">
<summary>Model answer</summary>

Components:

1. **Long-term**: a daily batch embedding from a Transformer over up to the last 2,000 to 10,000 events, trained with a dense multi-day horizon objective (PinnerFormer-style), plus optionally $K$ interest clusters. Stored in a KV store, fetched in about 2 ms.
2. **Short-term**: request-time causal Transformer over the last 100 events (item embedding, action type, watch ratio, time-gap bucket, position-in-session), 2 layers, $d=128$: about $2\times(12\cdot100\cdot128^2+2\cdot100^2\cdot128)\approx 4.4\times10^7$ MACs, sub-millisecond on GPU and a few ms on CPU. Recent events come from a streaming store with sub-second lag.
3. **Context**: time of day, device, network, entry point.
4. **Fusion**: a gate $g=\sigma(W[s;l;c])$, $u = g\odot s + (1-g)\odot l$, or concatenation into an MLP. Gating learns to rely on short-term mid-session and on long-term at session start.

Training: examples at many points within sessions so the model sees both regimes; dropout of the long-term embedding (simulating missing or stale) and of the short-term sequence (simulating cold sessions). Long-term embedding as used at serving is the one computed the day before the training example (point-in-time correctness) to avoid leakage.

Latency: KV fetch 2 ms, streaming fetch 2 ms (in parallel), encoder 1 to 3 ms, fusion negligible: within 15 ms with margin. Evaluate by position in session (first request versus tenth), and by tenure.

</details>

**Follow-ups:**

- What if the long-term embedding version changes while the short-term model is trained against the old one? (Version pinning, co-training or adapters; see Q13.20.)
- How do you encode time between events? (Log-bucketed deltas as embeddings, or relative time bias in attention.)

**Red flags:**

- Using the current day's long-term embedding in training (leakage).

#### Q13.11 — PinnerFormer's dense all-action loss
`Level: Senior` · `Type: Concept | Math` · `Time: ~15 min`

**Ask:** Why would a user embedding computed once a day be trained to predict all actions over the next several weeks rather than the next action? Write the loss.

**Listen for:**

- Horizon matching: the embedding is used for a whole day or more.
- Next-action objective over-fits to short-term state that will be stale.
- Dense supervision: many anchor positions, many future positives each.
- Sampled softmax with logQ; in-batch plus random negatives.
- Evidence: gap between batch and real-time shrinks.

<details markdown="1">
<summary>Model answer</summary>

The embedding is computed at time $t$ and used until $t+24\text{h}$ or longer. A next-action objective optimises for predicting the very next engagement, which is dominated by the immediate session context; that information is stale an hour later. So the embedding is optimised for a use it never gets. Training to predict actions over a future window $(t, t+W]$ explicitly optimises what the consumer needs: a summary of interests that persists over the refresh horizon.

Dense all-action loss: for a user sequence, select several anchor positions $t_1..t_m$; compute the embedding $u_{t_k}$ from history up to $t_k$; sample up to $P$ positive actions $\{i_{k,1},\dots,i_{k,P}\}$ from the window after $t_k$; loss

$$
\mathcal{L}=-\sum_{k=1}^{m}\sum_{p=1}^{P}\log\frac{\exp\big(s(u_{t_k},i_{k,p})-\log Q(i_{k,p})\big)}{\exp\big(s(u_{t_k},i_{k,p})-\log Q(i_{k,p})\big)+\sum_{j\in\mathcal{N}}\exp\big(s(u_{t_k},j)-\log Q(j)\big)},
$$

with negatives $\mathcal{N}$ from in-batch and random samples. The causal Transformer produces all anchor embeddings in one pass, so the extra supervision is cheap. The paper reports that this objective makes the daily-batch embedding nearly as good as a real-time one on its downstream tasks, which is the economically important result: batch inference over all users is far cheaper than real-time.

</details>

**Follow-ups:**

- How would you choose $W$? (Match to refresh period and consumers' horizons; evaluate on multiple horizons.)
- What about different action types? (Weight or condition on action type; multi-task heads or action-type-specific targets.)

**Red flags:**

- Cannot connect the objective to the refresh cadence.

#### Q13.12 — LightGCN and graph-based user embeddings
`Level: Senior` · `Type: Math | Concept` · `Time: ~15 min`

**Ask:** Write LightGCN's propagation in matrix form. Why did removing non-linearities and transforms help? What are the production obstacles to graph-based user embeddings?

**Listen for:**

- $E^{(k+1)}=D^{-1/2}AD^{-1/2}E^{(k)}$, layer averaging, BPR loss.
- Interpretation as smoothing; over-smoothing with depth.
- ID embeddings are the only parameters; transforms add overfitting without features.
- Production: graph freshness, scale, inductive gaps for new users, neighbour sampling, serving.

<details markdown="1">
<summary>Model answer</summary>

With bipartite adjacency $A=\begin{pmatrix}0&R\\R^\top&0\end{pmatrix}$ ($R$ the user-item interaction matrix) and degree matrix $D$:

$$
E^{(k+1)}=D^{-1/2}AD^{-1/2}E^{(k)},\qquad E=\frac{1}{K+1}\sum_{k=0}^{K}E^{(k)}.
$$

Only $E^{(0)}$ (ID embeddings) is learned, by BPR: $-\sum\log\sigma(\langle e_u,e_i\rangle-\langle e_u,e_j\rangle)$ over observed $i$ and sampled $j$.

Why it helped: in collaborative filtering without rich node features, the inputs are ID embeddings, which are already free parameters. A feature transform $W$ and non-linearity add parameters and optimisation difficulty without adding information; the useful operation is the propagation, which smooths each user's embedding toward the items they engaged with and their co-engaged users. Layer averaging mitigates over-smoothing (deep propagation makes all embeddings converge to the dominant eigenvector).

Production obstacles: (1) the graph changes constantly; full propagation is a batch job, so embeddings are stale; (2) new users and items are not in the graph (transductive); inductive variants need features; (3) scale: billions of edges, needs neighbour sampling (PinSage's random-walk importance neighbourhoods) or precomputed propagation; (4) popular nodes dominate neighbourhoods unless normalised or sampled; (5) serving requires either precomputed embeddings or online neighbourhood fetches. Graph methods earn their place in production mainly for item embeddings and for sparse users who benefit from neighbours, and as features for other models.

</details>

**Follow-ups:**

- How does PinSage choose neighbours? (Random-walk visit counts, top-T neighbours, importance-weighted pooling.)
- Is LightGCN's gain real against well-tuned MF? (Debated; tuned matrix factorisation baselines are often close.)

**Red flags:**

- Cannot write the normalised adjacency.

#### Q13.13 — Evaluating a user embedding
`Level: Senior` · `Type: Concept` · `Time: ~15 min`

**Ask:** You have trained a new general-purpose user embedding. Five teams might consume it. How do you evaluate it before asking them to adopt it?

**Listen for:**

- Temporal split; intrinsic future-action recall at several horizons.
- Downstream evaluation in consumers' models; offline and online.
- Stability across retrains; compatibility.
- Slices: activity, tenure, region; fairness and sensitive-attribute probes.
- Pitfalls: leakage, sampled metrics.

<details markdown="1">
<summary>Model answer</summary>

1. **Intrinsic**: on a strict temporal split, embed users with history up to $T$ and measure recall@k and NDCG for actions in $(T,T+1\text{d}]$, $(T,T+7\text{d}]$, $(T,T+28\text{d}]$, over the full catalogue (not sampled negatives). Slice by user activity and tenure.
2. **Downstream**: for each consumer, add the embedding as a feature (or replace the old one) in a fixed version of their model and measure their metric (NE, recall). This is the actual product. Aim for at least two consumers before declaring success.
3. **Stability**: day-over-day cosine of each user's embedding when behaviour is unchanged, and top-k neighbour overlap. A model whose embeddings rotate wildly forces all consumers to retrain on every update.
4. **Probes**: linear probes for interpretable content attributes (topic interests) to sanity check; privacy probes for sensitive attributes (if protected attributes are predictable, document and decide with privacy and legal).
5. **Robustness**: performance with truncated histories (cold users), with missing feature groups.
6. **Online**: an A/B with one consumer that has a clean metric.

Pitfalls: features computed with future data (popularity counts over the full window), random splits, test users' futures leaking into training via in-batch items, comparing models with sampled metrics, and evaluating only on heavy users.

</details>

**Follow-ups:**

- What stability threshold would you set? (Negotiate with consumers; e.g. median cosine above 0.9 for users with unchanged behaviour.)
- How do you handle the consumers who see a regression? (Investigate slices; adapters; keep old version available during transition.)

**Red flags:**

- Only reports intrinsic recall.

#### Q13.14 — Sequence model wins offline, loses online
`Level: Senior` · `Type: Debugging` · `Time: ~15 min`

**Ask:** You replaced a pooled-history user feature with a transformer over the last 200 actions. Offline AUC rose by 1.2 points, a very large gain. Online, the A/B test is flat to slightly negative. Walk me through how you would find the cause.

**Listen for:**

- Suspicion that a gain that large is leakage until proven otherwise.
- Point-in-time correctness of the history: training sequences must contain only events before the impression.
- Training-serving skew in how the sequence is assembled (logging delay, deduplication, event types).
- Concrete diagnostic: log serving-time sequences and replay them through the model.
- Freshness: online sequences may be minutes or hours stale.

<details markdown="1">
<summary>Model answer</summary>

A 1.2-point AUC jump from a feature change is a red flag before it is a win. My working hypothesis is that the offline evaluation saw information that serving does not have. I check in this order.

**1. Label leakage through the sequence.** The training pipeline usually builds the sequence by joining the impression log with the user's action log. If the join uses the day's snapshot rather than the exact impression timestamp, the sequence contains the very click you are trying to predict, or actions that happened because of it (add-to-cart after the click). Test: for a sample of training rows, assert that every event in the sequence has timestamp strictly less than the impression timestamp. Also train a model with the last $k$ events removed; if the gain collapses when you drop just the most recent one or two, that is leakage.

**2. Assembly skew.** Offline sequences come from a cleaned warehouse table: deduplicated, bot-filtered, with late-arriving events backfilled. Online sequences come from a streaming store with different event types, different dedup and no backfill. Diagnostic: log the exact sequence the model received at serving for a day, then rebuild the same requests offline and diff. Measure per-request Jaccard overlap of item IDs and the distribution of sequence lengths. I have seen online sequences that were 40% shorter because a client event type was not wired into the stream.

**3. Freshness lag.** If the online feature store updates the sequence every few hours, the model never sees the last session, while offline it did. Quantify: distribution of (impression time minus newest event in sequence) offline versus online. Fix by training with a simulated lag equal to serving lag, or by making the stream real-time.

**4. Embedding version mismatch.** History item IDs are embedded with the table from the training checkpoint; if the serving side uses a different ID mapping or hashing salt, inputs are garbage but still produce plausible scores.

**5. Only then, real modelling issues.** Distribution shift between the logged policy and the new one, or the ranker improving AUC on head users where the metric was already saturated. Slice the online result by user activity level.

The fastest single test is the replay: score the logged online requests with both models offline and compute AUC against the online labels. If the advantage disappears on replayed data, it is skew or leakage, not modelling.

</details>

**Follow-ups:**

- How would you build point-in-time-correct sequence features at training time without a full event scan per row? (See [production ML systems](./22_production_ml_systems.md).)
- Why might AUC gain and online engagement legitimately diverge? (See [the online-offline gap](./21_evaluation_metrics_and_the_online_offline_gap.md).)
- How do you guard against this class of bug permanently?

**Red flags:**

- Jumping to hyperparameter tuning or a longer test.
- Not asking how the training sequence is joined to the label timestamp.
- Accepting a large offline gain without suspicion.

#### Q13.15 — Retraining breaks every downstream consumer
`Level: Senior` · `Type: Debugging | Design` · `Time: ~15 min`

**Ask:** Your team retrains the shared user-embedding model weekly. After this week's retrain, three downstream rankers that consume the embedding as a feature dropped 2-4% in online metrics, even though the new embedding is better on your own evaluation. Explain why and how you would make retrains safe.

**Listen for:**

- Embedding spaces are only defined up to rotation and other symmetries; a retrain produces a different coordinate system.
- Downstream models learned weights against the old coordinates.
- Fixes: co-ordinated retraining, backward-compatible training, alignment, or version pinning.
- Shadow scoring and staged rollout.

<details markdown="1">
<summary>Model answer</summary>

The embedding is better on our metric, which is a dot-product retrieval or contrastive metric. That metric is invariant to an orthogonal rotation $R$: if $u' = Ru$ and $v' = Rv$, then $u'^\top v' = u^\top v$. Random initialisation, data order and any architecture change mean the new model lands in an arbitrarily rotated (and partly reshuffled) space. Our metric does not care.

The downstream rankers do care. They ingest the 128 raw coordinates as features into an MLP or tree model whose weights were fit to the old coordinates. Dimension 17 used to mean roughly "likes sports"; now it means something else. The ranker sees a feature distribution shift, sometimes subtle enough that the per-feature means and variances look unchanged, which is why naive monitoring missed it. A 2-4% drop is typical.

Ways to make retrains safe, from cheapest to most robust:

1. **Version pinning.** Publish embeddings as `v_n` and keep `v_{n-1}` available. Consumers opt into a new version only when they retrain. Cost: double storage during migration windows and a contract to retire old versions.
2. **Post-hoc alignment.** Solve orthogonal Procrustes between old and new embeddings on a shared set of users:

$$
R^* = \arg\min_{R^\top R = I} \lVert U_{\text{new}} R - U_{\text{old}} \rVert_F ,
$$

with closed form $R^* = WZ^\top$ where $U_{\text{new}}^\top U_{\text{old}} = W \Sigma Z^\top$ is the SVD. This removes rotation but not genuine changes in what the model learned; it reduces damage, not eliminates it.

3. **Backward-compatible training.** Add a loss term that keeps new embeddings usable by the old item tower or the old classifier head, in the style of backward-compatible representation learning. The new user embedding must still score well against old item embeddings. This constrains improvement somewhat but lets consumers swap without retraining.
4. **Warm-start retrains** from the previous checkpoint rather than random init, which keeps the space far more stable week to week.
5. **Rollout discipline.** Before publishing, run every registered consumer in shadow with the new version and compare their prediction distributions and offline metrics. Gate the release on it.

For a shared platform, I combine warm starts, versioning with a deprecation window, and a consumer registry with automated shadow checks. Downstream drift between versions should be monitored with a stability metric, such as mean cosine similarity between a user's old and new aligned vectors, or nearest-neighbour overlap.

</details>

**Follow-ups:**

- Why does warm-starting not fully solve the problem over many months?
- How would you measure embedding stability for a single user? (See [representation learning](./27_self_supervised_and_representation_learning.md).)
- What changes if the consumer is an ANN index of item vectors rather than a ranker?

**Red flags:**

- Assuming better upstream metrics must transfer downstream.
- Not knowing that dot-product losses are rotation-invariant.
- Proposing that all consumers simply retrain every week, with no coordination cost.

#### Q13.16 — Adding a real-time action sequence to a ranker
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** Your feed ranker uses a daily batch user embedding and hundreds of aggregated features. Product wants the feed to react within a session: if a user engages with three gardening posts, the next refresh should show more gardening. Design the addition of a real-time action sequence to the ranker, in the spirit of Pinterest's TransAct.

**Listen for:**

- A short sequence of recent actions (with action type and time) read from a streaming store at request time.
- Candidate-aware encoding (early fusion of the candidate with each action, or target attention), not just a pooled recent-history vector.
- Keeping the batch embedding for long-term taste and combining both.
- Latency and cost: sequence length, candidate count, and what can be computed once per request.
- Training-serving consistency for the streamed events.

<details markdown="1">
<summary>Model answer</summary>

**Data path.** Write every user action (item ID, action type such as click, save, hide, dwell bucket, timestamp) to a low-latency store keyed by user, keeping the most recent $N$ actions, with $N$ around 100. At request time, read the list in one lookup. In training, rebuild the same list from logs with the same cut-off and delay as production, or offline gains will not transfer.

**Encoding.** For each action, build a token from the item embedding, an action-type embedding and a time-gap bucket. Make the encoder **candidate-aware**: TransAct concatenates the candidate's embedding to every action token before a small Transformer (early fusion), so the same history is read differently for a gardening candidate and a cooking one. A cheaper alternative is DIN-style target attention from the candidate over the action tokens. Pool the encoder output (for example, max-pooling plus the most recent few positions) into a vector for the ranker.

**Combining time scales.** Keep the daily batch embedding: it encodes stable taste over weeks, and the real-time branch encodes the current session. Feed both to the ranker. Users with no recent actions then fall back gracefully to the batch representation.

**Latency and cost.** With 500 candidates and 100 actions, early fusion means 500 encoder passes over 100 tokens. Keep the encoder small (one or two layers, width 64-128), batch all candidates of a request on the GPU together, and consider precomputing the parts that do not depend on the candidate. Measure p99 latency against the ranking budget.

**Measuring success.** Beyond the overall online metric, look at within-session responsiveness: the change in engagement on the refresh after a burst of interest, and diversity, because a real-time branch can over-react and collapse the feed onto one topic. Add a cap or decay if it does.

</details>

**Follow-ups:**

- Why not just retrain the batch embedding hourly? *(Hourly is still too slow for within-session reactions, and retraining cost scales with users, not with active sessions.)*
- How do negative actions such as "hide" enter the model? *(As action-type tokens; the model learns that hiding gardening content should reduce gardening scores, which a positives-only history cannot express.)*
- What happens if the streaming store is down? *(Fall back to the batch branch with an empty sequence, which the model must have seen in training via dropout of the real-time branch.)*

**Red flags:**

- Training on sequences built differently from serving.
- Replacing the long-term embedding instead of complementing it.

#### Q13.17 — Wukong versus DCN: scaling feature interactions
`Level: Senior` · `Type: Concept` · `Time: ~15 min`

**Ask:** Explain how a Wukong layer is built and why stacking layers captures higher-order feature interactions. How does that differ from DCN-v2, and why does Meta's paper claim Wukong scales where earlier architectures plateau?

**Listen for:**

- The two blocks: a Factorization Machine Block for pairwise interactions between embeddings and a Linear Compression Block that recombines them.
- Interaction order roughly doubling per layer, reaching order $2^l$ after $l$ layers.
- DCN-v2's cross layers raising the interaction order by one per layer in a polynomial over input features.
- The scaling argument: dense compute per example can grow smoothly with depth and width, unlike embedding-table growth.

<details markdown="1">
<summary>Model answer</summary>

**What a Wukong layer does.** The input is a set of $n$ feature embeddings, each of dimension $d$ (one per categorical or dense feature). A layer has two parallel blocks:

- The **Factorization Machine Block (FMB)** computes interactions between all pairs of embeddings, in the spirit of an FM: essentially the matrix of dot products $X X^\top$ (often with a learned projection to keep cost manageable), which is then flattened and passed through an MLP to produce a new set of embeddings.
- The **Linear Compression Block (LCB)** linearly recombines the input embeddings into a new set, preserving lower-order information.

The two outputs are concatenated into the next layer's set of embeddings, with a residual connection and layer normalisation.

**Why the order doubles.** If the inputs to a layer already contain interactions of order up to $k$, multiplying pairs of them in the FMB produces interactions up to order $2k$. Starting from first-order features, after $l$ layers the model can represent interactions up to order $2^l$: four layers reach 16-way combinations. The LCB keeps lower-order terms available so the model is not forced to use only high orders.

**DCN-v2 by contrast.** A cross layer computes $x_{l+1} = x_0 \odot (W_l x_l + b_l) + x_l$, multiplying by the original input $x_0$ each time, so the polynomial degree grows by one per layer: $l$ layers reach order $l + 1$. Reaching very high orders needs many layers, and in practice DCN-style models stop improving when made much larger.

**The scaling claim.** Wukong's authors trained models across more than two orders of magnitude of compute and reported that quality kept improving roughly as a power law, while DCN-v2, AutoInt and similar architectures plateaued. The practical importance is that recommendation teams could spend extra compute on *dense* model capacity with a predictable return, rather than only growing embedding tables.

</details>

**Follow-ups:**

- Is higher interaction order always useful? *(No; many useful interactions are low-order, and high-order ones overfit without enough data; the LCB and regularisation matter.)*
- What does scaling Wukong cost at serving time? *(Dense FLOPs per candidate grow with depth and width, so ranking hundreds of candidates per request may need GPU serving or distillation into a smaller model.)*
- How would you test the scaling claim on your own data? *(Train three or four sizes under fixed data and compute-matched schedules, fit loss against compute, and confirm the trend online for at least two sizes.)*

**Red flags:**

- Confusing parameter count in embedding tables with dense model capacity.
- Treating an offline scaling curve as proof of online gains.

### Staff

#### Q13.18 — Precomputed versus online user towers
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Your two-tower retrieval serves 300k QPS. The user tower is a 4-layer Transformer over the last 500 events. Should you compute it at request time, precompute it, or something in between? Show the numbers.

**Listen for:**

- FLOP estimate per request and fleet-level cost.
- Freshness value measured, not assumed.
- Incremental computation: KV cache of history, append new events.
- Hybrid: batch long-term plus small online short-term.
- Failure modes: cache staleness, fallback, consistency with training.

<details markdown="1">
<summary>Model answer</summary>

Compute: per layer about $12Ld^2+2L^2d$ MACs. With $L=500$, $d=256$, 4 layers: $\approx 2.1\times10^9$ MACs, about 4 GFLOPs per request. At 300k QPS: $1.2\times10^{15}$ FLOP/s. With GPUs delivering perhaps 100 to 200 TFLOP/s effective on small-batch inference, that is roughly 6 to 12 GPUs of pure compute at perfect utilisation, realistically several tens with batching inefficiency and headroom. Not crazy, but not free; on CPU it is prohibitive.

Value of freshness: measure it. Compute recall for embeddings with staleness 0, 1 min, 10 min, 1 h, 1 day on logged requests. Typically the curve is steep in the first minutes for active sessions (feed, short video), flat for others.

Options:

1. **Request-time**: freshest, costs as above, adds latency (2 to 5 ms GPU).
2. **Precomputed daily**: cheapest; staleness kills in-session adaptation.
3. **Event-triggered recompute**: recompute after each user event via a stream (only active users, about events-per-second times cost), store; request reads the latest. Cost scales with events, not requests; if users make 1 event per 3 requests, it is cheaper and nearly fresh.
4. **Incremental with KV cache**: store the Transformer's per-layer keys and values for the history; a new event requires computing only the new token's states and attention over the cache: $O(Ld)$ per layer instead of $O(L^2d+Ld^2)$ for the full sequence. Memory per user: $2\times4\times500\times256\times2$ bytes $\approx$ 2 MB in fp16: too large for all users, viable for active users in a cache tier. Positional encoding must be relative or the sequence must be append-only.
5. **Hybrid**: daily long-term embedding plus a 1-layer request-time encoder over the last 50 events: about 1% of the compute, captures most of the freshness.

My recommendation absent measurements: hybrid, with event-triggered recompute for the heavy tower for active users. Whatever you choose, the training pipeline must reproduce exactly what serving sees (same staleness distribution), or the model is trained on fresher inputs than it gets.

</details>

**Follow-ups:**

- What is your fallback when the user tower service times out? (Cached last embedding, then the long-term embedding, then a context-only tower.)
- How do you simulate serving staleness in training? (Compute training features with the same lag distribution as serving.)

**Red flags:**

- No numbers.
- Assumes fresher is always worth it.

#### Q13.19 — Scaling sequence length
`Level: Staff` · `Type: Math | Design` · `Time: ~15 min`

**Ask:** Offline, going from 200 to 2,000 events improved recall by 3% and NE of the ranker by 0.4%. Product wants 20,000. Lay out the costs and the architecture choices.

**Listen for:**

- Quadratic attention cost, memory, storage and IO.
- Diminishing returns analysis by user segment; evaluate before building.
- Options: retrieval over history, hierarchical compression, linear attention, clustering, caching, offline precompute.
- Training cost: long-sequence batches, stochastic length, packing.

<details markdown="1">
<summary>Model answer</summary>

Costs at $d=256$: attention term $2L^2d$ per layer goes from $2\times10^{7}$ (L=200) to $2\times10^{9}$ (L=2k) to $2\times10^{11}$ (L=20k) MACs per layer: 100x more than 2k. Projection term $12Ld^2$ grows linearly: $1.6\times10^{10}$ at 20k. Memory for attention matrices without fused kernels: $L^2$ per head, 400M entries at 20k. Storage: 20k events at 16 to 32 bytes is 320 to 640 KB per user; with a billion users, hundreds of TB, and each request must read it.

Before building, check where the gain comes from: the 3% from 200 to 2k is probably concentrated in heavy users whose histories exceed 200. Only users with more than 2k events can benefit from 20k; measure their traffic share and the slope of gains (log-length vs metric). Often the curve is concave.

Architecture options:

1. **Retrieval over history** per request or per target (SIM, ETA, TWIN): keep the last 200 to 500 with full attention plus top-K retrieved old events. Cost nearly independent of $L$.
2. **Hierarchical**: encode sessions offline into session embeddings (e.g. 20k events become 1k sessions), then attend over sessions online.
3. **Offline long-history encoding**: daily batch Transformer with flash attention over 20k events (affordable once per user per day), producing a long-term embedding or $K$ interest vectors consumed online.
4. **Efficient attention**: linear or kernelised attention, or local plus global patterns. In my experience, quality versus softmax attention is the risk; test.
5. **Training**: stochastic length sampling (train most steps on shorter subsequences, as HSTU does), sequence packing, and activation checkpointing.

Recommendation: options 1 plus 3, since they control serving cost; measure the marginal gain at each step.

</details>

**Follow-ups:**

- How do you avoid the long-term module dominating and harming freshness? (Gating and dropout; separate short-term path always present.)
- What happens to training data volume? (Per-example size grows 10x; IO-bound pipelines; precompute and cache history slices.)

**Red flags:**

- Proposes full self-attention at 20k online per request without a cost estimate.

#### Q13.20 — A shared user-embedding platform
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** You are asked to provide a user embedding as a service for ten consumer teams. Design the versioning, refresh, compatibility and SLAs.

**Listen for:**

- Versioned artefacts; consumers pin versions; parallel availability during migration.
- Backward compatibility: alignment (orthogonal Procrustes), or compatible training (backward-compatible losses), or adapters.
- Refresh cadence, freshness SLOs, missing-user fallbacks.
- Point-in-time snapshots for training; leakage prevention.
- Ownership, monitoring, deprecation policy; privacy compliance.

<details markdown="1">
<summary>Model answer</summary>

Artefacts: `user_emb/vN/date=YYYY-MM-DD` daily snapshots, plus a real-time variant if offered. Each version has a model card: training data window, objective, dimensions, known weaknesses, evaluation results by slice.

Compatibility: a consumer model trained on $v_N$ breaks if $v_{N+1}$ lives in a different coordinate system. Options:

1. **Pinning**: consumers pin a version; the platform serves $v_N$ and $v_{N+1}$ in parallel for a migration window (e.g. 90 days). Simple, costs storage and compute.
2. **Alignment**: learn a linear map (orthogonal Procrustes on a set of users) from $v_{N+1}$ to $v_N$ space; approximate.
3. **Backward-compatible training**: add a loss term so that new embeddings work with the old item embeddings or old consumer heads (the "compatible representation" idea), at some quality cost.
4. Even daily retrains of the same version cause drift; use warm-starting and stability metrics, or freeze the model and only refresh inputs.

Training data for consumers: provide point-in-time snapshots so a consumer training on events from day $D$ joins embeddings from day $D-1$ as served. Never let them join "latest".

SLAs: freshness (snapshot available by 06:00 UTC daily; real-time p99 lag under 60 s), coverage (percentage of active users with an embedding), fallback embedding for missing users, latency for online fetch (p99 under 5 ms), and quality monitors (distribution drift, stability).

Governance: consumers are registered (needed for deprecations and privacy reviews); deletion propagates (embeddings for deleted users removed within the policy window, snapshots too); purpose limitation (some consumers may not be allowed to use embeddings trained on certain signals). Deprecation: announce, dual-serve, measure adoption, remove.

</details>

**Follow-ups:**

- How do you decide whether a new version is good enough to publish? (Intrinsic plus at least two consumers' offline evaluations; no consumer regresses beyond threshold.)
- Who pays for the compute? (Chargeback or central budget; a real Staff-level question.)

**Red flags:**

- Overwrites the embedding table in place with each retrain.

#### Q13.21 — Implement a causal sequential recommender
`Level: Staff` · `Type: Coding` · `Time: ~25 min`

**Ask:** Implement in PyTorch a SASRec-style causal Transformer user model and a sampled softmax loss with logQ correction and accidental-hit masking. Explain your padding scheme.

**Listen for:**

- Correct causal mask, positional embeddings, padding handling without NaNs.
- Loss at every position; ignore pad targets.
- Shared negatives across batch, logQ subtraction, masking accidental hits.
- Awareness of shapes and memory; tying item embeddings.

<details markdown="1">
<summary>Model answer</summary>

Right-padding with a causal mask means real tokens never attend to padding (padding sits after them), and no attention row is fully masked, so no NaNs. Padded target positions are dropped from the loss.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SASRec(nn.Module):
    def __init__(self, n_items: int, d: int = 64, n_layers: int = 2, n_heads: int = 2,
                 max_len: int = 200, dropout: float = 0.2):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)   # 0 = pad
        self.pos_emb = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: [B, L] item ids, right-padded with 0
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        h = self.drop(self.item_emb(seq) + self.pos_emb(pos))
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), diagonal=1)
        h = self.encoder(h, mask=causal)
        return self.norm(h)                                            # [B, L, d]

def sampled_softmax_loss(model: SASRec, h: torch.Tensor, targets: torch.Tensor,
                         log_q: torch.Tensor, num_neg: int = 1024) -> torch.Tensor:
    """h: [B, L, d] states; targets: [B, L] next items (0 = pad);
    log_q: [n_items + 1] log sampling probabilities, log_q[0] = -inf."""
    valid = targets > 0
    h, t = h[valid], targets[valid]                                    # [N, d], [N]
    neg = torch.multinomial(log_q.exp(), num_neg, replacement=True)    # shared negatives [M]
    W = model.item_emb.weight
    pos_logit = (h * W[t]).sum(-1, keepdim=True) - log_q[t].unsqueeze(1)          # [N, 1]
    neg_logit = h @ W[neg].T - log_q[neg].unsqueeze(0)                             # [N, M]
    neg_logit = neg_logit.masked_fill(neg.unsqueeze(0) == t.unsqueeze(1), float("-inf"))
    logits = torch.cat([pos_logit, neg_logit], dim=1)
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)

# Usage sketch
n_items = 100_000
model = SASRec(n_items)
counts = torch.ones(n_items + 1); counts[0] = 0                         # replace with item frequencies
log_q = torch.log(counts / counts.sum())
seq = torch.randint(1, n_items + 1, (32, 50))
inputs, targets = seq[:, :-1], seq[:, 1:]
loss = sampled_softmax_loss(model, model(inputs), targets, log_q)
loss.backward()
```

Notes: item embeddings are tied between input and output, standard for SASRec. Sampling from frequency-based $Q$ approximates popularity-weighted in-batch negatives; with uniform $Q$ the correction is a constant and can be dropped. For serving, the last valid position's state is the user embedding for ANN retrieval. Real systems add action types, time-gap embeddings and side features to the input tokens.

</details>

**Follow-ups:**

- How would you support left-truncation to the most recent 200 events with right padding? (Truncate before padding; positions index from the start of the kept window, or use relative positions.)
- How do you make serving incremental? (Cache per-layer keys and values; requires relative or stable positional scheme.)

**Red flags:**

- Key-padding masks that create fully masked rows and NaNs, with no awareness.
- Loss computed on pad positions.

#### Q13.22 — Item IDs versus semantic IDs as sequence tokens
`Level: Staff` · `Type: Design | Trade-off` · `Time: ~20 min`

**Ask:** Your sequential user model tokenises history as raw item IDs with a 500M-row embedding table. Catalogue churn is high: 20% of items are new each week. A team proposes replacing raw IDs with semantic IDs (a short code of 3-4 tokens per item, learned by residual quantisation of content embeddings). Lay out the trade-offs and how you would decide.

**Listen for:**

- Memory: 500M rows times dimension versus a few thousand codebook entries.
- Cold start: new items get meaningful tokens immediately.
- Loss of memorisation: items sharing a code collide; head items lose their unique identity.
- Hybrid designs: semantic ID plus hashed ID, or ID for head items only.
- Sequence length grows by the code length, raising attention cost.
- Evaluation sliced by item age and popularity.

<details markdown="1">
<summary>Model answer</summary>

Start with the economics. A 500M-row table at 128 dimensions in fp32 is $500\text{M} \times 128 \times 4 \approx 256$ GB, before optimiser state (Adam triples it). It must be sharded across hosts and its rows for new items are random until they collect interactions. With 20% weekly churn, a large slice of any user's recent history consists of items whose embeddings are barely trained. That is exactly the recent signal a sequence model is supposed to exploit.

Semantic IDs, as used in TIGER-style generative retrieval and in several 2024-2025 production recommenders, encode each item as a tuple like $(c_1, c_2, c_3)$ from an RQ-VAE over content embeddings, with codebooks of, say, 256 entries each. The vocabulary is $3 \times 256$ tokens, a rounding error in memory. A new item's code is computed from its content at publish time, so it shares statistical strength with similar items on day zero.

What you lose:

- **Memorisation.** Two items with the same code are indistinguishable. With $256^3 \approx 16.7$M codes and 500M items, collisions are guaranteed. Head items, where the ID embedding captured idiosyncratic collaborative signal that content does not explain, get worse. Expect head-item metrics to drop unless you compensate.
- **Content-collaborative mismatch.** Codes come from content; user behaviour often clusters differently (two visually similar products at different price points). Training the quantiser on embeddings that already mix collaborative signal helps.
- **Sequence length.** Each history item becomes 3-4 tokens, so $L=200$ becomes 600-800 tokens and self-attention cost grows roughly 9-16x. You can sum the code embeddings into one vector per item instead, which keeps length fixed.
- **Code instability.** Retraining the quantiser reassigns codes; the downstream model must be retrained in lockstep.

The design I would actually ship is a hybrid. Represent each item as the sum of its semantic-ID token embeddings plus a hashed ID embedding from a much smaller table (say 20-50M rows, with collisions tolerated). Head items get memorisation through the hash; tail and new items fall back on semantic codes. This mirrors what several large platforms reported in 2024: semantic IDs improved generalisation and tail performance, while pure-semantic models regressed on head items.

How to decide: run an offline comparison sliced by item age (under 1 day, 1-7 days, older) and by popularity decile, plus the memory and training-throughput deltas. Ship if new and tail items improve materially and head items stay within a tolerance agreed with the product owner. Then confirm online, watching catalogue coverage and new-item exposure alongside engagement.

</details>

**Follow-ups:**

- How does RQ-VAE produce hierarchical codes and why does hierarchy matter for generative retrieval? (See [generative retrieval](./09_generative_retrieval.md).)
- How would you handle the collision of two popular items on the same code?
- What does semantic ID tokenisation do to privacy or unlearning requirements?

**Red flags:**

- Claiming semantic IDs are strictly better with no head-item cost.
- Ignoring the sequence-length blow-up.
- No plan to slice evaluation by item freshness.

#### Q13.23 — Every user gets the same recommendations
`Level: Staff` · `Type: Debugging` · `Time: ~20 min`

**Ask:** Product reports that home-feed retrieval feels "the same for everyone". You check: the average pairwise cosine similarity between user embeddings is 0.93, and the top-100 retrieved items overlap 70% across random user pairs. Recall@100 on your offline set is still reasonable. Diagnose and fix.

**Listen for:**

- Dimensional collapse: embeddings occupy a low-rank subspace dominated by a popularity direction.
- Sampled softmax with in-batch negatives over-samples popular items; without logQ correction, the model learns popularity.
- Offline recall dominated by head items hides the problem.
- Diagnostics: singular value spectrum, effective rank, per-user novelty.
- Fixes: logQ correction, mixed negatives, removing the mean direction, regularisers for uniformity, temperature tuning.

<details markdown="1">
<summary>Model answer</summary>

Mean cosine 0.93 means the user vectors all point roughly the same way. Under dot-product retrieval, the shared direction acts as a global popularity score, so everyone retrieves the same head items. Offline recall stays fine because the evaluation set is itself dominated by popular items, and predicting popular items is a strong baseline.

**Diagnostics.**

1. Stack a sample of user embeddings into $U \in \mathbb{R}^{n \times d}$, centre it and compute singular values. Compute effective rank, for example

$$
r_{\text{eff}} = \exp\Big(-\sum_k p_k \log p_k\Big), \quad p_k = \frac{\sigma_k}{\sum_j \sigma_j} .
$$

A healthy 128-d tower might have effective rank of 40-80; a collapsed one sits in single digits. Also check the norm of the mean vector relative to average vector norm; a large ratio confirms a dominant shared direction.

2. Project the mean user vector onto item embeddings and correlate with item log-popularity. A correlation above 0.8 says the model encodes popularity in the user side.
3. Slice offline recall by item popularity decile. Expect recall on the tail to be near zero.

**Likely causes.**

- **In-batch negatives without logQ correction.** Popular items appear as negatives far more often than uniform sampling would imply, but they also appear as positives far more often; without subtracting $\log q(i)$ from the logit, the model learns to score by popularity. See the sampled softmax treatment in [bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md).
- **Temperature too high**, which weakens the push between negatives and encourages a uniform solution.
- **User features dominated by global or popularity features** (country, device), with history features undertrained or dropped by a bad join. Check feature importance by ablation.
- **Too few interaction features for most users**, so the tower falls back to a prior.

**Fixes, in the order I would try them.**

1. Add logQ correction with streaming frequency estimates. This alone often restores diversity.
2. Mix in uniformly sampled negatives alongside in-batch ones, so tail items are pushed away correctly.
3. Tune temperature down and add a uniformity or decorrelation regulariser (penalising off-diagonal covariance of the embedding batch).
4. At serving, subtract a fraction of the mean direction from user vectors as a stopgap, and validate online.
5. Change the evaluation: report recall by popularity bucket, catalogue coverage, and personalisation (one minus mean pairwise overlap of top-K lists). Add them to the launch gate so collapse cannot return silently.

</details>

**Follow-ups:**

- Why can a collapsed model still win an A/B test on short-term clicks?
- How does effective rank relate to embedding dimension choice?
- How would you detect collapse automatically in a weekly retrain pipeline?

**Red flags:**

- Calling it a diversity problem and proposing only a re-ranking diversity layer.
- No spectral or popularity-correlation diagnostic.
- Trusting aggregate recall as evidence the model is healthy.

#### Q13.24 — Serving cost of a generative ranker
`Level: Staff` · `Type: Math` · `Time: ~20 min`

**Ask:** You want to serve an HSTU-style ranker: 8 layers, width $d = 512$, user histories of 4,096 events, 1,000 candidates per request, 20,000 requests per second. Estimate the compute per request for (a) a naive design that scores each candidate with its own forward pass over the history, (b) an amortised design that encodes the history once and appends the candidates, and (c) a design that also caches each user's encoded history between requests. Assume a GPU sustains about $4 \times 10^{14}$ FLOPs per second. What does caching cost in memory?

**Listen for:**

- A per-token cost from parameter count (about $2 \times 12 d^2$ FLOPs per layer) plus attention cost that grows with history length.
- Recognising that the naive design is off by three orders of magnitude, and that amortisation is a prerequisite.
- Incremental caching reducing history cost to the number of new events.
- The KV-cache memory calculation, and the conclusion that only active users can be cached.

<details markdown="1">
<summary>Model answer</summary>

**Per-token cost.** A Transformer layer has about $12 d^2$ parameters (attention projections plus a 4x MLP), and each parameter costs 2 FLOPs per token, so projections and MLP cost $2 \times 12 \times 512^2 \times 8 \approx 5.0 \times 10^7$ FLOPs per token across 8 layers. Attention adds about $4 L d$ FLOPs per token per layer for scores and the weighted sum over $L$ positions.

**History encoding, once.** Projections: $5.0 \times 10^7 \times 4{,}096 \approx 2.1 \times 10^{11}$. Attention over the full history (an upper bound that ignores causal masking): $4 L^2 d \times 8 \approx 2.7 \times 10^{11}$. Total about $4.8 \times 10^{11}$ FLOPs.

**(a) Naive.** Repeating that for each of 1,000 candidates gives $4.8 \times 10^{14}$ FLOPs per request, or about $10^{19}$ FLOPs per second at 20,000 requests per second: roughly 24,000 GPUs. Not viable.

**(b) Amortised, as in M-FALCON.** Encode the history once ($4.8 \times 10^{11}$), then process the 1,000 candidates as extra tokens that attend to the history but not to each other. Each candidate costs about $5.0 \times 10^7 + 4 \times 4{,}096 \times 512 \times 8 \approx 1.2 \times 10^8$ FLOPs, so $1.2 \times 10^{11}$ for all of them. Total about $6 \times 10^{11}$ per request, about 30 GPUs at this traffic.

**(c) Cached history.** If a returning user added only 20 events since the last request, encoding just those costs about $20 \times 1.2 \times 10^8 \approx 2.4 \times 10^9$ FLOPs, and the request is dominated by the candidates: about $1.2 \times 10^{11}$, roughly 6 GPUs.

**The memory catch.** Caching means storing the keys and values for every history token: $2 \times d \times 2$ bytes in bf16 per layer, times 8 layers, is about 16 KB per token, so 64 MiB for one user's 4,096-event history. Ten million cached users would need about 670 TB. In practice you cache only users active in the current session, with a short time-to-live, compress older history (as TWIN-V2 and LONGER do), and accept full re-encoding for users returning after a long gap.

**What a Staff answer concludes.** Amortisation is mandatory; caching is a further 5x but is a memory-system design problem; and history length is the main cost lever, so sequence compression and retrieval of relevant history are worth more than micro-optimising kernels.

</details>

**Follow-ups:**

- How does causal masking change the history estimate? *(It roughly halves the attention term; the conclusion does not change.)*
- Where else could you cut cost? *(A smaller pre-ranking model to reduce candidates from 1,000 to 200; lower precision such as FP8; shorter histories with relevance-based retrieval.)*
- What breaks when you ship a new model version? *(Every cached state is invalid; plan a warm-up period or version-keyed caches.)*

**Red flags:**

- Estimating cost per request without separating history and candidate costs.
- Proposing to cache every user's full KV state without computing the memory.

#### Q13.25 — Designing a scaling-law study for your recommender
`Level: Staff` · `Type: Design` · `Time: ~20 min`

**Ask:** Leadership has read the HSTU and Wukong papers and asks whether your ranking model would improve predictably with more compute. Design a study that answers this for your own system within one quarter, and explain how its results would inform next year's GPU budget.

**Listen for:**

- A defined family of models varying width and depth, trained on the same data with schedules matched to compute.
- Measuring a stable offline metric (held-out log loss or normalised entropy) on a fixed temporal test set, then fitting loss against compute.
- Controlling confounders: data volume, repeated epochs, learning-rate tuning per size, embedding-table versus dense parameters.
- Confirming with online tests for at least two sizes and including serving cost.
- Turning the curve into a cost per unit of metric gain for budgeting.

<details markdown="1">
<summary>Model answer</summary>

**Question to answer.** Does quality keep improving with dense compute in *our* model family, at what rate, and is the improvement worth its training and serving cost?

**Model family.** Choose one architecture (for example the current ranker with its interaction module made deeper and wider, or a Wukong-style stack) and define four or five sizes spanning about 30-100x in dense compute per example. Hold the embedding tables fixed so that the study isolates dense capacity.

**Training protocol.** Same training data and the same number of examples for every size, so that differences come from capacity rather than data. Tune the learning rate per size on a small sweep, because a badly tuned large model looks like a plateau. Avoid repeating epochs differently across sizes. Use a fixed temporal test set (for example the week after training ends).

**Measurement.** Record held-out normalised entropy (log loss divided by the entropy of the base rate) and training FLOPs. Fit a power law of the form $\text{NE}(C) \approx a \cdot C^{-\alpha} + b$, where $C$ is compute and $b$ is the irreducible floor. A clear power law with a meaningful exponent is evidence of scaling; a flattening curve suggests the architecture or the data, not compute, is the bottleneck.

**Online confirmation.** Run online tests for the current size and one or two larger sizes. Offline NE gains do not convert one-to-one into engagement, so you need the conversion rate from offline gain to online gain for this product.

**Budget translation.** Combine three numbers: offline gain per doubling of compute, the online gain per unit of offline gain, and the cost per doubling (training GPUs plus serving GPUs, which usually dominate for rankers). The output is a cost per unit of online metric for each step up in size, which leadership can compare with other investments.

**Typical pitfalls.** Comparing models trained for different numbers of steps; counting embedding parameters as "model size"; testing on a random split; and ignoring that serving cost grows with candidates per request.

</details>

**Follow-ups:**

- The curve flattens after the second size. What do you conclude? *(Check tuning and data first; if it holds, the model family is data- or feature-limited, so invest there or change architecture.)*
- Training data grows 20% per year. How does that affect the plan? *(Scaling laws involve both model size and data; a compute-optimal plan grows both, and the study should include at least two data sizes.)*

**Red flags:**

- Running only one larger model and calling it a scaling law.
- Ignoring serving cost in the budget recommendation.

### Principal

#### Q13.26 — Betting on generative recommenders
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Your org runs a classical stack: two-tower retrieval, a DLRM-style ranker with hundreds of hand-crafted features, and separate user embeddings. A team proposes migrating to an HSTU-style generative recommender over raw action sequences. How do you evaluate and stage this bet?

**Listen for:**

- What the paradigm changes: unified sequence, fewer features, scaling with compute, GPU serving, amortised candidate scoring.
- Evidence and its limits; reproducing scaling curves on own data.
- Costs: hardware, latency, migration of features and teams, training infrastructure.
- Staging: start where sequences are rich (retrieval or a single surface), keep classical as fallback, kill criteria.
- Organisational implications: feature teams, platform teams, skills.

<details markdown="1">
<summary>Model answer</summary>

What changes: the user is modelled as a long stream of (item, action, time) tokens; retrieval and ranking become sequence prediction tasks over that stream; many hand-engineered features (counters, crosses) are dropped in favour of the model learning them from raw sequences; quality scales with compute in a way classical DLRMs did not; serving moves to GPUs with candidate batching and cached sequence computation.

Evidence: HSTU reported power-law scaling over about three orders of magnitude of training compute and production gains at a very large company. Limits: few independent replications at that scale, results depend on data richness (dense engagement streams), and costs are substantial.

Evaluation plan:

1. **Data audit**: do we have long, rich, clean action sequences across surfaces? If users have 20 actions a month, the paradigm's advantage is small.
2. **Scaling probe** (one quarter, a small team): train 3 model sizes on our data for retrieval on one surface; plot offline metric versus compute; compare against the classical stack at matched serving cost.
3. **Cost model**: GPU serving fleet for target QPS with amortised candidate scoring; compare with the current fleet. Include training cluster needs.
4. **Staging**: (a) ship as an additional retrieval source (lowest risk, measurable via recall contribution), (b) use its user state as features in the existing ranker, (c) replace the ranker on one surface, (d) expand. Each stage has explicit go/no-go metrics and a fallback.

Organisational: feature-engineering teams' roles shift to sequence data quality, new action types and content understanding; the platform team needs GPU serving and long-sequence training expertise; leadership must accept a multi-quarter investment with intermediate wins. Kill criteria: scaling exponent on our data too flat to justify serving cost at the next size, or stage (b) not beating the current user embedding.

</details>

**Follow-ups:**

- How do you keep the hand-crafted feature knowledge? (As auxiliary inputs or distillation targets during transition.)
- What would make you go faster? (Strong stage-a results and a hardware refresh cycle that favours GPUs anyway.)

**Red flags:**

- All-or-nothing migration.
- Dismisses the paradigm without evaluating.

#### Q13.27 — Privacy-preserving user modeling
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** New regulation and company policy require purpose limitation, consent-gated use of certain signals, deletion within 30 days including derived data, and minimisation. Your user embeddings feed dozens of models. Design the technical strategy and tell me what you would give up.

**Listen for:**

- Lineage: which signals feed which embeddings feed which models; consent-aware pipelines.
- Deletion propagation to derived embeddings and snapshots; retraining or unlearning policy for models.
- Purpose-scoped embeddings rather than one universal embedding.
- Minimisation and retention windows; on-device or federated options; DP where warranted.
- Honest trade-offs and quality cost; partnership with legal.

<details markdown="1">
<summary>Model answer</summary>

Architecture:

1. **Signal inventory and lineage**: every input signal is tagged with its legal basis and allowed purposes; lineage tracking maps signals to embeddings to consumer models. Without lineage you cannot answer "which models used this user's data for this purpose".
2. **Purpose-scoped embeddings**: instead of one universal embedding, a small number of embeddings each trained only on signals allowed for its purpose (e.g. content recommendation versus ads), with access control on consumption. Costs some quality and duplication; buys compliance and simplicity of audits.
3. **Consent-aware feature computation**: inputs filtered by the user's consent state at computation time; when consent changes, the user's embedding is recomputed from allowed signals.
4. **Deletion**: deleting a user removes raw events, recomputes or deletes their embeddings, and purges snapshots within 30 days (snapshot retention must be shorter than the deletion window or support deletion). For trained model weights, policy usually accepts that aggregate models trained on many users need not be retrained immediately, but per-user parameters (ID embeddings) must be deleted; periodic full retrains on retained data bound how long deleted data influences models. Machine unlearning research is promising but not something I would rely on as the primary mechanism today.
5. **Minimisation**: retention windows on raw sequences (e.g. 12 to 24 months), feature-level justification, coarsening (location to city level).
6. **Technical privacy**: DP training for embeddings built on sensitive signals; aggregation thresholds for cohort features; on-device personalisation for the most sensitive signals, with federated updates of a small user component.
7. **Audits**: probing embeddings for protected attributes; documented outcomes.

What I would give up: some quality from purpose separation and shorter retention, some freshness in recomputation, and engineering velocity from governance. I would quantify each with experiments and present them to leadership as a deliberate trade, not hide them.

</details>

**Follow-ups:**

- How do you test that deletion actually propagated? (Canary users with synthetic data, end-to-end audits.)
- When would you choose federated learning? (When signals cannot leave the device by policy and the model component is small.)

**Red flags:**

- "Hash the user ID" as a privacy strategy.
- No lineage.

#### Q13.28 — One foundation user model or many
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** Search, feed, ads and notifications each train their own user models. Leadership asks whether to consolidate into one foundation user model. Make a recommendation and a plan.

**Listen for:**

- Benefits: shared data and compute, transfer to small surfaces, consistency, less duplication.
- Costs: coupling, slower iteration, negative transfer, single point of failure, purpose limitation conflicts.
- Middle path: shared backbone plus surface-specific heads or adapters; shared sequence data platform.
- Governance, release cadence, evaluation contracts, funding.
- Evidence-driven plan with pilots.

<details markdown="1">
<summary>Model answer</summary>

Recommendation: consolidate the data and the backbone, not the decisions. Build a shared user-sequence data platform (unified, point-in-time correct action streams across surfaces, with consent and purpose tags) and a shared pretrained sequence backbone that surfaces adapt with their own heads, adapters or fine-tuning. Keep surface-specific models where objectives and latency differ.

Why not a single model for everything: surfaces have different objectives and horizons (notifications care about days, feed about the next minute), different latency budgets, different legal purposes (ads may not use some signals), and a single release train slows everyone and couples failures. Negative transfer between surfaces is real.

Why not status quo: four teams duplicate expensive long-sequence training, small surfaces lack data to train good models, and the user experience is inconsistent (search ignores what feed learned an hour ago).

Plan:

1. Quarter 1: build the shared sequence data platform; it is valuable even if the backbone fails.
2. Quarter 2: train a backbone; evaluate as features in two surfaces' models (one large, one small). Success: the small surface gains significantly; the large one is neutral or positive.
3. Quarter 3 onwards: adapter-based adoption; surfaces keep their own heads; release cadence agreed (e.g. monthly backbone, versioned, with dual-serving).
4. Governance: a backbone team with an evaluation contract (no registered consumer regresses), consumer council, central funding with usage reporting.

Kill or reshape criteria: if large surfaces see no gain and small ones only marginal, keep the data platform and drop the backbone.

</details>

**Follow-ups:**

- What happens when ads cannot legally use a signal the backbone was trained on? (Purpose-specific backbone variant or masked training; lineage decides.)
- How do you avoid the backbone team becoming a bottleneck? (Self-serve adapters, clear SLAs, consumers can fork in emergencies.)

**Red flags:**

- Answers "yes, one model" or "no" without trade-offs or a staged plan.

#### Q13.29 — Where the next 10x of user-model compute goes
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Leadership will fund a 10x increase in training and serving compute for user modelling over two years. The candidates are: longer histories (from 1k to 100k events), deeper sequence models (HSTU-style scaling of layers and width), bigger embedding tables, or more frequent retraining. How do you allocate it, and how do you justify the allocation to a CFO who will ask what each dollar buys?

**Listen for:**

- Recognition that embedding-table scale and dense compute scale differently; table growth has shown diminishing returns.
- Evidence from 2024-2025 work (HSTU, Wukong and others) that dense sequence-model compute follows power-law gains where tables did not.
- Running small-scale scaling experiments to fit local curves before committing.
- Serving cost, not training cost, as the binding constraint.
- Staged commitment with kill criteria.

<details markdown="1">
<summary>Model answer</summary>

My first move is to refuse to allocate from intuition. Each option has a different marginal return curve, and we can measure the local slope cheaply.

**What the evidence says.** For a decade, recommender quality grew mostly by growing sparse embedding tables. Returns flattened: doubling a trillion-parameter table rarely moves metrics much. Since 2024, published work on generative and sequential recommenders (HSTU, Wukong and follow-ups) reported power-law improvements in quality with dense compute, across several orders of magnitude, much like language models. So my prior is to shift spend from tables to dense sequence compute and history length.

**Plan.**

1. **Fit local scaling curves in the first quarter.** For each axis, train 4-5 points spanning 1/8x to 2x current scale on a fixed data budget, plot normalised entropy or recall against log compute, and fit $\text{loss}(C) \approx a\,C^{-\alpha} + b$. The exponent $\alpha$ and the gap to $b$ tell you which axis still has headroom. Spend maybe 5% of the budget here.
2. **Translate to business value.** Use historical launches to calibrate: what online lift did each 0.1% offline loss reduction produce? This gives an exchange rate from offline metric to revenue or engagement.
3. **Price serving, not just training.** A 100k-event history with full attention is infeasible online; even with linear-time or retrieval-based attention, the per-request cost matters. Compute a cost per thousand requests for each option. A deeper model that runs once per user per day (precomputed) is far cheaper to serve than a longer history in the online ranker. Often the right split is: big, deep, long-history model offline producing user embeddings or distilling into the online model, and a lean real-time model on the recent window.
4. **Allocate.** A plausible outcome: 50-60% into dense depth and history length for an offline foundation user model, 20% into serving efficiency (kernels, quantisation, caching) so the gains can actually be deployed, 10-15% into retraining frequency where freshness slices show measurable decay, and little or nothing into table size.
5. **Stage it.** Commit the first tranche against a milestone (for example, a demonstrated online lift at 3x compute). Release the remainder only if the curve holds. State kill criteria explicitly.

**To the CFO:** each tranche has a measured offline-to-online exchange rate and a cost per point of lift, compared to the alternative of spending the same amount on, for example, more ranking candidates. That framing replaces "bigger is better" with an investment case.

The thing nobody tells you: compute increases often get eaten by data pipeline limits. Longer histories need storage and feature infrastructure (see [recsys training infrastructure](./35_recsys_training_infrastructure.md)), and that work has a longer lead time than the modelling.

</details>

**Follow-ups:**

- What would make you abandon the scaling bet after the first tranche?
- How do you avoid the scaling experiments being confounded by data changes during the two years?
- How does distillation change the serving-cost math? (See [efficient inference](./20_efficient_inference_and_serving.md).)

**Red flags:**

- Allocating evenly across all four options with no measurement plan.
- Ignoring serving cost.
- Assuming language-model scaling laws transfer exactly without local validation.

#### Q13.30 — User modelling when users talk instead of click
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Over the next three years, a growing share of your users will reach your catalogue through conversational assistants and AI agents, some of them third-party, rather than by scrolling a feed. Click histories get sparser and partly invisible to you. What happens to your user-modelling stack, and what multi-year bets do you make now?

**Listen for:**

- Signal shift: fewer implicit impressions and clicks, more explicit natural-language intent.
- Natural-language user profiles or memories alongside dense embeddings.
- Agent traffic as a distinct user type with different behaviour and incentives.
- Identity and consent: third-party agents may not share history.
- Evaluation changes: task success, not click-through.
- Staged bets that preserve the existing stack while the shift is uncertain.

<details markdown="1">
<summary>Model answer</summary>

Today's user models are built on dense implicit feedback: thousands of impressions and clicks per user, logged on surfaces we own. Conversational and agentic access erodes that in three ways. Volume of implicit feedback drops, because an agent may surface three options where a feed showed fifty. Ownership drops, because a third-party agent sees the conversation and we only see a query. And intent becomes explicit, often richer than any click ("running shoes for wide feet, under a budget, not neon").

**What changes in the stack.**

1. **Representation.** Dense embeddings remain the workhorse for retrieval, but I would add a natural-language user profile or memory: a compact, editable summary of preferences, constraints and history, generated by an LLM from interactions and stored with consent. It is readable by an LLM ranker, editable by the user, and portable across surfaces. The dense and textual views should be trained to agree, for example by distilling the profile into the user tower as an input.
2. **Session over lifetime.** In conversation, the current dialogue carries most of the intent. Long-term embeddings act as priors that disambiguate, not as the main signal. The architecture tilts toward an LLM-based reranker conditioned on dialogue plus a short user summary (see [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md)).
3. **Agents as users.** Requests from an agent acting for a human have different statistics: systematic comparison, no impulse clicks, possibly adversarial optimisation of what they relay. Treat agent traffic as its own segment with its own models and its own abuse controls, and design structured APIs that let agents pass consented preference signals rather than scraping.
4. **Feedback.** Replace click labels with outcome labels: purchase, task completion, return rate, explicit satisfaction. These are sparser and delayed, so invest in delayed-feedback modelling and in LLM-based judges calibrated against human ratings (see [evaluation](./21_evaluation_metrics_and_the_online_offline_gap.md)).

**Multi-year bets.**

- Year 1: instrument conversational surfaces we own, log dialogue-level intent with consent, build the profile store, and measure how much of the existing embedding's value transfers to conversational ranking.
- Year 2: unify dense and textual user representations in one foundation user model that accepts both event sequences and text; open a preference API for partner agents.
- Year 3: shift evaluation and incentive metrics from engagement to task success.

**Hedge.** Feed surfaces will not vanish, and the dense stack funds the company today. I would keep it on its current roadmap and fund the new work as a separate track with explicit leading indicators: share of sessions arriving via agents, and the gap in conversion between agent-mediated and direct sessions. If those indicators move slower than expected, the new track shrinks. If they move faster, it accelerates.

Organisationally, the hardest part is that the profile store sits between privacy, product and ML. Assign one owner and a clear consent model from day one (see [responsible AI](./33_responsible_ai_fairness_and_llm_security.md)).

</details>

**Follow-ups:**

- How would you prevent a third-party agent from gaming your ranking through the preference API?
- What is lost if you replace dense embeddings entirely with text profiles?
- How do you value a user you only see through an agent?

**Red flags:**

- Assuming nothing changes because embeddings are general.
- Betting the whole stack on the shift with no hedge or leading indicators.
- Ignoring consent and data ownership for natural-language memories.

#### Q13.31 — Should we adopt an LLM-based recommender?
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** A team proposes replacing your ID-based sequential recommender with an HLLM-style design: a language model encodes each item from its text and images, and a second language model reads the user's sequence of item embeddings. They point to strong cold-start results. Decide whether and how to invest.

**Listen for:**

- Clarity on the benefit: content-based item representations help cold start, long tail and cross-domain transfer; ID embeddings still win on head items with rich interaction data.
- The costs: item encoding for the whole catalogue, user-side inference cost, latency and GPU capacity.
- A hybrid path rather than a replacement: content embeddings alongside IDs, or the LLM model as a retrieval source or feature.
- A staged plan with gates sliced by item age and popularity, and a clear stop criterion.

<details markdown="1">
<summary>Model answer</summary>

**What the approach buys.** An ID-based model learns nothing about an item until users interact with it, so new and long-tail items are poorly represented. An item LLM produces a meaningful embedding from content on day one, and a user LLM that reads content-based item embeddings can generalise across items that share no interaction history. The gains should therefore be largest for new items, tail items, new markets and sparse users, and smallest for head items, where ID embeddings already encode rich collaborative signal that text does not contain.

**What it costs.** Encoding the catalogue with a large model is a batch job that must rerun when items change or the model is updated. The user model is a large Transformer over long sequences, with the serving costs worked through in Q13.24, and the latency budget is the same as today's. There is also organisational cost: a new training stack, GPU capacity and on-call ownership.

**Recommendation: hybrid first.**

1. **Content embeddings as features.** Add item-LLM embeddings next to ID embeddings in the existing model, with ID dropout so the model learns to rely on content when IDs are untrained. This captures much of the cold-start benefit at low cost.
2. **LLM model as an extra retrieval source.** Serve the HLLM-style user model as one candidate generator, measuring its contribution to new-item exposure and engagement.
3. **Replacement only if earned.** Consider replacing the main sequential model only if stages 1 and 2 show that the LLM path wins on head traffic too, at acceptable serving cost.

**Gates and stop criterion.** Report every online test sliced by item age, item popularity decile and user activity. Proceed to stage 2 only if stage 1 shows clear gains on new and tail items with no loss on head items; stop if stage 2 cannot meet the latency budget at an acceptable GPU cost per unit of gain.

</details>

**Follow-ups:**

- How do you keep item embeddings fresh as the item LLM is retrained? *(Version the embeddings, re-encode the catalogue in batch, and switch atomically, or train with a backward-compatibility loss; see [Chapter 27](./27_self_supervised_and_representation_learning.md).)*
- Could you get the same cold-start benefit more cheaply? *(Often yes: a smaller content encoder plus ID dropout recovers much of it; the LLM's advantage is largest when item text is rich and domains are mixed.)*

**Red flags:**

- Replacing a working ID-based system on the strength of cold-start results alone.
- No analysis by item popularity or age.

#### Q13.32 — Acting on a published industrial result
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** A widely shared paper from a large company reports that replacing its retrieval-and-ranking cascade with a single generative recommender increased watch time by several percent and cut serving cost. Your CEO forwards it and asks why we are not doing the same. How do you respond, and what would you do in the next quarter?

**Listen for:**

- Respect for the result combined with a precise list of what does not transfer: traffic, product, baselines, infrastructure and team.
- Identifying the mechanism behind the gain and testing that mechanism cheaply on your own data.
- A time-boxed plan with an explicit decision at the end, not a vague "we will explore".
- Communication suitable for an executive: what we know, what we will learn, by when, and at what cost.

<details markdown="1">
<summary>Model answer</summary>

**Take it seriously, and be precise about transfer.** The result is real evidence that the direction can work at scale. It does not tell us the size of the gain for us, because several things differ:

- **The baseline.** The reported gain is relative to that company's previous system. If our cascade is newer or better tuned, our headroom is smaller; if it is older, it may be larger.
- **The product.** Short-video feeds have dense, fast feedback and long sessions, which favour sequence models. Products with sparse feedback benefit less.
- **The infrastructure.** End-to-end generation needs GPU serving at our traffic and an inference stack for it; the paper's cost reduction depends on their hardware and previous system.
- **The team.** Such systems take large, experienced teams over multiple years.

**Find the mechanism.** Ask what drove the gain: one model that removes inconsistencies between retrieval and ranking stages, much longer user sequences, preference alignment with a reward model, or simply more compute. Each mechanism can be tested more cheaply than a full replacement.

**Next quarter.** Run two or three cheap experiments that test the mechanisms most likely to matter for us: for example, longer real-time sequences in the current ranker, a generative retrieval source (semantic IDs) alongside existing candidate generators, and a stage-consistency analysis that measures how often the ranker's top items were never retrieved. In parallel, estimate serving cost at our traffic with the methods in the serving-cost question above.

**Executive message.** "This is a credible signal that one-model recommenders can win. We will know within one quarter which of its ingredients improve our product and what a full migration would cost. At the end of the quarter we will recommend one of three paths: adopt components into the current system, start a staged migration, or not pursue it, with the numbers behind the choice."

</details>

**Follow-ups:**

- The CEO asks for a yes or no today. What do you say? *(Not yet a yes for a migration; yes to a funded, time-boxed evaluation with a decision date.)*
- What would make you recommend a full migration? *(Component tests showing large, consistent gains, a serving-cost estimate within budget, and staffing to run two systems during the transition.)*

**Red flags:**

- Dismissing the paper because "our setting is different".
- Committing to a multi-year migration on the strength of one external paper.

## Case study / design exercise

**Prompt.** Design the user representation system for a large content platform (short video plus long-form plus live) that will power retrieval, ranking and notifications.

**Constraints and numbers.**

- 400M daily active users, median 150 actions per day for active users, histories up to 100k actions.
- Retrieval at 250k QPS, ranking at 250k QPS with 500 candidates, notifications computed for 400M users daily.
- User-side latency budget for retrieval: 12 ms p99.
- Policy: signals from minors and certain sensitive categories cannot be used for ads; deletion within 30 days.

**Expected phases.**

1. Clarify consumers and their horizons.
2. Data foundation: unified action stream, storage, point-in-time snapshots, consent tags.
3. Representations: long-term batch embedding, request-time short-term encoder, multi-interest for retrieval, lifelong retrieval for ranking.
4. Training objectives per consumer.
5. Serving, freshness, cost.
6. Evaluation, rollout, governance and privacy.

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Consumers and objectives | Distinct objectives for retrieval, ranking, notifications | Horizon matching and shared backbone strategy with justification |
| Data | Point-in-time correct sequences, storage estimate | Consent and purpose lineage built into the data platform |
| Modelling | Sensible short and long-term design, multi-interest retrieval | Scaling plan with measured returns; generative recommender staging |
| Serving | Latency and cost math, fallbacks | Incremental computation strategy and fleet-level cost trade-offs |
| Governance | Versioning and deletion | Purpose-scoped embeddings, consumer contracts, organisational ownership |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Consumers.** Retrieval (next minutes, needs ANN-compatible vectors, multiple interests), ranking (per-candidate relevance, lifelong history), notifications (next 1 to 3 days, daily batch), ads (separate purpose).

**Data.** Unified stream of (user, item, action type, surface, watch ratio, timestamp, consent tags). Storage: $4\times10^8$ users $\times$ up to $10^5$ actions, but median history much smaller; estimate around 50 to 200 TB compressed for lifelong histories; a hot store for the last 1,000 actions per active user. Daily point-in-time snapshots for training.

**Representations.**

- Long-term backbone: causal Transformer over the last 4,000 actions, trained with a dense all-action objective over 1-day and 7-day horizons, daily batch inference for all users with flash attention. Output: one embedding plus $K=4$ interest vectors via multi-head extraction.
- Short-term encoder: request-time, last 100 actions, 2 layers, $d=128$, on GPU: under 2 ms.
- Retrieval: user vector from fusing short-term and long-term plus $K$ interest vectors; $K+1$ ANN queries with quotas.
- Ranking: target attention over the last 500 actions plus TWIN-style lifelong retrieval over the full history.
- Notifications: long-term embedding plus a small horizon-specific head.
- Ads: a purpose-scoped variant trained without restricted signals.

**Cost.** Daily backbone inference: $4\times10^8$ users $\times$ roughly 4,000-token forward pass $\approx$ tens of GFLOPs each: on the order of $10^{19}$ FLOPs per day, a few hundred GPU-hours: acceptable. Request-time short-term: about $5\times10^{7}$ MACs per request at 250k QPS, a handful of GPUs.

**Evaluation.** Temporal splits; intrinsic recall at multiple horizons; downstream gains in each consumer; stability metrics; cohort slices; online A/Bs per consumer.

**Governance.** Versioned backbone with dual-serving windows; consumer registry; consent filtering at feature computation; deletion propagation within 30 days including snapshots; sensitive-attribute probing audits.

</details>

## Rapid-fire round

<details markdown="1">
<summary>Answers</summary>

1. **Why logQ correction with in-batch negatives?** In-batch negatives are sampled proportionally to popularity; subtracting $\log Q$ makes the sampled softmax consistent.
2. **SASRec training signal per sequence?** One next-item prediction per position.
3. **Main confound in BERT4Rec versus SASRec comparisons?** Loss and negatives (softmax over catalogue versus one-negative BCE).
4. **MIND's adaptive number of interests?** Grows roughly with the log of history length, capped at $K$.
5. **Label-aware attention purpose?** Route each target's gradient to the most relevant interest.
6. **LightGCN parameters?** Only the layer-0 ID embeddings.
7. **PinnerFormer's key idea?** Dense all-action loss over a future window, matching a daily refresh.
8. **Attention cost per layer?** About $12Ld^2+2L^2d$ multiply-adds including projections and feed-forward.
9. **Why right-pad with a causal mask?** Real tokens never attend to padding and no row is fully masked.
10. **Leakage trap in user-embedding evaluation?** Random interaction splits or popularity features computed on future data.
11. **What is ID dropout for?** Teaching the model to work when ID embeddings are absent or untrained.
12. **HSTU attention difference from standard Transformers?** Pointwise (SiLU) aggregated attention without softmax normalisation, plus relative time bias.
13. **Sampled metrics problem?** Ranking against a small random negative set can reorder models relative to full-catalogue metrics.
14. **Deletion obligation for derived embeddings?** Recompute or delete them, including snapshots, within the policy window.

</details>

## Preparation notes for candidates

- Always start by naming the consumer: retrieval tower, ranking feature, or shared embedding. The right design differs.
- Be fluent in the cost arithmetic for sequence encoders and target attention; interviewers want numbers.
- Know the reproducibility story (GRU4Rec baselines, BERT4Rec replication, sampled metrics). It signals scientific maturity, which matters at Staff-plus.
- Build: SASRec with sampled softmax and logQ on a public dataset (MovieLens, Amazon reviews), evaluate on a temporal split with full-catalogue recall, then add multi-interest heads and compare.
- Think through privacy and deletion concretely: how a deletion request flows through your system.
- Related chapters: [Bi-encoders and contrastive learning](./06_bi_encoders_and_contrastive_learning.md), [ANN search and vector indexing](./07_ann_search_and_vector_indexing.md), [CTR prediction](./11_ctr_prediction.md), [Recommender systems end to end](./14_recommender_systems_end_to_end.md), [LLMs for search and recommendation](./19_llms_for_search_and_recommendation.md).

## Further reading

- Covington et al., 2016, *Deep Neural Networks for YouTube Recommendations* — the canonical history-pooling user tower with extreme classification.
- Yi et al., 2019, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* — logQ correction and streaming frequency estimation.
- Hidasi et al., 2016, *Session-based Recommendations with Recurrent Neural Networks* — GRU4Rec.
- Kang and McAuley, 2018, *Self-Attentive Sequential Recommendation* — SASRec.
- Sun et al., 2019, *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer*.
- Petrov and Macdonald, 2022, *A Systematic Review and Replicability Study of BERT4Rec for Sequential Recommendation* — essential reading on reproducibility.
- Klenitskiy and Vasilev, 2023, *Turning Dross Into Gold Loss: is BERT4Rec really better than SASRec?* — the loss explains the gap.
- de Souza Pereira Moreira et al., 2021, *Transformers4Rec: Bridging the Gap between NLP and Sequential / Session-Based Recommendation*.
- Li et al., 2019, *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall* — MIND.
- Cen et al., 2020, *Controllable Multi-Interest Framework for Recommendation* — ComiRec.
- Pal et al., 2020, *PinnerSage: Multi-Modal User Embedding Framework for Recommendations at Pinterest* — clustering-based multi-interest at scale.
- Pancha et al., 2022, *PinnerFormer: Sequence Modeling for User Representation at Pinterest* — dense all-action loss, batch versus real-time.
- Ying et al., 2018, *Graph Convolutional Neural Networks for Web-Scale Recommender Systems* — PinSage.
- He et al., 2020, *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*.
- Chang et al., 2023, *TWIN: TWo-stage Interest Network for Lifelong User Behavior Modeling in CTR Prediction at Kuaishou* — lifelong sequences in production.
- Zhai et al., 2024, *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* — HSTU and generative recommenders.
- Krichene and Rendle, 2020, *On Sampled Metrics for Item Recommendation* — why sampled evaluation misleads.
- McMahan et al., 2017, *Communication-Efficient Learning of Deep Networks from Decentralized Data* — federated averaging.
