---
title: "02 - Linear Algebra, Optimization and Information Theory"
tags: [interviews, linear-algebra, optimization, information-theory, embeddings, softmax, contrastive-learning, matrix-factorization]
---

# 02. Linear algebra, optimization and information theory

[Contents](../README.md) | [Previous: Probability, statistics and experimentation](./01_probability_statistics_and_experimentation.md) | [Next: Deep learning fundamentals](./03_deep_learning_fundamentals.md)

> *Every retrieval bug is eventually a geometry bug; every training bug is eventually a numerics bug.*

## Why this matters at Staff and Principal level

Retrieval, ranking and recommendation are applied linear algebra wrapped around a loss function. A two-tower model is a learned factorisation; ANN search is a geometric approximation of an inner product; sampled softmax is importance sampling of a partition function; temperature is a knob on the curvature of that function. When a candidate understands these identities, they can predict, before running anything, why popular items flood the results after switching from cosine to dot product, why a contrastive model collapses when the batch shrinks, or why Adam silently fails on a 10-billion-row embedding table.

Senior candidates usually know the formulas. They plateau when asked to connect them to system behaviour: what the norm of an item embedding encodes, what bias in-batch negatives introduce and how large it is, why the InfoNCE bound saturates at $\log K$, or why an optimizer that works for dense layers wastes terabytes of memory on sparse ones. Staff candidates derive these on a whiteboard and turn them into design choices. Principal candidates use them to set platform-level conventions (similarity function, embedding versioning, loss standards, optimizer infrastructure) that hundreds of models inherit for years.

The thing nobody tells you is how often a quarter of modelling work is lost to a missing $-\log Q$ term, a temperature that was tuned for a different batch size, or a `log(sigmoid(x))` written by hand. This chapter is about never losing that quarter.

## Level calibration

| Dimension | Senior | Staff | Principal |
|---|---|---|---|
| Depth of mechanism | States formulas for softmax, KL, Adam | Derives CE gradient, InfoNCE bound, logQ correction; predicts behaviour from them | Uses the maths to choose conventions for a family of models and anticipate failure years out |
| Trade-off reasoning | Picks cosine or dot by habit | Chooses similarity, temperature, negatives and optimizer jointly with serving and ANN constraints | Weighs geometry choices against index compatibility, backfill cost and organisational migration |
| Scope | One model's training | Training recipe and numerics for a model family | Embedding platform, optimizer infrastructure, loss standards across teams |
| Production judgement | Fixes NaNs by lowering LR | Diagnoses divergence via sharpness, Adam epsilon, warmup, precision | Sets guardrails (gradient norms, loss-spike detectors, determinism) as platform features |
| Influence | Applies best practices | Writes the team's training playbook | Aligns research and infra on what to standardise and what to leave open |

## Primer: what you must own

This primer covers the handful of mathematical ideas that sit under almost every retrieval and ranking model: how vectors are compared, how scores become probabilities, how models are trained, and how we measure information. Each section starts with the idea in one sentence, builds intuition with a small example, and only then introduces the formula. If a formula feels dense, read the plain-language explanation around it first; every symbol is defined where it appears.

### 1. Comparing vectors: dot product versus cosine

**The idea in one sentence.** A dot product measures both *how aligned* two vectors are and *how long* they are, while cosine similarity measures only alignment.

**Building intuition.** A two-tower retrieval model turns a query into a vector $q$ and each item into a vector $d$, then scores the pair by comparing the two vectors. There are two common ways to compare them.

The **dot product** multiplies matching coordinates and adds them up. With $q = (1, 2)$ and $d = (3, 1)$, the dot product is $1 \times 3 + 2 \times 1 = 5$. Geometrically, it equals the length of $q$, times the length of $d$, times the cosine of the angle $\phi$ between them:

$$
q^\top d = \lVert q\rVert \, \lVert d\rVert \cos\phi
$$

Here $\lVert q\rVert$ is the length (norm) of $q$, and $\cos\phi$ is 1 when the vectors point the same way, 0 when they are perpendicular, and $-1$ when they point in opposite directions.

**Cosine similarity** divides out both lengths and keeps only $\cos\phi$. It answers "do these vectors point the same way?" and ignores how long they are.

**Why the difference matters.** For one fixed query, every item is scored with the same $\lVert q\rVert$, so the query length only rescales all scores and cannot change their order. The item length $\lVert d\rVert$ *does* change the order. An item with a long vector gets a higher dot-product score than a short item pointing in exactly the same direction.

Consider two items at the same angle to the query ($\cos\phi = 0.8$). Item A has length 1 and item B has length 3. Their dot-product scores are $0.8 \times \lVert q\rVert$ and $2.4 \times \lVert q\rVert$, so item B wins by a factor of three even though it is no more relevant in direction. With cosine, the two items tie.

**What models do with that freedom.** When a retrieval model is trained with dot product, item lengths tend to grow with popularity. Popular items appear as the correct answer more often, and making their vectors longer is an easy way for the model to raise their scores for many queries at once. The result is that **dot product quietly builds a popularity prior into the model**. Sometimes that is exactly what you want, because popular items really are clicked more. Sometimes it is a problem, because the same few head items then show up for every query.

**Cosine removes that freedom.** Because cosine scores are always between $-1$ and $1$, the differences between scores are small. To turn them into a sharp probability distribution, cosine-based models divide by a **temperature** $\tau$, typically between 0.02 and 0.1 (Section 2 explains temperature). If popularity should still influence ranking, it has to be added deliberately, for example as a separate bias term or a feature in the next ranking stage. Many teams prefer this because popularity becomes an explicit, tunable choice.

**Two practical consequences.**

- **Combining scores.** If you threshold retrieval scores, or merge scores from different retrieval sources, raw dot products are hard to compare because their scale depends on vector lengths. Cosine scores, or dot products of normalised vectors, have a fixed scale.
- **Search indexes.** Many vector indexes are built to find the nearest neighbours by Euclidean distance. For vectors of length 1, squared distance and cosine are directly linked:

$$
\lVert q - d\rVert^2 = 2 - 2\cos\phi
$$

So the nearest neighbour by distance is also the most similar item by cosine. Maximum inner product search (finding the largest dot product) is not a distance problem, but a standard trick converts it into one: append one extra coordinate to each item vector so that every item ends up with the same length $M$ (the largest item length), and append a 0 to the query. The extra coordinate for item $d$ is $\sqrt{M^2 - \lVert d\rVert^2}$. After this change, nearest neighbour by distance gives the same ranking as largest dot product. [Chapter 7](./07_ann_search_and_vector_indexing.md) covers indexes in depth.

**Why it matters in practice.** The choice between dot product and cosine is really a choice about where popularity lives in your system: implicitly inside the vector lengths, or explicitly in a separate, controllable signal.

The diagram below contrasts the two designs.

```mermaid
flowchart LR
    subgraph DotProduct
        A1[Query vector] --> C1[Dot product score]
        B1[Item vector: direction plus length] --> C1
        C1 --> D1[Ranking mixes relevance and popularity]
    end
    subgraph Cosine
        A2[Query vector] --> C2[Cosine score divided by temperature]
        B2[Item vector: direction only] --> C2
        P2[Explicit popularity signal] --> D2[Ranking stage combines them]
        C2 --> D2
    end
```

### 2. Turning scores into probabilities: softmax and temperature

**The idea in one sentence.** Softmax turns a list of scores into probabilities that add up to 1, and temperature controls how strongly it favours the highest score.

**Building intuition.** Suppose a model gives three items the scores $z = (2, 1, 0)$. We want probabilities. Softmax exponentiates each score and divides by the total:

$$
p_i = \frac{e^{z_i / \tau}}{\sum_j e^{z_j / \tau}}
$$

Here $z_i$ is the score of item $i$, $\tau$ is the temperature, and the sum in the denominator runs over all items so that the probabilities add up to 1.

With $\tau = 1$: $e^2 = 7.39$, $e^1 = 2.72$ and $e^0 = 1$, which sum to $11.11$. The probabilities are $0.67$, $0.24$ and $0.09$.

**What temperature does.** Dividing scores by $\tau$ stretches or squashes the gaps between them before exponentiating.

| Temperature | Probabilities for scores (2, 1, 0) | Behaviour |
| --- | --- | --- |
| 0.5 | 0.87, 0.12, 0.02 | Sharp: almost all mass on the top item |
| 1 | 0.67, 0.24, 0.09 | Moderate |
| 5 | 0.40, 0.33, 0.27 | Flat: close to uniform |

As $\tau$ approaches 0, softmax becomes "pick the maximum". As $\tau$ grows very large, every item gets the same probability.

**Temperature as a hard-negative knob.** In contrastive training (Section 11), the model sees one correct item and many wrong ones, called negatives. The training signal pushing each negative away is proportional to the probability softmax gives that negative. With a small temperature, nearly all of that probability, and therefore nearly all of the learning signal, goes to the few negatives that score highest: the **hard negatives** that look most like the right answer. With a large temperature, the signal is spread evenly across all negatives. So temperature quietly decides how much the model focuses on hard cases. The risk of a very small temperature is that some "hard negatives" are actually correct answers that happen to be unlabelled (false negatives), and the model then learns to push away good results.

**Computing softmax safely.** Exponentials overflow quickly: $e^{100}$ is far larger than a 32-bit float can hold. The fix relies on one property: adding the same constant to every score does not change the softmax. Subtracting the largest score $m$ before exponentiating keeps every exponent at or below 0:

$$
\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}, \qquad m = \max_j z_j
$$

This **log-sum-exp trick** is built into library functions such as PyTorch's `log_softmax` and `cross_entropy`, which is why you should always use them rather than computing `log(softmax(x))` yourself.

### 3. How a classifier learns: the gradient of cross-entropy

**The idea in one sentence.** For softmax with cross-entropy loss, the gradient on each score is simply "predicted probability minus target", which is why these losses train so smoothly.

**Building intuition.** Training means nudging each score in the direction that reduces the loss. The **cross-entropy loss** for a single example with correct class $c$ is the negative log of the probability the model gave that class:

$$
L = -\log p_c = -z_c + \log \sum_j e^{z_j}
$$

The right-hand form comes from writing out $p_c$ with the softmax formula (temperature 1). If the model gives the correct class probability 0.9, the loss is $-\log 0.9 = 0.105$. If it gives 0.1, the loss is $-\log 0.1 = 2.30$. Confident mistakes are punished heavily.

**The gradient.** Differentiating with respect to each score $z_j$ gives a remarkably simple result:

$$
\frac{\partial L}{\partial z_j} = p_j - y_j
$$

Here $y_j$ is the target: 1 for the correct class and 0 otherwise. Using the earlier example with scores $(2, 1, 0)$, probabilities $(0.67, 0.24, 0.09)$ and correct class 1 (the first item), the gradients are $(0.67 - 1, 0.24, 0.09) = (-0.33, 0.24, 0.09)$. Gradient descent moves each score against its gradient: the correct score goes up, and each wrong score goes down in proportion to how much probability it wrongly received.

**Three useful consequences.**

- **The gradient is always bounded**, between $-1$ and $1$ per score, so a single example can never produce an enormous update.
- **Learning stops on easy examples.** When the model is already right ($p \approx y$), the gradient is near zero. Training effort automatically concentrates on the examples the model gets wrong.
- **The same form appears elsewhere.** For a single sigmoid output with binary cross-entropy, as in click prediction, the gradient on the logit is $\sigma(z) - y$: again prediction minus target.

### 4. Low-rank structure: SVD and matrix factorisation

**The idea in one sentence.** A huge table of user-item interactions can usually be explained by a small number of hidden factors, and matrix factorisation finds those factors.

**Building intuition.** Picture a table with one row per user and one column per movie, where each cell is a rating. With millions of users and movies, the table is enormous. But tastes are not random: people who like one space opera tend to like others. If a few hidden "taste dimensions" (sci-fi, comedy, arthouse and so on) explain most ratings, we can describe each user by how much they care about each dimension, and each movie by how much it has of each dimension. A user's predicted rating for a movie is then the dot product of the two short vectors.

In matrix form: the rating matrix $R$, with $m$ users and $n$ items, is approximated by the product of a user-factor matrix $P$ ($m \times k$) and an item-factor matrix $Q$ ($n \times k$), where $k$ is small (say 64):

$$
R \approx P Q^\top
$$

The storage saving is enormous. A full table of $10^6$ users by $10^5$ items has $10^{11}$ cells; the factors need only $(10^6 + 10^5) \times 64 \approx 7 \times 10^7$ numbers.

**The ideal tool and why it does not apply directly.** The **singular value decomposition** (SVD) writes any matrix as $A = U \Sigma V^\top$, and keeping only the $k$ largest singular values gives the best possible rank-$k$ approximation (the Eckart-Young theorem). But SVD needs a fully known matrix. Real interaction data is almost entirely *unknown*: most users have never seen most items. So recommendation uses adapted methods:

- **Explicit ratings** (stars): fit $P$ and $Q$ only to the observed cells, minimising squared error plus a penalty on large values (L2 regularisation), using stochastic gradient descent or alternating least squares.
- **Implicit feedback** (clicks, plays, purchases): a missing value no longer means "unknown"; it weakly suggests "not interested". Hu, Koren and Volinsky's weighted approach handles this.

**Implicit feedback in detail.** Each user-item pair gets two numbers. The **preference** $p_{ui}$ is 1 if the user interacted with the item at all, and 0 otherwise. The **confidence** $c_{ui} = 1 + \alpha r_{ui}$ grows with the amount of interaction $r_{ui}$ (for example, the number of plays), so a song played 50 times counts far more than one played once, while non-interactions still count a little (confidence 1). The model then minimises a weighted error over *all* pairs:

$$
\min_{X, Y} \sum_{u, i} c_{ui} \left(p_{ui} - x_u^\top y_i\right)^2 + \lambda \left(\sum_u \lVert x_u\rVert^2 + \sum_i \lVert y_i\rVert^2\right)
$$

Here $x_u$ is user $u$'s factor vector, $y_i$ is item $i$'s, and $\lambda$ controls the regularisation strength.

**Why alternating least squares works.** The objective is hard to minimise over $X$ and $Y$ jointly, but if you freeze the item vectors, each user's best vector has an exact closed-form answer (it is an ordinary weighted least-squares problem), and vice versa. So the algorithm alternates: solve for all users, then all items, and repeat. The clever step that makes it scale is that the large shared part of each user's computation, $Y^\top Y$, is computed once per round; each user then only adds a correction for the $n_u$ items they actually interacted with. The cost per user is about $k^2 n_u + k^3$ operations, which is small because $k$ and $n_u$ are small.

One round of the algorithm looks like this:

```mermaid
flowchart TD
    A[Start with random user and item vectors] --> B[Freeze item vectors]
    B --> C[Compute Y transpose Y once]
    C --> D[Solve each user exactly, in parallel]
    D --> E[Freeze user vectors]
    E --> F[Solve each item exactly, in parallel]
    F --> G{Loss still improving?}
    G -->|yes| B
    G -->|no| H[Done: user and item factors]
```

**The link to modern models.** A two-tower neural model is a generalisation of matrix factorisation. Instead of storing a free vector per user and per item, it *computes* the vectors from features. That is what lets it handle new users and new items that have no interaction history.

### 5. Finding the main directions: eigenvectors and PCA

**The idea in one sentence.** Principal component analysis finds the directions in which a cloud of vectors varies the most, which helps diagnose and compress embeddings.

**Building intuition.** Imagine plotting thousands of item embeddings. If they spread out in every direction, they use their dimensions well. If they all lie in a thin cone pointing roughly the same way, then almost every pair has a high cosine similarity and the embeddings cannot tell items apart. PCA measures this: it finds the direction of greatest spread, then the next greatest at right angles to the first, and so on, and reports how much spread (variance) each direction holds. Mathematically, these directions are the eigenvectors of the data's covariance matrix, equivalently the right singular vectors of the mean-centred data.

**Three uses in retrieval.**

- **Diagnosing collapse.** If the top few directions hold almost all the variance, the embeddings have collapsed into a low-dimensional space. A convenient one-number summary is the **effective rank**: normalise the singular values so they sum to 1, compute their entropy $H$, and take $e^H$. A 256-dimensional embedding with an effective rank of 12 is using only about 12 dimensions' worth of space.
- **Compressing for serving.** Projecting 768-dimensional embeddings down to their top 128 principal directions and re-normalising often loses little retrieval quality, and cuts memory by a factor of six. It works less well if the model spreads important information into the low-variance directions.
- **Whitening.** Subtracting the mean and rescaling each principal direction to unit variance spreads a narrow cone back out, which often improves cosine-based retrieval with off-the-shelf pretrained encoders.

### 6. Compressing vectors: product quantisation in brief

**The idea in one sentence.** Product quantisation stores each vector as a few one-byte codes, each pointing to the nearest of 256 learned "prototype" pieces.

**Building intuition.** A 768-dimensional float32 vector takes 3,072 bytes; a billion of them take 3 TB. Product quantisation (PQ) cuts this dramatically:

1. Split each vector into $M$ chunks, for example 96 chunks of 8 dimensions.
2. For each chunk position, run k-means over the training vectors to learn 256 prototype chunks (a "codebook").
3. Store each vector as 96 numbers between 0 and 255, each naming the closest prototype for that chunk. That is 96 bytes instead of 3,072, a 32-fold saving.

**Searching compressed vectors quickly.** For a query, precompute a small table: for each chunk position and each of the 256 prototypes, the partial similarity between the query's chunk and that prototype. Scoring a stored vector is then just 96 table lookups and additions, with no multiplication against the full vector. The cost is a loss of accuracy, because each chunk is replaced by its nearest prototype. Optimised PQ (OPQ) first rotates the vectors so that information is spread evenly across chunks, which reduces that loss. [Chapter 7](./07_ann_search_and_vector_indexing.md) covers PQ and other indexes in depth.

### 7. The shape of the loss: convexity and stability

**The idea in one sentence.** Some losses have a single valley that any reasonable optimiser will find; most deep-learning losses do not, yet training still works for reasons worth understanding.

**Convex problems.** A loss is **convex** if the straight line between any two points on its graph never dips below the graph, like a bowl. Convex losses have one global minimum and no traps. Logistic regression is convex, which is why it trains reliably. Matrix factorisation is not convex overall, but it is convex in the user factors when item factors are fixed, and vice versa; that is exactly why the alternating method in Section 4 works.

**Non-convex deep networks.** Neural network losses have countless valleys and saddle points. In practice, gradient methods still find good solutions, because in very high dimensions most stationary points are saddles that the optimiser can escape rather than bad local minima, and large models have broad connected regions of low loss.

**Step size and stability.** Think of the loss near a minimum as a valley with some curvature. If the learning rate is too large for that curvature, each step overshoots the valley floor and lands higher on the opposite wall, and training diverges. For a simple quadratic valley with maximum curvature $\lambda_{\max}$, gradient descent is stable only if the learning rate satisfies:

$$
\eta < \frac{2}{\lambda_{\max}}
$$

During training, curvature can grow until it reaches this limit, a regime called the "edge of stability". **Many loss spikes are exactly this:** the model has moved into a sharper region than the current learning rate tolerates, and the optimiser bounces out.

**Sharp versus flat minima.** Training with small batches adds noise to each step, which tends to steer models into broad, flat valleys; very large batches tend to settle in sharper ones. Flat minima often generalise slightly better. The effect is debated in its details, but it is robust enough to explain why large-batch training needs careful tuning.

### 8. Optimisers: how each update is computed

**The idea in one sentence.** Different optimisers differ in how they smooth gradients over time and how they choose a separate step size for each parameter.

**SGD with momentum.** Plain stochastic gradient descent steps against the current gradient $g_t$. Momentum keeps a running sum $v_t$ of recent gradients and steps along that instead:

$$
v_t = \beta v_{t-1} + g_t, \qquad \theta_t = \theta_{t-1} - \eta v_t
$$

Here $\theta$ are the parameters, $\eta$ is the learning rate and $\beta$ (typically 0.9) controls how much history is kept. Like a ball rolling downhill, it builds speed along consistent directions and cancels out zig-zagging across a narrow valley.

**Adagrad.** Adagrad gives each parameter its own learning rate, which shrinks as that parameter accumulates gradient:

$$
\text{step size for a parameter} = \frac{\eta}{\sqrt{G_t + \epsilon}}, \qquad G_t = \sum_{s \le t} g_s^2
$$

Here $G_t$ adds up all past squared gradients for that parameter and $\epsilon$ is a tiny constant that avoids division by zero. Parameters that are rarely updated, such as the embedding for a rare product ID, keep large steps; frequently updated ones get small steps. That suits sparse problems well. The downside is that step sizes only ever shrink, which can stall long training runs.

**Adam.** Adam combines both ideas. It keeps a running average of gradients $m_t$ (momentum) and of squared gradients $v_t$ (per-parameter scale), and divides one by the square root of the other:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\theta_t = \theta_{t-1} - \eta \, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

The hats denote bias-corrected averages, $\hat m_t = m_t / (1 - \beta_1^t)$ and $\hat v_t = v_t / (1 - \beta_2^t)$. They fix the fact that both averages start at zero and would otherwise be too small in early steps. Typical values are $\beta_1 = 0.9$ and $\beta_2 = 0.999$.

**AdamW and why decay must be decoupled.** Weight decay shrinks parameters toward zero to prevent overfitting. In plain Adam, adding an L2 penalty means adding $\lambda\theta$ to the gradient, but that term then gets divided by $\sqrt{\hat v}$ like the rest of the gradient. Parameters with large gradients get *less* regularisation, the opposite of what you want. **AdamW** applies the decay directly to the weights, $\theta \leftarrow \theta - \eta \lambda \theta$, separately from the adaptive step. It is the default for training transformers.

**Optimisers for huge embedding tables.** Recommendation models often have embedding tables with a billion rows. At 64 dimensions in float32, the table alone is 256 GB. Adam stores two extra numbers per parameter, tripling that to about 768 GB. There is also a subtle correctness issue: in each batch only a few rows are used, and how Adam treats the untouched rows changes its behaviour. Production systems therefore usually use **row-wise Adagrad**, which keeps a single accumulator per row instead of one per number. That cuts optimiser memory by a factor of the embedding dimension and naturally gives rare IDs larger steps. The dense layers of the same model typically use Adam or AdamW. **Mixing optimisers in one model is standard practice**, not a hack.

### 9. Learning-rate schedules, warmup and large batches

**The idea in one sentence.** How the learning rate changes over training matters almost as much as its peak value.

- **Warmup.** Start with a tiny learning rate and increase it linearly over the first 1-5% of steps. Early on, gradients are large and Adam's estimate of their scale ($\hat v$) is based on very few samples, so full-size steps are erratic. Warmup gives those statistics time to settle. Transformers are particularly sensitive to it.
- **Decay.** After warmup, reduce the learning rate. Cosine decay or a linear decay to zero suits runs with a fixed length. For continuous training that never ends, as with recommenders retrained on streaming data, a constant learning rate with occasional re-warmup, or a warmup-stable-decay schedule, is more common.
- **Large batches.** For plain SGD, doubling the batch roughly allows doubling the learning rate (the linear scaling rule), up to a "critical batch size". Beyond it, larger batches stop reducing the number of steps needed and simply waste compute. For Adam, scaling the learning rate with the square root of the batch size is a better starting point.

**A trap specific to contrastive training.** When a model uses the other items in the batch as negatives (Section 11), the batch size is also the number of negatives per example. Changing the batch size therefore changes the training objective itself, including the best temperature and the strength of popularity bias, not just the optimisation speed.

### 10. Measuring information: entropy, cross-entropy and KL divergence

**The idea in one sentence.** These quantities measure uncertainty and how badly one probability distribution describes another, and they are what most training losses actually compute.

**Entropy: average surprise.** If an event has probability $p$, observing it carries "surprise" $-\log p$: rare events are surprising, certain ones are not. **Entropy** is the average surprise under a distribution $p$:

$$
H(p) = -\sum_x p(x) \log p(x)
$$

For a click/no-click outcome with a 2% click rate, $H = -(0.02 \log 0.02 + 0.98 \log 0.98) \approx 0.098$ nats (natural-log units). Because clicks are rare, most outcomes are unsurprising and the entropy is low.

**Cross-entropy: surprise under the wrong model.** If the true distribution is $p$ but we predict with a model $q$, our average surprise is the **cross-entropy**:

$$
H(p, q) = -\sum_x p(x) \log q(x) = H(p) + \mathrm{KL}(p \Vert q)
$$

The log-loss used to train classifiers is exactly this, averaged over the training data. Since $H(p)$ is fixed by the data, minimising cross-entropy is the same as minimising the KL term.

**KL divergence: the extra cost of using the wrong model.**

$$
\mathrm{KL}(p \Vert q) = \sum_x p(x) \log \frac{p(x)}{q(x)} \ge 0
$$

It is zero only when $q = p$. It is **not symmetric**, and the direction changes behaviour:

- $\mathrm{KL}(p \Vert q)$, the forward direction, heavily penalises $q$ for giving low probability anywhere $p$ has mass. Fitting $q$ this way makes it *cover* all of $p$, even if that means spreading out.
- $\mathrm{KL}(q \Vert p)$, the reverse direction, penalises $q$ for putting mass where $p$ has little. Fitting this way makes $q$ *lock onto one peak* of $p$.

**Mutual information** measures how much knowing one variable tells you about another. It is the KL divergence between their joint distribution and what the joint would be if they were independent: $I(X; Y) = \mathrm{KL}(p(x, y) \Vert p(x)p(y))$.

**Normalised entropy for comparing click models.** A raw log-loss of 0.09 might be excellent on traffic with a 2% click rate and terrible on traffic with a 0.5% click rate. Dividing the model's log-loss by the entropy of the base rate gives **normalised entropy** (NE). A value of 1 means "no better than always predicting the average"; lower is better. Industry uses it to compare models across surfaces.

### 11. Learning from comparisons: InfoNCE and sampled softmax

**The idea in one sentence.** Contrastive training teaches a model to pick the right item out of a small set of candidates, and when those candidates are not chosen uniformly, a correction is needed.

**InfoNCE.** For each query $x$, the model sees one correct item $y^+$ and $K - 1$ wrong items, and is trained with an ordinary softmax cross-entropy to pick the right one out of the $K$:

$$
\mathcal{L} = -\mathbb{E}\left[\log \frac{e^{f(x, y^+)}}{\sum_{j=1}^{K} e^{f(x, y_j)}}\right]
$$

Here $f(x, y)$ is the model's score for the pair. This loss has a useful interpretation: it gives a lower bound on the mutual information between queries and items, $I(X; Y) \ge \log K - \mathcal{L}$. Because the bound can never exceed $\log K$, **more negatives allow the model to capture more information**, which is one reason contrastive learning benefits from large batches. Q02.8 derives the bound.

**Sampled softmax and the logQ correction.** The ideal training objective is a softmax over the *entire* catalogue, which is impossible with millions of items. Sampled softmax approximates it using a small random sample of items as negatives. The catch is in *how* they are sampled. The cheapest source of negatives is the other items in the same batch, but those are sampled in proportion to popularity: a hit song appears in many batches, a niche one rarely. As a result, popular items are used as negatives far more often than a uniform sample would, and the model learns to push them down too much.

The fix is to subtract the log of each item's sampling probability $Q(j)$ from its score during training:

$$
s_j \;\rightarrow\; s_j - \log Q(j)
$$

Popular items have large $Q(j)$, so their training scores are lowered, which offsets how often they appear as negatives. This **logQ correction** is a short line of code with a large effect on retrieval quality. Q02.9 derives it.

The chain of cause and effect, and where the correction breaks it:

```mermaid
flowchart LR
    A[Negatives taken from the same batch] --> B[Popular items appear as negatives more often]
    B --> C[Model pushes popular items down too much]
    C --> D[Retrieval under-serves popular items]
    E[Subtract log Q from each score in training] -.->|cancels the over-sampling| B
```

### 12. A numerical stability checklist

Many training failures are arithmetic problems rather than modelling problems. Keep these rules:

- **Use the fused functions.** Call `log_softmax`, `cross_entropy` and `binary_cross_entropy_with_logits`, which apply the log-sum-exp trick internally. Never compute `log(softmax(x))` or `log(sigmoid(x))` by hand: for large inputs the inner value rounds to 0 or 1 and the log produces infinity.
- **Compute log-sigmoid stably** as $\log\sigma(x) = -\mathrm{softplus}(-x)$, with softplus evaluated as $\max(x, 0) + \log(1 + e^{-\lvert x\rvert})$.
- **Guard normalisation.** Divide by $\max(\lVert x\rVert, \epsilon)$ rather than $\lVert x\rVert$, so an all-zero vector does not produce a division by zero.
- **Keep losses in float32.** In float16 the largest representable number is 65,504, so $e^{z}$ overflows once $z$ exceeds about 11. Compute softmax and losses in float32 even when the rest of the model runs in lower precision.
- **Raise Adam's epsilon for sparse embeddings.** Rows that are rarely updated have tiny $\hat v$, so the default $\epsilon = 10^{-8}$ can produce huge steps. Values between $10^{-6}$ and $10^{-4}$ are common in recommendation models.

```mermaid
flowchart LR
    A[Scores] --> B[Subtract the maximum score]
    B --> C[Exponentiate and sum in float32]
    C --> D[Take the log: log-sum-exp]
    D --> E[Loss equals log-sum-exp minus correct score]
    E --> F[Gradient equals probability minus target]
```

### Key takeaways

- Dot product lets vector length encode popularity; cosine removes it so popularity can be controlled explicitly.
- Temperature sets how sharply softmax picks a winner and how much training focuses on hard negatives.
- The softmax cross-entropy gradient is "prediction minus target", which keeps updates bounded and focuses learning on mistakes.
- Interaction data is approximately low rank; matrix factorisation and two-tower models both exploit that.
- Mixed optimisers are normal: row-wise Adagrad for huge embedding tables, Adam or AdamW for dense layers.
- In contrastive training, batch size, temperature and the logQ correction all change the objective, not just the training speed.

## Question bank

These questions move from identities every ML engineer should derive cold, to the ways those identities surface as production behaviour, to platform-level choices that lock in geometry and optimisation conventions for years.

### Foundations

#### Q02.1 — Dot product vs cosine in a two-tower retriever
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** "We switched our two-tower retriever's scoring from cosine to dot product and recall@100 rose 4%, but the product team says results all look like the same popular items. Explain what happened geometrically and what you'd do."

**Listen for:**

- Decomposes dot product into norms times cosine; query norm is irrelevant to ranking
- Item norm learns popularity under softmax training
- Recall up is consistent with popularity prior (popular items are often positives)
- Options: cosine plus explicit popularity, norm regularisation, logQ correction, diversity in later stages
- Notes ANN implications (MIPS vs L2)

<details markdown="1">
<summary>Model answer</summary>

For a fixed query, score $= \lVert q\rVert\lVert d\rVert\cos\phi$; ranking depends only on $\lVert d\rVert\cos\phi$. Switching to dot product gave every item a free scalar: its norm. Under a softmax loss with in-batch negatives, increasing the norm of an item that is usually a positive for the queries near it lowers loss, so norms grow with popularity and with how "central" an item is. The retriever now multiplies relevance by a learned popularity prior. Recall@100 against logged clicks rises because logged clicks are themselves popularity-skewed: it is partly measuring the prior.

Diagnostics: plot item norm against log frequency (typically strongly correlated); compute recall stratified by item popularity decile; compute catalogue coverage and the Gini of impressions.

Fixes, depending on intent:

1. **Cosine plus explicit popularity.** Keep cosine for relevance, add a separate, tunable popularity term at ranking. This separates "is it relevant" from "is it popular" and lets product tune the mix.
2. **logQ correction** in training (if using in-batch negatives) removes the sampling component of popularity bias; it does not remove genuine popularity in the data.
3. **Norm regularisation or clipping**: penalise $\lVert d\rVert^2$ or cap it; a middle ground that keeps some prior.
4. **Downstream**: diversity and exploration in later stages, but do not rely on the ranker to fix a retriever that never surfaces tail items.

On the ANN side: dot product is maximum inner product search; HNSW and IVF variants support it, but with skewed norms, graph-based indexes can have poor recall for low-norm items. Normalising (cosine) makes the index a metric problem and typically improves ANN recall.

</details>

**Follow-ups:**

- If you use cosine, why do you need a temperature? (Logits bounded in $[-1,1]$; softmax over them is nearly uniform without scaling.)
- Is the query norm ever useful? (Yes, as a confidence signal for score thresholds or blending across sources.)

**Red flags:**

- "Cosine and dot product are basically the same"
- Celebrates the recall gain without slicing by popularity

#### Q02.2 — Derive the softmax cross-entropy gradient
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** "Derive the gradient of softmax cross-entropy with respect to the logits. Then tell me what that form implies for training on easy examples and for label smoothing."

**Listen for:**

- Writes the loss as $-z_c + \mathrm{LSE}(z)$ before differentiating (cleanest path)
- Arrives at $p - y$
- Bounded gradient; vanishes on confident correct examples
- Label smoothing gives target $y' = (1-\epsilon)y + \epsilon/K$, gradient $p - y'$, so logits stop growing

<details markdown="1">
<summary>Model answer</summary>

$L = -\log p_c = -z_c + \log\sum_k e^{z_k}$. Differentiate:

$$
\frac{\partial L}{\partial z_j} = -\mathbb{1}[j=c] + \frac{e^{z_j}}{\sum_k e^{z_k}} = p_j - y_j.
$$

Alternatively, via the softmax Jacobian $\partial p_i/\partial z_j = p_i(\mathbb{1}[i=j] - p_j)$ and the chain rule; same result, more algebra.

Implications:

- Each component of the gradient is in $[-1,1]$; no exploding gradient from the loss itself.
- On a confidently correct example ($p_c \to 1$), the gradient vanishes; training focuses on mistakes. That is efficient but can stall on a dataset dominated by easy negatives, the motivation for hard-negative mining and focal loss.
- With one-hot targets the loss is minimised only as $z_c - z_j \to \infty$, so logits can grow without bound, producing overconfidence. Label smoothing replaces $y$ with $y' = (1-\epsilon)y + \epsilon/K$; the gradient $p - y'$ is zero at a finite logit gap, which regularises confidence. In distillation, $y$ is the teacher's soft distribution and the same formula holds.
- For a temperature $\tau$, $\partial L/\partial z_j = (p_j - y_j)/\tau$, so lowering $\tau$ scales gradients up; part of why temperature and learning rate interact.

</details>

**Follow-ups:**

- What is the gradient with respect to the embedding $q$ in a dot-product retriever with logits $z_j = q^\top d_j$? ($\sum_j (p_j - y_j)d_j = \mathbb{E}_p[d] - d_c$: pull toward the positive, push toward the model's expected item.)
- Why does label smoothing sometimes hurt distillation? (It erases the dark-knowledge structure in teacher logits.)

**Red flags:**

- Cannot complete the derivation without the Jacobian, or gets the sign wrong
- Claims the gradient can explode due to the log

#### Q02.3 — Write a numerically stable loss
`Level: Foundations` · `Type: Coding` · `Time: ~10 min`

**Ask:** "Implement log-softmax and binary cross-entropy from logits without using the library loss functions, in a way that won't overflow in fp16 or fp32. Explain each line."

**Listen for:**

- Max subtraction in log-sum-exp
- BCE with logits using the softplus identity and absolute value
- Upcasting to fp32 for reductions
- Tests on extreme logits

<details markdown="1">
<summary>Model answer</summary>

```python
import torch

def log_softmax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    z = z.float()
    m = z.max(dim=dim, keepdim=True).values
    lse = m + torch.log(torch.exp(z - m).sum(dim=dim, keepdim=True))
    return z - lse

def softmax_ce(z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logp = log_softmax(z, dim=-1)
    return -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).mean()

def bce_with_logits(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # loss = -y log sigmoid(z) - (1-y) log(1 - sigmoid(z))
    #      = max(z, 0) - z*y + log(1 + exp(-|z|))
    z, y = z.float(), y.float()
    return (z.clamp(min=0) - z * y + torch.log1p(torch.exp(-z.abs()))).mean()

if __name__ == "__main__":
    z = torch.tensor([[1000.0, 0.0, -1000.0]])
    print(log_softmax(z))  # [0, -1000, -2000], no NaN
    print(bce_with_logits(torch.tensor([100.0, -100.0]), torch.tensor([0.0, 1.0])))  # 100
```

Why each piece:

- Subtracting the max makes the largest exponent $e^0 = 1$, so `exp` cannot overflow, and at least one term in the sum is 1, so the log cannot see zero.
- For BCE, the naive form computes $\sigma(z)$ then $\log$, which underflows to $\log 0 = -\infty$ for large negative $z$. The identity $-\log\sigma(z) = \mathrm{softplus}(-z)$ and the rewrite with $\lvert z\rvert$ keeps the exponent non-positive. `log1p` keeps precision when $e^{-\lvert z\rvert}$ is tiny.
- Upcast to fp32 before exponentials and reductions; in fp16, $e^{12}$ already overflows and summing thousands of small terms loses precision.

</details>

**Follow-ups:**

- How does the backward pass of your log-softmax behave? (Autograd gives $\delta - \mathrm{softmax}$ structure; stable because softmax is computed from shifted logits.)
- How would you compute log-sum-exp across shards of a vocabulary or item catalogue? (Each shard returns its max and sum of shifted exps; combine with a global max.)

**Red flags:**

- `torch.log(torch.sigmoid(z))`
- Clamps probabilities to $[10^{-7}, 1-10^{-7}]$ as the only fix (biases gradients, hides the issue)

#### Q02.4 — Entropy, cross-entropy and KL in practice
`Level: Foundations` · `Type: Concept` · `Time: ~10 min`

**Ask:** "Relate entropy, cross-entropy and KL. Then: in distillation from a cross-encoder teacher into a bi-encoder student, do you minimise forward or reverse KL, and why does it matter?"

**Listen for:**

- $H(p,q) = H(p) + \mathrm{KL}(p\Vert q)$
- Asymmetry: forward is mass-covering, reverse is mode-seeking
- Standard distillation minimises $\mathrm{KL}(p_T\Vert p_S)$, equivalent to CE with soft teacher targets
- Temperature in distillation and the $\tau^2$ gradient scaling

<details markdown="1">
<summary>Model answer</summary>

$H(p,q) = -\sum p\log q = -\sum p\log p + \sum p\log(p/q) = H(p) + \mathrm{KL}(p\Vert q)$. With $p$ fixed (data or teacher), minimising cross-entropy in $q$ is minimising forward KL. KL is non-negative (Gibbs' inequality, from Jensen) and zero iff $p=q$.

Forward KL $\mathrm{KL}(p\Vert q)$ heavily penalises $q(x)\approx 0$ where $p(x)>0$, so the student spreads mass to cover everything the teacher considers plausible. Reverse KL $\mathrm{KL}(q\Vert p)$ penalises $q$ placing mass where $p$ is small, so the student concentrates on one mode.

Distillation for retrieval: over a candidate list (positive plus negatives) for each query, compute teacher scores $s_T$ and student scores $s_S$, and minimise $\mathrm{KL}(\mathrm{softmax}(s_T/\tau)\Vert\mathrm{softmax}(s_S/\tau))$. Forward KL is the standard choice: we want the student to preserve the teacher's full ranking over candidates, including how much better the second-best is than the tenth, the "dark knowledge". Reverse KL would let the student nail the top item and ignore the rest, which is bad for recall-oriented retrieval.

Practicalities: with temperature $\tau$, gradients from soft targets scale roughly as $1/\tau^2$ (one factor from dividing logits by $\tau$, another because the teacher-student probability gap shrinks as distributions flatten), so the KL term is multiplied by $\tau^2$ to keep its magnitude comparable to the hard-label loss (Hinton et al., 2015). Margin-MSE on score differences is a popular alternative for cross-encoder to bi-encoder distillation because teacher scores are on a different scale from student scores.

</details>

**Follow-ups:**

- Where does reverse KL show up in practice? (Variational inference; RL fine-tuning of LLMs with a KL penalty to a reference model.)
- Is KL a distance? (No: asymmetric and fails the triangle inequality; Jensen-Shannon is symmetric and bounded.)

**Red flags:**

- Treats KL as symmetric
- Cannot connect cross-entropy minimisation to KL

#### Q02.5 — Random vectors, high dimensions and what a cosine of 0.3 means
`Level: Foundations` · `Type: Math` · `Time: ~8 min`

**Ask:** Two unit vectors are drawn independently and uniformly at random in $d = 768$ dimensions. What is the distribution of their cosine similarity, roughly? Now a teammate says "our retriever scores relevant pairs at cosine 0.3 and random pairs at 0.25, so the margin is tiny and the model is broken." How do you respond?

**Listen for:**

- Mean zero, variance $1/d$, so standard deviation about $1/\sqrt{d} \approx 0.036$ for $d = 768$.
- Concentration of measure: almost all random pairs are nearly orthogonal in high dimensions.
- A trained model is not isotropic: a random-pair mean of 0.25 signals anisotropy (a common direction), not necessarily failure.
- What matters for retrieval is ranking, i.e. the margin relative to the spread of negative scores, not absolute cosine values.
- Concrete fixes or diagnostics: mean-centering, whitening, checking the score distribution of hard negatives.

<details markdown="1">
<summary>Model answer</summary>

**The isotropic baseline.** Write a uniform unit vector as $u = g/\lVert g \rVert$ with $g \sim \mathcal{N}(0, I_d)$. By symmetry fix $v = e_1$, so $\cos(u, v) = u_1$. Since $\sum_i u_i^2 = 1$ and all coordinates are exchangeable, $\mathbb{E}[u_1^2] = 1/d$ and $\mathbb{E}[u_1] = 0$. For large $d$, $u_1$ is approximately $\mathcal{N}(0, 1/d)$ (exactly, $(u_1+1)/2 \sim \mathrm{Beta}\left(\tfrac{d-1}{2}, \tfrac{d-1}{2}\right)$). With $d = 768$:

$$
\sigma \approx \frac{1}{\sqrt{768}} \approx 0.036
$$

So among a billion random pairs, the largest cosine is around $\sigma\sqrt{2 \ln 10^9} \approx 0.036 \times 6.4 \approx 0.23$. That is a useful back-of-envelope: in an isotropic space, a cosine of 0.3 between two vectors is already roughly an eight-sigma event.

**Why trained models do not look like this.** Learned embeddings (from transformers especially) are anisotropic: they share a large common mean direction and the variance is concentrated in a few dimensions. If every embedding is $\mu + \epsilon$ with $\lVert \mu \rVert$ comparable to $\lVert \epsilon \rVert$, then random pairs have a cosine of roughly $\lVert\mu\rVert^2 / (\lVert\mu\rVert^2 + \mathbb{E}\lVert\epsilon\rVert^2)$, which can easily be 0.2 to 0.6. The "random pairs at 0.25" observation is a fingerprint of a shared component, not proof that the model is broken.

**What actually matters.** Retrieval is a ranking problem. Under dot product, a shared offset $\mu$ in item embeddings $\mu + \epsilon_i$ adds the same $q^\top \mu$ to every item score for a given query, which leaves the order intact; under cosine the normalisation also changes, so the order can shift, but much of the inflated baseline is common to all candidates. The right question is: for a query, how does the score of the relevant item compare with the distribution of scores over the corpus? If the negative scores have mean 0.25 and standard deviation 0.01, then 0.30 is a five-sigma separation and recall may be excellent. If the standard deviation is 0.05, the relevant item is buried among thousands of corpus items. Measure recall@k and the rank of the positive, not the raw gap.

**When anisotropy does hurt.** It compresses the useful dynamic range, so: (1) fixed thresholds ("serve anything above 0.5") become fragile across model versions; (2) quantisation (int8, PQ) spends bits on the shared direction; (3) temperature-scaled losses saturate. Standard remedies: subtract the corpus mean and renormalise, whitening (PCA then rescale), or train with a contrastive loss with in-batch negatives, which pushes towards uniformity on the sphere.

**The response to the teammate.** "The absolute margin is not the metric. Plot the per-query score distribution, compute the z-score of the positive against corpus negatives, and look at recall@k. If those are healthy, mean-centre for calibration and quantisation; if not, the problem is the training signal, not the cosine values."

</details>

**Follow-ups:**

- How does the expected maximum cosine over $N$ random corpus items scale with $N$ and $d$, and what does that imply for false positives in a billion-item index?
- Does mean-centering change the ranking under dot product? Under cosine?
- How would you measure anisotropy with one number?

**Red flags:**

- Believes random high-dimensional vectors have cosines spread uniformly over $[-1, 1]$.
- Judges retrieval quality from absolute cosine values instead of rank-based metrics.
- Cannot produce the $1/\sqrt{d}$ scaling.

#### Q02.6 — fp32, fp16, bf16, fp8: where precision actually bites
`Level: Foundations` · `Type: Concept` · `Time: ~8 min`

**Ask:** Give the bit layout of fp16 and bf16, and say what each is good and bad at. In a mixed-precision training step for a ranking model, which tensors must stay in fp32 and why? Give one concrete number showing what goes wrong otherwise.

**Listen for:**

- fp16: 1 sign, 5 exponent, 10 mantissa bits; max about 65504, smallest normal about $6 \times 10^{-5}$. bf16: 1, 8, 7; same range as fp32, about 3 significant decimal digits.
- fp16 fails on range (overflow, gradient underflow) and needs loss scaling; bf16 fails on precision (small updates vanish).
- Master weights and optimizer state in fp32; reductions (softmax denominators, loss, norms) accumulated in fp32.
- The update-swamping example: adding $10^{-4}$ to 1.0 in bf16 does nothing.
- Awareness that fp8 (E4M3 / E5M2) needs per-tensor or per-block scaling.

<details markdown="1">
<summary>Model answer</summary>

**Layouts.** A float stores $(-1)^s \times 1.m \times 2^{e - \text{bias}}$. Exponent bits buy range; mantissa bits buy relative precision, with machine epsilon $2^{-\text{mantissa bits}}$.

| Format | Exponent | Mantissa | Max | Epsilon |
|---|---|---|---|---|
| fp32 | 8 | 23 | about 3.4e38 | about 1.2e-7 |
| fp16 | 5 | 10 | 65504 | about 9.8e-4 |
| bf16 | 8 | 7 | about 3.4e38 | about 7.8e-3 |
| fp8 E4M3 | 4 | 3 | 448 | 0.125 |
| fp8 E5M2 | 5 | 2 | 57344 | 0.25 |

**fp16 fails on range.** Logits of 12 exponentiated give $e^{12} \approx 1.6 \times 10^5$, already overflowing. Gradients of rare embedding rows are often around $10^{-8}$, below fp16's subnormal floor of about $6 \times 10^{-8}$, so they flush to zero. Hence dynamic loss scaling: multiply the loss by $S$ (say $2^{16}$), unscale before the update, and back off when infs appear.

**bf16 fails on precision.** It has fp32's range, so no loss scaling is needed, which is why it became the default for large models. But with only 8 significant bits, near 1.0 the spacing between representable numbers is $2^{-7} \approx 0.0078$, so the nearest-even rounding of $1.0 + 10^{-4}$ is $1.0$. A weight of magnitude 1 receiving a learning-rate-scaled update of $10^{-4}$ never moves. Over thousands of steps that is the whole training signal. This is the concrete reason master weights stay in fp32 (or bf16 with stochastic rounding or Kahan-style compensation).

**What stays in fp32 in a typical recipe:**

- Master weights and the optimizer moments. Adam's $v_t$ holds squared gradients, which span a huge dynamic range; $\sqrt{v_t}$ of a tiny value in low precision produces exploding $m_t / \sqrt{v_t}$ ratios.
- Reductions: the softmax log-sum-exp, loss sums over a batch, LayerNorm and RMSNorm statistics, gradient-norm computation for clipping. Summing $10^5$ bf16 values in bf16 loses everything below the running sum's epsilon.
- Matmul accumulators: tensor cores take bf16 or fp8 inputs but accumulate in fp32. This is why bf16 GEMMs are fine while bf16 hand-written sums are not.

What can be low precision: activations, weights as fed to the matmul, and gradients flowing backward (bf16), and in fp8 training the GEMM inputs with scaling factors.

**fp8.** With 3 mantissa bits, fp8 is only viable with scaling: E4M3 for forward weights and activations, E5M2 for gradients (more range), and a scale factor per tensor (delayed scaling from an amax history) or, more robustly, per block of 32 to 128 elements (microscaling formats such as MXFP8). Outlier features in transformers make per-tensor scaling fragile, because one large activation forces the scale to waste the range for everything else.

**Recsys-specific note.** Embedding tables are often the largest tensor. Storing them in fp16 or int8 for serving is safe; training them with low-precision optimizer state is where rare IDs silently stop learning, because their accumulated updates are both small and infrequent.

</details>

**Follow-ups:**

- Why does bf16 not need loss scaling but fp16 does?
- How does stochastic rounding let you keep bf16 master weights?
- Where would you put the fp32 cast in a softmax over a 1M-item catalogue?

**Red flags:**

- Thinks bf16 is "more precise" than fp16.
- Keeps Adam moments in fp16 without justification.
- Has never heard of loss scaling or cannot explain why it exists.

### Depth

#### Q02.7 — Temperature in contrastive retrieval
`Level: Senior` · `Type: Concept` · `Time: ~12 min`

**Ask:** "In our in-batch contrastive retriever with cosine similarity, we tuned temperature to 0.05. A colleague changed it to 0.2 and recall dropped; another set it to 0.01 and training became unstable and recall also dropped. Explain both, mechanistically."

**Listen for:**

- Gradient weight per negative proportional to its softmax probability
- Low $\tau$: focus on hardest negatives, including false negatives; gradients scaled by $1/\tau$, instability
- High $\tau$: near-uniform weighting, weak separation, uniformity vs alignment trade-off
- Optimal $\tau$ depends on batch size, number of false negatives, and embedding dimension
- Learnable temperature as an option with a clamp

<details markdown="1">
<summary>Model answer</summary>

Loss for query $q$ with positive $d^+$ and in-batch negatives $d_j$, $s = \cos$:

$$
\mathcal{L} = -\frac{s^+}{\tau} + \log\left(e^{s^+/\tau} + \sum_j e^{s_j/\tau}\right).
$$

Gradient with respect to a negative's similarity: $\partial\mathcal{L}/\partial s_j = p_j/\tau$, where $p_j = e^{s_j/\tau}/Z$. So each negative is pushed away with force proportional to its softmax probability.

**$\tau = 0.2$ (too high).** Similarities lie in $[-1,1]$; divided by 0.2 they span $[-5,5]$. The softmax over hundreds of negatives is relatively flat, so all negatives get similar weight. The model learns coarse separation (push everything a bit away) but little fine-grained discrimination among near neighbours. Wang and Liu (2021) framed this as the uniformity-tolerance trade-off: high temperature gives tolerant, less uniform embeddings that lose discrimination for hard cases.

**$\tau = 0.01$ (too low).** Logits span $[-100,100]$; the softmax is nearly one-hot on the hardest negative. The gradient is dominated by one or two negatives per query, which in a recommendation batch are often false negatives (another item the user would have liked). The model is pushed to separate genuinely similar items. Gradients are scaled by $1/\tau = 100$, so with the same learning rate effective steps are large and training is unstable. In fp16, the logits can also overflow `exp`.

**Why 0.05 worked and why it is not universal.** The optimal temperature depends on batch size (more negatives means more hard negatives per batch, so you can afford a slightly higher $\tau$), on the false-negative rate of your data, and on embedding dimension (higher dimension gives more room). Re-tune it whenever batch size or negative sampling changes. A learnable temperature (as in CLIP, initialised at 0.07 and clamped, e.g., logit scale at most 100) is a reasonable default but still interacts with learning rate.

</details>

**Follow-ups:**

- What does temperature do at inference time? (Nothing for ranking: monotone. It matters only if scores are used as probabilities or mixed.)
- How do you detect false negatives dominating? (Inspect top-weighted negatives; measure how many are positives for the same user in held-out data.)

**Red flags:**

- "Temperature just scales the logits so it doesn't matter"
- No link to gradient weighting

#### Q02.8 — Derive InfoNCE as a mutual information lower bound
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** "Show that minimising InfoNCE maximises a lower bound on mutual information between query and item. What does the bound imply about batch size, and why might that implication mislead you in recommendation?"

**Listen for:**

- Sets up the $K$-way classification of the positive among $K$ samples
- Optimal critic is proportional to the density ratio $p(y\mid x)/p(y)$
- Arrives at $I \ge \log K - \mathcal{L}$, noting the approximation step or the rigorous argument
- Bound saturates at $\log K$; high-bias estimator of MI
- Caveat: better MI bound does not mean better retrieval; tightness not the goal; negatives not from marginal in practice

<details markdown="1">
<summary>Model answer</summary>

Setup: draw $(x, y_1)$ from the joint $p(x,y)$ and $y_2,\dots,y_K$ i.i.d. from the marginal $p(y)$. The positive's index is hidden. InfoNCE is the cross-entropy of identifying it:

$$
\mathcal{L} = -\mathbb{E}\left[\log\frac{e^{f(x,y_1)}}{\sum_{j=1}^K e^{f(x,y_j)}}\right].
$$

**Optimal critic.** The Bayes-optimal posterior that sample $i$ is the positive is

$$
P(i \mid x, y_{1:K}) = \frac{p(y_i\mid x)\prod_{l\ne i}p(y_l)}{\sum_j p(y_j\mid x)\prod_{l\ne j}p(y_l)} = \frac{p(y_i\mid x)/p(y_i)}{\sum_j p(y_j\mid x)/p(y_j)}.
$$

So the optimal $e^{f}$ is proportional to the density ratio $r(x,y) = p(y\mid x)/p(y)$.

**Bound.** Plug in the optimal critic:

$$
\mathcal{L}^{\text{opt}} = \mathbb{E}\log\left(1 + \frac{1}{r(x,y_1)}\sum_{j=2}^K r(x,y_j)\right).
$$

For large $K$, $\sum_{j\ge2} r(x,y_j) \approx (K-1)\,\mathbb{E}_{y\sim p(y)}[r(x,y)] = K-1$, since $\mathbb{E}_{p(y)}[p(y\mid x)/p(y)] = 1$. Hence

$$
\mathcal{L}^{\text{opt}} \approx \mathbb{E}\log\left(1 + \frac{K-1}{r(x,y_1)}\right) \ge \mathbb{E}\log\frac{K}{r(x,y_1)} = \log K - I(X;Y),
$$

using $\mathbb{E}[\log r(x,y_1)] = I(X;Y)$ under the joint. This is the original heuristic argument (van den Oord et al., 2018); it is not a proof, because both the large-$K$ approximation and the step $1 + (K-1)/r \ge K/r$ (which needs $r \ge 1$) are loose. The rigorous version (Poole et al., 2019) shows that for any critic $f$, $I(X;Y) \ge \log K - \mathcal{L}(f)$ holds exactly, by writing InfoNCE as a multi-sample variational bound. Since training minimises $\mathcal{L}(f)$, it maximises this lower bound.

**Implications.**

- The bound can never exceed $\log K$: with 1,024 negatives, at most $\log 1024 \approx 6.9$ nats. If true MI is larger (as it is for fine-grained item identity), the bound is loose; more negatives raise the ceiling. This motivates large batches, memory banks and cross-device negative gathering.
- It is a high-bias, low-variance estimator; as an MI estimate it is poor, which is fine because we do not need the number.

**Why it misleads in recommendation.**

1. **Negatives are not from the marginal over items you care about.** In-batch negatives follow the item frequency distribution, so the learned critic approximates $p(y\mid x)/q(y)$ with $q$ the sampling distribution; that is the logQ issue (Q02.9).
2. **False negatives.** In recommendation, many "negatives" are things the user would also like; more negatives means more false negatives, so beyond a point bigger batches hurt.
3. **MI is not the business objective.** Maximising MI rewards distinguishing items precisely, including by attributes irrelevant to user value; tighter bounds do not monotonically improve recall@k or downstream engagement. Tschannen et al. (2020) showed that MI maximisation alone does not explain representation quality.

</details>

**Follow-ups:**

- What is the critic learned at the optimum for a dot-product model? ($q^\top d \approx \log p(d\mid q) - \log p(d) + c(q)$: a PMI, which demotes popular items; whether you want that depends on the product.)
- How does a memory bank or MoCo queue change the bound? (More negatives, but stale embeddings; momentum encoder reduces inconsistency.)

**Red flags:**

- Claims InfoNCE "computes" mutual information
- Thinks the bound grows without limit as training proceeds

#### Q02.9 — Sampled softmax and the logQ correction
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** "Our two-tower model uses in-batch negatives. Derive why we need a logQ correction, what it corrects, how you'd estimate $Q$ in a streaming setting, and what happens if you forget it."

**Listen for:**

- Full softmax over catalogue; partition function as expectation under $Q$
- Importance-sampling estimate leads to logits $s_j - \log Q(j)$
- Without correction, the learned score is biased by $-\log Q$: popular items demoted
- Streaming frequency estimation (e.g., step-gap hashing); mixing in-batch with uniform negatives
- Correction applied in training only, not at serving

<details markdown="1">
<summary>Model answer</summary>

Target: maximum likelihood under the full softmax over catalogue $\mathcal{C}$:

$$
p(i\mid x) = \frac{e^{s(x,i)}}{Z(x)}, \qquad Z(x) = \sum_{j\in\mathcal{C}} e^{s(x,j)}.
$$

The gradient of $-\log p(i\mid x)$ is $-\nabla s(x,i) + \mathbb{E}_{j\sim p(\cdot\mid x)}[\nabla s(x,j)]$; the expectation over the whole catalogue is too expensive. Importance sampling with proposal $Q$:

$$
Z(x) = \sum_j Q(j)\,\frac{e^{s(x,j)}}{Q(j)} = \mathbb{E}_{j\sim Q}\left[e^{s(x,j) - \log Q(j)}\right] \approx \frac1m\sum_{j\in S} e^{s(x,j) - \log Q(j)}.
$$

So in the sampled softmax over the set $S$ (the positive plus sampled negatives), each logit is replaced by $s(x,j) - \log Q(j)$. The constant $1/m$ does not affect the softmax.

**What goes wrong without it.** In-batch negatives are the other positives in the batch, so $Q(j)$ is proportional to item $j$'s frequency in training data. Popular items appear as negatives far more often than under uniform sampling. Uncorrected, the sampled-softmax optimum is

$$
s(x,j) \approx \log p(j\mid x) - \log Q(j) + c(x),
$$

i.e., the model learns scores that subtract the log popularity. At serving time, retrieving by $s$ over the full catalogue under-ranks popular items, often severely. (Interestingly, some teams like the result as "debiasing"; but it is uncontrolled and its strength depends on batch size and data mix. If you want popularity demotion, add it explicitly.)

With correction during training, the learned $s$ approximates $\log p(j\mid x)$ up to a constant, and serving uses $s$ without any correction.

**Estimating $Q$ in streaming.** Items appear and disappear, so counts must be online. Yi et al. (2019) estimate frequency from the average number of steps between consecutive appearances of an item, using hashed arrays updated each batch: $\hat Q(j) \approx 1/(\text{gap}_j \cdot B)$. Alternatives: count-min sketch of recent occurrences with decay. For the positive, apply the same correction since it also came from the batch.

**Mixed negatives.** In-batch negatives are biased toward the head; adding uniformly sampled negatives (with their own $Q = 1/\lvert\mathcal{C}\rvert$ corrected) improves coverage of the tail. Combine them in one softmax with their respective $\log Q$ terms.

**Caveats.** The correction makes the estimator consistent as $m\to\infty$ but is still biased for small $m$; with cosine similarity and temperature, apply the correction after temperature scaling: logits $s/\tau - \log Q$. Accidental-hit removal (masking negatives equal to the positive) is needed for popular items that appear twice in a batch.

</details>

**Follow-ups:**

- Should you apply the correction at serving? (No; the training-time correction was to estimate the full softmax; serving ranks by $s$.)
- Your recall on tail items drops after adding the correction. Is that a bug? (Possibly not; the uncorrected model was over-promoting tail; decide the desired trade-off explicitly.)

**Red flags:**

- Adds $+\log Q$ instead of subtracting, or applies at serving
- Does not know in-batch negatives follow item frequency

#### Q02.10 — Implicit-feedback matrix factorisation with ALS
`Level: Senior` · `Type: Math` · `Time: ~15 min`

**Ask:** "Derive the ALS update for implicit-feedback matrix factorisation with confidence weighting. How do you make it scale to 100M users and 10M items, and when would you still use it instead of a two-tower model?"

**Listen for:**

- Preference/confidence split, $c_{ui} = 1 + \alpha r_{ui}$
- Normal equations per user; the $Y^\top Y$ precomputation trick
- Complexity $O(k^2 n_u + k^3)$ per user, embarrassingly parallel
- Choice of $\alpha$ and the meaning of zeros as weak negatives
- Pragmatic positioning: strong baseline, cheap, transductive; two-tower for features and cold start

<details markdown="1">
<summary>Model answer</summary>

Objective: $\sum_{u,i}c_{ui}(p_{ui} - x_u^\top y_i)^2 + \lambda(\sum\lVert x_u\rVert^2 + \sum\lVert y_i\rVert^2)$.

Fix $Y$. For user $u$, let $C^u = \mathrm{diag}(c_{u\cdot})$ and $p_u$ the preference vector. The objective in $x_u$ is a weighted least squares:

$$
\nabla_{x_u} = -2Y^\top C^u(p_u - Yx_u) + 2\lambda x_u = 0 \Rightarrow x_u = (Y^\top C^u Y + \lambda I)^{-1}Y^\top C^u p_u.
$$

Naively $Y^\top C^u Y$ costs $O(k^2 n)$ with $n$ items. But $C^u = I + (C^u - I)$ and $C^u - I$ is non-zero only on the $n_u$ items the user interacted with:

$$
Y^\top C^u Y = Y^\top Y + \sum_{i\in\mathcal{I}_u}(c_{ui}-1)\,y_i y_i^\top.
$$

$Y^\top Y$ ($k\times k$) is computed once per sweep. Similarly, $Y^\top C^u p_u = \sum_{i\in\mathcal{I}_u}c_{ui}y_i$ because $p_{ui}=0$ elsewhere. Per user: $O(k^2 n_u)$ to build the matrix and $O(k^3)$ to solve (Cholesky or conjugate gradient). Item updates are symmetric.

Scale: users are independent given $Y$, so shard users across workers and broadcast $Y$ (10M items $\times$ 128 floats = 5 GB; feasible to broadcast or partition with a join). Total cost per sweep is $O(k^2 N_{\text{nnz}} + (m+n)k^3)$; with $k=128$, $N_{\text{nnz}}=10^{10}$, this is a few hours on a modest cluster. Conjugate gradient with a few iterations warm-started from the previous solution avoids the $k^3$ term.

Hyperparameters: $\alpha$ (confidence scale, often 10-40 for counts, or use a log transform), $\lambda$, $k$. Zeros are weak negatives with weight 1, so $\alpha$ sets the positive-to-negative weight ratio. Popular items get large weight from many users; frequency-based down-weighting of negatives (eALS-style) helps.

When ALS still wins: as a strong, cheap baseline for candidate generation or as a feature generator (user and item factors fed into rankers); for catalogues with dense interaction history and few side features; when you need deterministic convergence and simple retraining. Two-tower models win when features matter (cold start, context, text and image), when you need inductive generalisation to new users and items, or when the objective is a softmax over the catalogue rather than squared error. Well-tuned MF baselines are notoriously hard to beat on academic benchmarks (Rendle et al., 2019-2020 revisited this point); treat that as a warning when evaluating new models.

</details>

**Follow-ups:**

- How do you get an embedding for a new user without retraining? (Fold-in: one ALS step for that user given $Y$; that is inference in a least-squares model.)
- Why is squared loss on binary preferences acceptable? (Ranking quality matters, not probabilities; and it gives closed forms.)

**Red flags:**

- Treats missing entries as missing (explicit-feedback formulation) on implicit data
- Builds $Y^\top C^u Y$ over all items per user

#### Q02.11 — Optimizers for huge sparse embedding tables
`Level: Senior` · `Type: Design` · `Time: ~15 min`

**Ask:** "Our CTR model has a 2 TB embedding table plus a 200 MB dense network. We use Adam for everything and hit memory limits; also, rare IDs seem to learn slowly or not at all. What optimizer setup would you use and why?"

**Listen for:**

- Adam state is 2x parameters; row-wise Adagrad state about $1/d$
- Dense Adam on sparse rows: moment decay and phantom updates; lazy variants change semantics
- Per-coordinate adaptivity helps rare IDs; Adam epsilon and bias correction for rarely updated rows
- Mixed optimizers: row-wise Adagrad or SGD for embeddings, AdamW for dense
- Regularisation of embeddings (frequency-aware) and LR separation

<details markdown="1">
<summary>Model answer</summary>

**Memory.** Adam stores $m$ and $v$ per parameter: a 2 TB fp32 table needs another 4 TB. Row-wise Adagrad keeps one accumulator per row: for $d=64$ that is $1/64$ of the table, about 31 GB. This alone usually decides the question.

**Semantics on sparse rows.** With dense Adam, a row not in the batch has zero gradient, but its $m$ is non-zero and decays, so it keeps moving for many steps after its last appearance: updates driven by stale momentum. Its $v$ also decays, so when the ID appears again, $\sqrt{\hat v}$ may be tiny and the step huge (bounded only by $\epsilon$). "Lazy Adam" updates moments only for touched rows, which fixes the phantom updates but means the per-row bias correction and decay are per-occurrence, not per-step, a different algorithm whose hyperparameters do not transfer.

**Rare IDs learning slowly.** With plain SGD, a rare ID gets a handful of small steps. Adagrad's per-coordinate step $\eta/\sqrt{G}$ is large when the accumulated squared gradient $G$ is small, so rare IDs learn quickly; frequent ones settle. That is the behaviour you want and why Adagrad-family optimizers dominated sparse logistic regression and remain standard for embeddings. FTRL-Proximal adds L1 for sparsity and is still used for wide linear parts.

**Recommended setup:**

- Embeddings: row-wise Adagrad (or row-wise Adam with lazy updates if empirically better), with a separate learning rate, initial accumulator value (e.g., 0.1) to avoid giant first steps, and frequency-aware regularisation (L2 applied only when the row is touched, scaled by inverse frequency) to avoid over-regularising rare rows.
- Dense network: AdamW with warmup and cosine or linear decay.
- Admission and eviction: do not allocate rows for IDs seen once (count-min sketch admission), evict stale rows; this also reduces overfitting on noise IDs.
- Precision: store embeddings in fp16 or bf16 or even int8 with fp32 accumulators held only for "hot" rows or use stochastic rounding; validate on a frequency-stratified metric.

Measure success by AUC or log-loss stratified by ID frequency bucket; the tail bucket should improve without the head regressing.

</details>

**Follow-ups:**

- Why does Adagrad's monotone LR decay matter less for embeddings than for dense layers? (Each row sees relatively few updates; decay is per row; dense layers see every step.)
- How does asynchronous training (parameter servers) interact with this? (Staleness on hot rows; Adagrad's damping on hot rows helps.)

**Red flags:**

- "Use Adam with a smaller learning rate"
- Unaware of optimizer state memory

#### Q02.12 — Log-loss vs AUC
`Level: Senior` · `Type: Concept` · `Time: ~10 min`

**Ask:** "For a CTR model, offline AUC improved by 0.002 but log-loss got worse. Which do you trust, and what's the decision process? Also, why do some teams report normalised entropy rather than log-loss?"

**Listen for:**

- AUC is pairwise ranking quality across all impressions, insensitive to calibration
- Log-loss is a proper scoring rule: penalises miscalibration and confidence
- Global AUC mixes cross-query/user comparisons that serving never makes; per-user or per-request AUC (GAUC)
- Normalised entropy accounts for base rate drift
- Decision depends on consumer: auctions need calibration; pure ranking may not

<details markdown="1">
<summary>Model answer</summary>

AUC equals the probability that a random positive scores above a random negative (the Mann-Whitney statistic). It ignores score values. Log-loss $-\frac1n\sum y\log\hat p + (1-y)\log(1-\hat p)$ is a strictly proper scoring rule: its expected value is minimised only by the true probability, so it measures both discrimination and calibration.

AUC up with log-loss worse usually means: better ordering, worse calibration (e.g., overconfident). Or: a gain on pairs that do not matter (comparing impressions from different users, which global AUC includes but serving never ranks against each other) combined with loss elsewhere. Check GAUC (impression-weighted per-user or per-request AUC) and the calibration ratio by segment.

Decision process:

- If predictions feed an auction, bid optimisation or multi-objective blend, calibration is a first-class requirement; a log-loss regression is a blocker unless fixed by a calibration layer, then re-evaluate log-loss after calibration.
- If the score is used only to rank within a request, GAUC is closer to what matters; log-loss after recalibration tells you whether the discrimination improved.
- In either case, small offline deltas (0.002 AUC) are within the noise of many pipelines; run a bootstrap over days and users to get confidence intervals before arguing.

**Normalised entropy.** $\mathrm{NE} = \mathrm{logloss}/H(\bar p)$, where $H(\bar p)$ is the entropy of the empirical base rate. Log-loss mechanically drops if the base rate moves toward 0 or 1, even with no model change; NE removes that effect, making comparisons across days, surfaces and traffic segments meaningful. With base CTR 2%, $H \approx 0.098$ nats; a model with log-loss 0.088 has NE about 0.90, a 10% improvement over predicting the base rate.

</details>

**Follow-ups:**

- Can AUC improve when every prediction gets worse in log-loss? (Yes; e.g., applying a monotone distortion to an improved ranking.)
- What is a proper scoring rule that is less sensitive to rare confident errors? (Brier score; bounded penalties; but less sensitive to tail probabilities, which matter in ads.)

**Red flags:**

- "AUC is the metric, log-loss doesn't matter"
- Unaware that global AUC includes cross-user pairs

#### Q02.13 — Adam vs AdamW: what decoupled weight decay actually changes
`Level: Senior` · `Type: Math` · `Time: ~12 min`

**Ask:** Write the update for Adam with L2 regularisation and for AdamW. Show why they are not equivalent, unlike in plain SGD. Then: which parameters in a two-tower recommender should get weight decay, and what goes wrong if you apply it to the embedding tables naively?

**Listen for:**

- In SGD, L2 penalty and weight decay are the same up to a reparameterisation of the coefficient.
- In Adam, the L2 gradient $\lambda\theta$ is divided by $\sqrt{\hat v_t} + \epsilon$, so parameters with large gradient variance are regularised less.
- AdamW applies $-\eta\lambda\theta$ directly, outside the adaptive preconditioner.
- Exclude biases, norm gains and usually embeddings (or use frequency-aware decay) from weight decay.
- Naive decay on sparse rows: rows not touched in a batch either never decay (lazy) or decay every step without signal (dense), both distorting rare IDs.

<details markdown="1">
<summary>Model answer</summary>

**SGD.** With loss $L(\theta) + \tfrac{\lambda}{2}\lVert\theta\rVert^2$:

$$
\theta_{t+1} = \theta_t - \eta\left(g_t + \lambda\theta_t\right) = (1 - \eta\lambda)\theta_t - \eta g_t
$$

which is exactly multiplicative weight decay with rate $\eta\lambda$. The two views coincide.

**Adam with L2.** The penalty gradient enters the moments: $\tilde g_t = g_t + \lambda\theta_t$, $m_t$ and $v_t$ are built from $\tilde g_t$, and

$$
\theta_{t+1} = \theta_t - \eta \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

The decay part of the step is roughly $\eta\lambda\theta / \sqrt{\hat v_t}$ per coordinate. Coordinates with large historical gradients (large $v$) are barely regularised; coordinates with tiny gradients are regularised heavily. The regulariser is no longer "shrink all weights uniformly"; it is entangled with gradient scale, and in practice it regularises the wrong parameters.

**AdamW.** Decouple:

$$
\theta_{t+1} = \theta_t - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\theta_t\right)
$$

Now every coordinate shrinks at the same relative rate $\eta\lambda$ per step, independent of the preconditioner. Two practical consequences: the optimal $\lambda$ couples to the learning-rate schedule (the effective decay is $\eta_t\lambda$, so it anneals with the schedule), and the equilibrium weight norm is set by a balance between the normalised update size and the decay, which is why AdamW with $\lambda \approx 0.01$ to $0.1$ is a robust default for transformers.

**Which parameters to decay.** Standard practice groups parameters:

- Decay: dense weight matrices in the towers and MLPs.
- No decay: biases, LayerNorm/RMSNorm gains, and usually the embedding tables, plus any scalar such as a learned temperature. Decaying a learned temperature or a norm gain pulls it towards zero and fights the model's ability to set its own scale.

**The embedding-table trap.** Embedding gradients are sparse: a row receives a gradient only when its ID appears in the batch. Two implementations, two failure modes:

- Dense decay (shrink every row every step): a long-tail ID that appears once per 10,000 steps receives about $10^4$ decay steps per gradient step and is driven towards zero; its score collapses to the "unknown item" region. You have built an accidental popularity bias.
- Lazy decay (shrink only rows touched in the batch): head IDs are decayed constantly, tail IDs almost never, so regularisation strength is proportional to frequency, the opposite of what you usually want, since the tail is where overfitting happens.

Better options: frequency-aware L2 applied in the loss on the batch's rows only, scaled inversely to frequency (or the reverse, depending on the goal); norm constraints such as max-norm or unit-norm embeddings with a temperature; or simply no decay plus dropout and early stopping. Sparse optimizers (row-wise Adagrad, lazy Adam) need to be chosen together with the regulariser, not independently.

</details>

**Follow-ups:**

- Why does the optimal weight decay change when you double the training length with a cosine schedule?
- How does weight decay interact with layers followed by normalisation, where the function is scale-invariant in the weights?
- What would you monitor to detect over-decayed tail embeddings?

**Red flags:**

- Claims L2 and weight decay are always identical.
- Applies the same decay to every parameter including norm gains and temperature.
- Does not consider gradient sparsity when regularising embedding tables.

#### Q02.14 — Streaming softmax over a catalogue that does not fit in memory
`Level: Senior` · `Type: Coding` · `Time: ~15 min`

**Ask:** You must compute the full-softmax probability of the positive item and the expected item embedding $\sum_i p_i e_i$ for a query, over 50M items scored in chunks on several devices. You cannot materialise all logits. Write the single-pass, numerically stable merge, and explain how it generalises across devices. Where else does this trick appear?

**Listen for:**

- A running max $m$, running normaliser $s = \sum e^{z_i - m}$ and running weighted sum, rescaled by $e^{m_\text{old} - m_\text{new}}$ when the max increases.
- The merge is associative and commutative, so it works as a tree reduction across chunks and devices.
- Output: $\log p_+ = z_+ - (m + \log s)$.
- Recognition that this is the core of FlashAttention and of distributed full-softmax evaluation.

<details markdown="1">
<summary>Model answer</summary>

**State.** For a set of logits $\{z_i\}$ with value vectors $\{e_i\}$, keep a triple $(m, s, a)$:

$$
m = \max_i z_i, \quad s = \sum_i e^{z_i - m}, \quad a = \sum_i e^{z_i - m} e_i
$$

Then $\log Z = m + \log s$ and $\sum_i p_i e_i = a / s$. Every exponent is $\le 0$, so nothing overflows.

**Merge.** Two partial states combine as:

$$
m = \max(m_1, m_2), \quad s = s_1 e^{m_1 - m} + s_2 e^{m_2 - m}, \quad a = a_1 e^{m_1 - m} + a_2 e^{m_2 - m}
$$

This is associative and commutative, so the same function serves a sequential scan over chunks, a tree all-reduce across devices, or a map-reduce job.

```python
import numpy as np

def chunk_state(z, E):
    # z: [n] logits, E: [n, d] item embeddings for this chunk
    m = z.max()
    w = np.exp(z - m)
    return m, w.sum(), w @ E

def merge(st1, st2):
    m1, s1, a1 = st1
    m2, s2, a2 = st2
    m = max(m1, m2)
    c1, c2 = np.exp(m1 - m), np.exp(m2 - m)
    return m, s1 * c1 + s2 * c2, a1 * c1 + a2 * c2

def full_softmax_stats(q, chunks, pos_logit):
    state = (-np.inf, 0.0, 0.0)
    for E in chunks:                       # stream from disk or other shards
        z = (E @ q).astype(np.float64)     # accumulate statistics in high precision
        state = merge(state, chunk_state(z, E))
    m, s, a = state
    log_z = m + np.log(s)
    return pos_logit - log_z, a / s        # log p(pos), expected embedding
```

The initial state $(-\infty, 0, 0)$ is the identity: $e^{-\infty - m} = 0$. Guard the corner case where both maxima are $-\infty$ (an empty or fully masked chunk) to avoid $(-\infty) - (-\infty) = \text{NaN}$; real implementations special-case it.

**Gradient for free.** The gradient of $-\log p_+$ with respect to the query is $\sum_i p_i e_i - e_+ = a/s - e_+$, so the same pass yields the exact full-softmax gradient. This is how you evaluate how biased a sampled-softmax gradient is: compare against the exact gradient on a held-out set of queries.

**Across devices.** Each shard computes its local triple; an all-reduce with the custom merge (or two collectives: all-reduce max for $m$, then all-reduce sum of rescaled $s$ and $a$) gives the global state. Communication is $O(d)$ per query, independent of catalogue size. That is the key point: a full softmax over a sharded 50M-item table costs one pass of compute plus a tiny reduction, which makes exact evaluation feasible even if training uses sampled negatives.

**Where it appears.**

- FlashAttention: attention is a softmax-weighted sum of values; the online merge lets the kernel tile over keys without writing the $n \times n$ score matrix to HBM.
- Vocabulary-parallel cross-entropy in LLM training, where the output vocabulary is sharded across tensor-parallel ranks.
- Log-sum-exp pooling and any "logsumexp over a stream" in sequence models.

**Complexity.** $O(N d)$ compute, $O(d)$ memory per query, one pass. Precision: compute logits in bf16 if you must, but accumulate $s$ and $a$ in fp32 or fp64.

</details>

**Follow-ups:**

- How would you compute the exact gradient with respect to every item embedding in the same budget? What extra pass is needed?
- How does this change if you only need top-k probabilities?
- Why is the two-collective version (max, then sum) slightly more expensive than a single custom reduction?

**Red flags:**

- Materialises all 50M logits or computes $\sum e^{z_i}$ without subtracting a max.
- Uses a global max computed in a separate pass without realising one pass suffices.
- Cannot connect the trick to FlashAttention or distributed cross-entropy.

### Staff

#### Q02.15 — Large-batch contrastive training
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** "We want to scale our two-tower contrastive training from batch 4,096 on 8 GPUs to batch 65,536 on 128 GPUs to finish in a day. What changes in the optimisation and the objective, and how do you de-risk it?"

**Listen for:**

- Batch size changes number of negatives: objective, optimal temperature and popularity bias all shift
- LR scaling rules (linear for SGD, square root for Adam) with warmup; critical batch size
- Cross-device negative gathering: all-gather cost and gradient correctness
- False negatives increase with batch size; accidental hits
- De-risking: scaling sweeps at intermediate sizes; monitoring gradient noise scale; matching evaluation

<details markdown="1">
<summary>Model answer</summary>

**Objective change.** With in-batch negatives, each query now has 65,535 candidates instead of 4,095. The InfoNCE ceiling rises from $\log 4096 \approx 8.3$ to $\log 65536 \approx 11.1$ nats; hard negatives appear more often, so the loss becomes more discriminative. Consequences: the optimal temperature usually shifts; the sampling distribution $Q$ per negative is the same but each popular item appears many more times per batch, so logQ correction and accidental-hit masking become more important; and the false-negative count per query grows roughly linearly. Decide whether to gather negatives globally (all-gather embeddings, $O(B \cdot d)$ communication per step, fine for $d=128$) or keep local negatives per device (cheaper, fewer negatives). If global, ensure gradients flow correctly through gathered embeddings (the default all-gather does not backpropagate to other devices; use a differentiable gather or compute loss so each device's own embeddings receive gradients).

**Optimisation.** For Adam-family, start with $\eta \propto \sqrt{B}$ (a factor of 4 for $16\times$ batch), longer warmup (e.g., 2-5% of steps), and verify; beyond the critical batch size, increasing batch no longer reduces steps proportionally, so the wall-clock gain is less than $16\times$. Estimate the gradient noise scale at the current setup; if $B_{\text{noise}}$ is around 8k, going to 65k gives diminishing returns. LAMB or LARS help at very large batch for dense layers; embedding tables keep row-wise Adagrad.

**Embedding tables.** With 16x more examples per step, each hot row gets many gradient contributions summed per step; Adagrad accumulators grow faster; per-row effective learning rate changes. Rare rows are unchanged per occurrence but see fewer steps. Re-tune embedding LR.

**De-risking plan:**

1. Run 4k, 16k and 65k with scaled hyperparameters on a fixed data budget; compare recall@k stratified by popularity and by query type, not just loss (loss is not comparable across batch sizes).
2. Sweep temperature at the target batch.
3. Track gradient norm, update-to-weight ratios per layer, and loss spikes.
4. Hold total examples seen constant to separate "more negatives" from "more data".
5. Confirm online with a short A/B since offline metrics may reward head-popularity shifts.

</details>

**Follow-ups:**

- The loss at 65k is higher than at 4k. Regression? (No: more negatives make the task harder; compare retrieval metrics.)
- Could you get the negatives benefit without large batches? (Memory bank or cross-batch memory with stale embeddings; GradCache to decouple batch size from memory.)

**Red flags:**

- Scales LR linearly with Adam and no warmup
- Compares training loss across batch sizes

#### Q02.16 — Compressing embeddings: PCA, dimension and PQ
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** "Our 768-dimensional item embeddings for 500M items cost too much to serve. Options on the table: train a smaller model, PCA to 128, product quantisation, or Matryoshka-style training. Walk me through the linear algebra of each and how you'd choose."

**Listen for:**

- Memory arithmetic: 500M x 768 x 4 bytes = about 1.5 TB
- PCA: Eckart-Young optimality for reconstruction, not for ranking; anisotropy; renormalisation
- PQ: subspace codebooks, ADC, OPQ rotation; recall vs memory; re-ranking with full vectors
- Matryoshka: nested prefixes trained jointly
- Measure via recall@k against exact search, and end-to-end metrics

<details markdown="1">
<summary>Model answer</summary>

Baseline memory: $5\times10^8 \times 768 \times 4$ B $\approx 1.54$ TB in fp32.

**PCA to 128.** Compute the covariance (on a sample), keep the top 128 eigenvectors, project. Eckart-Young says this minimises reconstruction error in squared norm; retrieval cares about preserving inner products for the queries you actually see, a related but different objective. If embeddings are anisotropic (common for pretrained text encoders), the top components often encode frequency or generic "this is a document" directions; the remaining variance might be what discriminates. So measure recall, and consider whitening or removing the top component. Queries must be projected with the same matrix. Memory: 256 GB fp32 or 128 GB fp16.

**Product quantisation.** Split into $M$ subvectors (e.g., $M=96$, 8 dims each), 256 centroids per subspace, 1 byte per subspace: 96 bytes per item, 48 GB total. Asymmetric distance computation keeps the query in full precision. Error is the sum of per-subspace quantisation errors; OPQ rotates to balance energy across subspaces. Recall drop at $M=96$ for 768-d is usually modest; standard practice is to retrieve 10x candidates with PQ and re-rank with full or fp16 vectors stored on SSD or a smaller tier.

**Smaller model.** Retrain with 128-d output; the model learns to use the capacity well, often better than PCA, but costs a training cycle and a full backfill.

**Matryoshka representation learning.** Train with losses on nested prefixes (first 64, 128, 256, 768 dims) so any prefix is a usable embedding. Gives a family of dimensions from one model; truncation is free at serving; quality per dimension is close to dedicated models.

**Choosing.** Build a small evaluation harness: exact search on full vectors as ground truth; recall@100 and downstream NDCG for each option at matched memory. Typical outcome at this scale: Matryoshka or a retrained 256-d model plus PQ for the ANN index, with full-precision re-ranking of a few hundred candidates. Also consider binary quantisation for a first pass if latency is critical. The decision also depends on refresh: PQ codebooks must be retrained when the embedding model changes; PCA matrices too.

</details>

**Follow-ups:**

- How do you know how many dimensions the model actually uses? (Singular value spectrum and effective rank; a sharp drop suggests compressibility.)
- Does PQ work with dot-product (non-normalised) vectors? (Yes with ADC on inner products, but norm variation complicates error; often quantise direction and norm separately.)

**Red flags:**

- PCA without re-evaluating retrieval
- Forgets to transform queries consistently

#### Q02.17 — Debugging divergence through the optimisation lens
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** "A ranking model trains fine for two days, then the loss spikes and slowly recovers, repeatedly, and eventually goes NaN. Nothing changed in the code. Give me your hypotheses in priority order and the instrumentation you'd add."

**Listen for:**

- Data hypotheses first: corrupt or extreme batches, new ID floods, label pipeline changes
- Optimisation: sharpness growth vs learning rate (edge of stability), Adam second-moment underestimation for rarely-updated parameters, epsilon
- Numerics: logits growth, fp16 overflow, unnormalised attention, embedding norm growth
- Instrumentation: per-layer gradient and update norms, max logit, embedding norm percentiles, per-batch loss with data provenance
- Mitigations: gradient clipping, lower peak LR or schedule decay, epsilon tuning, z-loss, normalisation, skipping bad batches

<details markdown="1">
<summary>Model answer</summary>

Hypotheses, ordered by base rate in production recommendation training:

1. **Data.** A burst of anomalous examples (bot traffic with extreme feature values, a backfill with a broken label join producing all-positives, a new ID range). Spikes aligned with specific data partitions are the giveaway. Log per-batch loss with partition IDs and replay the offending batch on a checkpoint.
2. **Adam with stale second moments.** Parameters that receive gradient rarely (rare feature crosses, a dormant expert, a rarely-used embedding row) have decayed $v$. When a large gradient arrives, the step $\hat m/(\sqrt{\hat v}+\epsilon)$ is huge. This creates a spike that the rest of the network then compensates for. Fixes: larger $\epsilon$ (e.g., $10^{-6}$ to $10^{-4}$), higher $\beta_2$ only if gradients are stationary (it actually makes the decay slower), update clipping (per-parameter, as in Adafactor-style RMS clipping), or row-wise Adagrad for sparse parts.
3. **Sharpness exceeding the step size.** As training proceeds, curvature along some directions grows until $\lambda_{\max}\eta > 2$; the optimizer is ejected, loss spikes, then it re-enters a flatter region. Constant learning rates in continual training are vulnerable. Reduce peak LR, add decay, or use warmup-stable-decay schedules.
4. **Numerics.** Unbounded growth of logits (in output layers or attention), embedding norms, or batch-norm statistics; eventually fp16 overflow causes inf then NaN. Watch max-abs activation per layer.
5. **Loss scaling in mixed precision.** Dynamic loss scaling normally skips steps with inf gradients; if a custom scaler or a bug lets inf through, NaN follows.

Instrumentation:

- Per-layer gradient norm, update norm, and the update-to-parameter ratio $\lVert\Delta\theta\rVert/\lVert\theta\rVert$ (healthy is often around $10^{-3}$ for dense layers).
- Max logit, max attention score, embedding norm percentiles (p50, p99, max).
- Adam $\sqrt{\hat v}$ minimum per tensor; count of parameters with $\sqrt{\hat v} < \epsilon$.
- Per-batch loss tagged with data partition; automatic dump of batches that exceed a z-score threshold.
- Periodic estimate of top Hessian eigenvalue via power iteration on a held-out batch (cheap enough to run hourly).

Mitigations in parallel with root-cause: global gradient-norm clipping (protects against single bad batches), a z-loss or logit penalty (small $(\log Z)^2$ term) to keep logits bounded, skip-batch-on-spike logic with alerting, and checkpoint rollback with a lower LR. Do not just lower the learning rate and move on: if it is data, you have a pipeline bug that will hit serving too.

</details>

**Follow-ups:**

- Gradient clipping is on and you still see spikes. Why? (Clipping bounds gradient norm, not Adam's update, which divides by a tiny $\sqrt{\hat v}$.)
- How do you distinguish data spikes from optimisation spikes quickly? (Replay the same batch on an earlier checkpoint: if loss is high, it is data.)

**Red flags:**

- "Lower the learning rate" as the only idea
- No instrumentation plan

#### Q02.18 — Debugging dimensional collapse with the singular value spectrum
`Level: Staff` · `Type: Debugging` · `Time: ~15 min`

**Ask:** A 256-dimensional two-tower retriever was upgraded with a deeper item tower and a new auxiliary loss. Training loss improved, offline recall@100 dropped 6%, and the ANN index recall at fixed latency also dropped. Someone ran an SVD on a sample of 1M item embeddings and found the top 10 singular values carry 90% of the energy. Walk through the diagnosis and the fixes.

**Listen for:**

- Dimensional collapse: embeddings occupy a low-dimensional subspace, so effective capacity is far below 256.
- A quantitative metric: effective rank via the entropy of the normalised singular values, or participation ratio.
- Hypotheses tied to the change: the auxiliary loss rewards a few shared directions; a deeper tower with a final low-rank bottleneck; loss of negatives diversity; a collapsing temperature.
- Why the ANN index got worse too: clustering and quantisation quality depend on spread.
- Fixes: decorrelation or uniformity regularisers, more and harder negatives, temperature control, projection heads, per-feature normalisation; and checking both towers.

<details markdown="1">
<summary>Model answer</summary>

**Name the symptom.** If $X \in \mathbb{R}^{n \times d}$ is the centred embedding matrix with singular values $\sigma_1 \ge \dots \ge \sigma_d$, define $p_k = \sigma_k^2 / \sum_j \sigma_j^2$ and

$$
\mathrm{erank}(X) = \exp\left(-\sum_k p_k \log p_k\right), \qquad \mathrm{PR}(X) = \frac{\left(\sum_k \sigma_k^2\right)^2}{\sum_k \sigma_k^4}
$$

An isotropic 256-dimensional cloud has erank near 256. "Top 10 carry 90% of the energy" means erank somewhere around 10 to 20. The model is effectively a 15-dimensional retriever wearing a 256-dimensional coat. Lower training loss is consistent with this: the loss is often dominated by easy in-batch negatives that a few directions separate fine, while fine-grained distinctions among the long tail need the missing dimensions.

**First, confirm it is real and localise it.** Compute erank on (a) the version before the change, (b) query embeddings and item embeddings separately, (c) per item category. Check whether centring changes the picture: a single giant common direction inflates $\sigma_1$ without true collapse (that is anisotropy, fixable by mean subtraction). Track erank over training steps: collapse that develops late points to the auxiliary loss or temperature; collapse from step zero points to architecture.

**Hypotheses tied to the change.**

1. The auxiliary loss. A classification or regression head on top of item embeddings (for example category or price prediction) rewards encoding a handful of label directions, and its gradients can dominate the contrastive gradient. Test: set the aux weight to zero, or attach the aux head to a separate projection.
2. A learnable temperature drifting down. Small $\tau$ makes the loss focus on the hardest few negatives and can sharpen along few directions; check the logged $\tau$ and clamp it.
3. Architecture. A deeper tower with a narrow intermediate layer (say 32 units) caps rank at 32 regardless of output width. ReLU stacks without normalisation also tend to rank-collapse with depth. Inspect layer widths and the per-layer erank.
4. Negatives. If the batch composition changed (fewer unique items per batch, or sampling skewed to the head), the loss stops pushing items apart in directions that matter for the tail.

**Why the ANN index also got worse.** IVF centroids and PQ codebooks assume data spread over the space. Collapsed embeddings mean many items sit in a few dense regions: lists are imbalanced, probing a fixed number of lists covers fewer true neighbours, and PQ sub-spaces that carry almost no variance waste their codes. Index recall and model recall degrade together, which is a good tell.

**Fixes, in order of cost.**

- Restore the contrastive signal: more in-batch and cross-batch negatives, logQ correction, mined hard negatives for tail items; clamp or fix $\tau$.
- Isolate auxiliary objectives behind their own projection head so they do not reshape the retrieval space.
- Add a spread regulariser: a uniformity loss $\log \mathbb{E}\, e^{-t\lVert x - y\rVert^2}$, or a decorrelation penalty on the off-diagonal of the batch covariance (VICReg or Barlow Twins style).
- Fix the architecture: remove narrow bottlenecks, add normalisation, use residual connections.
- Gate deployment on erank as a guardrail metric alongside recall, so collapse never ships silently again.

**What to tell the team.** Training loss was the wrong success signal; add the spectrum to the standard evaluation dashboard for every embedding model.

</details>

**Follow-ups:**

- How do you distinguish anisotropy (one dominant mean direction) from true dimensional collapse?
- Can you shrink the dimension to 32 after the fact and lose nothing? What would that tell you about the original model?
- Why might the query tower collapse while the item tower does not?

**Red flags:**

- Trusts the falling training loss and blames the ANN index alone.
- Has no quantitative definition of collapse.
- Proposes increasing the embedding dimension as the fix.

#### Q02.19 — Should we switch our ranker to Muon or Shampoo?
`Level: Staff` · `Type: Design` · `Time: ~15 min`

**Ask:** A research team reports that Muon (orthogonalised momentum) reached the same validation loss as AdamW in 30% fewer steps on a small transformer. Your production ranker has a 2B-parameter dense part and 400B parameters in embedding tables, retrained daily. Explain what Muon and Shampoo do mathematically, and design the evaluation that decides whether to adopt one.

**Listen for:**

- Adam is a diagonal preconditioner; Shampoo uses Kronecker-factored left and right preconditioners per weight matrix; Muon replaces the momentum matrix by its nearest semi-orthogonal matrix via Newton-Schulz iterations.
- These apply to 2D dense weight matrices only; embeddings, biases, norms and output heads stay on AdamW or Adagrad.
- Step savings must be translated into wall-clock and cost, including optimizer overhead and communication.
- Evaluation needs tuned baselines, several scales, and production metrics, not just loss on a toy.
- Daily retraining and warm starts: optimizer state migration and reproducibility.

<details markdown="1">
<summary>Model answer</summary>

**The mathematics.** For a weight matrix $W \in \mathbb{R}^{m \times n}$ with gradient $G$:

- Adam scales each entry by $1/\sqrt{v_{ij}}$, a diagonal preconditioner that ignores correlations between rows and columns.
- Shampoo keeps $L = \sum_t G_t G_t^\top$ ($m \times m$) and $R = \sum_t G_t^\top G_t$ ($n \times n$) and updates with $L^{-1/4} G R^{-1/4}$. It approximates full-matrix Adagrad with a Kronecker factorisation. Cost: inverse matrix roots, amortised by recomputing every few steps. SOAP runs Adam in Shampoo's eigenbasis and is more robust to tune.
- Muon takes the momentum $M$ with SVD $U\Sigma V^\top$ and steps along $UV^\top$, the orthogonal polar factor, which sets every singular value of the update to 1. It is computed with 5 or so Newton-Schulz iterations (matmuls only, bf16-friendly), with no extra state beyond momentum. Intuition: the steepest-descent direction under the spectral norm, so the update moves all directions of the weight matrix equally instead of being dominated by a few large singular directions.

The link: Shampoo with no accumulation (preconditioners built from the current gradient only) gives $(GG^\top)^{-1/4} G (G^\top G)^{-1/4} = U\Sigma^{-1/2}\Sigma\Sigma^{-1/2}V^\top = UV^\top$, exactly Muon's direction. Muon is memoryless Shampoo applied to momentum.

**Scope in a recommender.** Both are defined for dense 2D matrices. Embedding tables (400B parameters, sparse row updates) stay on row-wise Adagrad or sparse Adam; biases, norm gains, and typically the first layer and output heads stay on AdamW. So the candidate change affects only the 2B dense part. Ask up front whether the dense part is even the training bottleneck: in many ranking systems wall-clock is dominated by embedding lookups and communication, so a 30% step reduction on the dense part might yield a 5% wall-clock reduction.

**Evaluation design.**

1. Tuned baselines. Most "new optimizer wins" shrink once AdamW's learning rate, warmup, $\beta_2$ and weight decay are tuned. Give both arms the same tuning budget.
2. Scales. Run at 3 model scales and confirm the gain does not shrink with size; extrapolate the trend before you trust it at 2B.
3. Measure the right thing: wall-clock and accelerator-hours to target normalised cross-entropy, including Newton-Schulz overhead (a few percent of step FLOPs) and the extra all-gathers under sharded data parallel, where orthogonalisation needs the full matrix.
4. Daily retraining. Warm starts carry optimizer state; switching requires either a cold reset of state (measure the transient) or a converted state. Check that day-over-day prediction drift and calibration do not get worse.
5. Robustness: sensitivity to learning rate (a flatter basin is valuable operationally), loss-spike rate, and behaviour under feature-distribution shift.
6. Online validation: a small offline gain in normalised entropy has to show up in an A/B test, with calibration checked, since ad pricing depends on it.

**Decision rule.** Adopt if, at production scale and with tuned baselines, it delivers a material cost reduction at equal quality (or quality at equal cost) and does not increase incidents. Otherwise keep it as a research track. A reasonable expectation: a modest real gain on the dense part, and the larger win being stability and learning-rate transfer across widths.

</details>

**Follow-ups:**

- Why does Muon pair naturally with bf16 while Shampoo's inverse roots often need fp32?
- How does the update's spectral normalisation interact with learning-rate transfer across model widths?
- What would you do if the gain appears only for short training runs?

**Red flags:**

- Proposes applying Muon to embedding tables.
- Compares against an untuned AdamW baseline or uses steps instead of wall-clock.
- Ignores the daily warm-start and calibration implications.

### Principal

#### Q02.20 — Choosing the geometry for a company-wide embedding platform
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** "You're defining the embedding platform used by search, feed, ads and notifications: user, item, query and creator embeddings, consumed by dozens of models and ANN indexes. Decide the similarity function, normalisation, dimensionality and versioning policy. Defend your choices and tell me what you'd leave to individual teams."

**Listen for:**

- Treats geometry as an API contract: consumers depend on scale and semantics
- Prefers normalised embeddings plus explicit scalar side-channels (popularity, quality) as default, with reasons
- Dimensionality via nested (Matryoshka) embeddings to serve multiple cost tiers
- Versioning and backward compatibility: index rebuild cost, compatible training or learned transformations between versions
- Governance: what is standard vs team-specific; evaluation suite; deprecation

<details markdown="1">
<summary>Model answer</summary>

**Principle: an embedding is an API.** Once dozens of consumers depend on it (ANN indexes, features in rankers, clustering, analytics), its geometry, scale and semantics are a contract. Changes cost index rebuilds, feature drift in downstream models, and coordinated retraining. Design for stability and explicit side-channels.

**Similarity and normalisation: unit-norm embeddings, cosine or dot on normalised vectors, as the default.** Reasons:

- Scores are comparable across queries, surfaces and versions; thresholds and score blending become possible.
- ANN indexes are better behaved on normalised vectors (metric space, stable recall across items).
- Popularity and quality are exposed as separate, versioned scalars, not hidden in norms. Each surface decides how much prior to apply; the ads team wants different popularity treatment from notifications.

Teams that need MIPS with learned norms (e.g., a retrieval model where norm-as-prior gives measurable lift) can publish a norm scalar alongside the unit direction; the platform stores both. That preserves the option without making every consumer handle it.

**Dimensionality: nested embeddings.** Train with Matryoshka losses so prefixes of 64, 128, 256 and 512 are each usable. Cheap consumers (notifications, real-time features) take 64; first-stage retrieval takes 128 with PQ; re-ranking takes 512. One model, one backfill, many cost tiers.

**Versioning and compatibility.** Two strategies:

1. **Backward-compatible training**: new model trained with an additional loss that keeps new embeddings compatible with the old index (e.g., new queries against old items). Allows staged rollout: new query tower first, item backfill later.
2. **Learned transformation**: fit a mapping from old to new space for consumers that cannot retrain immediately.

Policy: at most two live major versions; every version ships with a compatibility report (recall of new queries against old index, alignment metrics), a deprecation date, and consumer migration tracking. Minor versions (retrains with the same recipe) must pass drift checks: neighbourhood overlap of top-k for a fixed probe set above a threshold, so downstream features do not silently shift.

**Standard vs team-specific.**

- Standardised: normalisation, the side-channel scalars, dimension tiers, versioning protocol, evaluation suite (retrieval recall per surface, cold-start, fairness slices, effective rank and anisotropy checks), freshness SLAs for item embeddings.
- Left to teams: task-specific heads or adapters on top of shared embeddings, temperatures and losses for their own fine-tuning, use of norms where justified.

**Costs and trade-offs I would state:** normalised geometry may cost a small amount of retrieval quality for surfaces that benefit from implicit popularity priors; nested training has slight quality cost at full dimension; compatibility losses constrain how far a new model can move, so plan occasional "breaking" versions with funded migration. The win is organisational velocity: a new surface can adopt embeddings in a week instead of a quarter.

</details>

**Follow-ups:**

- One team's model needs to update item embeddings hourly while others rebuild weekly. How? (Streaming item tower inference into an incremental index; compatibility guaranteed because the tower is unchanged.)
- How would you detect that a "minor" retrain has silently changed semantics? (Probe-set neighbourhood overlap, downstream feature-importance shifts, canary rankers.)

**Red flags:**

- Picks dot product because "it gave higher recall once"
- No versioning or migration strategy

#### Q02.21 — Optimizer and training infrastructure for multi-terabyte models
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** "Over the next three years our ranking models will grow from 2 TB to 20 TB of embeddings, with continual training on streaming data. Lay out the optimiser, precision and training-infrastructure strategy, including what you'd bet on and what you'd avoid."

**Listen for:**

- Memory budget arithmetic including optimizer state; row-wise or factored optimizers
- Precision strategy: low-precision storage with stochastic rounding or high-precision master copies for hot rows
- Sharding: model-parallel embeddings with all-to-all, data-parallel dense; or parameter servers; trade-offs
- Continual training: no LR decay to zero, stability safeguards, recovery
- Bets: embedding compression (hashing, quantisation, TT/low-rank), tiered memory; avoid premature exotic optimisers
- Evaluates the "embeddings vs dense compute" balance: maybe the right move is not 20 TB

<details markdown="1">
<summary>Model answer</summary>

**First question: should it be 20 TB?** Embedding size growth often tracks ID cardinality, not value. Much of the table is rarely used rows with poor estimates. Before scaling memory, measure quality vs table size per feature: hashing collision curves, admission thresholds, and the marginal AUC per TB. Recent evidence across the industry is that dense compute (sequence models, interaction layers) is the more productive scaling axis for ranking models, while embedding tables saturate. My strategy would budget growth to where marginal gains justify it.

**Optimiser state.** Adam would turn 20 TB into 60 TB. Standardise on row-wise Adagrad (or row-wise Adam variants storing a scalar second moment per row) for embeddings: state overhead about $1/d$. For dense parameters, AdamW; dense is small in comparison. Evaluate factored optimisers (Adafactor-style) for large dense components.

**Precision.** Store embeddings in fp16, bf16 or 8-bit with per-row scales; use stochastic rounding on updates so small updates are not systematically lost (with bf16's 8-bit mantissa, adding $10^{-4}$ to a value of 1.0 rounds to zero deterministically). Keep fp32 accumulators for optimizer state. Validate on tail-ID metrics, where precision losses show first.

**Sharding and hardware.**

- Model-parallel embedding sharding (table-wise, row-wise, column-wise) across accelerators with all-to-all exchange of lookups, data-parallel dense layers. This is the modern standard for synchronous training; communication volume scales with batch times number of features times dimension.
- Tiered memory: hot rows in HBM, warm in host DRAM, cold on SSD with a software cache; ID frequency is Zipfian, so a cache covering 10% of rows typically serves 90%+ of lookups.
- Parameter servers with async updates remain viable for extreme scale but bring staleness; I would avoid async for dense layers.

**Continual training.** Streaming training never "finishes": use constant or slowly decayed learning rates for dense layers with periodic warm restarts, row-wise Adagrad for embeddings (with accumulator caps or decay so long-lived rows do not freeze), and stability infrastructure: per-batch anomaly detection, automatic rollback to the last healthy checkpoint, and gating of model publication on validation metrics computed on the freshest hour.

**Bets I'd make:** compressed embeddings (mixed-dimension by frequency, hashing with learned combinations, quantisation-aware training), tiered memory with good caching, and shifting capacity to dense sequence modelling. **Bets I'd avoid:** a bespoke optimiser without a clear memory or stability motivation; async dense training; relying on a single hardware vendor's proprietary embedding stack without an abstraction layer.

**Organisation.** A small platform team owns the sharding, optimiser and precision layers with a stable API; modelling teams own features and architectures. Publish a cost model (dollars per TB-day, per marginal 0.01% NE) so product teams make informed scaling requests.

</details>

**Follow-ups:**

- How would you test that stochastic rounding matters? (Train identical models with deterministic vs stochastic rounding; compare tail-ID log-loss and embedding norm drift.)
- What fails first when you move from synchronous to asynchronous updates? (Hot rows with conflicting updates; dense-layer divergence.)

**Red flags:**

- Plans linear hardware scaling without questioning the value of size
- Unaware of optimizer-state memory

#### Q02.22 — Loss functions as product decisions
`Level: Principal` · `Type: Strategy` · `Time: ~20 min`

**Ask:** "Across our org, teams use pointwise log-loss, pairwise, listwise softmax and contrastive losses, each claiming theirs is best. Leadership asks you to standardise. What's your framework, and what would you actually mandate?"

**Listen for:**

- Ties losses to how predictions are consumed: probabilities vs orderings vs representations
- Proper scoring rules where values are consumed; ranking losses where only order matters
- Pairwise/listwise biases: position, popularity, sampling; calibration loss
- Mandates on interfaces (calibrated outputs, logged propensities), not specific losses
- Encourages hybrid losses with explicit weights and measurement

<details markdown="1">
<summary>Model answer</summary>

**Framework: the loss follows the consumer.** Ask what downstream component consumes the model's output.

1. **Values are consumed** (auctions, bid optimisation, expected-value blending of multiple objectives, budget pacing): outputs must be calibrated probabilities. Use a proper scoring rule (log-loss) at least as a component, plus a calibration layer and calibration guardrails.
2. **Only order within a request is consumed** (a final reranker in organic search): listwise softmax or pairwise losses optimise closer to NDCG; calibration is optional.
3. **Representations are consumed** (retrieval embeddings, shared user embeddings): contrastive losses with explicit sampling corrections; the downstream consumer is an ANN index plus later stages, so recall@k at the candidate-set size is the target.

Most real systems need two at once: a ranker whose scores both order results and feed a blend. Hybrid losses (log-loss plus a listwise term, weighted) are common and work well; the weight is a product decision, not a modelling detail.

**What I would mandate** (interfaces, not losses):

- Any model whose output is combined numerically with another model's output must publish calibrated probabilities, with calibration monitored per major segment.
- Any model trained on logged interactions must document its handling of position bias and sampling bias (logQ, IPS, or explicit statement of none), and serving must log propensities where randomisation exists.
- Standard evaluation per model type: NE and calibration for probability models; NDCG/GAUC per request for rankers; recall@k vs exact search and stratified by popularity for retrievers.
- Every launch's offline-to-online correlation is tracked, so the org learns which offline metrics predict outcomes per surface.

**What I would not mandate:** a specific loss. Teams should be free to innovate on objectives within these interfaces. Standardising the loss freezes research; standardising the contract enables composition.

**Expected pushback and response:** research teams worry about calibration overhead; a shared calibration service makes it cheap. Product teams want "one number"; give them per-surface decision metrics backed by the online-offline correlation data.

</details>

**Follow-ups:**

- When does a pairwise loss produce badly calibrated outputs that break an auction? (Scores are shift-invariant in pairwise training; arbitrary offsets across queries.)
- How do you blend three calibrated probabilities into one score? (Expected value under a utility model; weights from business value, tuned via experiments.)

**Red flags:**

- Picks one loss for everything
- Treats loss choice as purely a modelling preference

#### Q02.23 — A multi-year bet on numeric formats for training and serving
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** You own the ML platform for search, recommendations and ads. Hardware roadmaps now offer fp8 training, fp4 and microscaling formats for inference, and int8 or binary embeddings for retrieval. Your teams train everything in bf16 and serve fp16 rankers and fp32 embeddings. Lay out a two-to-three-year strategy for numeric precision: where to move, in what order, what to build centrally, and how you keep quality from silently eroding.

**Listen for:**

- Precision as an economic lever: memory, bandwidth and FLOPs scale roughly with bits, so halving bits buys capacity or cost.
- Sequencing by risk and payoff: retrieval storage and serving first, training last.
- Central numerics tooling: per-block scaling, quantisation-aware evaluation, a precision regression suite.
- Guardrails specific to the business: ads calibration, tail-item quality, reproducibility.
- Organisational mechanics: owning the format decision, hardware co-design, not letting each team reinvent quantisation.

<details markdown="1">
<summary>Model answer</summary>

**Frame the economics.** For memory-bound workloads (embedding lookups, LLM decoding, ANN scans) cost scales nearly linearly with bytes moved. A 1B-item index at 256 dimensions is 1 TB in fp32, 256 GB in int8, 32 GB binary. For compute-bound training, fp8 tensor cores roughly double bf16 throughput, but end-to-end gains are usually 1.3x to 1.6x because of non-GEMM work and communication. Precision is therefore a capacity lever: the savings can buy bigger models or bigger indexes, not just a smaller bill. That is how I would pitch it to leadership.

**Sequencing by risk-adjusted payoff.**

*Year 1: serving and storage.*

- Embeddings: move retrieval to int8 scalar quantisation with per-dimension scales (typically under 1% recall loss), and test binary or 1.5-bit codes plus fp re-ranking of a shortlist for first-stage recall. Train with Matryoshka or quantisation-aware objectives so new models are robust by construction.
- Rankers: int8 or fp8 weights and activations for dense layers with per-channel scales; keep the final logit layer and calibration in higher precision.
- LLM components (query rewriting, generation): 4-bit weight-only quantisation is mature; adopt with an evaluation harness.

*Year 2: training in fp8 for dense compute.* Adopt fp8 GEMMs with per-block scaling (microscaling) for the large dense and transformer parts, master weights and optimizer state in fp32, reductions in fp32. Start with the largest compute-bound models where the win is biggest and the team is strongest.

*Year 3: selective lower precision.* fp4 inference for LLM serving where the quality evaluation allows, low-precision optimizer states (8-bit Adam) for memory relief, and hardware co-design input for the next accelerator purchase.

**What to build centrally.**

- A numerics library with the blessed recipes (scaling granularity, which ops stay in fp32, rounding modes) so forty teams do not each invent their own.
- A precision regression suite: every model ships with a reference bf16 or fp32 evaluation, and each lower-precision variant must pass gates on quality metrics, calibration, and slices.
- Observability: overflow/underflow counters, amax histories, and drift between reference and quantised outputs in production shadow traffic.

**Guardrails specific to this business.**

- Ads: predicted CTR feeds auctions and billing. A 2% systematic calibration shift is a revenue and trust event. Calibration error is a hard gate, measured on slices (small advertisers, new campaigns).
- Tail items and cold-start: quantisation error hurts low-norm and rarely updated embeddings most; evaluate on tail slices, not averages.
- Reproducibility: lower precision plus non-deterministic kernels makes day-over-day diffs noisier; define acceptable tolerances so on-call engineers are not chasing numeric noise.

**Org and decision rights.** One platform group owns the format matrix and the recipes; product teams own their quality sign-off. Tie the programme to the capacity plan: commit that, for example, 30% of the saved serving capacity is reinvested in larger models, so teams see upside rather than only risk. Revisit annually with hardware vendors, because the formats themselves are still moving.

**What I would not do.** Mandate fp8 training everywhere on day one, or accept "average metric unchanged" as the gate.

</details>

**Follow-ups:**

- How would you decide between int8 embeddings and a smaller fp16 dimension at the same byte budget?
- What evidence would make you pull fp8 training back to bf16 for a model family?
- How do you budget engineering headcount against the projected hardware savings?

**Red flags:**

- Treats precision as a purely kernel-level detail with no business guardrails.
- Proposes starting with the riskiest change (low-precision training of revenue-critical models).
- No plan for central tooling, leading to every team reinventing quantisation.

#### Q02.24 — Using scaling laws to plan a multi-year compute budget for recommendation models
`Level: Principal` · `Type: Strategy` · `Time: ~25 min`

**Ask:** Leadership asks whether doubling the training compute for your recommendation foundation model next year is worth it, and how to split it between model size, data and embedding capacity. You have results from about 20 training runs at different scales. How do you fit and use a scaling law, what does the optimisation and information-theory view tell you about its limits, and how do you present the decision?

**Listen for:**

- Fit a power law with an irreducible term, $L(C) = E + A C^{-\alpha}$, in log space, with uncertainty.
- Compute-optimal allocation between parameters and tokens comes from minimising $L(N, D)$ subject to $C \approx 6ND$.
- Irreducible loss is the entropy of the target given the features: the floor a better optimiser cannot beat.
- Recsys differences: sparse embedding parameters do not scale like dense ones, data is non-stationary and finite per user, and offline loss to online value is not linear.
- Present marginal value per unit compute with confidence intervals, not a single extrapolated point.

<details markdown="1">
<summary>Model answer</summary>

**Fit.** Model the loss (normalised cross-entropy or log-loss) as

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

with $N$ dense parameters and $D$ training examples. Fit by minimising a robust loss (Huber on log-loss residuals) over the 20 runs, bootstrapping runs to get intervals on $\alpha$, $\beta$ and $E$. Each run must be near-optimally tuned at its own scale (learning rate and schedule length matched to $D$); otherwise you are fitting your tuning mistakes, which is the single most common error in scaling studies.

**Allocate.** With $C \approx 6ND$ FLOPs, minimise $L$ subject to the budget. Setting the Lagrangian derivative to zero gives $\alpha A N^{-\alpha} = \beta B D^{-\beta}$, hence

$$
N^{*} \propto C^{\frac{\beta}{\alpha + \beta}}, \qquad D^{*} \propto C^{\frac{\alpha}{\alpha + \beta}}
$$

If $\alpha \approx \beta$, grow both as $\sqrt{C}$. Doubling compute then reduces the reducible loss by a factor of about $2^{-\alpha\beta/(\alpha+\beta)}$. With $\alpha = \beta = 0.3$, that is $2^{-0.15} \approx 0.90$, a 10% cut of the reducible part, not of the whole loss.

**The information-theoretic floor.** Log-loss decomposes as the conditional entropy $H(Y \mid X)$ plus the KL divergence from the true conditional to the model. $E$ estimates $H(Y \mid X)$ for the current feature set: click behaviour is genuinely noisy, so $E$ is often most of the loss. If you are already near $E$, no amount of compute helps; only new information (features, context, better labels) lowers the floor. This is the most important strategic insight: compare "double compute" with "add a new signal" on the same axis, expected loss reduction per unit of cost.

**Where recsys breaks the LLM template.**

- Embedding tables add parameters with almost no FLOPs; their benefit saturates with ID coverage and frequency, so fit them as a separate axis (or in bytes, not parameters).
- Data is not an unlimited pool: per-user history is finite and stale data has a decaying value under distribution shift, so "more $D$" means longer windows with diminishing or negative returns. Fit $D$ with recency-weighted data or cap it.
- Serving cost: a larger ranker must meet a latency budget on every request; the compute-optimal training point is not the inference-optimal one. Distillation into the serving model and the capacity of the serving fleet are part of the plan.
- Offline to online: map loss reductions to business metrics with the historical relation from past launches (for example, how online engagement moved per 0.1% normalised-entropy gain), including its noise.

**Present the decision.** Show a curve of predicted loss versus compute with confidence bands, the marginal online value per doubling with uncertainty, the comparison against non-compute investments (features, data quality), and the serving cost implied. Recommend a staged commitment: fund a 2x run at the extrapolated optimum with a checkpoint gate (does the measured loss fall within the predicted band?) before committing the full budget. If it lands outside the band, the scaling law is wrong and the plan changes; that is a feature, not a failure.

</details>

**Follow-ups:**

- How would you detect that your scaling exponent is an artefact of poor learning-rate tuning at large scale?
- How do you fold the latency budget of serving into the compute-optimal choice?
- What do you do if the fitted $E$ is higher than the loss of your best production model?

**Red flags:**

- Extrapolates a straight log-log line with no irreducible term and no uncertainty.
- Treats embedding parameters and dense parameters as interchangeable.
- Presents offline loss gains as revenue without a calibrated mapping.

## Case study / design exercise

**Prompt.** You inherit a two-tower retrieval model for a video platform. It uses dot-product similarity, in-batch negatives with no correction, batch size 2,048, Adam for all parameters, and a 512-dimensional output indexed in an HNSW graph. Complaints: (1) results are dominated by the same 2,000 popular videos; (2) newly uploaded videos take days to get any retrieval traffic; (3) training occasionally diverges; (4) the index costs too much. Redesign the training objective, geometry, optimiser and serving representation.

**Constraints and numbers.**

- 200M items, 30M new per month; 1B users; 50k QPS for retrieval; p99 latency budget 20 ms for the retrieval stage.
- Item frequency follows a Zipf-like law; the top 0.01% of items account for 30% of positives.
- Current HNSW index: 200M x 512 x 4 bytes, about 410 GB, replicated 20x.
- Training budget: 64 GPUs; one full retrain per week, incremental updates daily.

**Expected phases.**

1. **Diagnose (10 min)**: tie each complaint to a mechanism (norm-as-popularity, no logQ, item tower cold start, Adam on sparse IDs, index size).
2. **Objective and geometry (10 min)**: normalised embeddings with learned temperature, logQ correction with streaming frequency estimation, mixed negatives, explicit popularity scalar.
3. **Cold start (5-10 min)**: content features in the item tower so new items get embeddings at upload; no reliance on ID embeddings alone; ID dropout during training.
4. **Optimisation and stability (5 min)**: row-wise Adagrad for ID tables, AdamW for dense, warmup, clipping, monitoring.
5. **Serving (5-10 min)**: dimension reduction via Matryoshka, PQ, cost arithmetic, recall validation.

**Rubric.**

| Area | Meets bar (Staff) | Exceeds bar (Principal) |
|---|---|---|
| Diagnosis | Correctly links popularity to norms and missing logQ | Quantifies expected effects and designs ablations to confirm each mechanism before changing everything |
| Objective | Normalised embeddings, temperature, logQ, mixed negatives | Treats popularity as an explicit, product-tunable signal and plans metric slices to govern it |
| Cold start | Content features and ID dropout in item tower | Upload-time embedding pipeline with freshness SLA and exploration integration |
| Optimisation | Row-wise Adagrad plus AdamW, warmup, clipping | Instrumentation and automatic rollback as part of continual training |
| Serving | Reduces memory with PQ or smaller dims, validates recall | Full cost model, tiered re-ranking, and migration plan with index compatibility |

<details markdown="1">
<summary>Reference solution sketch</summary>

**Diagnosis.**

- Popular-item domination: dot product lets norms encode popularity; but note that in-batch training *without* logQ actually demotes popular items in the learned score. Both effects coexist; measure: plot item norm vs log frequency, and retrieval share by popularity decile. Likely the norm effect dominates here because Adam on ID embeddings inflates norms of frequent items.
- Cold-start: if the item tower is driven mainly by item-ID embeddings, new items have random or zero embeddings.
- Divergence: Adam on sparse rows (stale second moments), no warmup or clipping.
- Index cost: 410 GB x 20 replicas, about 8 TB of RAM.

**Objective.** Normalise both towers; learnable temperature initialised at 0.05 with a clamp. Logits $s/\tau - \log\hat Q(j)$ with streaming frequency estimates; mask accidental hits. Add 4,096 uniformly sampled negatives per batch, shared across queries, with their own $\log Q$ term, to cover the tail. Expose a separate popularity scalar to the ranking stage.

**Cold start.** Item tower uses title and description text, visual embeddings, creator embedding, and category; the ID embedding is added with dropout (e.g., 50% of training examples drop it) so the tower learns to work without it. New uploads are embedded at ingestion and inserted into the index within minutes. Combine with an exploration budget in ranking.

**Optimisation.** Row-wise Adagrad for ID tables with initial accumulator 0.1; AdamW for dense, warmup 2% of steps, cosine decay for weekly retrain, constant small LR for daily incremental. Global gradient clipping at a norm tuned from the healthy-run distribution. Monitor update-to-weight ratios and embedding norm percentiles; auto-rollback on loss spikes.

**Serving.** Train with Matryoshka losses at 64/128/256/512. Index the 128-d prefix with PQ at $M=32$ (32 bytes per item): $200\text{M}\times32$ B = 6.4 GB per replica, vs 410 GB. Retrieve top 1,000 by ADC, re-rank with 256-d fp16 vectors (102 GB, held in a sharded store) to top 500 for the ranker. Validate recall@500 against exact 512-d search on a probe set; expect a few points of loss, recovered by re-ranking. Memory drops from about 8 TB to well under 1 TB across replicas.

**Migration.** Ship behind an A/B with the old index; slice metrics by popularity decile and item age; set product-agreed targets for tail exposure and engagement.

</details>

## Rapid-fire round

1. Ranking by dot product for a fixed query depends on which two quantities?
2. What is $\nabla_z$ of softmax cross-entropy?
3. Write log-sum-exp stably.
4. $H(p,q) - H(p) = ?$
5. Which KL direction is mode-seeking?
6. Upper limit of the InfoNCE MI estimate with $K$ candidates?
7. In sampled softmax with proposal $Q$, what do you add to the logits?
8. Why does Adam's L2 differ from AdamW's weight decay?
9. What is the per-user cost of an implicit ALS update with the Gram-matrix trick?
10. Stability condition for gradient descent on a quadratic with max curvature $\lambda_{\max}$?
11. What does normalised entropy normalise by?
12. Storage per vector for PQ with $M=64$ and 256 centroids?
13. What is the linear scaling rule, and when does it break?
14. Why do recsys teams often raise Adam's epsilon?
15. For unit vectors, relate squared Euclidean distance to cosine.

<details markdown="1">
<summary>Answers</summary>

1. The item norm and the cosine of the angle with the query.
2. $p - y$.
3. $m + \log\sum_j e^{z_j - m}$ with $m = \max_j z_j$.
4. $\mathrm{KL}(p\Vert q)$.
5. Reverse KL, $\mathrm{KL}(q\Vert p)$.
6. $\log K$.
7. $-\log Q(j)$ for each sampled item (including the positive).
8. Adam's L2 gradient is divided by $\sqrt{\hat v}$, so frequently updated weights are regularised less; AdamW applies decay directly to weights, independent of gradient statistics.
9. $O(k^2 n_u + k^3)$.
10. $\eta < 2/\lambda_{\max}$.
11. The entropy of the empirical base rate (log-loss of always predicting the average CTR).
12. 64 bytes (plus shared codebooks).
13. Scale the SGD learning rate linearly with batch size (with warmup); it breaks beyond the critical batch size and is weaker for adaptive optimizers.
14. Rarely updated parameters have tiny second-moment estimates, producing huge steps; a larger epsilon caps them.
15. $\lVert q - d\rVert^2 = 2 - 2\cos\phi$.

</details>

## Preparation notes for candidates

- Derive on paper until fluent: softmax CE gradient, the logQ correction, the InfoNCE bound, the ALS normal equations, Adam's update with bias correction. Interviewers at this level ask you to derive, then ask what the derivation implies.
- Always connect a formula to a system symptom: norms to popularity, temperature to hard-negative weighting, epsilon to rare-ID spikes, batch size to negatives.
- Build a small two-tower model on a public interaction dataset; toggle dot vs cosine, logQ on and off, batch sizes, and temperature; plot recall by popularity decile. This single exercise covers half the chapter.
- Practise memory arithmetic quickly: rows x dims x bytes, optimizer state multiples, PQ code sizes.
- Common traps: comparing losses across batch sizes or temperatures, calling InfoNCE an MI estimator, applying logQ at serving, trusting AUC for auction models.

## Further reading

- Strang, *Linear Algebra and Learning from Data*, 2019 — SVD, low rank and PCA with an ML lens.
- Boyd and Vandenberghe, 2004, *Convex Optimization* — the reference for convexity and duality.
- Cover and Thomas, 2006, *Elements of Information Theory* — entropy, KL and mutual information.
- Hu, Koren and Volinsky, 2008, *Collaborative Filtering for Implicit Feedback Datasets* — weighted ALS and confidence weighting.
- Koren, Bell and Volinsky, 2009, *Matrix Factorization Techniques for Recommender Systems* — the MF overview.
- Bengio and Senécal, 2008, *Adaptive Importance Sampling to Accelerate Training of a Neural Probabilistic Language Model* — sampled softmax foundations.
- Yi et al., 2019, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* — logQ correction with streaming frequency estimation.
- van den Oord, Li and Vinyals, 2018, *Representation Learning with Contrastive Predictive Coding* — InfoNCE.
- Poole et al., 2019, *On Variational Bounds of Mutual Information* — rigorous treatment of the InfoNCE bound.
- Wang and Liu, 2021, *Understanding the Behaviour of Contrastive Loss* — temperature and hardness.
- Kingma and Ba, 2015, *Adam*; Loshchilov and Hutter, 2019, *Decoupled Weight Decay Regularization* — Adam and AdamW.
- Duchi, Hazan and Singer, 2011, *Adaptive Subgradient Methods* — Adagrad.
- Goyal et al., 2017, *Accurate, Large Minibatch SGD* — linear scaling and warmup.
- McCandlish et al., 2018, *An Empirical Model of Large-Batch Training* — gradient noise scale and critical batch size.
- Cohen et al., 2021, *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability* — sharpness and step size.
- Jégou, Douze and Schmid, 2011, *Product Quantization for Nearest Neighbor Search* — PQ.
- Kusupati et al., 2022, *Matryoshka Representation Learning* — nested embeddings.
